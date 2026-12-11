import casadi
import meshcat.geometry as mg
import math
import multiprocessing
import numpy as np
import pinocchio as pin
from pinocchio import casadi as cpin
from pinocchio.visualize import MeshcatVisualizer
from tf_transformations import quaternion_from_euler, euler_from_quaternion, quaternion_from_matrix
import os
import sys
import cv2
import rclpy
from rclpy.node import Node
from std_msgs.msg import Header, String
from builtin_interfaces.msg import Time
from std_srvs.srv import SetBool, Trigger
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.impl.implementation_singleton import rclpy_implementation
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
# from data_msgs.msg import ArmControlStatus
import argparse
from ament_index_python.packages import get_package_share_directory
import ast
import threading
import time
from pathlib import Path
import xml.etree.ElementTree as ET
from piper_ik_timing import IkTimingExecutor, IkTimingLog, TimedLock

HEARTBEAT_TIMEOUT = 3.0  # seconds, measured on the IK host
GRIPPER_FEEDBACK_MAX_AGE = 0.25
FLOOR_CLIPPING_CLEARANCE = 0.01
CARTESIAN_TARGET_MAX_AGE_NS = 1_000_000_000
IK_SEED_MAX_JOINT_GAP = math.radians(10.0)
JOINT_LIMITS_RAD = (
    (-154.0 / 180.0 * math.pi, 154.0 / 180.0 * math.pi),
    (0.0, 195.0 / 180.0 * math.pi),
    (-175.0 / 180.0 * math.pi, 0.0),
    (-102.0 / 180.0 * math.pi, 102.0 / 180.0 * math.pi),
    (-75.0 / 180.0 * math.pi, 75.0 / 180.0 * math.pi),
    (-120.0 / 180.0 * math.pi, 120.0 / 180.0 * math.pi),
)

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'


def matrix_to_xyzrpy(matrix):
    x = matrix[0, 3]
    y = matrix[1, 3]
    z = matrix[2, 3]
    roll = math.atan2(matrix[2, 1], matrix[2, 2])
    pitch = math.asin(-matrix[2, 0])
    yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    return [x, y, z, roll, pitch, yaw]


def create_transformation_matrix(x, y, z, roll, pitch, yaw):
    transformation_matrix = np.eye(4)
    A = np.cos(yaw)
    B = np.sin(yaw)
    C = np.cos(pitch)
    D = np.sin(pitch)
    E = np.cos(roll)
    F = np.sin(roll)
    DE = D * E
    DF = D * F
    transformation_matrix[0, 0] = A * C
    transformation_matrix[0, 1] = A * DF - B * E
    transformation_matrix[0, 2] = B * F + A * DE
    transformation_matrix[0, 3] = x
    transformation_matrix[1, 0] = B * C
    transformation_matrix[1, 1] = A * E + B * DF
    transformation_matrix[1, 2] = B * DE - A * F
    transformation_matrix[1, 3] = y
    transformation_matrix[2, 0] = -D
    transformation_matrix[2, 1] = C * F
    transformation_matrix[2, 2] = C * E
    transformation_matrix[2, 3] = z
    transformation_matrix[3, 0] = 0
    transformation_matrix[3, 1] = 0
    transformation_matrix[3, 2] = 0
    transformation_matrix[3, 3] = 1
    return transformation_matrix

class PikaFloorGuard:
    def __init__(self, model, clearance, urdf_path, plane_z=0.0):
        self.model = model
        self.data = model.createData()
        self.wrist_id = model.getJointId("joint6")
        self.clearance = clearance
        self.plane_z = plane_z
        self.vertices = self._gripper_hull(Path(urdf_path))
        self.reach_bound = (
            sum(np.linalg.norm(p.translation) for p in model.jointPlacements[1:])
            + float(np.max(np.linalg.norm(self.vertices, axis=1)))
        )

    def _gripper_hull(self, urdf_path):
        from scipy.spatial import ConvexHull

        mounted = pin.buildModelFromUrdf(str(urdf_path))
        if self.model.nq != 6 or mounted.nq != 8:
            raise ValueError("Pika floor guard requires the six-axis PiPER and two finger joints")
        for i in range(1, 7):
            name = f"joint{i}"
            active_id = self.model.getJointId(name)
            mounted_id = mounted.getJointId(name)
            if not self.model.jointPlacements[active_id].isApprox(mounted.jointPlacements[mounted_id]):
                raise ValueError(f"Pika floor URDF placement differs for {name}")

        data = mounted.createData()
        q = pin.neutral(mounted)
        wrist_id = mounted.getJointId("joint6")
        root = ET.parse(urdf_path).getroot()
        vertices = []
        for link_name, jaw_name in (("gripper_base", None), ("link7", "joint7"), ("link8", "joint8")):
            collision = root.find(f"./link[@name='{link_name}']/collision")
            mesh = collision.find("geometry/mesh")
            prefix = "package://pika_gripper_description/"
            filename = mesh.get("filename")
            if not filename.startswith(prefix):
                raise ValueError(f"Unexpected Pika collision mesh for {link_name}: {filename}")
            path = urdf_path.parent.parent / filename.removeprefix(prefix)
            # Binary STL records contain one normal, three vertices and a two-byte attribute.
            triangles = np.fromfile(path, dtype=np.dtype([("normal", "<f4", 3),
                ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]), offset=84)
            points = triangles["vertices"].reshape(-1, 3).astype(float)
            points *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            origin = collision.find("origin")
            xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            geometry = pin.SE3(pin.rpy.rpyToMatrix(rpy), xyz)
            jaw_positions = (0.0,)
            if jaw_name is not None:
                q_index = mounted.joints[mounted.getJointId(jaw_name)].idx_q
                jaw_positions = (mounted.lowerPositionLimit[q_index], mounted.upperPositionLimit[q_index])
            for jaw in jaw_positions:
                if jaw_name is not None:
                    q[q_index] = jaw
                pin.framesForwardKinematics(mounted, data, q)
                frame = data.oMf[mounted.getFrameId(link_name)]
                placement = data.oMi[wrist_id].inverse() * frame * geometry
                vertices.append(points @ placement.rotation.T + placement.translation)

        points = np.concatenate(vertices)
        # The lowest point in any direction lies on the hull. Including both
        # endpoints of each prismatic joint covers its full travel.
        return points[ConvexHull(points).vertices]

    def lowest_z(self, joints):
        pin.forwardKinematics(self.model, self.data, joints)
        wrist = self.data.oMi[self.wrist_id]
        return wrist.translation[2] + float(np.min(self.vertices @ wrist.rotation[2, :]))

    def clearance_at(self, joints):
        return self.lowest_z(joints) - self.plane_z

    def path_error(self, start, target, minimum_clearance=None):
        clearance = self.clearance if minimum_clearance is None else max(self.clearance, minimum_clearance)
        start = np.asarray(start, dtype=float)
        target = np.asarray(target, dtype=float)
        if start.shape != (6,) or not np.isfinite(start).all():
            return "invalid starting joint angles"
        if target.shape != (6,) or not np.isfinite(target).all():
            return "invalid target joint angles"
        for index, (q, (lo, hi)) in enumerate(zip(target, JOINT_LIMITS_RAD), 1):
            if not lo <= q <= hi:
                return f"target J{index} {math.degrees(q):.3f} deg is outside [{math.degrees(lo):.3f}, {math.degrees(hi):.3f}] deg"

        required = f"{clearance * 1000:.1f} mm required"
        for label, joints in (("start", start), ("target", target)):
            height = self.clearance_at(joints)
            if height < clearance:
                return f"{label} clearance {height * 1000:.1f} mm ({required})"

        # Bound the lowest possible point between the sampled joint poses.
        pending = [(start, target)]
        while pending:
            left, right = pending.pop()
            midpoint = (left + right) * 0.5
            height = self.clearance_at(midpoint)
            uncertainty = self.reach_bound * float(np.sum(np.abs(right - left))) * 0.5
            if height - uncertainty >= clearance:
                continue
            if height < clearance:
                return f"path clearance {height * 1000:.1f} mm ({required})"
            if uncertainty <= 0.001:
                return f"path clearance cannot be verified at {height * 1000:.1f} mm ({required})"
            pending.extend(((left, midpoint), (midpoint, right)))
        return None


class Arm_IK:
    def __init__(self, args, optimizer_only=False):
        self.args = args
        np.set_printoptions(precision=5, suppress=True, linewidth=200)

        package_path = get_package_share_directory('piper_description')
        urdf_path = os.path.join(package_path, 'urdf', 'piper_description' + ('-lift.urdf' if args.lift else '.urdf'))

        self.robot = pin.RobotWrapper.BuildFromURDF(
            urdf_path,
            package_dirs=package_path,  # 添加包搜索路径
        )

        # self.robot = pin.RobotWrapper.BuildFromURDF(urdf_path)

        self.mixed_jointsToLockIDs = ["joint7",
                                      "joint8"
                                      ]

        self.reduced_robot = self.robot.buildReducedRobot(
            list_of_joints_to_lock=self.mixed_jointsToLockIDs,
            reference_configuration=np.array([0] * self.robot.model.nq),
        )

        # self.mixed_jointsToLockIDs = []
        # self.reduced_robot = self.robot

        # self.first_matrix = create_transformation_matrix(0, 0, 0, 0, -1.57, -1.57)
        self.first_matrix = create_transformation_matrix(0, 0, 0, 0, -1.57, 0)
        self.second_matrix = create_transformation_matrix(self.args.gripper_xyzrpy[0], self.args.gripper_xyzrpy[1], self.args.gripper_xyzrpy[2],
                                                          self.args.gripper_xyzrpy[3], self.args.gripper_xyzrpy[4], self.args.gripper_xyzrpy[5])
        self.last_matrix = np.dot(self.first_matrix, self.second_matrix)
        q = quaternion_from_matrix(self.last_matrix)
        self.reduced_robot.model.addFrame(
            pin.Frame('ee',
                      self.reduced_robot.model.getJointId('joint6'),
                      pin.SE3(
                          # pin.Quaternion(1, 0, 0, 0),
                          pin.Quaternion(q[3], q[0], q[1], q[2]),
                          np.array([self.last_matrix[0, 3], self.last_matrix[1, 3], self.last_matrix[2, 3]]),  # -y
                      ),
                      pin.FrameType.OP_FRAME)
        )

        if optimizer_only:
            self._init_optimizer()
            return

        self.geom_model = pin.buildGeomFromUrdf(self.robot.model, urdf_path, pin.GeometryType.COLLISION)
        for i in range(4, 10):
            for j in range(0, 3):
                self.geom_model.addCollisionPair(pin.CollisionPair(i, j))
        self.geometry_data = pin.GeometryData(self.geom_model)

        # print("self.robot.model.nq:", self.robot.model.nq)
        # for i, joint in enumerate(self.reduced_robot.model.joints):
        #     joint_name = self.reduced_robot.model.names[i]
        #     print(f"Joint {i}: {joint_name}, ID: {joint.id}")
        # for i in range(self.reduced_robot.model.nframes):
        #    frame = self.reduced_robot.model.frames[i]
        #    frame_id = self.reduced_robot.model.getFrameId(frame.name)
        #    print(f"Frame ID: {frame_id}, Name: {frame.name}")

        # # Initialize the Meshcat visualizer  for visualization
        self.vis = MeshcatVisualizer(self.reduced_robot.model, self.reduced_robot.collision_model, self.reduced_robot.visual_model)
        self.vis.initViewer(open=False)
        self.vis.loadViewerModel("pinocchio")
        camera_target = np.eye(4)
        camera_target[:3, 3] = [0.22, 0.0, 0.23]
        self.vis.viewer["/Cameras/default"].set_transform(camera_target)
        # The Meshcat camera's local coordinates are Y-up. Half the default
        # orbit distance gives a closer view while preserving mouse orbit.
        camera = self.vis.viewer["/Cameras/default/rotated/<object>"]
        camera.set_property("position", [1.05, 0.53, 0.95])
        self.vis.viewer["pinocchio"].set_property("visible", False)

        target_marker = self.vis.viewer["ee_target"]
        target_marker.set_property("visible", False)
        target_marker["origin"].set_object(mg.Sphere(0.012), mg.MeshBasicMaterial(color=0xFFFFFF))
        axis_length = 0.14
        for index, (axis, color) in enumerate(zip("xyz", (0xFF625D, 0x48EF89, 0x54A8FF))):
            size = np.full(3, 0.009)
            size[index] = axis_length
            offset = np.eye(4)
            offset[index, 3] = axis_length / 2
            marker_axis = target_marker[axis]
            marker_axis.set_object(mg.Box(size), mg.MeshBasicMaterial(color=color))
            marker_axis.set_transform(offset)

    def _init_optimizer(self):
        # Creating Casadi models and data for symbolic computing
        self.cmodel = cpin.Model(self.reduced_robot.model)
        self.cdata = self.cmodel.createData()

        # Creating symbolic variables
        self.cq = casadi.SX.sym("q", self.reduced_robot.model.nq, 1)
        self.cTf = casadi.SX.sym("tf", 4, 4)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.cq)

        # # Get the hand joint ID and define the error function
        self.gripper_id = self.reduced_robot.model.getFrameId("ee")
        self.error = casadi.Function(
            "error",
            [self.cq, self.cTf],
            [
                casadi.vertcat(
                    cpin.log6(
                        self.cdata.oMf[self.gripper_id].inverse() * cpin.SE3(self.cTf)
                    ).vector,
                )
            ],
        )

        # Defining the optimization problem
        self.opti = casadi.Opti()
        self.var_q = self.opti.variable(self.reduced_robot.model.nq)
        # self.var_q_last = self.opti.parameter(self.reduced_robot.model.nq)   # for smooth
        self.param_tf = self.opti.parameter(4, 4)

        # self.totalcost = casadi.sumsqr(self.error(self.var_q, self.param_tf))
        # self.regularization = casadi.sumsqr(self.var_q)

        error_vec = self.error(self.var_q, self.param_tf)
        pos_error = error_vec[:3]  # 取前3个值为位置误差
        ori_error = error_vec[3:]  # 取后3个值为姿态误差
        # 设置位置和姿态的权重
        weight_position = 1.0  # 位置权重
        weight_orientation = 1.0  # 姿态权重
        # 总成本函数
        self.totalcost = casadi.sumsqr(weight_position * pos_error) + casadi.sumsqr(weight_orientation * ori_error)
        # 正则化项
        self.regularization = casadi.sumsqr(self.var_q)

        # self.smooth_cost = casadi.sumsqr(self.var_q - self.var_q_last) # for smooth

        # Setting optimization constraints and goals
        self.opti.subject_to(self.opti.bounded(
            self.reduced_robot.model.lowerPositionLimit,
            self.var_q,
            self.reduced_robot.model.upperPositionLimit)
        )
        # print("self.reduced_robot.model.lowerPositionLimit:", self.reduced_robot.model.lowerPositionLimit)
        # print("self.reduced_robot.model.upperPositionLimit:", self.reduced_robot.model.upperPositionLimit)
        self.opti.minimize(20 * self.totalcost + 0.01 * self.regularization)
        # self.opti.minimize(20 * self.totalcost + 0.01 * self.regularization + 0.1 * self.smooth_cost) # for smooth

        opts = {
            'ipopt': {
                'print_level': 0,
                'max_iter': 50,
                'tol': 1e-4
            },
            'print_time': False
        }
        if self.args.ik_timeout > 0:
            opts['ipopt']['max_wall_time'] = self.args.ik_timeout
        self.opti.solver("ipopt", opts)

    def solve(self, target_pose, seed):
        model = self.reduced_robot.model
        self.opti.set_initial(self.var_q, np.clip(seed, model.lowerPositionLimit, model.upperPositionLimit))
        self.opti.set_value(self.param_tf, target_pose)
        started_ns = time.monotonic_ns()
        try:
            sol = self.opti.solve_limited()
        except RuntimeError as exc:
            return None, dict(started_ns=started_ns, duration_ns=time.monotonic_ns() - started_ns,
                              status="solver_error", error=str(exc), timed_out=False)

        elapsed_ns = time.monotonic_ns() - started_ns
        stats = sol.stats()
        status = stats.get("return_status")
        timed_out = status in ("Maximum_WallTime_Exceeded", "Maximum_CpuTime_Exceeded") or (
            self.args.ik_timeout > 0 and elapsed_ns > self.args.ik_timeout * 1e9
        )
        result = np.asarray(sol.value(self.var_q)).reshape(-1) if not timed_out else None
        return result, dict(started_ns=started_ns, duration_ns=elapsed_ns,
                            iterations=stats.get("iter_count"), status=status, timed_out=timed_out)

    def check_self_collision(self, q, gripper=np.array([0, 0])):
        pin.forwardKinematics(self.robot.model, self.robot.data, np.concatenate([q, gripper], axis=0))
        pin.updateGeometryPlacements(self.robot.model, self.robot.data, self.geom_model, self.geometry_data)
        collision = pin.computeCollisions(self.geom_model, self.geometry_data, False)
        # print("collision:", collision)
        return collision

    def get_pose(self, q):
        index = 6 + (1 if self.args.lift else 0)
        pin.forwardKinematics(self.reduced_robot.model, self.reduced_robot.data, np.concatenate([q], axis=0))
        end_pose = create_transformation_matrix(self.reduced_robot.data.oMi[index].translation[0], self.reduced_robot.data.oMi[index].translation[1], self.reduced_robot.data.oMi[index].translation[2],
                                                math.atan2(self.reduced_robot.data.oMi[index].rotation[2, 1], self.reduced_robot.data.oMi[index].rotation[2, 2]),
                                                math.asin(-self.reduced_robot.data.oMi[index].rotation[2, 0]),
                                                math.atan2(self.reduced_robot.data.oMi[index].rotation[1, 0], self.reduced_robot.data.oMi[index].rotation[0, 0]))
        end_pose = np.dot(end_pose, self.last_matrix)
        return matrix_to_xyzrpy(end_pose)


def run_ik_optimizer(args, connection):
    # One persistent optimizer, independent of the ROS executor and device I/O.
    with connection:
        arm = Arm_IK(args, optimizer_only=True)
        connection.send(None)  # Ready for requests.
        try:
            while True:
                request_id, target, seed = connection.recv()
                result, stats = arm.solve(target, seed)
                connection.send((request_id, result, stats))
        except (EOFError, BrokenPipeError):
            return


class RosOperator(Node):
    def __init__(self, args, optimizer_connection, timing=None):
        super().__init__(f'piper_IK{args.index_name}')
        self.args = args
        self.ik_request_period_ns = 1e9 / args.ik_request_hz if args.ik_request_hz else 0
        self.next_ik_request_ns = 0
        self.optimizer_connection = optimizer_connection
        self.optimizer_ready = False
        self.optimizer_failed = False
        self.ik_pending = None
        self.ik_inflight = None
        self.ik_request_id = 0
        self.last_accepted_ik = None
        self.last_accepted_ik_stamp = -1
        self.arm_end_pose_subscriber = None
        self.arm_joint_state_publisher = None
        self.arm_end_pose_publisher = None
        self.arm_end_pose_orient_publisher = None
        self.arm_receive_end_pose_publisher = None
        self.lift_publisher = None
        self.last_ctrl_arm_joint_state = None
        self.arm_joint_state = None
        self.timing = timing
        self.publish_lock = TimedLock(timing) if timing is not None else threading.Lock()
        # None preserves ordinary IK use until a Pika inference session takes control.
        self.inference_enabled = None
        self.heartbeat_deadline = 0.0
        self.session_stamp = 0
        self.rejected_pose_stamp = -1
        self.gripper_width = None
        self.joint_feedback_time = self.gripper_feedback_time = -math.inf
        self.hold_target = None
        self.home_confirmed = False
        self.hold_pending = False
        self.home_active = False
        self.publish_thread = None
        self.home_thread = None
        self.sol_q = None
        self.msg = None
        self.xyzrpy = None
        self.display_target = None
        self.last_published_joint_command = None
        self.display_lift_position = None
        self.arm_ik = Arm_IK(args)
        self.floor_guard = (
            PikaFloorGuard(
                self.arm_ik.reduced_robot.model,
                args.pika_floor_clearance,
                args.pika_floor_urdf,
                plane_z=args.pika_floor_z,
            )
            if args.pika_floor_clearance is not None else None
        )
        self.floor_blocked = False
        self.floor_limited = False
        self.init_ros()

    def _floor_path_error(self, target, minimum_clearance=None):
        if self.floor_guard is None:
            return None
        measured = self.arm_joint_state
        if measured is None:
            return "no measured joint angles"
        age = time.monotonic() - self.joint_feedback_time
        if age > self.args.joint_feedback_max_age:
            return f"joint feedback too old ({age * 1000:.0f} ms)"
        error = self.floor_guard.path_error(measured, target, minimum_clearance)
        if error is not None:
            return f"from measured pose: {error}"
        previous = self.last_ctrl_arm_joint_state
        if previous is not None:
            error = self.floor_guard.path_error(previous, target, minimum_clearance)
            if error is not None:
                return f"from previous command: {error}"
        return None

    def _check_target_locked(self, target):
        error = self._floor_path_error(target)
        if error is None:
            return True
        self._stop_for_floor_locked(error)
        return False

    def _stop_for_floor_locked(self, error):
        if self.timing is not None:
            self.timing.record("floor_rejected", reason=error)
        self.floor_blocked = True
        self.home_active = False
        self._hold_locked()
        self.get_logger().error(f"Pika floor guard rejected joint motion: {error}")

    def _clip_inference_floor_target_locked(self, target, width):
        measured = self.arm_joint_state
        if measured is None or self.floor_guard is None or not math.isfinite(width):
            return None
        if target.shape != (6,) or not np.isfinite(target).all():
            return None
        if any(not lo <= q <= hi for q, (lo, hi) in zip(target, JOINT_LIMITS_RAD)):
            return None
        clearance = max(self.floor_guard.clearance, FLOOR_CLIPPING_CLEARANCE)
        if self._floor_path_error(measured, clearance) is not None:
            return None
        if self.floor_guard.clearance_at(measured) <= clearance:
            return None

        # Shorten the IK joint displacement while keeping its direction.
        # Test the entire path for each candidate, including from the last
        # command to account for a command still executing in the controller.
        delta = target - measured
        lower, upper = 0.0, 1.0
        accepted = measured.copy()
        for _ in range(8):
            fraction = (lower + upper) * 0.5
            candidate = measured + fraction * delta
            if self._floor_path_error(candidate, clearance) is None:
                lower, accepted = fraction, candidate
            else:
                upper = fraction

        # The original IK solution passed the existing arm self-collision
        # test. Check the replacement path with those same collision pairs.
        gripper = np.array([width / 2.0, -width / 2.0])
        previous = self.last_ctrl_arm_joint_state
        for start in (measured,) if previous is None else (measured, previous):
            steps = max(1, math.ceil(np.max(np.abs(accepted - start)) / math.radians(1.0)))
            for joints in np.linspace(start, accepted, steps + 1):
                if self.arm_ik.check_self_collision(joints, gripper):
                    return None
        if self._floor_path_error(accepted, clearance) is not None:
            return None
        return accepted

    def arm_joint_state_ctrl(self, joint_state):
        self.last_ctrl_arm_joint_state = joint_state[:6]
        joint_state_msg = JointState()
        joint_state_msg.header = Header()
        joint_state_msg.header.stamp = self.get_clock().now().to_msg()
        joint_state_msg.name = [f"joint{i}" for i in range(1, len(joint_state) + 1)]
        joint_state_msg.position = [float(v) for v in joint_state]
        joint_state_msg.velocity = [float(1) for v in joint_state]
        joint_state_msg.effort = [float(1) for v in joint_state]
        self.publish_arm_command(joint_state_msg)
        if len(joint_state) > 6:
            self._publish_gripper_width(joint_state[6], joint_state_msg.header.stamp)

    def publish_arm_command(self, msg):
        self.arm_joint_state_publisher.publish(msg)
        self.last_published_joint_command = msg

    def publish_joint_command_for_dashboard(self):
        command = self.last_published_joint_command
        if command is not None:
            self.dashboard_joint_command_publisher.publish(command)

    def _publish_gripper_width(self, width, stamp):
        if self.gripper_command_publisher is None or not math.isfinite(width):
            return
        if time.monotonic() - self.gripper_feedback_time > GRIPPER_FEEDBACK_MAX_AGE:
            return
        command = JointState()
        command.header.stamp = stamp
        command.name = ["joint7"]
        command.position = [float(np.clip(width, 0.0, 0.098))]
        command.velocity = [1.0]
        command.effort = [1.0]
        self.gripper_command_publisher.publish(command)

    def _hold_locked(self):
        self.last_accepted_ik = None
        self.floor_limited = False
        self.inference_enabled = False
        self.msg = self.sol_q = self.xyzrpy = None
        self.last_ctrl_arm_joint_state = None
        self.home_confirmed = False
        self.hold_target = None
        self.hold_pending = True
        self._publish_hold_locked()

    def _publish_hold_locked(self):
        # Never substitute zero angles or the last commanded pose for feedback.
        if self.hold_target is None:
            if self.arm_joint_state is None or time.monotonic() - self.joint_feedback_time > self.args.joint_feedback_max_age:
                return
            self.hold_target = self.arm_joint_state.copy()
            if self.gripper_width is not None:
                self.hold_target = np.r_[self.hold_target, self.gripper_width]
        self.arm_joint_state_ctrl(self.hold_target)
        self.hold_pending = False

    def start_from_home(self, request, response):
        return self.set_inference_enabled(SetBool.Request(data=True), response, require_home=True)

    def set_inference_enabled(self, request, response, require_home=False):
        with self.publish_lock:
            if request.data:
                if require_home and (not self.home_confirmed or self.arm_joint_state is None or
                                     np.max(np.abs(self.arm_joint_state - self.args.initial_joint)) > math.radians(1)):
                    response.message = 'Initial joint position has not been confirmed'
                    return response
                if not self.optimizer_ready or self.optimizer_failed:
                    response.message = 'IK optimizer is unavailable'
                    return response
                if self.inference_enabled or self.hold_pending or self.home_active:
                    response.message = 'An inference session or hold is already active'
                    return response
                now = time.monotonic()
                if (
                    now - self.joint_feedback_time > self.args.joint_feedback_max_age
                    or now - self.gripper_feedback_time > GRIPPER_FEEDBACK_MAX_AGE
                ):
                    response.message = 'Fresh Piper joint angles and Pika gripper width required'
                    return response
                error = self._floor_path_error(self.arm_joint_state)
                if error is not None:
                    response.message = f'Pika floor guard: {error}'
                    return response
                self.floor_blocked = False
                self.msg = self.sol_q = self.xyzrpy = self.last_ctrl_arm_joint_state = None
                self.last_accepted_ik = None
                self.last_accepted_ik_stamp = -1
                self.session_stamp = self.get_clock().now().nanoseconds
                self.home_confirmed = False
                self.hold_target = None
                self.inference_enabled = True
                self.heartbeat_deadline = time.monotonic() + HEARTBEAT_TIMEOUT
            else:
                self.home_active = False
                self._hold_locked()
            response.success = not self.hold_pending
            response.message = 'OK' if response.success else 'Stopped issuing targets; waiting for fresh feedback to hold'
        return response

    def return_home(self, request, response):
        del request
        with self.publish_lock:
            if self.home_active or (self.home_thread is not None and self.home_thread.is_alive()):
                response.success = False
                response.message = 'Initial-pose return is already active'
                return response
            now = time.monotonic()
            if (
                self.arm_joint_state is None
                or self.gripper_width is None
                or now - self.joint_feedback_time > self.args.joint_feedback_max_age
                or now - self.gripper_feedback_time > GRIPPER_FEEDBACK_MAX_AGE
            ):
                response.success = False
                response.message = 'Fresh Piper joint angles and Pika gripper width required'
                self.get_logger().warning(response.message)
                return response
            error = self._floor_path_error(self.args.initial_joint)
            if error is not None:
                response.message = f'Pika floor guard rejected the return path: {error}'
                self.get_logger().warning(response.message)
                return response
            self.floor_blocked = False
            self.inference_enabled = False
            self.hold_target = None
            self.home_confirmed = False
            self.home_active = True
            self.last_accepted_ik = None
            self.msg = self.sol_q = self.xyzrpy = None
            self.last_ctrl_arm_joint_state = None
            self.hold_pending = False
            start = self.arm_joint_state.copy()
            gripper = self.gripper_width
        self.home_thread = threading.Thread(
            target=self._return_home_thread,
            args=(start, gripper),
            daemon=True,
        )
        self.home_thread.start()
        response.success = True
        response.message = 'Returning Piper to configured initial joints'
        return response

    def _return_home_thread(self, start, gripper):
        target = np.asarray(self.args.initial_joint, dtype=float)
        max_step = 1.0 / 180.0 * math.pi
        steps = max(1, int(math.ceil(np.max(np.abs(target - start)) / max_step)))
        for value in np.linspace(start, target, steps + 1)[1:]:
            with self.publish_lock:
                if not self.home_active or self.inference_enabled:
                    return
                if not self._check_target_locked(value):
                    return
                self.arm_joint_state_ctrl(np.r_[value, gripper])
            time.sleep(1 / 100)
        # MOVE J accepts the endpoint before the arm has physically reached it.
        sent_at = time.monotonic()
        while rclpy.ok():
            with self.publish_lock:
                if not self.home_active or self.inference_enabled:
                    return
                now = time.monotonic()
                if now - self.joint_feedback_time > self.args.joint_feedback_max_age:
                    reason = "joint feedback too old"
                elif self.joint_feedback_time > sent_at and np.max(np.abs(self.arm_joint_state - target)) <= math.radians(1):
                    self.home_active = False
                    self.hold_pending = False
                    self.home_confirmed = True
                    self.get_logger().info("Initial pose confirmed within 1 degree on all six joints")
                    return
                elif now - sent_at >= 30:
                    reason = f"target not reached within 30 seconds; measured deg={np.rad2deg(self.arm_joint_state).round(2)}, target deg={np.rad2deg(target).round(2)}"
                else:
                    if not self._check_target_locked(target):
                        return
                    self.arm_joint_state_ctrl(np.r_[target, gripper])
                    reason = None
                if reason:
                    self.home_active = False
                    self._hold_locked()
                    self.get_logger().warning(f"Initial-pose return stopped: {reason}")
                    return
            time.sleep(0.05)

    def publish_status(self):
        if self.floor_blocked:
            mode = 'floor-blocked'
        elif self.home_confirmed:
            mode = 'at-home'
        elif self.home_active:
            mode = 'returning-home'
        elif self.inference_enabled:
            mode = 'floor-limited' if self.floor_limited else 'inference'
        elif self.hold_pending:
            mode = 'waiting-for-feedback'
        else:
            mode = 'stopped' if self.inference_enabled is False else 'ready'
        self.status_publisher.publish(String(data=mode))

    def heartbeat_callback(self, msg):
        stamp = rclpy.time.Time.from_msg(msg).nanoseconds
        age = (self.get_clock().now().nanoseconds - stamp) / 1e9
        with self.publish_lock:
            if self.inference_enabled and 0 <= age < HEARTBEAT_TIMEOUT and self._motion_allowed_locked(stamp):
                self.heartbeat_deadline = time.monotonic() + HEARTBEAT_TIMEOUT - age

    def _motion_allowed_locked(self, stamp):
        if not rclpy.ok():
            return False
        if self.inference_enabled and time.monotonic() >= self.heartbeat_deadline:
            self._hold_locked()
            rclpy.logging.get_logger(f'piper_IK{self.args.index_name}').warning('IK hold: inference heartbeat deadline expired')
        return self.inference_enabled is not False and stamp >= self.session_stamp

    def inference_joint_callback(self, msg):
        with self.publish_lock:
            stamp = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds
            if self.inference_enabled and self._motion_allowed_locked(stamp):
                if not self._check_target_locked(msg.position[:6]):
                    return
                self.last_ctrl_arm_joint_state = np.array(msg.position[:6])
                self.publish_arm_command(msg)
                if len(msg.position) > 6:
                    self._publish_gripper_width(msg.position[6], self.get_clock().now().to_msg())

    def _cartesian_motion_allowed_locked(self, stamp):
        return (
            stamp > self.rejected_pose_stamp
            and stamp >= self.last_accepted_ik_stamp
            and self._motion_allowed_locked(stamp)
            and 0 <= self.get_clock().now().nanoseconds - stamp <= CARTESIAN_TARGET_MAX_AGE_NS
        )

    def arm_joint_state_ctrl_linear_interpolation(self, joint_state, stamp):
        with self.publish_lock:
            if not self._cartesian_motion_allowed_locked(stamp):
                return False
            start = self.last_ctrl_arm_joint_state
            if start is None:
                start = self.arm_joint_state
        joint_state_diff = max(abs(start - joint_state[:6]))
        if joint_state_diff > 30.0 / 180 * 3.1415926:
            print("max_diff:", joint_state_diff / 3.1415926 * 180)
            step = int(joint_state_diff / (1.0 / 180 * 3.1415926))
            joint_state_list = np.linspace(start, joint_state[:6], step + 1)
            for i in range(1, len(joint_state_list)):
                joint_state_inter = joint_state_list[i].tolist()
                if len(joint_state) > 6:
                    joint_state_inter.append(joint_state[-1])
                with self.publish_lock:
                    if not self._cartesian_motion_allowed_locked(stamp):
                        return False
                    if not self._check_target_locked(joint_state_inter[:6]):
                        return False
                    self.arm_joint_state_ctrl(np.array(joint_state_inter))
                time.sleep(1 / 200)
        else:
            with self.publish_lock:
                if not self._cartesian_motion_allowed_locked(stamp):
                    return False
                if not self._check_target_locked(joint_state[:6]):
                    return False
                self.arm_joint_state_ctrl(joint_state)
        return True

    def arm_joint_state_callback(self, msg, receipt=None):
        started_ns = time.monotonic_ns() if receipt is not None else None
        valid = len(msg.position) >= 6 and all(math.isfinite(q) for q in msg.position[:6])
        acquired_ns = feedback_age_ns = updated_ns = None
        if valid:
            with self.publish_lock:
                if receipt is not None:
                    acquired_ns = time.monotonic_ns()
                self.arm_joint_state = np.array(msg.position[:6])
                feedback_age_ns = (self.get_clock().now() - rclpy.time.Time.from_msg(msg.header.stamp)).nanoseconds
                age = feedback_age_ns / 1e9
                self.joint_feedback_time = time.monotonic() - age if age >= 0 else -math.inf
                if receipt is not None:
                    updated_ns = time.monotonic_ns()
        if receipt is not None:
            self.timing.record(
                "joint_feedback", **receipt, started_ns=started_ns,
                acquired_ns=acquired_ns, updated_ns=updated_ns, feedback_age_ns=feedback_age_ns,
                header_ns=msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec,
                valid=valid,
            )

    def gripper_callback(self, msg):
        if msg.position and math.isfinite(msg.position[0]):
            with self.publish_lock:
                self.gripper_width = msg.position[0]
                self.gripper_feedback_time = time.monotonic()

    def display_lift_callback(self, msg):
        if len(msg.position) and math.isfinite(msg.position[0]):
            self.display_lift_position = msg.position[0]

    def update_meshcat(self):
        # Keep all viewer I/O off the IK and stop/heartbeat callbacks.
        vis = self.arm_ik.vis
        last_target = None
        visible = False
        while rclpy.ok():
            time.sleep(0.1)
            target = self.display_target
            if target is not last_target:
                vis.viewer["ee_target"].set_transform(target)
                if last_target is None:
                    vis.viewer["ee_target"].set_property("visible", True)
                last_target = target
            joints = self.arm_joint_state  # Feedback replaces the whole array on each sample.
            if joints is None:
                continue
            if self.args.lift:
                if self.display_lift_position is None:
                    continue
                joints = np.r_[self.display_lift_position, joints]
            vis.display(joints)
            if not visible:
                vis.viewer["pinocchio"].set_property("visible", True)
                visible = True

    def publishing(self):
        try:
            self._publish_until_shutdown()
        except rclpy_implementation.RCLError:
            if rclpy.ok():
                raise

    def _publish_until_shutdown(self):
        while rclpy.ok():
            with self.publish_lock:
                if self.hold_pending or self.hold_target is not None:
                    self._publish_hold_locked()
                self._motion_allowed_locked(self.session_stamp)
                msg, sol_q, xyzrpy = self.msg, self.sol_q, self.xyzrpy
                if msg is not None and (self.get_clock().now() - rclpy.time.Time.from_msg(msg.header.stamp)).nanoseconds > CARTESIAN_TARGET_MAX_AGE_NS:
                    msg = None
                    self.last_ctrl_arm_joint_state = None
            if msg is None or sol_q is None or xyzrpy is None:
                time.sleep(1 / 50)
                continue
            count = 0
            if self.args.lift:
                joint_position = []
                joint_position.append(sol_q[0])
                joint_state_msg = JointState()
                joint_state_msg.header = Header()
                joint_state_msg.header.stamp = self.get_clock().now().to_msg()
                joint_state_msg.name = [f'joint1']
                joint_state_msg.position = joint_position
                with self.publish_lock:
                    if self._motion_allowed_locked(rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds):
                        self.lift_publisher.publish(joint_state_msg)
                count += 1

            joint_position = []
            joint_position.append(sol_q[count + 0])
            joint_position.append(sol_q[count + 1])
            joint_position.append(sol_q[count + 2])
            joint_position.append(sol_q[count + 3])
            joint_position.append(sol_q[count + 4])
            joint_position.append(sol_q[count + 5])

            joint_state_msg = JointState()
            joint_state_msg.header = Header()
            joint_state_msg.header.stamp = self.get_clock().now().to_msg()
            joint_state_msg.name = [f'joint{i+1}' for i in range(8)]
            joint_state_msg.position = joint_position
            if not self.args.use_orient:
                # joint_state_msg.position.append(msg.pose.orientation.w / 2.0)
                # joint_state_msg.position.append(-msg.pose.orientation.w / 2.0)
                joint_state_msg.position.append(msg.pose.orientation.w)
            # self.arm_joint_state_publisher.publish(joint_state_msg)
            if not self.arm_joint_state_ctrl_linear_interpolation(
                    np.array(joint_state_msg.position), rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds):
                continue

            if not self.args.use_orient:
                end_pose_msg = PoseStamped()
                end_pose_msg.header = Header()
                end_pose_msg.header.stamp = self.get_clock().now().to_msg()
                end_pose_msg.header.frame_id = "map"
                end_pose_msg.pose.position.x = xyzrpy[0]
                end_pose_msg.pose.position.y = xyzrpy[1]
                end_pose_msg.pose.position.z = xyzrpy[2]
                end_pose_msg.pose.orientation.x = xyzrpy[3]
                end_pose_msg.pose.orientation.y = xyzrpy[4]
                end_pose_msg.pose.orientation.z = xyzrpy[5]
                # end_pose_msg.pose.orientation.w = joint_position[-2] - joint_position[-1]
                end_pose_msg.pose.orientation.w = msg.pose.orientation.w
                self.arm_end_pose_publisher.publish(end_pose_msg)

            x, y, z, w = quaternion_from_euler(xyzrpy[3], xyzrpy[4], xyzrpy[5])
            end_pose_msg = PoseStamped()
            end_pose_msg.header = Header()
            end_pose_msg.header.stamp = self.get_clock().now().to_msg()
            end_pose_msg.header.frame_id = "map"
            end_pose_msg.pose.position.x = xyzrpy[0]
            end_pose_msg.pose.position.y = xyzrpy[1]
            end_pose_msg.pose.position.z = xyzrpy[2]
            end_pose_msg.pose.orientation.x = x
            end_pose_msg.pose.orientation.y = y
            end_pose_msg.pose.orientation.z = z
            end_pose_msg.pose.orientation.w = w
            self.arm_end_pose_orient_publisher.publish(end_pose_msg)

            if not self.args.use_orient:
                end_pose_msg.pose.position.x = msg.pose.position.x
                end_pose_msg.pose.position.y = msg.pose.position.y
                end_pose_msg.pose.position.z = msg.pose.position.z
                end_pose_msg.pose.orientation.x = msg.pose.orientation.x
                end_pose_msg.pose.orientation.y = msg.pose.orientation.y
                end_pose_msg.pose.orientation.z = msg.pose.orientation.z
                x, y, z, w = quaternion_from_euler(end_pose_msg.pose.orientation.x, end_pose_msg.pose.orientation.y, end_pose_msg.pose.orientation.z)
                end_pose_msg.pose.orientation.x = x
                end_pose_msg.pose.orientation.y = y
                end_pose_msg.pose.orientation.z = z
                end_pose_msg.pose.orientation.w = w
                self.arm_receive_end_pose_publisher.publish(end_pose_msg)
            time.sleep(1 / 50)

    def arm_end_pose_callback(self, msg):
        stamp = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds
        with self.publish_lock:
            if not self._cartesian_motion_allowed_locked(stamp):
                return
        if self.ik_pending is None or stamp >= self.ik_pending[1]:
            self.ik_pending = (msg, stamp)

    def _mark_optimizer_failed(self, reason):
        self.ik_inflight = self.ik_pending = None
        with self.publish_lock:
            self.optimizer_failed = True
            if self.inference_enabled or self.msg is not None:
                self._hold_locked()
        self.get_logger().error(f"IK optimizer disconnected: {reason}")

    def _service_optimizer(self):
        # This timer and the target subscriber share the default callback group.
        # One request may be in flight and one pending target may be replaced.
        if self.optimizer_failed or not rclpy.ok():
            return
        try:
            if self.optimizer_connection.poll():
                reply = self.optimizer_connection.recv()
                if not self.optimizer_ready and reply is None:
                    with self.publish_lock:
                        self.optimizer_ready = True
                elif self.ik_inflight is not None and reply[0] == self.ik_inflight[0]:
                    request_id, msg, stamp = self.ik_inflight
                    self.ik_inflight = None
                    _, joints, stats = reply
                    self._apply_ik_result(request_id, msg, stamp, joints, stats)
                else:
                    if rclpy.ok():
                        self._mark_optimizer_failed("unexpected reply")
                    return
            self._dispatch_ik_request()
        except (EOFError, OSError) as exc:
            if rclpy.ok():
                self._mark_optimizer_failed(str(exc) or type(exc).__name__)

    def _dispatch_ik_request(self):
        if not self.optimizer_ready or self.ik_inflight is not None or self.ik_pending is None:
            return
        if time.monotonic_ns() < self.next_ik_request_ns:
            return
        msg, stamp = self.ik_pending
        self.ik_pending = None
        with self.publish_lock:
            if not self._cartesian_motion_allowed_locked(stamp):
                return
            if (
                self.arm_joint_state is None
                or time.monotonic() - self.joint_feedback_time > self.args.joint_feedback_max_age
            ):
                return
            measured = self.arm_joint_state.copy()
            accepted = self.last_accepted_ik
            use_accepted = accepted is not None and np.max(np.abs(accepted[-6:] - measured)) <= IK_SEED_MAX_JOINT_GAP
            seed = accepted[-6:].copy() if use_accepted else measured
            if self.args.lift:
                if self.display_lift_position is None:
                    return
                seed = np.r_[self.display_lift_position, seed]

        position = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
        orientation = msg.pose.orientation
        angles_width = [orientation.x, orientation.y, orientation.z, orientation.w]
        if not np.isfinite(position).all() or not np.isfinite(angles_width).all():
            return
        quat = angles_width if self.args.use_orient else quaternion_from_euler(*angles_width[:3])
        target = pin.SE3(pin.Quaternion(quat[3], quat[0], quat[1], quat[2]), position).homogeneous
        self.display_target = target.copy()
        self.ik_request_id += 1
        request_id = self.ik_request_id
        self.optimizer_connection.send((request_id, target, seed))
        self.ik_inflight = (request_id, msg, stamp)
        self.next_ik_request_ns = time.monotonic_ns() + self.ik_request_period_ns
        if self.timing is not None:
            self.timing.record("ik_request", request_id=request_id, target_stamp_ns=stamp,
                               target=target.tolist(), measured_joints=measured.tolist(), seed=seed.tolist(),
                               seed_source="accepted" if use_accepted else "measured")

    def _apply_ik_result(self, request_id, msg, stamp, sol_q, stats):
        if self.timing is not None:
            self.timing.record("ik_optimizer", request_id=request_id, target_stamp_ns=stamp, **stats)
        with self.publish_lock:
            if not self._cartesian_motion_allowed_locked(stamp):
                if self.timing is not None:
                    self.timing.record("ik_discarded", request_id=request_id, reason="expired_or_inactive")
                return

        get_result = sol_q is not None and sol_q.shape == (6 + int(self.args.lift),) and np.isfinite(sol_q).all()
        if get_result:
            width = msg.pose.orientation.w
            get_result = not self.arm_ik.check_self_collision(sol_q, np.array([width / 2.0, -width / 2.0]))
        if get_result:
            xyzrpy = self.arm_ik.get_pose(sol_q)
            position = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
            get_result = bool(np.max(np.abs(xyzrpy[:3] - position)) <= 0.3)
        if stats["timed_out"]:
            self.get_logger().warning("IK exceeded its time budget", throttle_duration_sec=1.0)
        if self.timing is not None:
            self.timing.record("ik_solve", request_id=request_id, target_stamp_ns=stamp,
                               started_ns=stats["started_ns"],
                               duration_ns=time.monotonic_ns() - stats["started_ns"],
                               success=bool(get_result), timed_out=stats["timed_out"],
                               solution=sol_q.tolist() if sol_q is not None and np.isfinite(sol_q).all() else None)
        with self.publish_lock:
            if not self._cartesian_motion_allowed_locked(stamp):
                return
            if self.floor_guard is None and time.monotonic() - self.joint_feedback_time > self.args.joint_feedback_max_age:
                return
            if get_result:
                self.floor_limited = False
                error = None
                if self.inference_enabled:
                    started_ns = time.monotonic_ns() if self.timing is not None else None
                    error = self._floor_path_error(sol_q)
                    if self.timing is not None:
                        self.timing.record("floor_path", target_stamp_ns=stamp, started_ns=started_ns,
                                           duration_ns=time.monotonic_ns() - started_ns, reason=error)
                if error is not None:
                    started_ns = time.monotonic_ns() if self.timing is not None else None
                    clipped = self._clip_inference_floor_target_locked(sol_q, msg.pose.orientation.w)
                    if self.timing is not None:
                        self.timing.record("floor_clip", target_stamp_ns=stamp, started_ns=started_ns,
                                           duration_ns=time.monotonic_ns() - started_ns,
                                           success=clipped is not None)
                    if clipped is None:
                        self._stop_for_floor_locked(error)
                        return
                    sol_q = clipped
                    xyzrpy = self.arm_ik.get_pose(sol_q)
                    self.floor_limited = True
                    self.get_logger().warning(
                        f"Pika floor guard shortened the target: {error}",
                        throttle_duration_sec=1.0,
                    )
                if self._cartesian_motion_allowed_locked(stamp):
                    self.msg, self.sol_q, self.xyzrpy = msg, sol_q, xyzrpy
                    self.last_accepted_ik = sol_q.copy()
                    self.last_accepted_ik_stamp = stamp
                    if self.timing is not None:
                        self.timing.record("ik_accepted", request_id=request_id, target_stamp_ns=stamp,
                                           joints=sol_q.tolist(), limited=self.floor_limited)
            elif self.gripper_command_publisher is not None:
                # Cancel the old arm target. Move only the jaws when the
                # measured arm pose still permits the full jaw travel.
                self.rejected_pose_stamp = stamp
                self.last_accepted_ik = None
                self.msg = self.sol_q = self.xyzrpy = None
                if self.inference_enabled and self._check_target_locked(self.arm_joint_state):
                    self._publish_gripper_width(msg.pose.orientation.w, self.get_clock().now().to_msg())

    def init_ros(self):
        #  /piper_FK/urdf_end_pose  /piper_IK/ctrl_end_pose
        self.arm_end_pose_subscriber = self.create_subscription(PoseStamped, f'/piper_IK{self.args.index_name}/ctrl_end_pose', self.arm_end_pose_callback, 1)
        self.create_timer(0.005, self._service_optimizer)
        control_group = MutuallyExclusiveCallbackGroup()
        self.arm_joint_state_subscriber = self.create_subscription(JointState, f'/joint_states_single{self.args.index_name}', self.arm_joint_state_callback, 1, callback_group=control_group)
        self.create_subscription(JointState, '/gripper/joint_state', self.gripper_callback, 1, callback_group=control_group)
        self.create_service(SetBool, '~/inference_enabled', self.set_inference_enabled, callback_group=control_group)
        self.create_service(Trigger, '~/start_from_home', self.start_from_home, callback_group=control_group)
        self.create_service(Trigger, '~/return_home', self.return_home, callback_group=control_group)
        self.meshcat_url_publisher = self.create_publisher(String, '~/meshcat_url', 1)
        meshcat_url = String(data=self.arm_ik.vis.viewer.url())
        self.create_timer(1.0, lambda: self.meshcat_url_publisher.publish(meshcat_url))
        self.status_publisher = self.create_publisher(String, f'/piper_IK{self.args.index_name}/status', 1)
        self.create_timer(0.2, self.publish_status)
        self.create_subscription(Time, '~/inference_heartbeat', self.heartbeat_callback, 1, callback_group=control_group)
        self.create_subscription(JointState, f'/joint_states{self.args.index_name}/inference_target', self.inference_joint_callback, 1, callback_group=control_group)
        self.arm_joint_state_publisher = self.create_publisher(JointState, f'/joint_states{self.args.index_name}', 1)
        self.dashboard_joint_command_publisher = self.create_publisher(JointState, '~/joint_command', 1)
        self.create_timer(0.1, self.publish_joint_command_for_dashboard)
        topic = self.args.pika_gripper_command_topic
        self.gripper_command_publisher = self.create_publisher(JointState, topic, 1) if topic else None
        self.arm_end_pose_orient_publisher = self.create_publisher(PoseStamped, f'/piper_IK{self.args.index_name}/urdf_end_pose_orient', 1)
        # self.arm_control_status_publisher = self.create_publisher(ArmControlStatus, f'/arm_control_status{self.args.index_name}', 1)
        if not self.args.use_orient:
            self.arm_end_pose_publisher = self.create_publisher(PoseStamped, f'/piper_IK{self.args.index_name}/urdf_end_pose', 1)
            self.arm_receive_end_pose_publisher = self.create_publisher(PoseStamped, f'/piper_IK{self.args.index_name}/receive_end_pose_orient', 1)
        if self.args.lift:
            self.create_subscription(JointState, '/joint_states_single_lift', self.display_lift_callback, 1)
            self.lift_publisher = self.create_publisher(JointState, f'/joint_states_lift', queue_size=1)
        threading.Thread(target=self.update_meshcat, daemon=True).start()
        self.publish_thread = threading.Thread(target=self.publishing)
        self.publish_thread.start()


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--use_orient', action='store', type=str, help='use_orient',
                        default=False, required=False)
    parser.add_argument('--lift', action='store', type=bool, help='lift',
                        default=False, required=False)
    parser.add_argument('--index_name', action='store', type=str, help='index_name',
                        default="", required=False)
    parser.add_argument('--initial_joint', type=float, nargs=6,
                        default=[0.0] * 6, metavar=('J1', 'J2', 'J3', 'J4', 'J5', 'J6'),
                        help='Initial Piper joint angles in radians for return-home')
    parser.add_argument('--gripper_xyzrpy', action='store', nargs='+', type=float, help='gripper_xyzrpy',
                        default=[0.19, 0, 0, 0, 0, 0], required=False)
    parser.add_argument('--pika-floor-clearance', type=float, default=None,
                        help='Minimum Pika Gripper clearance above the configured plane, in metres')
    parser.add_argument('--pika-floor-z', type=float, default=0.0,
                        help='Floor plane height in base_link coordinates, in metres')
    parser.add_argument('--pika-floor-urdf', type=Path,
                        help='Combined PiPER and Pika Gripper URDF used by the floor guard')
    parser.add_argument('--pika-gripper-command-topic',
                        help='Dedicated JointState command topic for the Pika serial gripper')
    parser.add_argument('--joint-feedback-max-age', type=float, default=0.25,
                        help='Maximum age of PiPER joint feedback in seconds')
    parser.add_argument('--ik-timing-log', type=Path,
                        help='Write diagnostic timings to a new JSON Lines file')
    parser.add_argument('--ik-timeout', type=float, default=0.0,
                        help='IK wall time budget in seconds (0 disables the budget)')
    parser.add_argument('--ik-request-hz', type=float, default=0.0,
                        help='Maximum Cartesian IK solve starts per second (0 disables the limit)')
    args, unknown = parser.parse_known_args()
    if not math.isfinite(args.pika_floor_z):
        parser.error('--pika-floor-z requires a finite height')
    if not math.isfinite(args.joint_feedback_max_age) or args.joint_feedback_max_age <= 0:
        parser.error('--joint-feedback-max-age requires a positive finite value')
    if not math.isfinite(args.ik_timeout) or args.ik_timeout < 0:
        parser.error('--ik-timeout requires a finite nonnegative value')
    if not math.isfinite(args.ik_request_hz) or args.ik_request_hz < 0:
        parser.error('--ik-request-hz requires a finite nonnegative value')
    if args.pika_gripper_command_topic and (args.pika_floor_clearance is None or args.use_orient):
        parser.error('--pika-gripper-command-topic requires the Pika floor guard and RPY pose input')
    if (args.pika_floor_clearance is None) != (args.pika_floor_urdf is None):
        parser.error('--pika-floor-clearance and --pika-floor-urdf must be supplied together')
    if args.pika_floor_clearance is not None and (
        args.lift or not math.isfinite(args.pika_floor_clearance) or args.pika_floor_clearance <= 0
    ):
        parser.error('--pika-floor-clearance requires a positive distance and a PiPER without lift')
    return args


def main():
    args = get_arguments()
    for index, (value, (lower, upper)) in enumerate(
        zip(args.initial_joint, JOINT_LIMITS_RAD), start=1
    ):
        if not lower <= value <= upper:
            raise SystemExit(
                f"J{index} is out of range: {math.degrees(value):g} degrees"
            )
    timing = IkTimingLog(args.ik_timing_log) if args.ik_timing_log is not None else None
    ctx = multiprocessing.get_context("spawn")
    controller, optimizer = ctx.Pipe()
    worker = ctx.Process(target=run_ik_optimizer, args=(args, optimizer),
                         name="piper-ik-optimizer", daemon=True)
    try:
        worker.start()
        optimizer.close()
        rclpy.init()
        ros_operator = RosOperator(args, controller, timing)
        executor = (
            IkTimingExecutor(ros_operator.arm_joint_state_subscriber)
            if timing is not None else MultiThreadedExecutor(num_threads=2)
        )
        try:
            rclpy.spin(ros_operator, executor=executor)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        except rclpy_implementation.RCLError:
            if rclpy.ok():
                raise
        finally:
            rclpy.try_shutdown()
            executor.shutdown()
    finally:
        controller.close()
        optimizer.close()
        if worker.pid is not None:
            worker.join(timeout=0.5)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=1.0)
            if worker.is_alive():
                worker.kill()
                worker.join()
            worker.close()
        if timing is not None:
            timing.close()


if __name__ == "__main__":
    main()


# def update_data(data):
#     return


# def get_arguments():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--index_name', action='store', type=str, help='index_name',
#                         default="", required=False)
#     parser.add_argument('--lift', action='store', type=bool, help='lift',
#                         default=False, required=False)
#     parser.add_argument('--gripper_xyzrpy', action='store', nargs='+', type=float, help='gripper_xyzrpy',
#                         default=[0.0, 0, 0, 0, 0, 0], required=False)
#     args = parser.parse_args()
#     return args


# if __name__ == "__main__":
#     args = get_arguments()
#     rclpy.init()
#     # ros_operator = RosOperator(args)
#     # rclpy.spin(ros_operator)

#     cv2.namedWindow('xyzrpy', cv2.WINDOW_NORMAL)
#     cv2.createTrackbar('x', 'xyzrpy', 0, 100, update_data)
#     cv2.createTrackbar('y', 'xyzrpy', 0, 100, update_data)
#     cv2.createTrackbar('z', 'xyzrpy', 0, 100, update_data)
#     cv2.createTrackbar('roll', 'xyzrpy', 0, 100, update_data)
#     cv2.createTrackbar('pitch', 'xyzrpy', 0, 100, update_data)
#     cv2.createTrackbar('yaw', 'xyzrpy', 0, 100, update_data)
#     cv2.setTrackbarPos('x', 'xyzrpy', 70)
#     cv2.setTrackbarPos('y', 'xyzrpy', 50)
#     cv2.setTrackbarPos('z', 'xyzrpy', 70)
#     cv2.setTrackbarPos('roll', 'xyzrpy', 50)
#     cv2.setTrackbarPos('pitch', 'xyzrpy', 50)
#     cv2.setTrackbarPos('yaw', 'xyzrpy', 50)
#     cv2.imshow('xyzrpy', np.ones((100, 100, 3), dtype=np.uint8) * 255)
#     arm_ik = Arm_IK(args)
#     while True:
#         cv2.imshow('xyzrpy', np.ones((100, 100, 3), dtype=np.uint8) * 255)
#         x = 0.13+(cv2.getTrackbarPos('x', 'xyzrpy') - 50) / 100
#         y = (cv2.getTrackbarPos('y', 'xyzrpy') - 50) / 100
#         z = (cv2.getTrackbarPos('z', 'xyzrpy') - 50) / 100
#         roll = (cv2.getTrackbarPos('roll', 'xyzrpy') - 50) / 50 * 3.14
#         pitch = (cv2.getTrackbarPos('pitch', 'xyzrpy') - 50) / 50 * 3.14
#         yaw = (cv2.getTrackbarPos('yaw', 'xyzrpy') - 50) / 50 * 3.14
#         print("xyzrpy:", x, y, z, roll, pitch, yaw)
#         q = quaternion_from_euler(roll, pitch, yaw)
#         target = pin.SE3(
#             pin.Quaternion(q[3], q[0], q[1], q[2]),
#             np.array([x, y, z]),
#         )
#         sol_q, tau_ff, get_result = arm_ik.ik_fun(target.homogeneous, 0)
#         pose = arm_ik.get_pose(sol_q)
#         print("FK:", pose[0], pose[1], pose[2], pose[3], pose[4], pose[5])
#         # # print("result:", sol_q, tau_ff)
#         # if get_result:
#         #     joint_state_msg = JointState()
#         #     joint_state_msg.header = Header()
#         #     joint_state_msg.header.stamp = rospy.Time.now()
#         #     joint_state_msg.name = [f'joint{i+1}' for i in range(8)]
#         #
#         #     joint_state_msg.position.append(sol_q[0])
#         #     joint_state_msg.position.append(sol_q[1])
#         #     joint_state_msg.position.append(sol_q[2])
#         #     joint_state_msg.position.append(sol_q[3])
#         #     joint_state_msg.position.append(sol_q[4])
#         #     joint_state_msg.position.append(sol_q[5])
#         #     joint_state_msg.position.append(0)
#         #     joint_state_msg.position.append(0)
#         #     # joint_state_msg.position.append(0 + cv2.getTrackbarPos('gripper', 'joint_controller') * (0.08 - 0) / 100)
#         #     arm_joint_state_ctrl_publisher.publish(joint_state_msg)

#         if cv2.waitKey(1) == ord('q'):
#             break
