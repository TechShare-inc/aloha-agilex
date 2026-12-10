import casadi
import meshcat.geometry as mg
import math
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
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
# from data_msgs.msg import ArmControlStatus
import argparse
from ament_index_python.packages import get_package_share_directory
import ast
import threading
import time

HEARTBEAT_TIMEOUT = 3.0  # seconds, measured on the IK host
FEEDBACK_MAX_AGE = 0.25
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

class Arm_IK:
    def __init__(self, args):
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

        self.init_data = np.zeros(self.reduced_robot.model.nq)
        self.history_data = np.zeros(self.reduced_robot.model.nq)

        # # Initialize the Meshcat visualizer  for visualization
        self.vis = MeshcatVisualizer(self.reduced_robot.model, self.reduced_robot.collision_model, self.reduced_robot.visual_model)
        self.vis.initViewer(open=False)
        self.vis.loadViewerModel("pinocchio")
        self.vis.displayFrames(True, frame_ids=[113, 114], axis_length=0.15, axis_width=5)
        self.vis.viewer["pinocchio"].set_property("visible", False)

        # Enable the display of end effector target frames with short axis lengths and greater width.
        frame_viz_names = ['ee_target']
        FRAME_AXIS_POSITIONS = (
            np.array([[0, 0, 0], [1, 0, 0],
                      [0, 0, 0], [0, 1, 0],
                      [0, 0, 0], [0, 0, 1]]).astype(np.float32).T
        )
        FRAME_AXIS_COLORS = (
            np.array([[1, 0, 0], [1, 0.6, 0],
                      [0, 1, 0], [0.6, 1, 0],
                      [0, 0, 1], [0, 0.6, 1]]).astype(np.float32).T
        )
        axis_length = 0.1
        axis_width = 10
        for frame_viz_name in frame_viz_names:
            self.vis.viewer[frame_viz_name].set_object(
                mg.LineSegments(
                    mg.PointsGeometry(
                        position=axis_length * FRAME_AXIS_POSITIONS,
                        color=FRAME_AXIS_COLORS,
                    ),
                    mg.LineBasicMaterial(
                        linewidth=axis_width,
                        vertexColors=True,
                    ),
                )
            )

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
        self.opti.solver("ipopt", opts)

    def ik_fun(self, target_pose, gripper=0, motorstate=None, motorV=None):
        gripper = np.array([gripper/2.0, -gripper/2.0])
        if motorstate is not None:
            self.init_data = motorstate
        self.opti.set_initial(self.var_q, self.init_data)

        self.opti.set_value(self.param_tf, target_pose)
        # self.opti.set_value(self.var_q_last, self.init_data) # for smooth

        try:
            # sol = self.opti.solve()
            sol = self.opti.solve_limited()
            sol_q = self.opti.value(self.var_q)

            if self.init_data is not None:
                max_diff = max(abs(self.history_data - sol_q))
                # print("max_diff:", max_diff)
                self.init_data = sol_q
                if max_diff > 30.0/180.0*3.1415:
                    # print("Excessive changes in joint angle:", max_diff)
                    self.init_data = np.zeros(self.reduced_robot.model.nq)
            else:
                self.init_data = sol_q
            self.history_data = sol_q

            if motorV is not None:
                v = motorV * 0.0
            else:
                v = (sol_q - self.init_data) * 0.0

            tau_ff = pin.rnea(self.reduced_robot.model, self.reduced_robot.data, sol_q, v,
                              np.zeros(self.reduced_robot.model.nv))

            is_collision = self.check_self_collision(sol_q, gripper)
            dist = self.get_dist(sol_q, target_pose[:3, 3])
            print("dist:", dist)
            return sol_q, tau_ff, not is_collision

        except Exception as e:
            print(f"ERROR in convergence, plotting debug info.{e}")
            # sol_q = self.opti.debug.value(self.var_q)   # return original value
            return None, '', False

    def check_self_collision(self, q, gripper=np.array([0, 0])):
        pin.forwardKinematics(self.robot.model, self.robot.data, np.concatenate([q, gripper], axis=0))
        pin.updateGeometryPlacements(self.robot.model, self.robot.data, self.geom_model, self.geometry_data)
        collision = pin.computeCollisions(self.geom_model, self.geometry_data, False)
        # print("collision:", collision)
        return collision

    def get_dist(self, q, xyz):
        print("q:", q)
        index = 6 + (1 if self.args.lift else 0)
        pin.forwardKinematics(self.reduced_robot.model, self.reduced_robot.data, np.concatenate([q], axis=0))
        dist = math.sqrt(pow((xyz[0] - self.reduced_robot.data.oMi[index].translation[0]), 2) + pow((xyz[1] - self.reduced_robot.data.oMi[index].translation[1]), 2) + pow((xyz[2] - self.reduced_robot.data.oMi[index].translation[2]), 2))
        return dist

    def get_pose(self, q):
        index = 6 + (1 if self.args.lift else 0)
        pin.forwardKinematics(self.reduced_robot.model, self.reduced_robot.data, np.concatenate([q], axis=0))
        end_pose = create_transformation_matrix(self.reduced_robot.data.oMi[index].translation[0], self.reduced_robot.data.oMi[index].translation[1], self.reduced_robot.data.oMi[index].translation[2],
                                                math.atan2(self.reduced_robot.data.oMi[index].rotation[2, 1], self.reduced_robot.data.oMi[index].rotation[2, 2]),
                                                math.asin(-self.reduced_robot.data.oMi[index].rotation[2, 0]),
                                                math.atan2(self.reduced_robot.data.oMi[index].rotation[1, 0], self.reduced_robot.data.oMi[index].rotation[0, 0]))
        end_pose = np.dot(end_pose, self.last_matrix)
        return matrix_to_xyzrpy(end_pose)


class RosOperator(Node):
    def __init__(self, args):
        super().__init__(f'piper_IK{args.index_name}')
        self.args = args
        self.arm_end_pose_subscriber = None
        self.arm_joint_state_publisher = None
        self.arm_end_pose_publisher = None
        self.arm_end_pose_orient_publisher = None
        self.arm_receive_end_pose_publisher = None
        self.lift_publisher = None
        self.last_ctrl_arm_joint_state = None
        self.arm_joint_state = None
        self.publish_lock = threading.Lock()
        # None preserves ordinary IK use until a Pika inference session takes control.
        self.inference_enabled = None
        self.heartbeat_deadline = 0.0
        self.session_stamp = 0
        self.gripper_width = None
        self.joint_feedback_time = self.gripper_feedback_time = -math.inf
        self.hold_pending = False
        self.home_active = False
        self.publish_thread = None
        self.home_thread = None
        self.sol_q = None
        self.msg = None
        self.xyzrpy = None
        self.display_target = None
        self.display_lift_position = None
        self.arm_ik = Arm_IK(args)
        self.init_ros()

    def arm_joint_state_ctrl(self, joint_state):
        self.last_ctrl_arm_joint_state = joint_state[:6]
        joint_state_msg = JointState()
        joint_state_msg.header = Header()
        joint_state_msg.header.stamp = self.get_clock().now().to_msg()
        joint_state_msg.name = [f"joint{i}" for i in range(1, 8)]
        joint_state_msg.position = [float(v) for v in joint_state]
        joint_state_msg.velocity = [float(1) for v in joint_state]
        joint_state_msg.effort = [float(1) for v in joint_state]
        self.arm_joint_state_publisher.publish(joint_state_msg)

    def _hold_locked(self):
        self.inference_enabled = False
        self.msg = self.sol_q = self.xyzrpy = None
        self.last_ctrl_arm_joint_state = None
        self.hold_pending = True
        self._publish_hold_locked()

    def _publish_hold_locked(self):
        # Never substitute zero angles or the last commanded pose for feedback.
        if time.monotonic() - self.joint_feedback_time > FEEDBACK_MAX_AGE or self.gripper_width is None:
            return
        self.arm_joint_state_ctrl([*self.arm_joint_state, self.gripper_width])
        self.hold_pending = False

    def set_inference_enabled(self, request, response):
        with self.publish_lock:
            if request.data:
                if self.inference_enabled or self.hold_pending or self.home_active:
                    response.message = 'An inference session or hold is already active'
                    return response
                if time.monotonic() - min(self.joint_feedback_time, self.gripper_feedback_time) > FEEDBACK_MAX_AGE:
                    response.message = 'Fresh Piper joint angles and Pika gripper width required'
                    return response
                self.msg = self.sol_q = self.xyzrpy = self.last_ctrl_arm_joint_state = None
                self.session_stamp = self.get_clock().now().nanoseconds
                self.inference_enabled = True
                self.heartbeat_deadline = time.monotonic() + HEARTBEAT_TIMEOUT
            elif self.inference_enabled or self.home_active:
                self.home_active = False
                self._hold_locked()
            response.success = not self.hold_pending
            response.message = 'OK' if response.success else 'Stopped issuing targets; waiting for fresh feedback to hold'
        return response

    def return_home(self, request, response):
        del request
        with self.publish_lock:
            if self.home_active:
                response.success = False
                response.message = 'Initial-pose return is already active'
                return response
            if (
                self.arm_joint_state is None
                or self.gripper_width is None
                or time.monotonic() - min(
                    self.joint_feedback_time, self.gripper_feedback_time
                ) > FEEDBACK_MAX_AGE
            ):
                response.success = False
                response.message = 'Fresh Piper joint angles and Pika gripper width required'
                return response
            self.inference_enabled = False
            self.home_active = True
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
                self.arm_joint_state_ctrl(np.r_[value, gripper])
            time.sleep(1 / 100)
        with self.publish_lock:
            if self.home_active:
                self.home_active = False
                self.hold_pending = False

    def publish_status(self):
        if self.home_active:
            mode = 'returning-home'
        elif self.inference_enabled:
            mode = 'inference'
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
        if self.inference_enabled and time.monotonic() >= self.heartbeat_deadline:
            self._hold_locked()
            rclpy.logging.get_logger(f'piper_IK{self.args.index_name}').warning('IK hold: inference heartbeat deadline expired')
        return self.inference_enabled is not False and stamp >= self.session_stamp

    def inference_joint_callback(self, msg):
        with self.publish_lock:
            stamp = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds
            if self.inference_enabled and self._motion_allowed_locked(stamp):
                self.arm_joint_state_publisher.publish(msg)

    def arm_joint_state_ctrl_linear_interpolation(self, joint_state, stamp):
        with self.publish_lock:
            if not self._motion_allowed_locked(stamp):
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
                    if not self._motion_allowed_locked(stamp):
                        return False
                    self.arm_joint_state_ctrl(np.array(joint_state_inter))
                time.sleep(1 / 200)
        else:
            with self.publish_lock:
                if not self._motion_allowed_locked(stamp):
                    return False
                self.arm_joint_state_ctrl(joint_state)
        return True

    def arm_joint_state_callback(self, msg):
        if len(msg.position) >= 6 and all(math.isfinite(q) for q in msg.position[:6]):
            with self.publish_lock:
                self.arm_joint_state = np.array(msg.position[:6])
                age = (self.get_clock().now() - rclpy.time.Time.from_msg(msg.header.stamp)).nanoseconds / 1e9
                self.joint_feedback_time = time.monotonic() - age if age >= 0 else -math.inf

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
        while rclpy.ok():
            with self.publish_lock:
                if self.hold_pending:
                    self._publish_hold_locked()
                self._motion_allowed_locked(self.session_stamp)
                msg, sol_q, xyzrpy = self.msg, self.sol_q, self.xyzrpy
                if msg is not None and (self.get_clock().now() - rclpy.time.Time.from_msg(msg.header.stamp)).nanoseconds > 1_000_000_000:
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

            xyzrpy = self.arm_ik.get_pose(sol_q[:6+(1 if self.args.lift else 0)])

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
            if not self._motion_allowed_locked(stamp):
                return
        if self.last_ctrl_arm_joint_state is None and self.arm_joint_state is None:
            print("check joint_state topic")
            return
        # print(msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
        if self.args.use_orient:
            target = pin.SE3(
                pin.Quaternion(msg.pose.orientation.w, msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z),
                np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z]),
            )
        else:
            q = quaternion_from_euler(msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z)
            target = pin.SE3(
                pin.Quaternion(q[3], q[0], q[1], q[2]),
                np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z]),
            )
        self.display_target = target.homogeneous.copy()
        sol_q, tau_ff, get_result = self.arm_ik.ik_fun(target.homogeneous, msg.pose.orientation.w)
        if get_result:
            xyzrpy = self.arm_ik.get_pose(sol_q[:6+(1 if self.args.lift else 0)])
            diffX = abs(xyzrpy[0] - msg.pose.position.x)
            diffY = abs(xyzrpy[1] - msg.pose.position.y)
            diffZ = abs(xyzrpy[2] - msg.pose.position.z)
            diffRoll = abs(xyzrpy[3] - msg.pose.orientation.x)
            diffPitch = abs(xyzrpy[4] - msg.pose.orientation.y)
            diffYaw = abs(xyzrpy[5] - msg.pose.orientation.z)
            # print("diff:", diffX, diffY, diffZ, diffRoll, diffPitch, diffYaw)
            if diffX > 0.3 or diffY > 0.3 or diffZ > 0.3:# or diffRoll > 1 or diffPitch > 1 or diffYaw > 1:
                get_result = False        # print("result:", sol_q, tau_ff)
        if get_result:
            # status_msg = ArmControlStatus()
            # status_msg.over_limit = False
            # self.arm_control_status_publisher.publish(status_msg)
            with self.publish_lock:
                if self._motion_allowed_locked(stamp):
                    self.msg, self.sol_q, self.xyzrpy = msg, sol_q, xyzrpy
        # else:
        #     status_msg = ArmControlStatus()
        #     status_msg.over_limit = True
        #     self.arm_control_status_publisher.publish(status_msg)

    def init_ros(self):
        #  /piper_FK/urdf_end_pose  /piper_IK/ctrl_end_pose
        self.arm_end_pose_subscriber = self.create_subscription(PoseStamped, f'/piper_IK{self.args.index_name}/ctrl_end_pose', self.arm_end_pose_callback, 1)
        # A running IK solve must not block cancellation or fresh joint feedback.
        control_group = MutuallyExclusiveCallbackGroup()
        self.arm_joint_state_subscriber = self.create_subscription(JointState, f'/joint_states_single{self.args.index_name}', self.arm_joint_state_callback, 1, callback_group=control_group)
        self.create_subscription(JointState, '/gripper/joint_state', self.gripper_callback, 1, callback_group=control_group)
        self.create_service(SetBool, '~/inference_enabled', self.set_inference_enabled, callback_group=control_group)
        self.create_service(Trigger, '~/return_home', self.return_home, callback_group=control_group)
        self.status_publisher = self.create_publisher(String, f'/piper_IK{self.args.index_name}/status', 1)
        self.create_timer(0.2, self.publish_status)
        self.create_subscription(Time, '~/inference_heartbeat', self.heartbeat_callback, 1, callback_group=control_group)
        self.create_subscription(JointState, f'/joint_states{self.args.index_name}/inference_target', self.inference_joint_callback, 1, callback_group=control_group)
        self.arm_joint_state_publisher = self.create_publisher(JointState, f'/joint_states{self.args.index_name}', 1)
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
    # args = parser.parse_args()
    args, unknown = parser.parse_known_args()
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
    rclpy.init()
    ros_operator = RosOperator(args)
    rclpy.spin(ros_operator, executor=MultiThreadedExecutor(num_threads=2))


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
