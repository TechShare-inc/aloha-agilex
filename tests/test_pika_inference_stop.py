"""Exercise the real inference/IK stop paths with no ROS graph, CAN or motors."""
import importlib.util
import os
import signal
import sys
import threading
import unittest
from pathlib import Path
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class FakeNode:
    def __init__(self, name):
        self.name = name


def load_script(path, dependencies):
    modules = {name: MagicMock() for name in dependencies.split()}
    modules["rclpy.node"].Node = FakeNode
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules), patch.object(sys, "path", sys.path.copy()), patch.dict(os.environ):
        spec.loader.exec_module(module)
    return module


ROS = ("rclpy rclpy.node std_msgs std_msgs.msg std_srvs std_srvs.srv builtin_interfaces "
       "builtin_interfaces.msg sensor_msgs sensor_msgs.msg geometry_msgs geometry_msgs.msg "
       "tf_transformations cv2")
ik = load_script(ROOT / "scripts/piper_IK-ros2.py", ROS + " rclpy.callback_groups rclpy.executors "
                 "casadi meshcat meshcat.geometry pinocchio pinocchio.visualize "
                 "ament_index_python ament_index_python.packages")
act = load_script(ROOT / "act/single_pika_inference-ros2.py", ROS + " rclpy.signals torch "
                  "einops utils policy transformers nav_msgs nav_msgs.msg cv_bridge "
                  "torchvision model_dict_mapping scipy scipy.spatial open3d tf2_ros")


class StopTest(unittest.TestCase):
    def setUp(self):
        with patch.object(ik.RosOperator, "init_ros"), patch.object(ik, "Arm_IK"):
            self.node = ik.RosOperator(SimpleNamespace(index_name="", use_orient=False, lift=False))
        n = self.node
        n.arm_joint_state = np.array([0.1, -0.2, 0.3, 0.4, 0.5, -0.6])
        n.gripper_width = 0.0364
        n.joint_feedback_time = n.gripper_feedback_time = 10.0
        n.get_clock = MagicMock()
        n.get_clock().now().nanoseconds = 10_000_000_000
        self.clock = self.enter_mock(ik, "time")
        self.clock.monotonic.return_value = 10.0
        n.arm_joint_state_publisher = MagicMock()
        self.commands = []
        n.arm_joint_state_publisher.publish.side_effect = lambda m: self.commands.append(list(m.position))
        ik.rclpy.time.Time.from_msg.side_effect = lambda stamp: stamp
        self.assertTrue(self.switch(True).success)

    def enter_mock(self, module, name):
        item = patch.object(module, name)
        self.addCleanup(item.stop)
        return item.start()

    def switch(self, enabled):
        return self.node.set_inference_enabled(
            SimpleNamespace(data=enabled), SimpleNamespace(success=False, message=""))

    def joint_target(self):
        return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(nanoseconds=self.node.session_stamp)),
                               position=[0.0] * 6 + [0.0364])

    def assert_holding(self):
        self.assertFalse(self.node.inference_enabled)
        self.assertFalse(self.node.hold_pending)
        self.assertEqual(self.commands[-1], [*self.node.arm_joint_state, self.node.gripper_width])

    def test_control_c_during_initial_move(self):
        node = object.__new__(act.RosOperator)
        node.stopping, node.motion_lock = threading.Event(), threading.Lock()
        node.pose_tick, node.arm_end_pose_ctrl_thread = threading.Event(), None
        node.motion_requested = True
        node.ik_control, node.get_logger, node.destroy_node = MagicMock(), MagicMock(), MagicMock()
        act.SetBool.Request.side_effect = lambda data: SimpleNamespace(data=data)
        def request_stop(req):
            future = Future()
            future.set_result(self.switch(req.data))
            return future
        node.ik_control.call_async.side_effect = request_stop
        self.node.inference_joint_callback(self.joint_target())
        with patch.object(act, "RosOperator", return_value=node), \
                patch.object(act.rclpy, "spin", side_effect=lambda _: signal.raise_signal(signal.SIGINT)):
            act.run_inference(None)
        self.assertTrue(node.stopping.is_set())
        node.get_logger().info.assert_called_once()
        self.assert_holding()
        self.node.inference_joint_callback(self.joint_target())
        self.assertEqual(len(self.commands), 2)

    def test_stop_before_first_enter_does_not_move_arm(self):
        node = object.__new__(act.RosOperator)
        node.stopping, node.motion_lock = threading.Event(), threading.Lock()
        node.pose_tick = threading.Event()
        node.motion_requested = False
        node.ik_control = MagicMock()
        node.stop_motion()
        node.ik_control.call_async.assert_not_called()
        self.assertEqual(self.commands, [])

    def test_pose_worker_stops_before_node_destruction(self):
        target = [[0.2, 0.1, 0.3, 0., 0., 0., 0.7]]
        for phase in ("before_timer", "waiting_for_tick", "waiting_for_fk"):
            with self.subTest(phase=phase):
                node = object.__new__(act.RosOperator)
                node.args = SimpleNamespace(arm_end_pose_names=["piper"], arm_end_pose_dim=7,
                                            preemptive_publishing=False)
                node.stopping, node.motion_lock = threading.Event(), threading.Lock()
                node.pose_tick, node.arm_end_pose_ctrl_thread = threading.Event(), None
                node.arm_end_pose_ctrl_thread_return_lock = threading.Lock()
                node.arm_end_pose_ctrl_thread_return_lock.acquire()
                node.motion_requested = False
                node.last_ctrl_arm_end_poses = [] if phase == "waiting_for_fk" else [target]
                node.arm_end_pose_deques = [act.BlockingDeque()]
                node.create_timer, node.destroy_timer = MagicMock(), MagicMock()
                reached = threading.Event()

                def slerp(*args):
                    if phase == "before_timer":
                        reached.set()
                        if not node.stopping.wait(2):
                            raise TimeoutError("expected stop during interpolation setup")
                    return [0., 0., 0., 1.]

                node.arm_end_pose_ctrl = MagicMock(side_effect=lambda _: reached.set())
                def spin(_):
                    node.arm_end_pose_ctrl_linear_interpolation_thread(target, False, False)
                    if phase != "waiting_for_fk":
                        self.assertTrue(reached.wait(2))
                    raise KeyboardInterrupt

                node.destroy_node = lambda: self.assertFalse(node.arm_end_pose_ctrl_thread.is_alive())
                with patch.object(act, "geometric_slerp", side_effect=slerp), \
                        patch.object(act, "RosOperator", return_value=node), \
                        patch.object(act.rclpy, "spin", side_effect=spin):
                    act.run_inference(None)
                if phase == "waiting_for_tick":
                    node.create_timer.assert_called_once_with(1 / 200, node.pose_tick.set)
                    node.destroy_timer.assert_called_once_with(node.create_timer.return_value)
                    node.arm_end_pose_ctrl.assert_called_once()
                else:
                    node.create_timer.assert_not_called()
                    node.arm_end_pose_ctrl.assert_not_called()
                node.arm_end_pose_ctrl_linear_interpolation_thread(target, False, False)
                self.assertIsNone(node.arm_end_pose_ctrl_thread)

    def test_start_requires_updated_ik(self):
        node = object.__new__(act.RosOperator)
        node.motion_active = False
        node.get_logger, node.ik_control = MagicMock(), MagicMock()
        node.ik_control.wait_for_service.return_value = False
        self.assertFalse(node.begin_motion())
        node.ik_control.call_async.assert_not_called()

    def test_stop_interrupts_interpolation_and_rejects_old_targets_after_rearm(self):
        stamp = self.node.session_stamp
        self.clock.sleep.side_effect = lambda _: self.switch(False)
        moving = np.array([1.2] * 6 + [0.08])
        self.assertFalse(self.node.arm_joint_state_ctrl_linear_interpolation(moving, stamp))
        self.assert_holding()
        self.assertEqual(len(self.commands), 2)  # one interpolation step, then measured hold
        self.node.get_clock().now().nanoseconds += 1
        self.assertTrue(self.switch(True).success)
        self.assertFalse(self.node.arm_joint_state_ctrl_linear_interpolation(moving, stamp))
        self.assertEqual(len(self.commands), 2)

    def test_cancel_while_solver_is_running_discards_result(self):
        solve_started, finish = threading.Event(), threading.Event()
        def solve(*args):
            solve_started.set()
            if not finish.wait(2):
                raise TimeoutError("solver test did not finish")
            return np.zeros(6), None, True
        n = self.node
        n.arm_ik = MagicMock()
        n.arm_ik.ik_fun.side_effect = solve
        n.arm_ik.get_pose.return_value = [0.0] * 6
        msg = self.joint_target()
        msg.pose = SimpleNamespace(position=SimpleNamespace(x=0., y=0., z=0.),
                                   orientation=SimpleNamespace(x=0., y=0., z=0., w=0.04))
        worker = threading.Thread(target=n.arm_end_pose_callback, args=(msg,))
        worker.start()
        try:
            self.assertTrue(solve_started.wait(2))
            self.assertTrue(self.switch(False).success)
        finally:
            finish.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assert_holding()
        self.assertIsNone(n.sol_q)
        self.assertIsNone(n.msg)

    def test_heartbeat_loss_while_waiting_for_second_enter(self):
        self.node.inference_joint_callback(self.joint_target())
        self.clock.monotonic.return_value += ik.HEARTBEAT_TIMEOUT + 0.01
        self.node.joint_feedback_time = self.clock.monotonic()
        with patch.object(ik.rclpy, "ok", side_effect=[True, False]):
            self.node.publishing()
        self.assert_holding()
        self.node.heartbeat_callback(self.joint_target().header.stamp)
        self.node.inference_joint_callback(self.joint_target())
        self.assertEqual(len(self.commands), 2)

    def test_stale_feedback_blocks_targets_and_delays_hold_until_new_sample(self):
        self.node.joint_feedback_time -= 1.0
        self.assertFalse(self.switch(False).success)
        self.assertFalse(self.switch(True).success)
        self.node.inference_joint_callback(self.joint_target())
        self.assertEqual(self.commands, [])
        self.node.joint_feedback_time = self.clock.monotonic()
        with patch.object(ik.rclpy, "ok", side_effect=[True, False]):
            self.node.publishing()
        self.assert_holding()


if __name__ == "__main__":
    unittest.main()
