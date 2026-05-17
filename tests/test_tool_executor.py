from __future__ import annotations

import time
import unittest

from main_agent.errors import HttpServiceError
from main_agent.tool_executor import ToolExecutor
from main_agent.llm_decider import ToolCall


class FakeVisionClient:
    def __init__(self):
        self.calls = []
        self.scan_session_id = "scan-123"

    def scan_start(self, request_id: str):
        self.calls.append(("scan_start", request_id))
        return {"scan_session_id": self.scan_session_id}

    def scan_capture(self, request_id: str, scan_session_id: str, pose_label: str, robot_state: dict):
        self.calls.append(("scan_capture", request_id, scan_session_id, pose_label, robot_state))
        return {"scan_session_id": scan_session_id, "frame_index": len([c for c in self.calls if c[0] == "scan_capture"]) - 1}

    def scan_finalize(self, request_id: str, scan_session_id: str):
        self.calls.append(("scan_finalize", request_id, scan_session_id))
        return {"scan_session_id": scan_session_id, "frame_count": 4}

    def locate_landmark(self, request_id: str, target: str, scan_session_id: str):
        self.calls.append(("locate_landmark", request_id, target, scan_session_id))
        return {"target": target, "landmark": {"type": "camera_point", "position": [1, 2, 3]}}

    def observe_target(self, request_id: str, target: str):
        self.calls.append(("observe_target", request_id, target))
        return {
            "target": target,
            "found": True,
            "offset": {"x": 0.4, "y": -0.4},
            "matched_detection": {"label": target, "score": 0.9, "bbox": [10, 10, 100, 100]},
        }

    def ask_vlm(self, request_id: str, prompt: str, capture_count: int = 1, capture_interval_sec: float = 0.0):
        self.calls.append(("ask_vlm", request_id, prompt, capture_count, capture_interval_sec))
        return {"answer": "画面里有一张桌子。", "fallback_used": False}


class TargetMissingVisionClient(FakeVisionClient):
    def locate_landmark(self, request_id: str, target: str, scan_session_id: str):
        self.calls.append(("locate_landmark", request_id, target, scan_session_id))
        raise HttpServiceError("target_not_found", "target not found", {"target": target})


class TrackingMissingVisionClient(FakeVisionClient):
    def observe_target(self, request_id: str, target: str):
        self.calls.append(("observe_target", request_id, target))
        return {"target": target, "found": False, "offset": None, "matched_detection": None}


class SequenceVisionClient(FakeVisionClient):
    def __init__(self, observations):
        super().__init__()
        self.observations = list(observations)

    def observe_target(self, request_id: str, target: str):
        self.calls.append(("observe_target", request_id, target))
        if self.observations:
            return self.observations.pop(0)
        return {
            "target": target,
            "found": True,
            "offset": {"x": 0.4, "y": 0.0},
            "matched_detection": {"label": target, "score": 0.9, "bbox": [10, 10, 100, 100]},
        }


class FakeMechanicalClient:
    def __init__(self):
        self.calls = []
        self.current_joint_angles = [0, 25, 35, 0, 10, 0]
        self.states = {
            "look_left": {"joint_angles": [-20, 25, 35, 0, 10, 0]},
            "look_left_up": {"joint_angles": [-20, 15, 30, 0, 20, 0]},
            "look_left_down": {"joint_angles": [-20, 35, 40, 0, 0, 0]},
            "look_front": {"joint_angles": [0, 25, 35, 0, 10, 0]},
            "look_front_up": {"joint_angles": [0, 15, 30, 0, 20, 0]},
            "look_front_down": {"joint_angles": [0, 35, 40, 0, 0, 0]},
            "look_right": {"joint_angles": [20, 25, 35, 0, 10, 0]},
            "look_right_up": {"joint_angles": [20, 15, 30, 0, 20, 0]},
            "look_right_down": {"joint_angles": [20, 35, 40, 0, 0, 0]},
            "scan_view_front": {"joint_angles": [0, 25, 35, 0, 10, 0]},
            "scan_view_minus_y": {"joint_angles": [-15, 25, 35, 0, 10, 0]},
            "scan_view_plus_y": {"joint_angles": [15, 25, 35, 0, 10, 0]},
            "look_up": {"joint_angles": [0, 15, 30, 0, 20, 0]},
        }
        self.last_pose = "look_front"

    def command(self, request_id: str, cmd: str, params: dict):
        self.calls.append((request_id, cmd, params))
        if cmd in self.states:
            self.last_pose = cmd
            self.current_joint_angles = list(self.states[cmd]["joint_angles"])
        if cmd == "move_joints":
            self.current_joint_angles = list(params["joint_angles"])
        return {"request_id": request_id, "status": "success", "message": f"{cmd} completed", "data": params}

    def get_status(self, request_id: str):
        self.calls.append((request_id, "get_status", {}))
        return {"joint_angles": list(self.current_joint_angles)}


class LaggingMechanicalClient(FakeMechanicalClient):
    def command(self, request_id: str, cmd: str, params: dict):
        self.calls.append((request_id, cmd, params))
        if cmd == "move_joints":
            target = list(params["joint_angles"])
            self.current_joint_angles = [
                target[0] - 1.0,
                target[1] + 1.0,
                *target[2:],
            ]
            return {"request_id": request_id, "status": "success", "message": f"{cmd} completed", "data": params}
        return super().command(request_id, cmd, params)


class ToolExecutorTests(unittest.TestCase):
    def test_mechanical_command_mapping(self):
        vision = FakeVisionClient()
        mechanical = FakeMechanicalClient()
        executor = ToolExecutor(vision, mechanical)

        summary = executor.execute("req-1", [ToolCall("mechanical.look_left", {})])

        self.assertEqual(mechanical.calls[0][1], "look_left")
        self.assertEqual(summary.outputs[0]["tool"], "mechanical.look_left")

    def test_robot_touch_target_scans_then_moves(self):
        vision = FakeVisionClient()
        mechanical = FakeMechanicalClient()
        executor = ToolExecutor(
            vision,
            mechanical,
            default_speed=0.3,
            scan_pose_sequence=["look_left", "look_front", "look_right", "look_up"],
            scan_capture_repeats=1,
            scan_settle_sec=0.0,
        )

        summary = executor.execute("req-2", [ToolCall("robot.touch_target", {"target": "杯子"})])

        self.assertEqual(vision.calls[0], ("scan_start", "req-2"))
        self.assertEqual([call[0] for call in vision.calls].count("scan_capture"), 4)
        self.assertEqual(vision.calls[-2][0], "scan_finalize")
        self.assertEqual(vision.calls[-1][0], "locate_landmark")
        self.assertEqual(mechanical.calls[-1][1], "move_to_landmark")
        self.assertEqual(mechanical.calls[-1][2]["speed"], 0.3)
        self.assertIn("杯子", summary.appended_reply)

    def test_robot_touch_target_can_capture_multiple_frames_per_pose(self):
        vision = FakeVisionClient()
        mechanical = FakeMechanicalClient()
        executor = ToolExecutor(vision, mechanical, scan_pose_sequence=["look_left", "look_front"], scan_capture_repeats=3, scan_settle_sec=0.0)

        executor.execute("req-repeat", [ToolCall("robot.touch_target", {"target": "杯子"})])

        captures = [call for call in vision.calls if call[0] == "scan_capture"]
        self.assertEqual(len(captures), 6)
        self.assertEqual([call[3] for call in captures], ["look_left", "look_left", "look_left", "look_front", "look_front", "look_front"])

    def test_default_scan_sequence_uses_lododo_tri_view_poses(self):
        vision = FakeVisionClient()
        mechanical = FakeMechanicalClient()
        executor = ToolExecutor(vision, mechanical, scan_settle_sec=0.0)

        executor.execute("req-default", [ToolCall("robot.touch_target", {"target": "杯子"})])

        captures = [call for call in vision.calls if call[0] == "scan_capture"]
        pose_labels = [call[3] for call in captures]
        self.assertEqual(len(captures), 3)
        self.assertEqual(pose_labels, ["scan_view_front", "scan_view_minus_y", "scan_view_plus_y"])

    def test_robot_touch_target_reports_missing_target_to_user(self):
        vision = TargetMissingVisionClient()
        mechanical = FakeMechanicalClient()
        executor = ToolExecutor(vision, mechanical, default_speed=0.3, scan_pose_sequence=["look_left"], scan_settle_sec=0.0)

        summary = executor.execute("req-3", [ToolCall("robot.touch_target", {"target": "杯子"})])

        self.assertIn("没有在当前画面里找到杯子", summary.appended_reply)
        self.assertEqual(summary.outputs[-1]["error"]["code"], "target_not_found")
        self.assertNotEqual(mechanical.calls[-1][1], "move_to_landmark")

    def test_vision_ask_vlm_uses_configured_multi_capture(self):
        vision = FakeVisionClient()
        mechanical = FakeMechanicalClient()
        executor = ToolExecutor(vision, mechanical, vlm_capture_count=5, vlm_capture_interval_sec=0.2)

        summary = executor.execute("req-vlm", [ToolCall("vision.ask_vlm", {"prompt": "画面里面有什么"})])

        self.assertEqual(vision.calls[-1], ("ask_vlm", "req-vlm", "画面里面有什么", 5, 0.2))
        self.assertIn("画面里有一张桌子", summary.appended_reply)

    def test_tracking_next_joint_angles_uses_bbox_offsets(self):
        executor = ToolExecutor(FakeVisionClient(), FakeMechanicalClient(), tracking_config={"deadband_x": 0.12, "deadband_y": 0.12})

        result = executor._tracking_next_joint_angles(
            [0, 25, 35, 0, 10, 0],
            {"offset": {"x": 0.4, "y": -0.4}},
        )

        self.assertEqual(result[:2], [2.0, 23.5])

    def test_tracking_pid_output_is_limited(self):
        executor = ToolExecutor(
            FakeVisionClient(),
            FakeMechanicalClient(),
            tracking_config={
                "deadband_x": 0.0,
                "deadband_y": 0.0,
                "pid_kp_x": 10.0,
                "pid_kp_y": 10.0,
                "pid_max_step_deg_x": 3.0,
                "pid_max_step_deg_y": 2.0,
            },
        )

        result = executor._tracking_next_joint_angles(
            [0, 25, 35, 0, 10, 0],
            {"offset": {"x": 1.0, "y": -1.0}},
            dt=0.5,
        )

        self.assertEqual(result[:2], [3.0, 23.0])

    def test_tracking_start_and_stop_runs_background_loop(self):
        vision = FakeVisionClient()
        mechanical = FakeMechanicalClient()
        executor = ToolExecutor(
            vision,
            mechanical,
            tracking_config={"poll_interval_sec": 0.01, "max_lost_frames": 5},
        )

        start = executor.execute("req-track", [ToolCall("robot.track_target", {"target": "bottle"})])
        time.sleep(0.05)
        stop = executor.execute("req-track", [ToolCall("robot.stop_tracking", {})])

        self.assertIn("开始跟踪bottle", start.appended_reply)
        self.assertIn("已停止跟踪bottle", stop.appended_reply)
        self.assertTrue(any(call[0] == "observe_target" for call in vision.calls))
        self.assertTrue(any(call[1] == "move_joints" for call in mechanical.calls))

    def test_tracking_scans_when_target_is_missing_until_stopped(self):
        vision = TrackingMissingVisionClient()
        mechanical = FakeMechanicalClient()
        notifications = []
        executor = ToolExecutor(
            vision,
            mechanical,
            tracking_config={"poll_interval_sec": 0.01, "scan_step_deg": 3.0, "max_lost_frames": 1},
            tracking_notify=lambda message, trace_id: notifications.append(message),
        )

        executor.execute("req-scan", [ToolCall("robot.track_target", {"target": "bottle"})])
        time.sleep(0.05)
        stop = executor.execute("req-scan", [ToolCall("robot.stop_tracking", {})])

        move_calls = [call for call in mechanical.calls if call[1] == "move_joints"]
        self.assertIn("已停止跟踪bottle", stop.appended_reply)
        self.assertTrue(move_calls)
        self.assertEqual(move_calls[0][2]["joint_angles"][0], 3.0)
        self.assertEqual(move_calls[0][2]["joint_angles"][1], 25.0)
        self.assertEqual(notifications, [])

    def test_tracking_scan_reverses_at_pan_limits(self):
        executor = ToolExecutor(
            FakeVisionClient(),
            FakeMechanicalClient(),
            tracking_config={"scan_step_deg": 3.0, "joint_limits": {"shoulder_pan": [-5.0, 5.0], "shoulder_lift": [-45.0, 45.0]}},
        )

        angles, direction = executor._tracking_scan_joint_angles([4.0, 25, 35, 0, 10, 0], 4.0, 1.0)

        self.assertEqual(direction, -1.0)
        self.assertEqual(angles[0], 1.0)
        self.assertEqual(angles[1:], [25.0, 35.0, 0.0, 10.0, 0.0])

    def test_tracking_scan_command_keeps_current_non_pan_joints(self):
        vision = TrackingMissingVisionClient()
        mechanical = FakeMechanicalClient()
        mechanical.current_joint_angles = [0, 25.3, 35, 0, 10, 0]
        executor = ToolExecutor(
            vision,
            mechanical,
            tracking_config={"poll_interval_sec": 0.01, "scan_step_deg": 3.0},
        )

        executor.execute("req-scan-current", [ToolCall("robot.track_target", {"target": "bottle"})])
        time.sleep(0.02)
        executor.execute("req-scan-current", [ToolCall("robot.stop_tracking", {})])

        move_calls = [call for call in mechanical.calls if call[1] == "move_joints"]
        self.assertTrue(move_calls)
        self.assertEqual(move_calls[0][2]["joint_angles"][0], 3.0)
        self.assertEqual(move_calls[0][2]["joint_angles"][1], 25.3)

    def test_tracking_uses_last_command_as_reference_while_target_is_found(self):
        vision = SequenceVisionClient(
            [
                {"target": "bottle", "found": True, "offset": {"x": 0.4, "y": 0.0}},
                {"target": "bottle", "found": True, "offset": {"x": 0.4, "y": 0.0}},
            ]
        )
        mechanical = LaggingMechanicalClient()
        mechanical.current_joint_angles = [0, 25, 35, 0, 10, 0]
        executor = ToolExecutor(
            vision,
            mechanical,
            tracking_config={"poll_interval_sec": 0.01, "deadband_y": 0.0, "pid_kp_y": 0.0},
        )

        executor.execute("req-lag", [ToolCall("robot.track_target", {"target": "bottle"})])
        time.sleep(0.03)
        executor.execute("req-lag", [ToolCall("robot.stop_tracking", {})])

        move_calls = [call for call in mechanical.calls if call[1] == "move_joints"]
        self.assertGreaterEqual(len(move_calls), 2)
        self.assertEqual(move_calls[0][2]["joint_angles"][1], 25.0)
        self.assertEqual(move_calls[1][2]["joint_angles"][1], 25.0)


if __name__ == "__main__":
    unittest.main()
