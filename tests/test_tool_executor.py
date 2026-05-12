from __future__ import annotations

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


class TargetMissingVisionClient(FakeVisionClient):
    def locate_landmark(self, request_id: str, target: str, scan_session_id: str):
        self.calls.append(("locate_landmark", request_id, target, scan_session_id))
        raise HttpServiceError("target_not_found", "target not found", {"target": target})


class FakeMechanicalClient:
    def __init__(self):
        self.calls = []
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
        return {"request_id": request_id, "status": "success", "message": f"{cmd} completed", "data": params}

    def get_status(self, request_id: str):
        self.calls.append((request_id, "get_status", {}))
        return self.states[self.last_pose]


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


if __name__ == "__main__":
    unittest.main()
