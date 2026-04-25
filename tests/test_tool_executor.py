from __future__ import annotations

import unittest

from main_agent.tool_executor import ToolExecutor
from main_agent.llm_decider import ToolCall


class FakeVisionClient:
    def __init__(self):
        self.calls = []

    def locate_landmark(self, request_id: str, target: str):
        self.calls.append((request_id, target))
        return {"target": target, "landmark": {"type": "camera_point", "position": [1, 2, 3]}}


class FakeMechanicalClient:
    def __init__(self):
        self.calls = []

    def command(self, request_id: str, cmd: str, params: dict):
        self.calls.append((request_id, cmd, params))
        return {"request_id": request_id, "status": "success", "message": f"{cmd} completed", "data": params}


class ToolExecutorTests(unittest.TestCase):
    def test_mechanical_command_mapping(self):
        vision = FakeVisionClient()
        mechanical = FakeMechanicalClient()
        executor = ToolExecutor(vision, mechanical)

        summary = executor.execute("req-1", [ToolCall("mechanical.look_left", {})])

        self.assertEqual(mechanical.calls[0][1], "look_left")
        self.assertEqual(summary.outputs[0]["tool"], "mechanical.look_left")

    def test_robot_touch_target_calls_vision_then_mechanical(self):
        vision = FakeVisionClient()
        mechanical = FakeMechanicalClient()
        executor = ToolExecutor(vision, mechanical, default_speed=0.3)

        summary = executor.execute("req-2", [ToolCall("robot.touch_target", {"target": "杯子"})])

        self.assertEqual(vision.calls, [("req-2", "杯子")])
        self.assertEqual(mechanical.calls[0][1], "move_to_landmark")
        self.assertEqual(mechanical.calls[0][2]["speed"], 0.3)
        self.assertIn("杯子", summary.appended_reply)


if __name__ == "__main__":
    unittest.main()
