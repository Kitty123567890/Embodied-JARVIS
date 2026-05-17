from __future__ import annotations

import unittest

from main_agent.errors import DecisionValidationError
from main_agent.llm_decider import LLMDecider


class LLMDeciderTests(unittest.TestCase):
    def setUp(self):
        self.decider = LLMDecider(config={"provider": "mock"}, prompts={"system_prompt": "", "tool_prompt": ""})

    def test_mock_touch_target(self):
        result = self.decider.decide("碰一下那个杯子", {}, [])
        self.assertEqual(result.tool_calls[0].name, "robot.touch_target")
        self.assertEqual(result.tool_calls[0].arguments["target"], "杯子")

    def test_mock_track_target(self):
        result = self.decider.decide("跟踪那个瓶子", {}, [])
        self.assertEqual(result.tool_calls[0].name, "robot.track_target")
        self.assertEqual(result.tool_calls[0].arguments["target"], "瓶子")

    def test_mock_stop_tracking(self):
        result = self.decider.decide("停止跟踪", {}, [])
        self.assertEqual(result.tool_calls[0].name, "robot.stop_tracking")

    def test_mock_visual_question_uses_vlm(self):
        result = self.decider.decide("画面里面有什么", {}, [])

        self.assertEqual(result.tool_calls[0].name, "vision.ask_vlm")
        self.assertEqual(result.tool_calls[0].arguments["prompt"], "画面里面有什么")

    def test_validate_rejects_missing_target(self):
        with self.assertRaises(DecisionValidationError):
            self.decider._validate_decision({
                "reply_text": "ok",
                "tool_calls": [{"name": "robot.touch_target", "arguments": {}}],
            })

        with self.assertRaises(DecisionValidationError):
            self.decider._validate_decision({
                "reply_text": "ok",
                "tool_calls": [{"name": "robot.track_target", "arguments": {}}],
            })

    def test_validate_rejects_unknown_tool(self):
        with self.assertRaises(DecisionValidationError):
            self.decider._validate_decision({
                "reply_text": "ok",
                "tool_calls": [{"name": "mechanical.move_to_landmark", "arguments": {}}],
            })

    def test_validate_rejects_missing_vlm_prompt(self):
        with self.assertRaises(DecisionValidationError):
            self.decider._validate_decision({
                "reply_text": "ok",
                "tool_calls": [{"name": "vision.ask_vlm", "arguments": {}}],
            })

    def test_validate_allows_null_arguments_for_mechanical_tools(self):
        result = self.decider._validate_decision({
            "reply_text": "ok",
            "tool_calls": [{"name": "mechanical.look_left", "arguments": None}],
        })

        self.assertEqual(result.tool_calls[0].name, "mechanical.look_left")
        self.assertEqual(result.tool_calls[0].arguments, {})

    def test_validate_ignores_non_object_arguments_for_mechanical_tools(self):
        result = self.decider._validate_decision({
            "reply_text": "ok",
            "tool_calls": [{"name": "mechanical.look_left", "arguments": "left"}],
        })

        self.assertEqual(result.tool_calls[0].arguments, {})


if __name__ == "__main__":
    unittest.main()
