from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from main_agent.clients.mechanical_client import MechanicalClient
from main_agent.clients.vision_client import VisionClient
from main_agent.llm_decider import ToolCall


MECHANICAL_COMMAND_MAP = {
    "mechanical.home": "home",
    "mechanical.stop": "stop",
    "mechanical.look_front": "look_front",
    "mechanical.look_left": "look_left",
    "mechanical.look_right": "look_right",
    "mechanical.look_up": "look_up",
    "mechanical.look_down": "look_down",
}


@dataclass(slots=True)
class ExecutionSummary:
    outputs: list[dict[str, Any]]
    appended_reply: str = ""


class ToolExecutor:
    def __init__(
        self,
        vision_client: VisionClient,
        mechanical_client: MechanicalClient,
        default_speed: float = 0.2,
        scan_pose_sequence: list[str] | None = None,
    ):
        self.vision_client = vision_client
        self.mechanical_client = mechanical_client
        self.default_speed = default_speed
        self.scan_pose_sequence = scan_pose_sequence or ["look_left", "look_front", "look_right", "look_up"]

    def execute(self, request_id: str, tool_calls: list[ToolCall]) -> ExecutionSummary:
        outputs: list[dict[str, Any]] = []
        reply_parts: list[str] = []
        for tool_call in tool_calls:
            if tool_call.name in MECHANICAL_COMMAND_MAP:
                result = self.mechanical_client.command(request_id, MECHANICAL_COMMAND_MAP[tool_call.name], tool_call.arguments)
                outputs.append({"tool": tool_call.name, "result": result})
                reply_parts.append(result.get("message", "动作已执行"))
                continue
            if tool_call.name == "robot.touch_target":
                target = tool_call.arguments["target"]
                scan = self.vision_client.scan_start(request_id)
                scan_session_id = scan["scan_session_id"]
                scan_outputs = []
                for pose_label in self.scan_pose_sequence:
                    mech_step = self.mechanical_client.command(request_id, pose_label, {})
                    robot_state = self.mechanical_client.get_status(request_id)
                    capture = self.vision_client.scan_capture(request_id, scan_session_id, pose_label, robot_state)
                    scan_outputs.append({
                        "pose_label": pose_label,
                        "mechanical": mech_step,
                        "robot_state": robot_state,
                        "capture": capture,
                    })
                finalize = self.vision_client.scan_finalize(request_id, scan_session_id)
                vision_data = self.vision_client.locate_landmark(request_id, target, scan_session_id)
                mech_result = self.mechanical_client.command(
                    request_id,
                    "move_to_landmark",
                    {
                        "landmark": vision_data["landmark"],
                        "speed": tool_call.arguments.get("speed", self.default_speed),
                    },
                )
                outputs.append(
                    {
                        "tool": tool_call.name,
                        "target": target,
                        "scan_session_id": scan_session_id,
                        "scan": scan_outputs,
                        "finalize": finalize,
                        "vision": vision_data,
                        "result": mech_result,
                    }
                )
                reply_parts.append(f"已尝试接触{target}。")
                continue
            outputs.append({"tool": tool_call.name, "result": "skipped"})
        return ExecutionSummary(outputs=outputs, appended_reply=" ".join(reply_parts).strip())
