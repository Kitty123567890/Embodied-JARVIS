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
    def __init__(self, vision_client: VisionClient, mechanical_client: MechanicalClient, default_speed: float = 0.2):
        self.vision_client = vision_client
        self.mechanical_client = mechanical_client
        self.default_speed = default_speed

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
                vision_data = self.vision_client.locate_landmark(request_id, target)
                mech_result = self.mechanical_client.command(
                    request_id,
                    "move_to_landmark",
                    {
                        "landmark": vision_data["landmark"],
                        "speed": tool_call.arguments.get("speed", self.default_speed),
                    },
                )
                outputs.append({
                    "tool": tool_call.name,
                    "target": target,
                    "vision": vision_data,
                    "result": mech_result,
                })
                reply_parts.append(f"已尝试接触{target}。")
                continue
            outputs.append({"tool": tool_call.name, "result": "skipped"})
        return ExecutionSummary(outputs=outputs, appended_reply=" ".join(reply_parts).strip())
