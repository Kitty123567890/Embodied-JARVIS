from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any
from urllib import parse, request

from main_agent.errors import DecisionValidationError, HttpServiceError

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class DecisionResult:
    reply_text: str
    tool_calls: list[ToolCall]


MECHANICAL_TOOLS = {
    "mechanical.home",
    "mechanical.stop",
    "mechanical.look_front",
    "mechanical.look_left",
    "mechanical.look_right",
    "mechanical.look_up",
    "mechanical.look_down",
}
ROBOT_TOOLS = {"robot.touch_target"}
SUPPORTED_TOOLS = MECHANICAL_TOOLS | ROBOT_TOOLS


class LLMDecider:
    def __init__(self, config: dict[str, Any], prompts: dict[str, Any]):
        self.config = config
        self.prompts = prompts

    def decide(self, user_text: str, vision_context: dict[str, Any], history: list[dict[str, Any]]) -> DecisionResult:
        provider = self.config.get("provider", "mock")
        if provider == "mock":
            return self._mock_decide(user_text)
        if provider == "gemini":
            raw = self._call_gemini(user_text, vision_context, history)
            return self._validate_decision(raw)
        raise DecisionValidationError("tool_not_supported", f"Unsupported LLM provider: {provider}")

    def _call_gemini(self, user_text: str, vision_context: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        api_key = self.config.get("api_key") or os.getenv(self.config.get("api_key_env", "GEMINI_API_KEY"), "")
        if not api_key:
            raise HttpServiceError("service_unavailable", "Gemini API key is missing", {})

        base_url = self.config.get("base_url", "https://generativelanguage.googleapis.com/v1beta/models")
        model = self.config.get("model", "gemini-2.0-flash")
        endpoint = f"{base_url.rstrip('/')}/{model}:generateContent?key={parse.quote(api_key)}"

        contents: list[dict[str, Any]] = []
        for item in history:
            role = "model" if item.get("role") == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": item.get("content", "")}]})
        contents.append(
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            f"Vision context: {json.dumps(vision_context, ensure_ascii=False)}\n"
                            f"User request: {user_text}\n"
                            "Return a JSON object with keys reply_text and tool_calls only."
                        )
                    }
                ],
            }
        )

        body = {
            "systemInstruction": {
                "parts": [
                    {
                        "text": f"{self.prompts['system_prompt']}\n\n{self.prompts['tool_prompt']}"
                    }
                ]
            },
            "contents": contents,
            "generationConfig": {
                "temperature": self.config.get("temperature", 0.1),
                "responseMimeType": "application/json",
            },
        }

        req = request.Request(
            url=endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.config.get("timeout", 20)) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise HttpServiceError("service_unavailable", str(exc), {"provider": "gemini"})

        try:
            candidate = payload["candidates"][0]
            parts = candidate["content"]["parts"]
            content = "".join(part.get("text", "") for part in parts)
            return json.loads(content)
        except Exception as exc:
            raise DecisionValidationError("llm_output_invalid", f"Failed to parse Gemini JSON: {exc}", payload)

    def _mock_decide(self, user_text: str) -> DecisionResult:
        text = user_text.strip()
        if any(token in text for token in ["回到初始", "回原位", "home"]):
            return DecisionResult("我现在回到初始位置。", [ToolCall("mechanical.home", {})])
        if any(token in text for token in ["停止", "急停", "stop"]):
            return DecisionResult("我已尝试停止当前机械动作。", [ToolCall("mechanical.stop", {})])
        look_map = {
            "左": "mechanical.look_left",
            "右": "mechanical.look_right",
            "前": "mechanical.look_front",
            "上": "mechanical.look_up",
            "下": "mechanical.look_down",
        }
        for token, tool_name in look_map.items():
            if f"看{token}" in text or f"朝{token}" in text:
                return DecisionResult(f"我先看向{token}边。", [ToolCall(tool_name, {})])
        if any(token in text for token in ["碰", "触", "touch"]):
            target = self._extract_target(text)
            if target:
                return DecisionResult(f"我去碰一下{target}。", [ToolCall("robot.touch_target", {"target": target})])
            return DecisionResult("我还不能确定你要我碰哪个目标。", [])
        return DecisionResult(f"收到：{text}", [])

    @staticmethod
    def _extract_target(text: str) -> str | None:
        patterns = [
            r"(?:碰|触|touch)(?:一下)?(?:那个|這個|这个)?(.+)",
            r"(?:把)?(.+?)(?:碰一下|触一下)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                target = match.group(1).strip(" ，。!?？")
                if target:
                    return target
        return None

    @staticmethod
    def _validate_decision(raw: dict[str, Any]) -> DecisionResult:
        if not isinstance(raw, dict):
            raise DecisionValidationError("llm_output_invalid", "LLM output must be an object")
        reply_text = raw.get("reply_text")
        tool_calls = raw.get("tool_calls", [])
        if not isinstance(reply_text, str) or not reply_text.strip():
            raise DecisionValidationError("llm_output_invalid", "reply_text must be a non-empty string", raw)
        if not isinstance(tool_calls, list):
            raise DecisionValidationError("llm_output_invalid", "tool_calls must be a list", raw)
        parsed_calls: list[ToolCall] = []
        for item in tool_calls:
            if not isinstance(item, dict):
                raise DecisionValidationError("llm_output_invalid", "Each tool call must be an object", raw)
            name = item.get("name")
            arguments = item.get("arguments", {})
            if name not in SUPPORTED_TOOLS:
                raise DecisionValidationError("tool_not_supported", f"Unsupported tool: {name}", raw)
            if not isinstance(arguments, dict):
                raise DecisionValidationError("llm_output_invalid", f"Arguments for {name} must be an object", raw)
            if name == "robot.touch_target" and not isinstance(arguments.get("target"), str):
                raise DecisionValidationError("llm_output_invalid", "robot.touch_target requires a string target", raw)
            parsed_calls.append(ToolCall(name=name, arguments=arguments))
        return DecisionResult(reply_text=reply_text.strip(), tool_calls=parsed_calls)
