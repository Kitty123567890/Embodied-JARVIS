from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any
from urllib import request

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
ROBOT_TOOLS = {"robot.touch_target", "robot.track_target", "robot.stop_tracking"}
VISION_TOOLS = {"vision.ask_vlm"}
SUPPORTED_TOOLS = MECHANICAL_TOOLS | ROBOT_TOOLS | VISION_TOOLS


class LLMDecider:
    def __init__(self, config: dict[str, Any], prompts: dict[str, Any]):
        self.config = config
        self.prompts = prompts

    def decide(self, user_text: str, vision_context: dict[str, Any], history: list[dict[str, Any]]) -> DecisionResult:
        provider = self.config.get("provider", "mock")
        if provider == "mock":
            return self._mock_decide(user_text)
        if provider == "zhipuai":
            raw = self._call_zhipuai(user_text, vision_context, history)
            return self._validate_or_local_fallback(user_text, raw)
        if provider == "deepseek":
            raw = self._call_deepseek(user_text, vision_context, history)
            return self._validate_or_local_fallback(user_text, raw)
        raise DecisionValidationError("tool_not_supported", f"Unsupported LLM provider: {provider}")

    def _call_zhipuai(self, user_text: str, vision_context: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        api_key = self.config.get("api_key") or os.getenv(self.config.get("api_key_env", "ZHIPUAI_API_KEY"), "")
        if not api_key:
            raise HttpServiceError("service_unavailable", "ZhipuAI API key is missing", {})

        messages = [
            {"role": "system", "content": f"{self.prompts['system_prompt']}\n\n{self.prompts['tool_prompt']}"},
            {"role": "system", "content": f"Vision context: {json.dumps(vision_context, ensure_ascii=False)}"},
        ]
        messages.extend(history)
        messages.append(
            {
                "role": "user",
                "content": (
                    f"User request: {user_text}\n"
                    "Return a JSON object with keys reply_text and tool_calls only."
                ),
            }
        )
        body = {
            "model": self.config.get("model", "glm-4.7-flash"),
            "messages": messages,
            "temperature": self.config.get("temperature", 0.1),
            "response_format": {"type": "json_object"},
        }
        req = request.Request(
            url=self.config.get("base_url", "https://open.bigmodel.cn/api/paas/v4/chat/completions"),
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.config.get("timeout", 20)) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise HttpServiceError("service_unavailable", str(exc), {"provider": "zhipuai"})

        try:
            content = payload["choices"][0]["message"]["content"]
            return json.loads(content)
        except Exception as exc:
            raise DecisionValidationError("llm_output_invalid", f"Failed to parse ZhipuAI JSON: {exc}", payload)

    def _call_deepseek(self, user_text: str, vision_context: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        api_key = self.config.get("api_key") or os.getenv(self.config.get("api_key_env", "DEEPSEEK_API_KEY"), "")
        if not api_key:
            raise HttpServiceError("service_unavailable", "DeepSeek API key is missing", {})

        messages = [
            {"role": "system", "content": f"{self.prompts['system_prompt']}\n\n{self.prompts['tool_prompt']}"},
            {"role": "system", "content": f"Vision context: {json.dumps(vision_context, ensure_ascii=False)}"},
        ]
        messages.extend(history)
        messages.append(
            {
                "role": "user",
                "content": (
                    f"User request: {user_text}\n"
                    "Return a JSON object with keys reply_text and tool_calls only."
                ),
            }
        )
        body = {
            "model": self.config.get("model", "deepseek-chat"),
            "messages": messages,
            "temperature": self.config.get("temperature", 0.1),
            "response_format": {"type": "json_object"},
        }
        req = request.Request(
            url=self.config.get("base_url", "https://api.deepseek.com/chat/completions"),
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.config.get("timeout", 20)) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise HttpServiceError("service_unavailable", str(exc), {"provider": "deepseek"})

        try:
            content = payload["choices"][0]["message"]["content"]
            return json.loads(content)
        except Exception as exc:
            raise DecisionValidationError("llm_output_invalid", f"Failed to parse DeepSeek JSON: {exc}", payload)

    def _mock_decide(self, user_text: str) -> DecisionResult:
        text = user_text.strip()
        if any(token in text for token in ["停止跟踪", "停止追踪", "别跟", "别追"]):
            return DecisionResult("我停止跟踪。", [ToolCall("robot.stop_tracking", {})])
        if any(token in text for token in ["跟踪", "追踪", "盯着", "看住"]):
            target = self._extract_tracking_target(text)
            if target:
                return DecisionResult(f"我开始跟踪{target}。", [ToolCall("robot.track_target", {"target": target})])
            return DecisionResult("我还不能确定你要跟踪哪个目标。", [])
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
        if any(token in text for token in ["停止跟踪", "停止追踪", "别跟", "别追"]):
            return DecisionResult("我停止跟踪。", [ToolCall("robot.stop_tracking", {})])
        if any(token in text for token in ["跟踪", "追踪", "盯着", "看住"]):
            target = self._extract_tracking_target(text)
            if target:
                return DecisionResult(f"我开始跟踪{target}。", [ToolCall("robot.track_target", {"target": target})])
            return DecisionResult("我还不能确定你要跟踪哪个目标。", [])
        if self._is_visual_question(text):
            return DecisionResult("我看一下。", [ToolCall("vision.ask_vlm", {"prompt": text})])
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
    def _extract_tracking_target(text: str) -> str | None:
        patterns = [
            r"(?:跟踪|追踪|盯着|看住)(?:那个|這個|这个)?(.+)",
            r"(?:把)?(.+?)(?:跟踪|追踪|盯着|看住)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                target = match.group(1).strip(" ，。!?？")
                if target:
                    return target
        return None

    def _validate_or_local_fallback(self, user_text: str, raw: dict[str, Any]) -> DecisionResult:
        try:
            return self._with_local_intent_fallback(user_text, self._validate_decision(raw))
        except DecisionValidationError:
            local_decision = self._local_intent_decision(user_text, str(raw.get("reply_text", "")) if isinstance(raw, dict) else "")
            if local_decision is not None:
                return local_decision
            raise

    def _with_local_intent_fallback(self, user_text: str, decision: DecisionResult) -> DecisionResult:
        if decision.tool_calls:
            return decision
        return self._local_intent_decision(user_text, decision.reply_text) or decision

    def _local_intent_decision(self, user_text: str, reply_text: str = "") -> DecisionResult | None:
        text = user_text.strip()
        if any(token in text for token in ["停止跟踪", "停止追踪", "别跟", "别追"]):
            return DecisionResult(reply_text or "我停止跟踪。", [ToolCall("robot.stop_tracking", {})])
        if any(token in text for token in ["跟踪", "追踪", "盯着", "看住"]):
            target = self._extract_tracking_target(text)
            if target:
                return DecisionResult(reply_text or f"我开始跟踪{target}。", [ToolCall("robot.track_target", {"target": target})])
        if any(token in text for token in ["回到初始", "回原位", "home"]):
            return DecisionResult(reply_text or "我现在回到初始位置。", [ToolCall("mechanical.home", {})])
        if any(token in text for token in ["停止", "急停", "stop"]):
            return DecisionResult(reply_text or "我已尝试停止当前机械动作。", [ToolCall("mechanical.stop", {})])
        look_map = {
            "左": ("mechanical.look_left", "我先看向左边。"),
            "右": ("mechanical.look_right", "我先看向右边。"),
            "前": ("mechanical.look_front", "我先看向前方。"),
            "上": ("mechanical.look_up", "我先看向上方。"),
            "下": ("mechanical.look_down", "我先看向下方。"),
        }
        if any(token in text for token in ["看", "看看", "转向", "朝", "向"]):
            for token, (tool_name, default_reply) in look_map.items():
                if token in text:
                    return DecisionResult(reply_text or default_reply, [ToolCall(tool_name, {})])
        if any(token in text for token in ["碰", "触", "touch"]):
            target = self._extract_target(text)
            if target:
                return DecisionResult(reply_text or f"我去碰一下{target}。", [ToolCall("robot.touch_target", {"target": target})])
        if self._is_visual_question(text):
            return DecisionResult(reply_text or "我看一下。", [ToolCall("vision.ask_vlm", {"prompt": text})])
        return None

    @staticmethod
    def _is_visual_question(text: str) -> bool:
        visual_tokens = ["画面", "看到", "看见", "摄像头", "镜头", "桌上", "桌面", "电脑", "屏幕", "我在", "这是什么", "有什么"]
        question_tokens = ["什么", "哪里", "哪个", "几", "怎么", "做什么", "有啥", "吗", "?"]
        return any(token in text for token in visual_tokens) and any(token in text for token in question_tokens)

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
            item = LLMDecider._normalize_tool_call_item(item)
            if not isinstance(item, dict):
                raise DecisionValidationError("llm_output_invalid", "Each tool call must be an object", raw)
            name = item.get("name")
            if name not in SUPPORTED_TOOLS:
                raise DecisionValidationError("tool_not_supported", f"Unsupported tool: {name}", raw)
            arguments = item.get("arguments", {})
            if name in MECHANICAL_TOOLS and not isinstance(arguments, dict):
                arguments = {}
            if not isinstance(arguments, dict):
                raise DecisionValidationError("llm_output_invalid", f"Arguments for {name} must be an object", raw)
            if name in {"robot.touch_target", "robot.track_target"} and not isinstance(arguments.get("target"), str):
                raise DecisionValidationError("llm_output_invalid", f"{name} requires a string target", raw)
            if name == "vision.ask_vlm" and not isinstance(arguments.get("prompt"), str):
                raise DecisionValidationError("llm_output_invalid", f"{name} requires a string prompt", raw)
            parsed_calls.append(ToolCall(name=name, arguments=arguments))
        return DecisionResult(reply_text=reply_text.strip(), tool_calls=parsed_calls)

    @staticmethod
    def _normalize_tool_call_item(item: Any) -> Any:
        if isinstance(item, str):
            return {"name": item.strip(), "arguments": {}}
        if not isinstance(item, dict):
            return item
        if "name" in item:
            return item
        for key in ("tool", "tool_name", "function", "cmd", "command"):
            value = item.get(key)
            if isinstance(value, str):
                normalized = dict(item)
                normalized["name"] = value.strip()
                normalized.setdefault("arguments", item.get("args", item.get("params", {})))
                return normalized
        return item
