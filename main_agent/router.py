from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any

from main_agent.errors import AppError, DecisionValidationError, HttpServiceError
from main_agent.llm_decider import LLMDecider
from main_agent.session import SessionState
from main_agent.tool_executor import ToolExecutor
from speech_agent.asr import ASRService
from speech_agent.tts import TTSService
from speech_agent.wakeup import WakeupService

logger = logging.getLogger(__name__)


class RouterState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    EXECUTING = "EXECUTING"
    RESPONDING = "RESPONDING"


@dataclass(slots=True)
class RouterDependencies:
    wakeup_service: WakeupService
    asr_service: ASRService
    tts_service: TTSService
    llm_decider: LLMDecider
    tool_executor: ToolExecutor
    session: SessionState
    vision_client: Any


class MainRouter:
    def __init__(self, deps: RouterDependencies):
        self.deps = deps
        self.state = RouterState.IDLE

    def run_forever(self) -> None:
        while True:
            self._set_state(RouterState.IDLE)
            self.deps.wakeup_service.wait_for_wakeup()
            self._set_state(RouterState.LISTENING)
            speech_input = self.deps.asr_service.listen_once()
            print(f"[ASR] {speech_input.text}")
            if not speech_input.text:
                self.deps.tts_service.speak("我没有听清。", speech_input.trace_id)
                continue
            try:
                response_text = self._handle_user_input(speech_input.trace_id, speech_input.text)
            except KeyboardInterrupt:
                raise
            except AppError as exc:
                logger.warning("Application error: %s", exc)
                response_text = self._app_error_reply(exc)
            except Exception as exc:  # pragma: no cover - safety net
                logger.exception("Unexpected failure")
                response_text = f"系统内部错误：{exc}"
            self._set_state(RouterState.RESPONDING)
            self.deps.tts_service.speak(response_text, speech_input.trace_id)

    def _handle_user_input(self, request_id: str, user_text: str) -> str:
        self._set_state(RouterState.THINKING)
        vision_context = self.deps.vision_client.get_context(request_id)
        decision = self.deps.llm_decider.decide(user_text, vision_context, self.deps.session.recent_history())
        self.deps.session.append("user", user_text)

        reply_text = decision.reply_text
        if decision.tool_calls:
            self._set_state(RouterState.EXECUTING)
            summary = self.deps.tool_executor.execute(request_id, decision.tool_calls)
            if summary.appended_reply:
                reply_text = f"{reply_text} {summary.appended_reply}".strip()
        self.deps.session.append("assistant", reply_text)
        return reply_text

    def _set_state(self, state: RouterState) -> None:
        if self.state != state:
            logger.info("State: %s -> %s", self.state, state)
            self.state = state

    @staticmethod
    def _app_error_reply(exc: AppError) -> str:
        code = exc.payload.code
        if code == "service_timeout":
            return "执行失败：服务响应超时，请检查视觉服务、网络或稍后重试。"
        if code == "service_unavailable":
            return "执行失败：相关服务不可用，请检查各个 agent 是否已经启动。"
        return f"执行失败：{exc.payload.message}"
