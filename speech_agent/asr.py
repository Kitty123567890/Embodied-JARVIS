from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from .contracts import SpeechInput

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ASRConfig:
    mode: str = "stdin"
    prompt: str = "You"
    funasr_model_dir: str | None = None


class ASRService:
    """ASR facade.

    The default `stdin` mode keeps local development unblocked.
    A microphone/FunASR backend can be added later without changing main-agent code.
    """

    def __init__(self, config: ASRConfig):
        self.config = config

    def listen_once(self) -> SpeechInput:
        if self.config.mode != "stdin":
            logger.warning("Unsupported ASR mode '%s', falling back to stdin", self.config.mode)
        text = input(f"[{self.config.prompt}] ").strip()
        return SpeechInput(trace_id=uuid.uuid4().hex, text=text)
