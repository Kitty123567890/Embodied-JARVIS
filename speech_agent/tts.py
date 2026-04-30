from __future__ import annotations

import logging
from dataclasses import dataclass

from .contracts import TTSResult

logger = logging.getLogger(__name__)

try:
    import pyttsx3  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    pyttsx3 = None


@dataclass(slots=True)
class TTSConfig:
    enabled: bool = True
    backend: str = "pyttsx3"
    rate: int = 180
    volume: float = 1.0
    voice_name: str | None = None


class TTSService:
    def __init__(self, config: TTSConfig):
        self.config = config
        self._engine = None
        if not config.enabled:
            logger.info("TTS is disabled")
            return
        if config.backend != "pyttsx3":
            logger.warning("Unsupported TTS backend '%s', falling back to pyttsx3", config.backend)
        if pyttsx3 is None:
            logger.warning("pyttsx3 is not available; TTS will log text only")
            return
        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", config.rate)
        self._engine.setProperty("volume", config.volume)
        if config.voice_name:
            self._set_voice(config.voice_name)

    def _set_voice(self, voice_name: str) -> None:
        if self._engine is None:
            return
        normalized = voice_name.lower()
        for voice in self._engine.getProperty("voices"):
            haystacks = [getattr(voice, "name", ""), getattr(voice, "id", "")]
            if any(normalized in str(item).lower() for item in haystacks):
                self._engine.setProperty("voice", voice.id)
                logger.info("Selected TTS voice: %s", voice.id)
                return
        logger.warning("Requested TTS voice '%s' not found; using system default", voice_name)

    def speak(self, text: str, trace_id: str) -> TTSResult:
        if not text:
            return TTSResult(trace_id=trace_id, ok=True, message="empty text")
        print(f"[TTS] {text}")
        if self._engine is None:
            return TTSResult(trace_id=trace_id, ok=True, message="logged only")
        try:
            self._engine.say(text)
            self._engine.runAndWait()
            return TTSResult(trace_id=trace_id, ok=True, message="spoken")
        except Exception as exc:  # pragma: no cover - runtime dependency
            logger.exception("TTS failed")
            return TTSResult(trace_id=trace_id, ok=False, message=str(exc))

    def stop(self) -> None:
        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                logger.exception("Failed to stop TTS engine")
