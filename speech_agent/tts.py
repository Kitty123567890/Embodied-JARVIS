from __future__ import annotations

import logging
import subprocess
import sys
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
    reinit_each_utterance: bool = False
    warmup_prefix: str = ""


class TTSService:
    def __init__(self, config: TTSConfig):
        self.config = config
        self._engine = None
        if not config.enabled:
            logger.info("TTS is disabled")
            return
        if config.backend == "pyttsx3_subprocess":
            return
        if config.backend != "pyttsx3":
            logger.warning("Unsupported TTS backend '%s', falling back to pyttsx3", config.backend)
        if pyttsx3 is None:
            logger.warning("pyttsx3 is not available; TTS will log text only")
            return
        self._engine = self._create_engine()

    def _create_engine(self):
        if pyttsx3 is None:
            return None
        engine = pyttsx3.init()
        engine.setProperty("rate", self.config.rate)
        engine.setProperty("volume", self.config.volume)
        if self.config.voice_name:
            self._set_voice(self.config.voice_name, engine)
        return engine

    def _set_voice(self, voice_name: str, engine=None) -> None:
        active_engine = self._engine if engine is None else engine
        if active_engine is None:
            return
        normalized = voice_name.lower()
        for voice in active_engine.getProperty("voices"):
            haystacks = [getattr(voice, "name", ""), getattr(voice, "id", "")]
            if any(normalized in str(item).lower() for item in haystacks):
                active_engine.setProperty("voice", voice.id)
                logger.info("Selected TTS voice: %s", voice.id)
                return
        logger.warning("Requested TTS voice '%s' not found; using system default", voice_name)

    def speak(self, text: str, trace_id: str) -> TTSResult:
        if not text:
            return TTSResult(trace_id=trace_id, ok=True, message="empty text")
        print(f"[TTS] {text}")
        if self.config.backend == "pyttsx3_subprocess":
            return self._speak_subprocess(text, trace_id)
        engine = self._create_engine() if self.config.reinit_each_utterance else self._engine
        if engine is None:
            return TTSResult(trace_id=trace_id, ok=True, message="logged only")
        try:
            spoken_text = f"{self.config.warmup_prefix}{text}" if self.config.warmup_prefix else text
            engine.say(spoken_text)
            engine.runAndWait()
            if self.config.reinit_each_utterance:
                try:
                    engine.stop()
                finally:
                    del engine
            return TTSResult(trace_id=trace_id, ok=True, message="spoken")
        except Exception as exc:  # pragma: no cover - runtime dependency
            logger.exception("TTS failed")
            self._engine = self._create_engine()
            return TTSResult(trace_id=trace_id, ok=False, message=str(exc))

    def _speak_subprocess(self, text: str, trace_id: str) -> TTSResult:
        spoken_text = f"{self.config.warmup_prefix}{text}" if self.config.warmup_prefix else text
        script = (
            "import sys, pyttsx3\n"
            "text, voice_name, rate, volume = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])\n"
            "engine = pyttsx3.init()\n"
            "engine.setProperty('rate', rate)\n"
            "engine.setProperty('volume', volume)\n"
            "if voice_name:\n"
            "    normalized = voice_name.lower()\n"
            "    for voice in engine.getProperty('voices'):\n"
            "        haystacks = [str(getattr(voice, 'name', '')), str(getattr(voice, 'id', ''))]\n"
            "        if any(normalized in item.lower() for item in haystacks):\n"
            "            engine.setProperty('voice', voice.id)\n"
            "            break\n"
            "engine.say(text)\n"
            "engine.runAndWait()\n"
            "engine.stop()\n"
        )
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    script,
                    spoken_text,
                    self.config.voice_name or "",
                    str(int(self.config.rate)),
                    str(float(self.config.volume)),
                ],
                check=True,
            )
            return TTSResult(trace_id=trace_id, ok=True, message="spoken")
        except Exception as exc:  # pragma: no cover - runtime dependency
            logger.exception("TTS subprocess failed")
            return TTSResult(trace_id=trace_id, ok=False, message=str(exc))

    def stop(self) -> None:
        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                logger.exception("Failed to stop TTS engine")
