from __future__ import annotations

import logging
import math
import os
import tempfile
import time
import uuid
from collections import deque
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from .contracts import SpeechInput

logger = logging.getLogger(__name__)

try:
    import sounddevice as sd  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    sd = None

try:
    from funasr import AutoModel  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    AutoModel = None


@dataclass(slots=True)
class ASRConfig:
    mode: str = "stdin"
    prompt: str = "You"
    model_dir: str | None = None
    sample_rate: int = 16000
    block_duration_sec: float = 0.2
    silence_threshold: float = 0.012
    silence_duration_sec: float = 0.8
    min_speech_sec: float = 0.4
    max_record_sec: float = 10.0
    pre_speech_buffer_sec: float = 0.6
    input_device: int | None = None
    device: str = "cpu"


class ASRService:
    """Single-utterance ASR service.

    Supported modes:
    - `stdin`: development fallback
    - `funasr_mic`: record from microphone until silence, then transcribe with FunASR
    """

    def __init__(self, config: ASRConfig):
        self.config = config
        self._model = None
        if self.config.mode == "funasr_mic":
            self._model = self._load_model()

    def listen_once(self) -> SpeechInput:
        if self.config.mode == "stdin":
            text = input(f"[{self.config.prompt}] ").strip()
            return SpeechInput(trace_id=uuid.uuid4().hex, text=text)
        if self.config.mode == "funasr_mic":
            return self._listen_once_funasr()
        logger.warning("Unsupported ASR mode '%s', falling back to stdin", self.config.mode)
        text = input(f"[{self.config.prompt}] ").strip()
        return SpeechInput(trace_id=uuid.uuid4().hex, text=text)

    def _load_model(self):
        if AutoModel is None:
            raise RuntimeError("FunASR is not installed. Please install dependencies from requirements.txt")
        model_dir = self.config.model_dir
        if not model_dir:
            raise RuntimeError("ASR model_dir is required for funasr_mic mode")
        if not os.path.isdir(model_dir):
            raise RuntimeError(f"ASR model directory not found: {model_dir}")
        logger.info("Loading FunASR model from %s", model_dir)
        return AutoModel(model=model_dir, trust_remote_code=True, disable_update=True, device=self.config.device)

    def _listen_once_funasr(self) -> SpeechInput:
        if sd is None:
            raise RuntimeError("sounddevice is not installed. Please install dependencies from requirements.txt")
        if self._model is None:
            raise RuntimeError("FunASR model is not initialized")

        sample_rate = self.config.sample_rate
        block_size = max(1, int(sample_rate * self.config.block_duration_sec))
        max_blocks = max(1, math.ceil(self.config.max_record_sec / self.config.block_duration_sec))
        silence_blocks = max(1, math.ceil(self.config.silence_duration_sec / self.config.block_duration_sec))
        min_speech_blocks = max(1, math.ceil(self.config.min_speech_sec / self.config.block_duration_sec))
        pre_buffer_blocks = max(1, math.ceil(self.config.pre_speech_buffer_sec / self.config.block_duration_sec))

        pre_buffer: deque[np.ndarray] = deque(maxlen=pre_buffer_blocks)
        speech_frames: list[np.ndarray] = []
        started = False
        trailing_silence = 0
        speech_block_count = 0
        trace_id = uuid.uuid4().hex

        logger.info("Listening from microphone for a single utterance")
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=block_size,
            device=self.config.input_device,
        ) as stream:
            for _ in range(max_blocks):
                frames, _overflow = stream.read(block_size)
                chunk = np.asarray(frames, dtype=np.float32).reshape(-1)
                energy = float(np.sqrt(np.mean(np.square(chunk)))) if chunk.size else 0.0
                is_speech = energy >= self.config.silence_threshold

                if not started:
                    pre_buffer.append(chunk)
                    if is_speech:
                        started = True
                        speech_frames.extend(pre_buffer)
                        speech_block_count += len(pre_buffer)
                        trailing_silence = 0
                    continue

                speech_frames.append(chunk)
                speech_block_count += 1
                if is_speech:
                    trailing_silence = 0
                else:
                    trailing_silence += 1

                if speech_block_count >= min_speech_blocks and trailing_silence >= silence_blocks:
                    break

        if not speech_frames:
            logger.info("No speech detected during ASR capture")
            return SpeechInput(trace_id=trace_id, text="", metadata={"duration_ms": 0, "mode": self.config.mode})

        audio = np.concatenate(speech_frames).astype(np.float32)
        text = self._transcribe(audio)
        duration_ms = int(len(audio) / sample_rate * 1000)
        return SpeechInput(
            trace_id=trace_id,
            text=text,
            metadata={
                "duration_ms": duration_ms,
                "sample_rate": sample_rate,
                "mode": self.config.mode,
            },
        )

    def _transcribe(self, audio: np.ndarray) -> str:
        wav_path = None
        try:
            fd, wav_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            sf.write(wav_path, audio, self.config.sample_rate, subtype="PCM_16")
            result = self._model.generate(input=[wav_path])
            if isinstance(result, dict):
                return str(result.get("text", "")).strip()
            if isinstance(result, list) and result:
                first = result[0]
                if isinstance(first, dict):
                    return str(first.get("text", "")).strip()
                return " ".join(str(item) for item in result).strip()
            return str(result).strip()
        finally:
            if wav_path and os.path.exists(wav_path):
                try:
                    os.remove(wav_path)
                except OSError:
                    pass
