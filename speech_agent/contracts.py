from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class SpeechInput:
    trace_id: str
    text: str
    source: str = "asr"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TTSResult:
    trace_id: str
    ok: bool
    stopped: bool = False
    message: str = ""
