from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ConversationTurn:
    role: str
    content: str


@dataclass(slots=True)
class SessionState:
    history: list[ConversationTurn] = field(default_factory=list)

    def new_request_id(self) -> str:
        return uuid.uuid4().hex

    def append(self, role: str, content: str) -> None:
        self.history.append(ConversationTurn(role=role, content=content))

    def recent_history(self, limit: int = 8) -> list[dict[str, Any]]:
        return [{"role": turn.role, "content": turn.content} for turn in self.history[-limit:]]
