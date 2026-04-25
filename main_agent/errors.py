from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ErrorPayload:
    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


class AppError(Exception):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.payload = ErrorPayload(code=code, message=message, details=details or {})


class HttpServiceError(AppError):
    pass


class DecisionValidationError(AppError):
    pass
