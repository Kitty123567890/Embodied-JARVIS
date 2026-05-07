from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .http import JsonHttpClient
from main_agent.errors import HttpServiceError


@dataclass(slots=True)
class MechanicalClient:
    http: JsonHttpClient

    def command(self, request_id: str, cmd: str, params: dict[str, Any]) -> dict[str, Any]:
        payload = self.http.post("/commands", {"request_id": request_id, "cmd": cmd, "params": params})
        if payload.get("status") not in {"success", "running"}:
            error_payload = payload.get("error") or {}
            raise HttpServiceError(
                error_payload.get("code", "mechanical_execution_failed"),
                payload.get("message", f"mechanical command '{cmd}' failed"),
                payload,
            )
        return payload

    def get_status(self, request_id: str) -> dict[str, Any]:
        payload = self.command(request_id, "get_status", {})
        return payload.get("data", {})
