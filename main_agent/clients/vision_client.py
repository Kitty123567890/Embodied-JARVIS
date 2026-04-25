from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .http import JsonHttpClient
from main_agent.errors import HttpServiceError


@dataclass(slots=True)
class VisionClient:
    http: JsonHttpClient

    def get_context(self, request_id: str) -> dict[str, Any]:
        payload = self.http.get("/context", query={"request_id": request_id}, headers={"X-Request-ID": request_id})
        self._ensure_success(payload)
        return payload["data"]

    def locate_landmark(self, request_id: str, target: str) -> dict[str, Any]:
        payload = self.http.post("/landmark/locate", {"request_id": request_id, "target": target})
        self._ensure_success(payload)
        return payload["data"]

    @staticmethod
    def _ensure_success(payload: dict[str, Any]) -> None:
        if payload.get("status") != "success":
            error_payload = payload.get("error") or {}
            raise HttpServiceError(
                error_payload.get("code", "service_failed"),
                payload.get("message", "vision request failed"),
                payload,
            )
