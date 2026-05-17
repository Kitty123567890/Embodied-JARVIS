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

    def scan_start(self, request_id: str) -> dict[str, Any]:
        payload = self.http.post("/scan/start", {"request_id": request_id})
        self._ensure_success(payload)
        return payload["data"]

    def scan_capture(self, request_id: str, scan_session_id: str, pose_label: str, robot_state: dict[str, Any]) -> dict[str, Any]:
        payload = self.http.post(
            "/scan/capture",
            {
                "request_id": request_id,
                "scan_session_id": scan_session_id,
                "pose_label": pose_label,
                "robot_state": robot_state,
            },
        )
        self._ensure_success(payload)
        return payload["data"]

    def scan_finalize(self, request_id: str, scan_session_id: str) -> dict[str, Any]:
        payload = self.http.post("/scan/finalize", {"request_id": request_id, "scan_session_id": scan_session_id})
        self._ensure_success(payload)
        return payload["data"]

    def locate_landmark(self, request_id: str, target: str, scan_session_id: str) -> dict[str, Any]:
        payload = self.http.post("/landmark/locate", {"request_id": request_id, "target": target, "scan_session_id": scan_session_id})
        self._ensure_success(payload)
        return payload["data"]

    def observe_target(self, request_id: str, target: str, include_image: bool = False) -> dict[str, Any]:
        payload = self.http.post("/track/observe", {"request_id": request_id, "target": target, "include_image": include_image})
        self._ensure_success(payload)
        return payload["data"]

    def ask_vlm(self, request_id: str, prompt: str, capture_count: int = 1, capture_interval_sec: float = 0.0) -> dict[str, Any]:
        payload = self.http.post(
            "/vlm/ask",
            {
                "request_id": request_id,
                "prompt": prompt,
                "capture_count": capture_count,
                "capture_interval_sec": capture_interval_sec,
            },
        )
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
