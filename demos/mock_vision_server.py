from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

TARGETS = {
    "杯子": {"type": "camera_point", "position": [0.12, -0.03, 0.40]},
    "苹果": {"type": "camera_point", "position": [0.18, 0.05, 0.35]},
    "人": {"type": "camera_point", "position": [0.30, 0.00, 0.90]},
}


def success_response(request_id: str, message: str, data: dict) -> dict:
    return {"request_id": request_id, "status": "success", "message": message, "data": data}


def failed_response(request_id: str, code: str, message: str, details: dict | None = None) -> dict:
    return {
        "request_id": request_id,
        "status": "failed",
        "message": message,
        "data": {},
        "error": {"code": code, "message": message, "details": details or {}},
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/context":
            self._write_json(HTTPStatus.NOT_FOUND, failed_response("unknown", "invalid_request", "unknown path"))
            return
        query = parse_qs(parsed.query)
        request_id = (query.get("request_id") or [self.headers.get("X-Request-ID", "unknown")])[0]
        payload = success_response(
            request_id,
            "context returned",
            {
                "scene_summary": "桌上有一个杯子和一个苹果",
                "detections": [
                    {"label": "cup", "score": 0.93},
                    {"label": "apple", "score": 0.89},
                ],
                "person": {"present": True, "face_bbox": [100, 80, 120, 120]},
            },
        )
        self._write_json(HTTPStatus.OK, payload)

    def do_POST(self) -> None:
        if self.path != "/landmark/locate":
            self._write_json(HTTPStatus.NOT_FOUND, failed_response("unknown", "invalid_request", "unknown path"))
            return
        payload = self._read_json()
        request_id = payload.get("request_id", "unknown")
        target = payload.get("target")
        if not isinstance(target, str) or not target:
            self._write_json(HTTPStatus.BAD_REQUEST, failed_response(request_id, "invalid_request", "target is required"))
            return
        if target not in TARGETS:
            self._write_json(HTTPStatus.NOT_FOUND, failed_response(request_id, "target_not_found", f"target {target} not found"))
            return
        self._write_json(
            HTTPStatus.OK,
            success_response(request_id, "landmark located", {"target": target, "landmark": TARGETS[target]}),
        )

    def log_message(self, format: str, *args) -> None:
        return

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length else "{}"
        return json.loads(body)

    def _write_json(self, status: HTTPStatus, payload: dict) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 18081), Handler)
    print("mock vision server listening on http://127.0.0.1:18081")
    server.serve_forever()
