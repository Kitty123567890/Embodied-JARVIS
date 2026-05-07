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
SESSIONS: dict[str, list[dict]] = {}
COUNTER = 0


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
                "scene_summary": "桌上有一个杯子和一个苹果，前方有一位用户。",
                "detections": [
                    {"label": "cup", "score": 0.93, "bbox": [50, 60, 140, 180]},
                    {"label": "apple", "score": 0.89, "bbox": [160, 80, 220, 150]},
                    {"label": "person", "score": 0.99, "bbox": [260, 40, 420, 420]},
                ],
                "person": {"present": True, "face_bbox": [300, 80, 370, 160]},
                "behavior": {"label": "standing", "score": 0.88},
                "frame_size": [640, 480],
            },
        )
        self._write_json(HTTPStatus.OK, payload)

    def do_POST(self) -> None:
        global COUNTER
        payload = self._read_json()
        request_id = payload.get("request_id", "unknown")
        if self.path == "/scan/start":
            COUNTER += 1
            scan_session_id = f"scan_{COUNTER:03d}"
            SESSIONS[scan_session_id] = []
            self._write_json(HTTPStatus.OK, success_response(request_id, "scan session started", {"scan_session_id": scan_session_id}))
            return
        if self.path == "/scan/capture":
            scan_session_id = payload.get("scan_session_id")
            if scan_session_id not in SESSIONS:
                self._write_json(HTTPStatus.NOT_FOUND, failed_response(request_id, "scan_session_not_found", "scan session not found"))
                return
            frame_index = len(SESSIONS[scan_session_id])
            SESSIONS[scan_session_id].append(payload)
            self._write_json(HTTPStatus.OK, success_response(request_id, "scan frame captured", {"scan_session_id": scan_session_id, "frame_index": frame_index}))
            return
        if self.path == "/scan/finalize":
            scan_session_id = payload.get("scan_session_id")
            if scan_session_id not in SESSIONS:
                self._write_json(HTTPStatus.NOT_FOUND, failed_response(request_id, "scan_session_not_found", "scan session not found"))
                return
            self._write_json(HTTPStatus.OK, success_response(request_id, "scan session finalized", {"scan_session_id": scan_session_id, "frame_count": len(SESSIONS[scan_session_id])}))
            return
        if self.path == "/landmark/locate":
            scan_session_id = payload.get("scan_session_id")
            target = payload.get("target")
            if scan_session_id not in SESSIONS:
                self._write_json(HTTPStatus.NOT_FOUND, failed_response(request_id, "scan_session_not_found", "scan session not found"))
                return
            if len(SESSIONS[scan_session_id]) < 4:
                self._write_json(HTTPStatus.BAD_REQUEST, failed_response(request_id, "scan_session_incomplete", "scan session incomplete"))
                return
            if target not in TARGETS:
                self._write_json(HTTPStatus.NOT_FOUND, failed_response(request_id, "target_not_found", f"target {target} not found"))
                return
            self._write_json(HTTPStatus.OK, success_response(request_id, "landmark located", {"target": target, "landmark": TARGETS[target], "debug": {"source_frame": "frame_0003.png", "score": 0.81}}))
            return
        self._write_json(HTTPStatus.NOT_FOUND, failed_response(request_id, "invalid_request", "unknown path"))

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
