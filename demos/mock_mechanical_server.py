from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

POSES = {
    "home": [0, 20, 35, 0, 15, 0],
    "look_front": [0, 25, 35, 0, 10, 0],
    "look_front_up": [0, 15, 30, 0, 20, 0],
    "look_front_down": [0, 35, 40, 0, 0, 0],
    "look_left": [-20, 25, 35, 0, 10, 0],
    "look_left_up": [-20, 15, 30, 0, 20, 0],
    "look_left_down": [-20, 35, 40, 0, 0, 0],
    "look_right": [20, 25, 35, 0, 10, 0],
    "look_right_up": [20, 15, 30, 0, 20, 0],
    "look_right_down": [20, 35, 40, 0, 0, 0],
    "scan_view_front": [0, 25, 35, 0, 10, 0],
    "scan_view_minus_y": [-15, 25, 35, 0, 10, 0],
    "scan_view_plus_y": [15, 25, 35, 0, 10, 0],
    "look_up": [0, 15, 30, 0, 20, 0],
    "look_down": [0, 35, 40, 0, 0, 0],
}
STATE = {"robot_state": "idle", "joint_angles": POSES["home"]}
SUPPORTED_COMMANDS = {"get_status", "home", "stop", "move_to_landmark", *POSES.keys()}


def success_response(request_id: str, message: str, data: dict) -> dict:
    return {"request_id": request_id, "status": "success", "message": message, "data": data}


def failed_response(request_id: str, code: str, message: str, data: dict | None = None) -> dict:
    return {
        "request_id": request_id,
        "status": "failed",
        "message": message,
        "data": data or {},
        "error": {"code": code, "message": message, "details": {}},
    }


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path != "/commands":
            self._write_json(HTTPStatus.NOT_FOUND, failed_response("unknown", "invalid_request", "unknown path"))
            return
        payload = self._read_json()
        request_id = payload.get("request_id", "unknown")
        cmd = payload.get("cmd")
        params = payload.get("params", {})
        if cmd not in SUPPORTED_COMMANDS:
            self._write_json(HTTPStatus.BAD_REQUEST, failed_response(request_id, "tool_not_supported", f"unsupported cmd: {cmd}"))
            return
        if cmd == "get_status":
            self._write_json(HTTPStatus.OK, success_response(request_id, "status returned", dict(STATE)))
            return
        if cmd == "stop":
            STATE["robot_state"] = "stopped"
            self._write_json(HTTPStatus.OK, success_response(request_id, "stop completed", {}))
            return
        if cmd == "move_to_landmark":
            landmark = params.get("landmark")
            if not isinstance(landmark, dict):
                self._write_json(HTTPStatus.BAD_REQUEST, failed_response(request_id, "invalid_request", "landmark is required"))
                return
            STATE["robot_state"] = "idle"
            self._write_json(
                HTTPStatus.OK,
                success_response(
                    request_id,
                    "moved to landmark",
                    {
                        "point_base": [0.31, -0.08, 0.22],
                        "joint_angles": [5, 28, 42, 0, 12, 0],
                    },
                ),
            )
            return
        STATE["robot_state"] = "idle"
        STATE["joint_angles"] = POSES.get(cmd, STATE["joint_angles"])
        self._write_json(HTTPStatus.OK, success_response(request_id, f"{cmd} completed", {}))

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
    server = ThreadingHTTPServer(("127.0.0.1", 18082), Handler)
    print("mock mechanical server listening on http://127.0.0.1:18082")
    server.serve_forever()
