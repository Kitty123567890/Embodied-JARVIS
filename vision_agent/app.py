from __future__ import annotations

import argparse
import json
import logging
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from vision_agent.config import load_config
from vision_agent.service import VisionAgentService

logger = logging.getLogger(__name__)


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


def make_handler(service: VisionAgentService):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            request_id = (parse_qs(parsed.query).get("request_id") or [self.headers.get("X-Request-ID", "unknown")])[0]
            try:
                if parsed.path != "/context":
                    self._write_json(HTTPStatus.NOT_FOUND, failed_response(request_id, "invalid_request", "unknown path"))
                    return
                payload = service.get_context()
                self._write_json(HTTPStatus.OK, success_response(request_id, "context returned", payload))
            except RuntimeError as exc:
                traceback.print_exc()
                message = str(exc)
                code = "camera_unavailable" if "camera" in message.lower() else "context_unavailable"
                self._write_json(HTTPStatus.INTERNAL_SERVER_ERROR, failed_response(request_id, code, message))
            except Exception as exc:
                traceback.print_exc()
                self._write_json(HTTPStatus.INTERNAL_SERVER_ERROR, failed_response(request_id, "context_unavailable", str(exc)))

        def do_POST(self) -> None:
            try:
                payload = self._read_json()
            except Exception as exc:
                self._write_json(HTTPStatus.BAD_REQUEST, failed_response("unknown", "invalid_json", f"invalid JSON body: {exc}"))
                return
            request_id = payload.get("request_id", "unknown")
            try:
                if self.path == "/scan/start":
                    data = service.scan_start()
                    self._write_json(HTTPStatus.OK, success_response(request_id, "scan session started", data))
                    return
                if self.path == "/scan/capture":
                    data = service.scan_capture(payload["scan_session_id"], payload["pose_label"], payload.get("robot_state", {}))
                    self._write_json(HTTPStatus.OK, success_response(request_id, "scan frame captured", data))
                    return
                if self.path == "/scan/finalize":
                    data = service.scan_finalize(payload["scan_session_id"])
                    self._write_json(HTTPStatus.OK, success_response(request_id, "scan session finalized", data))
                    return
                if self.path == "/landmark/locate":
                    data = service.locate_landmark(payload["target"], payload["scan_session_id"])
                    self._write_json(HTTPStatus.OK, success_response(request_id, "landmark located", data))
                    return
                if self.path == "/track/observe":
                    data = service.observe_target(payload["target"], bool(payload.get("include_image", False)))
                    self._write_json(HTTPStatus.OK, success_response(request_id, "target observed", data))
                    return
                if self.path == "/vlm/ask":
                    data = service.ask_vlm(
                        payload["prompt"],
                        int(payload.get("capture_count", 1)),
                        float(payload.get("capture_interval_sec", 0.0)),
                    )
                    self._write_json(HTTPStatus.OK, success_response(request_id, "vlm answer returned", data))
                    return
                self._write_json(HTTPStatus.NOT_FOUND, failed_response(request_id, "invalid_request", "unknown path"))
            except KeyError as exc:
                missing_key = str(exc).strip("'")
                if missing_key == "scan_session_not_found":
                    self._write_json(HTTPStatus.NOT_FOUND, failed_response(request_id, "scan_session_not_found", "scan session not found"))
                    return
                if missing_key in {"scan_session_id", "pose_label", "target", "prompt"}:
                    self._write_json(
                        HTTPStatus.BAD_REQUEST,
                        failed_response(request_id, "invalid_request", f"missing required field: {missing_key}", {"missing_field": missing_key}),
                    )
                    return
                self._write_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    failed_response(request_id, "landmark_inference_failed", f"missing internal field: {missing_key}", {"missing_field": missing_key}),
                )
            except LookupError as exc:
                code = str(getattr(exc, "code", str(exc)))
                message = str(getattr(exc, "message", code.replace("_", " ")))
                details = getattr(exc, "details", None)
                self._write_json(HTTPStatus.NOT_FOUND, failed_response(request_id, code, message, details))
            except ValueError as exc:
                code = str(exc)
                self._write_json(HTTPStatus.BAD_REQUEST, failed_response(request_id, code, code.replace("_", " ")))
            except Exception as exc:
                traceback.print_exc()
                self._write_json(HTTPStatus.INTERNAL_SERVER_ERROR, failed_response(request_id, "landmark_inference_failed", str(exc)))

        def log_message(self, format: str, *args) -> None:
            return

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8") if length else "{}"
            payload = json.loads(body)
            if not isinstance(payload, dict):
                raise ValueError("body must be a JSON object")
            return payload

        def _write_json(self, status: HTTPStatus, payload: dict) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                logger.warning("client disconnected before response was sent: path=%s status=%s", self.path, status)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Embodied-JARVIS vision agent")
    parser.add_argument("--config", default="config/vision.example.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    service = VisionAgentService(config)
    handler = make_handler(service)
    server = ThreadingHTTPServer((config.server.host, config.server.port), handler)
    print(f"vision agent listening on http://{config.server.host}:{config.server.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
