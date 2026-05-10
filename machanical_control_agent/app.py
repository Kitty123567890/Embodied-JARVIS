from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from machanical_control_agent.control_agent import ControlAgent, failed_response
from machanical_control_agent.robot_driver import load_config


def build_handler(agent: ControlAgent) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/commands":
                self._write_json(HTTPStatus.NOT_FOUND, failed_response("unknown", "invalid_request", "unknown path"))
                return
            try:
                payload = self._read_json()
            except Exception as exc:
                self._write_json(
                    HTTPStatus.BAD_REQUEST,
                    failed_response("unknown", "invalid_json", f"invalid JSON body: {exc}"),
                )
                return
            response = agent.handle(payload)
            http_status = HTTPStatus.OK if response.get("status") in {"success", "running", "stopped"} else HTTPStatus.BAD_REQUEST
            self._write_json(http_status, response)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8") if length else "{}"
            payload = json.loads(body)
            if not isinstance(payload, dict):
                raise ValueError("body must be a JSON object")
            return payload

        def _write_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Embodied-JARVIS mechanical control agent")
    parser.add_argument("--host", default=None, help="HTTP bind host")
    parser.add_argument("--port", type=int, default=None, help="HTTP bind port")
    args = parser.parse_args()

    config = load_config()
    host = args.host or str(config.get("host", "127.0.0.1"))
    port = args.port or int(config.get("port", 18082))
    agent = ControlAgent(config=config)
    server = ThreadingHTTPServer((host, port), build_handler(agent))
    print(f"mechanical control agent listening on http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()

