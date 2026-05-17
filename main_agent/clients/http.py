from __future__ import annotations

import json
import socket
from typing import Any
from urllib import error, parse, request

from main_agent.errors import HttpServiceError


class JsonHttpClient:
    def __init__(self, base_url: str, timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def get(self, path: str, query: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        if query:
            url = f"{url}?{parse.urlencode(query)}"
        req = request.Request(url=url, headers=headers or {}, method="GET")
        return self._send(req)

    def post(self, path: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
        req_headers = {"Content-Type": "application/json"}
        if headers:
            req_headers.update(headers)
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(url=f"{self.base_url}{path}", data=body, headers=req_headers, method="POST")
        return self._send(req)

    def _send(self, req: request.Request) -> dict[str, Any]:
        try:
            with request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8")
            try:
                payload = json.loads(body) if body else {}
            except json.JSONDecodeError:
                raise HttpServiceError(
                    "http_error",
                    f"HTTP {exc.code} from {req.full_url}",
                    {"url": req.full_url, "status": exc.code, "body": body},
                )
            error_payload = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(error_payload, dict):
                raise HttpServiceError(
                    str(error_payload.get("code") or "http_error"),
                    str(error_payload.get("message") or payload.get("message") or f"HTTP {exc.code} from {req.full_url}"),
                    payload,
                )
            raise HttpServiceError("http_error", f"HTTP {exc.code} from {req.full_url}", payload)
        except error.URLError as exc:
            raise HttpServiceError("service_unavailable", str(exc.reason), {"url": req.full_url})
        except (TimeoutError, socket.timeout) as exc:
            raise HttpServiceError("service_timeout", f"request timed out: {req.full_url}", {"url": req.full_url, "timeout": self.timeout}) from exc
        except json.JSONDecodeError as exc:
            raise HttpServiceError("invalid_response", str(exc), {"url": req.full_url})
