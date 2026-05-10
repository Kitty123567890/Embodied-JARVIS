from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from main_agent.clients.http import JsonHttpClient
from main_agent.errors import HttpServiceError


class JsonHttpClientTests(unittest.TestCase):
    def test_http_error_preserves_service_error_code(self):
        payload = {
            "status": "failed",
            "message": "target not found",
            "error": {"code": "target_not_found", "message": "target not found", "details": {"target": "杯子"}},
        }
        exc = HTTPError(
            url="http://127.0.0.1:18081/landmark/locate",
            code=404,
            msg="Not Found",
            hdrs={},
            fp=io.BytesIO(json.dumps(payload).encode("utf-8")),
        )

        with patch("main_agent.clients.http.request.urlopen", side_effect=exc):
            with self.assertRaises(HttpServiceError) as cm:
                JsonHttpClient("http://127.0.0.1:18081").post("/landmark/locate", {})

        self.assertEqual(cm.exception.payload.code, "target_not_found")
        self.assertEqual(cm.exception.payload.details["error"]["details"]["target"], "杯子")

    def test_timeout_is_wrapped_as_service_timeout(self):
        with patch("main_agent.clients.http.request.urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaises(HttpServiceError) as cm:
                JsonHttpClient("http://127.0.0.1:18081", timeout=0.1).get("/context")

        self.assertEqual(cm.exception.payload.code, "service_timeout")
        self.assertIn("/context", cm.exception.payload.details["url"])


if __name__ == "__main__":
    unittest.main()
