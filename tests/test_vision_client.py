from __future__ import annotations

import unittest

from main_agent.clients.vision_client import VisionClient


class FakeHttp:
    def __init__(self):
        self.calls = []

    def get(self, path, query=None, headers=None):
        self.calls.append(("get", path, query, headers))
        return {"status": "success", "data": {"scene_summary": "ok"}}

    def post(self, path, payload, headers=None):
        self.calls.append(("post", path, payload, headers))
        return {"status": "success", "data": payload}


class VisionClientTests(unittest.TestCase):
    def test_scan_lifecycle_methods(self):
        client = VisionClient(FakeHttp())
        client.scan_start("r1")
        client.scan_capture("r1", "scan", "look_left", {"joint_angles": [1, 2, 3]})
        client.scan_finalize("r1", "scan")
        client.locate_landmark("r1", "杯子", "scan")
        self.assertEqual(client.http.calls[0][1], "/scan/start")
        self.assertEqual(client.http.calls[1][1], "/scan/capture")
        self.assertEqual(client.http.calls[2][1], "/scan/finalize")
        self.assertEqual(client.http.calls[3][1], "/landmark/locate")

    def test_ask_vlm_posts_capture_settings(self):
        client = VisionClient(FakeHttp())

        result = client.ask_vlm("r2", "画面里面有什么", capture_count=5, capture_interval_sec=0.2)

        self.assertEqual(client.http.calls[-1][1], "/vlm/ask")
        self.assertEqual(client.http.calls[-1][2]["prompt"], "画面里面有什么")
        self.assertEqual(client.http.calls[-1][2]["capture_count"], 5)
        self.assertEqual(client.http.calls[-1][2]["capture_interval_sec"], 0.2)
        self.assertEqual(result["prompt"], "画面里面有什么")


if __name__ == "__main__":
    unittest.main()
