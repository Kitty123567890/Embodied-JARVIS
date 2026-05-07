from __future__ import annotations

import base64
import json
import os
from typing import Any
from urllib import request

import cv2
import numpy as np

from vision_agent.config import VLMConfig


class VLMSummarizer:
    def __init__(self, config: VLMConfig):
        self.config = config

    def summarize(self, image_bgr: np.ndarray, detections: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        api_key = self.config.api_key or os.getenv(self.config.api_key_env, "")
        if not api_key:
            labels = [item["label"] for item in detections]
            if labels:
                return f"当前画面检测到：{', '.join(labels[:5])}", {"label": "unknown", "score": 0.0}
            return "当前画面未检测到明确目标。", {"label": "unknown", "score": 0.0}

        ok, encoded = cv2.imencode(".jpg", image_bgr)
        if not ok:
            raise RuntimeError("Failed to encode frame for VLM request")
        image_b64 = base64.b64encode(encoded.tobytes()).decode("utf-8")
        prompt = (
            "你是一个机器人视觉理解模块。"
            "根据图片和结构化检测结果，只返回 JSON，格式为 "
            '{"scene_summary": "...", "behavior": {"label": "standing|sitting|hand_raised|approaching_camera|unknown", "score": 0~1}}。'
            f" 检测结果: {json.dumps(detections, ensure_ascii=False)}"
        )

        provider = self.config.provider
        if provider == "zhipuai":
            body = {
                "model": self.config.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                        ],
                    }
                ],
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
            }
            req = request.Request(
                self.config.base_url,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                method="POST",
            )
            with request.urlopen(req, timeout=self.config.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            content = payload["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            return parsed.get("scene_summary", ""), parsed.get("behavior", {"label": "unknown", "score": 0.0})

        raise RuntimeError(f"Unsupported VLM provider: {provider}")
