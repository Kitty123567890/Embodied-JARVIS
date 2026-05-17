from __future__ import annotations

import base64
import json
import os
from typing import Any
from urllib import error, request

import cv2
import numpy as np

from vision_agent.config import VLMConfig


class VLMSummarizer:
    def __init__(self, config: VLMConfig):
        self.config = config

    def summarize(self, image_bgr: np.ndarray, detections: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        api_key = self._api_key()
        if not api_key:
            return self._fallback_summary(detections)
        prompt = (
            "你是一个机器人视觉理解模块。"
            "根据图片和结构化检测结果，只返回 JSON，格式为 "
            '{"scene_summary": "...", "behavior": {"label": "standing|sitting|hand_raised|approaching_camera|unknown", "score": 0~1}}。'
            f" 检测结果: {json.dumps(detections, ensure_ascii=False)}"
        )
        parsed = self._request_json(image_bgr, prompt)
        if not isinstance(parsed, dict):
            return self._fallback_summary(detections)
        return parsed.get("scene_summary", ""), parsed.get("behavior", {"label": "unknown", "score": 0.0})

    def answer_question(self, image_bgr: np.ndarray, prompt: str, detections: list[dict[str, Any]]) -> dict[str, Any]:
        api_key = self._api_key()
        if not api_key:
            return {
                "answer": self._fallback_answer(detections),
                "confidence": 0.0,
                "fallback_used": True,
            }
        vlm_prompt = (
            "你是机器人第一视角视觉问答模块。"
            "请根据图片直接回答用户的问题，不要编造看不见的内容。"
            "如果无法确定，请说明不确定。"
            "只返回 JSON，格式为 "
            '{"answer": "...", "confidence": 0~1}。'
            f" 用户问题: {prompt}"
            f" 检测结果: {json.dumps(detections, ensure_ascii=False)}"
        )
        parsed = self._request_json(image_bgr, vlm_prompt)
        if not isinstance(parsed, dict):
            return {
                "answer": self._fallback_answer(detections),
                "confidence": 0.0,
                "fallback_used": True,
            }
        answer = parsed.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            return {
                "answer": self._fallback_answer(detections),
                "confidence": 0.0,
                "fallback_used": True,
            }
        confidence = parsed.get("confidence", 0.0)
        return {
            "answer": answer.strip(),
            "confidence": float(confidence) if isinstance(confidence, int | float) else 0.0,
            "fallback_used": False,
        }

    def select_detection_for_target(self, image_bgr: np.ndarray, target: str, detections: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not detections:
            return None
        api_key = self._api_key()
        if not api_key:
            return None
        indexed = [
            {
                "index": idx,
                "label": item.get("label"),
                "score": item.get("score"),
                "bbox": item.get("bbox"),
            }
            for idx, item in enumerate(detections)
        ]
        prompt = (
            "你是机器人视觉目标选择模块。"
            "用户目标是：" + target + "。"
            "请只从给定 detections 中选择最可能对应这个目标的一项。"
            "如果没有合适项，返回 null。"
            "只返回 JSON，格式为 "
            '{"selected_index": 0 或 null, "reason": "..."}。'
            f" detections: {json.dumps(indexed, ensure_ascii=False)}"
        )
        parsed = self._request_json(image_bgr, prompt)
        if not isinstance(parsed, dict):
            return None
        selected_index = parsed.get("selected_index")
        if not isinstance(selected_index, int):
            return None
        if 0 <= selected_index < len(detections):
            chosen = dict(detections[selected_index])
            chosen["selected_index"] = selected_index
            chosen["reason"] = parsed.get("reason", "")
            return chosen
        return None

    def _request_json(self, image_bgr: np.ndarray, prompt: str) -> dict[str, Any] | None:
        api_key = self._api_key()
        if not api_key:
            return None
        ok, encoded = cv2.imencode(".jpg", image_bgr)
        if not ok:
            return None
        image_b64 = base64.b64encode(encoded.tobytes()).decode("utf-8")
        provider = str(self.config.provider).strip().lower()
        if provider not in {"zhipuai", "qwen", "dashscope"}:
            return None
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
        try:
            with request.urlopen(req, timeout=self.config.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            content = payload["choices"][0]["message"]["content"]
            return json.loads(content)
        except (error.URLError, error.HTTPError, TimeoutError, KeyError, IndexError, json.JSONDecodeError):
            return None

    def _api_key(self) -> str:
        return self.config.api_key or os.getenv(self.config.api_key_env, "")

    def _fallback_summary(self, detections: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        labels = [str(item.get("label", "")) for item in detections if item.get("label")]
        if labels:
            return f"当前画面检测到：{', '.join(labels[:5])}", {"label": "unknown", "score": 0.0}
        return "当前画面未检测到明确目标。", {"label": "unknown", "score": 0.0}

    def _fallback_answer(self, detections: list[dict[str, Any]]) -> str:
        labels = [str(item.get("label", "")) for item in detections if item.get("label")]
        if labels:
            return f"我检测到：{', '.join(labels[:5])}。"
        return "我暂时没有识别到明确目标。"
