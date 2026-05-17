from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib import error, parse, request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

class DebugVLMSummarizer:
    def __init__(self, config):
        from vision_agent.vlm import VLMSummarizer

        self._summarizer = VLMSummarizer(config)
        self.config = config
        self.last_request_started = False
        self.last_request_elapsed_sec: float | None = None
        self.last_parsed: dict[str, Any] | None = None
        self.last_error: dict[str, Any] | None = None
        self.last_http_payload: dict[str, Any] | None = None
        self.last_prompt_preview: str | None = None
        self.last_image_jpeg_bytes: int | None = None

    def summarize(self, image_bgr, detections: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        original_request_json = self._summarizer._request_json

        def debug_request_json(request_image_bgr, prompt: str):
            return self._request_json(request_image_bgr, prompt)

        self._summarizer._request_json = debug_request_json
        try:
            return self._summarizer.summarize(image_bgr, detections)
        finally:
            self._summarizer._request_json = original_request_json

    def _request_json(self, image_bgr, prompt: str) -> dict[str, Any] | None:
        self.last_request_started = True
        started = time.perf_counter()
        self.last_prompt_preview = prompt[:500]
        try:
            parsed = self._request_json_verbose(image_bgr, prompt)
            self.last_parsed = parsed
            return parsed
        finally:
            self.last_request_elapsed_sec = time.perf_counter() - started

    def _request_json_verbose(self, image_bgr, prompt: str) -> dict[str, Any] | None:
        api_key = self._api_key()
        if not api_key:
            self.last_error = {"type": "missing_api_key", "message": "VLM API key is missing"}
            return None
        ok, encoded = cv2.imencode(".jpg", image_bgr)
        if not ok:
            self.last_error = {"type": "image_encode_failed", "message": "cv2.imencode('.jpg') failed"}
            return None
        image_bytes = encoded.tobytes()
        self.last_image_jpeg_bytes = len(image_bytes)
        image_b64 = base64.b64encode(image_bytes).decode("utf-8")
        provider = str(self.config.provider).strip().lower()
        if provider not in {"zhipuai", "qwen", "dashscope"}:
            self.last_error = {"type": "unsupported_provider", "provider": self.config.provider}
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
                status = getattr(resp, "status", None)
                raw_body = resp.read().decode("utf-8")
            payload = json.loads(raw_body)
            self.last_http_payload = payload
            content = payload["choices"][0]["message"]["content"]
            try:
                return json.loads(content)
            except json.JSONDecodeError as exc:
                self.last_error = {
                    "type": "vlm_content_json_decode_error",
                    "message": str(exc),
                    "content_preview": content[:1000],
                    "http_status": status,
                }
                return None
        except error.HTTPError as exc:
            raw_body = exc.read().decode("utf-8", errors="replace")
            parsed_body = parse_json_or_none(raw_body)
            self.last_error = {
                "type": "http_error",
                "status": exc.code,
                "reason": exc.reason,
                "body_json": parsed_body,
                "body_preview": None if parsed_body is not None else raw_body[:1500],
            }
            return None
        except error.URLError as exc:
            self.last_error = {"type": "url_error", "message": str(exc.reason)}
            return None
        except (TimeoutError, socket.timeout) as exc:
            self.last_error = {"type": "timeout", "message": str(exc), "timeout": self.config.timeout}
            return None
        except (KeyError, IndexError) as exc:
            self.last_error = {
                "type": "unexpected_http_payload",
                "message": str(exc),
                "http_payload": self.last_http_payload,
            }
            return None
        except json.JSONDecodeError as exc:
            self.last_error = {"type": "http_json_decode_error", "message": str(exc)}
            return None

    def _api_key(self) -> str:
        return self._summarizer._api_key()


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug vision-agent VLM summarizer.")
    parser.add_argument("--config", default="config/vision.local.yaml", help="Vision agent YAML config path")
    parser.add_argument("--from-vision-agent", action="store_true", help="Call a running vision-agent /context instead of opening the camera")
    parser.add_argument("--base-url", default=None, help="Vision-agent base URL for --from-vision-agent")
    parser.add_argument("--image", default=None, help="Use an image file instead of camera capture")
    parser.add_argument("--capture-count", type=int, default=5, help="Number of camera frames to capture; the last frame is sent to VLM")
    parser.add_argument("--capture-interval-sec", type=float, default=0.2, help="Delay between camera captures")
    parser.add_argument("--detections-json", default=None, help="Optional JSON list of detections; skips YOLO when set")
    parser.add_argument("--skip-yolo", action="store_true", help="Call VLM with an empty detections list")
    parser.add_argument("--save-frame", default=None, help="Save path. For camera multi-frame mode this is a directory; defaults to debug/vlm_frames/<request_id>/")
    parser.add_argument("--show", action="store_true", help="Show the frame used for VLM")
    args = parser.parse_args()
    if cv2 is None:
        raise RuntimeError("debug_vlm_summarizer requires opencv-python")

    from vision_agent.config import load_config

    request_id = f"debug_vlm_{uuid.uuid4().hex[:8]}"
    config = load_config(args.config)
    if args.from_vision_agent:
        print_json(debug_running_vision_agent(request_id, config, args.base_url))
        return

    image_bgr, image_source, captured_frames = load_image_bgr(config, args.image, args.capture_count, args.capture_interval_sec)
    detections = load_or_detect_detections(config, image_bgr, args.detections_json, args.skip_yolo)
    saved_frames = save_debug_frames(captured_frames, args.save_frame, request_id)
    saved_frame_path = saved_frames[-1]["path"] if saved_frames else None

    summarizer = DebugVLMSummarizer(config.vlm)
    started = time.perf_counter()
    scene_summary, behavior = summarizer.summarize(image_bgr, detections)
    total_elapsed = time.perf_counter() - started

    api_key = summarizer._api_key()
    fallback_used = not summarizer.last_request_started or summarizer.last_parsed is None
    print_json(
        {
            "request_id": request_id,
            "config_path": args.config,
            "image": {
                "source": image_source,
                "width": int(image_bgr.shape[1]),
                "height": int(image_bgr.shape[0]),
                "capture_count": len(captured_frames),
                "sent_frame_index": len(captured_frames) - 1,
                "saved_to": saved_frame_path,
                "saved_frames": saved_frames,
            },
            "vlm_config": sanitized_vlm_config(config),
            "api_key_present": bool(api_key),
            "api_key_source": api_key_source(config),
            "detections": detections,
            "request_started": summarizer.last_request_started,
            "request_elapsed_sec": None if summarizer.last_request_elapsed_sec is None else round(summarizer.last_request_elapsed_sec, 3),
            "total_elapsed_sec": round(total_elapsed, 3),
            "fallback_used": fallback_used,
            "vlm_error": summarizer.last_error,
            "prompt_preview": summarizer.last_prompt_preview,
            "image_jpeg_bytes": summarizer.last_image_jpeg_bytes,
            "http_payload": summarizer.last_http_payload,
            "raw_vlm_json": summarizer.last_parsed,
            "summary_result": {
                "scene_summary": scene_summary,
                "behavior": behavior,
            },
        }
    )

    if args.show:
        cv2.imshow("debug vlm summarizer frame", image_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def load_image_bgr(config: Any, image_path: str | None, capture_count: int, capture_interval_sec: float):
    from vision_agent.camera import CameraManager

    if image_path:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"failed to read image: {image_path}")
        return image, str(image_path), [image]
    camera = CameraManager(config.camera)
    try:
        frames = []
        total = max(int(capture_count), 1)
        for index in range(total):
            frame = camera.capture_frame()
            frames.append(frame.image_bgr)
            if index < total - 1:
                time.sleep(max(float(capture_interval_sec), 0.0))
        return frames[-1], f"camera:{config.camera.index}", frames
    finally:
        camera.close()


def save_debug_frames(frames: list[Any], save_frame_arg: str | None, request_id: str) -> list[dict[str, Any]]:
    if not frames:
        return []
    if save_frame_arg and len(frames) == 1:
        save_paths = [Path(save_frame_arg)]
    else:
        save_dir = Path(save_frame_arg) if save_frame_arg else Path("debug") / "vlm_frames" / request_id
        save_paths = [save_dir / f"frame_{index:04d}.jpg" for index in range(len(frames))]
    saved = []
    for index, (frame, save_path) in enumerate(zip(frames, save_paths)):
        save_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(save_path), frame):
            raise RuntimeError(f"failed to save frame: {save_path}")
        saved.append({"index": index, "path": str(save_path), "sent_to_vlm": index == len(frames) - 1})
    return saved


def debug_running_vision_agent(request_id: str, config: Any, base_url: str | None) -> dict[str, Any]:
    resolved_base_url = (base_url or f"http://{config.server.host}:{config.server.port}").rstrip("/")
    started = time.perf_counter()
    url = f"{resolved_base_url}/context?{parse.urlencode({'request_id': request_id})}"
    try:
        req = request.Request(url=url, headers={"X-Request-ID": request_id}, method="GET")
        with request.urlopen(req, timeout=float(config.vlm.timeout)) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        elapsed = time.perf_counter() - started
        data = payload.get("data") if isinstance(payload, dict) else None
        return {
            "request_id": request_id,
            "mode": "running_vision_agent_context",
            "base_url": resolved_base_url,
            "elapsed_sec": round(elapsed, 3),
            "http_status_success": payload.get("status") == "success" if isinstance(payload, dict) else False,
            "context": data,
            "diagnosis": diagnose_context_payload(data),
            "raw_response": payload,
        }
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return {
            "request_id": request_id,
            "mode": "running_vision_agent_context",
            "base_url": resolved_base_url,
            "error": {
                "type": "HTTPError",
                "status": exc.code,
                "body": body,
            },
        }
    except Exception as exc:
        return {
            "request_id": request_id,
            "mode": "running_vision_agent_context",
            "base_url": resolved_base_url,
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
        }


def diagnose_context_payload(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {"ok": False, "reason": "response data is not an object"}
    scene_summary = data.get("scene_summary")
    detections = data.get("detections")
    behavior = data.get("behavior")
    fallback_like = isinstance(scene_summary, str) and scene_summary.startswith("当前画面检测到")
    fallback_like = fallback_like or scene_summary == "当前画面未检测到明确目标。"
    return {
        "ok": isinstance(scene_summary, str) and bool(scene_summary),
        "scene_summary_present": isinstance(scene_summary, str) and bool(scene_summary),
        "behavior_present": isinstance(behavior, dict),
        "detections_count": len(detections) if isinstance(detections, list) else None,
        "looks_like_fallback_summary": fallback_like,
        "note": "looks_like_fallback_summary=true means /context returned a summary, but it may have come from local fallback instead of VLM.",
    }


def load_or_detect_detections(config: Any, image_bgr, detections_json: str | None, skip_yolo: bool) -> list[dict[str, Any]]:
    if detections_json:
        payload = json.loads(detections_json)
        if not isinstance(payload, list):
            raise ValueError("--detections-json must be a JSON list")
        return [dict(item) for item in payload if isinstance(item, dict)]
    if skip_yolo:
        return []
    from vision_agent.detectors import YOLODetector

    detector = YOLODetector(config.detector)
    return [asdict(item) for item in detector.detect(image_bgr)]


def sanitized_vlm_config(config: Any) -> dict[str, Any]:
    return {
        "provider": config.vlm.provider,
        "base_url": config.vlm.base_url,
        "model": config.vlm.model,
        "api_key_configured": bool(config.vlm.api_key),
        "api_key_env": config.vlm.api_key_env,
        "api_key_env_present": bool(os.getenv(config.vlm.api_key_env, "")),
        "timeout": config.vlm.timeout,
    }


def api_key_source(config: Any) -> str:
    if config.vlm.api_key:
        return "config.vlm.api_key"
    if os.getenv(config.vlm.api_key_env, ""):
        return f"env:{config.vlm.api_key_env}"
    return "missing"


def print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def parse_json_or_none(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


if __name__ == "__main__":
    main()
