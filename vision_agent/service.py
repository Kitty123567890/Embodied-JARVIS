from __future__ import annotations

import base64
import time
from dataclasses import asdict
from typing import Any

import cv2

from vision_agent.camera import CameraManager
from vision_agent.config import VisionAgentConfig
from vision_agent.detectors import Detection, RetinaFaceDetector, YOLODetector
from vision_agent.landmark_runtime.service import LandmarkService
from vision_agent.vlm import VLMSummarizer


class VisionAgentService:
    def __init__(self, config: VisionAgentConfig):
        self.config = config
        self.camera = CameraManager(config.camera)
        self.yolo = YOLODetector(config.detector)
        self.face = RetinaFaceDetector(config.detector)
        self.vlm = VLMSummarizer(config.vlm)
        self.landmark = LandmarkService(config.landmark, self.yolo, self.vlm)

    def get_context(self) -> dict[str, Any]:
        frame = self.camera.capture_frame()
        object_detections = self.yolo.detect(frame.image_bgr)
        face_detections = self.face.detect(frame.image_bgr)
        best_face = max(face_detections, key=lambda item: item.score, default=None)
        detections = [asdict(item) for item in object_detections]
        if self.config.vlm.provider not in {"none", "mock", "disabled"}:
            scene_summary, behavior = self.vlm.summarize(frame.image_bgr, detections)
        else:
            scene_summary, behavior = self.vlm._fallback_summary(detections)
        return {
            "scene_summary": scene_summary,
            "detections": detections,
            "person": {
                "present": best_face is not None,
                "face_bbox": best_face.bbox if best_face is not None else None,
            },
            "behavior": behavior,
            "frame_size": [frame.width, frame.height],
        }

    def observe_target(self, target: str, include_image: bool = False) -> dict[str, Any]:
        frame = self.camera.capture_frame()
        detections = [asdict(item) for item in self.yolo.detect(frame.image_bgr)]
        selected, selection_mode = self.landmark._select_detection(target, detections, frame.image_bgr)
        result: dict[str, Any] = {
            "target": target,
            "frame_size": [frame.width, frame.height],
            "detections": detections,
            "found": selected is not None,
            "selection_mode": selection_mode,
            "matched_detection": selected,
        }
        if include_image:
            result["debug_image_jpeg_b64"] = self._debug_image_b64(frame.image_bgr, detections, selected)
        if selected is None:
            result.update({"bbox_center": None, "offset": None})
            return result
        x0, y0, x1, y1 = [float(value) for value in selected["bbox"]]
        center_x = 0.5 * (x0 + x1)
        center_y = 0.5 * (y0 + y1)
        half_w = max(float(frame.width) * 0.5, 1.0)
        half_h = max(float(frame.height) * 0.5, 1.0)
        result.update(
            {
                "bbox_center": [round(center_x, 3), round(center_y, 3)],
                "offset": {
                    "x": round((center_x - half_w) / half_w, 6),
                    "y": round((center_y - half_h) / half_h, 6),
                },
            }
        )
        return result

    def ask_vlm(self, prompt: str, capture_count: int = 1, capture_interval_sec: float = 0.0) -> dict[str, Any]:
        frame = self._capture_last_frame(capture_count, capture_interval_sec)
        detections = [asdict(item) for item in self.yolo.detect(frame.image_bgr)]
        if self.config.vlm.provider in {"none", "mock", "disabled"}:
            answer_data = {
                "answer": self.vlm._fallback_answer(detections),
                "confidence": 0.0,
                "fallback_used": True,
            }
        else:
            answer_data = self.vlm.answer_question(frame.image_bgr, prompt, detections)
        return {
            "prompt": prompt,
            "answer": answer_data["answer"],
            "confidence": answer_data.get("confidence", 0.0),
            "fallback_used": bool(answer_data.get("fallback_used", False)),
            "detections": detections,
            "frame_size": [frame.width, frame.height],
            "capture_count": max(int(capture_count), 1),
        }

    def _capture_last_frame(self, capture_count: int, capture_interval_sec: float):
        total = max(int(capture_count), 1)
        frame = None
        for index in range(total):
            frame = self.camera.capture_frame()
            if index < total - 1:
                time.sleep(max(float(capture_interval_sec), 0.0))
        if frame is None:
            raise RuntimeError("Failed to capture frame from camera")
        return frame

    @staticmethod
    def _debug_image_b64(image_bgr, detections: list[dict[str, Any]], selected: dict[str, Any] | None) -> str | None:
        debug = image_bgr.copy()
        selected_bbox = selected.get("bbox") if isinstance(selected, dict) else None
        for detection in detections:
            bbox = detection.get("bbox")
            if not isinstance(bbox, list | tuple) or len(bbox) != 4:
                continue
            x0, y0, x1, y1 = [int(value) for value in bbox]
            is_selected = selected_bbox == bbox
            color = (0, 255, 0) if is_selected else (255, 128, 0)
            thickness = 2 if is_selected else 1
            cv2.rectangle(debug, (x0, y0), (x1, y1), color, thickness)
            label = f"{detection.get('label', '')} {float(detection.get('score', 0.0)):.2f}"
            cv2.putText(debug, label, (x0, max(y0 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        h, w = debug.shape[:2]
        cv2.line(debug, (w // 2, 0), (w // 2, h), (0, 255, 255), 1)
        cv2.line(debug, (0, h // 2), (w, h // 2), (0, 255, 255), 1)
        ok, encoded = cv2.imencode(".jpg", debug)
        if not ok:
            return None
        return base64.b64encode(encoded.tobytes()).decode("utf-8")

    def scan_start(self) -> dict[str, Any]:
        return {"scan_session_id": self.landmark.start_scan()}

    def scan_capture(self, scan_session_id: str, pose_label: str, robot_state: dict[str, Any]) -> dict[str, Any]:
        frame = self.camera.capture_frame()
        joint_angles = robot_state.get("joint_angles")
        if not isinstance(joint_angles, list):
            raise ValueError("invalid_request")
        frame_index = self.landmark.capture_scan(scan_session_id, pose_label, joint_angles, frame.image_bgr)
        return {"scan_session_id": scan_session_id, "frame_index": frame_index}

    def scan_finalize(self, scan_session_id: str) -> dict[str, Any]:
        return self.landmark.finalize_scan(scan_session_id)

    def locate_landmark(self, target: str, scan_session_id: str) -> dict[str, Any]:
        return self.landmark.locate_landmark(scan_session_id, target)
