from __future__ import annotations

from dataclasses import asdict
from typing import Any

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
