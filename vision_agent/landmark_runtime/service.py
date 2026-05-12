from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vision_agent.config import LandmarkConfig
from vision_agent.detectors import YOLODetector
from vision_agent.intrinsics import normalize_camera_intrinsics
from vision_agent.landmark_runtime.lododo_triangulation import (
    TargetObservation,
    TriangulationConfig,
    triangulate_target,
)
from vision_agent.landmark_runtime.robot_runtime_bridge import RobotPoseSolver
from vision_agent.vlm import VLMSummarizer


@dataclass(slots=True)
class ScanSession:
    session_id: str
    root: Path
    frames_dir: Path
    dataset_path: Path
    payload: dict[str, Any]


class LandmarkLookupError(LookupError):
    def __init__(self, code: str, message: str, details: dict[str, Any]):
        super().__init__(code)
        self.code = code
        self.message = message
        self.details = details


class LandmarkService:
    def __init__(self, config: LandmarkConfig, yolo: YOLODetector, vlm: VLMSummarizer):
        self.config = config
        self.yolo = yolo
        self.vlm = vlm
        self.scan_root = Path(config.scan_root)
        self.scan_root.mkdir(parents=True, exist_ok=True)
        self.pose_solver = RobotPoseSolver(
            runtime_root=config.robot_runtime_root,
            handeye_path=config.handeye_path,
            joint_names=config.joint_names,
            joint_angle_unit=config.joint_angle_unit,
        )
        raw_intrinsics = json.loads(Path(config.intrinsics_path).read_text(encoding="utf-8"))
        self.intrinsics = normalize_camera_intrinsics(raw_intrinsics)
        self._sessions: dict[str, ScanSession] = {}
        self._target_aliases = {
            "cup": {"cup", "mug", "杯子", "杯", "水杯", "马克杯"},
            "bottle": {"bottle", "瓶子", "水瓶"},
            "apple": {"apple", "苹果"},
            "person": {"person", "people", "human", "man", "woman", "人", "人类", "用户"},
            "cell phone": {"cell phone", "phone", "mobile phone", "手机"},
            "book": {"book", "书", "本子"},
            "chair": {"chair", "椅子"},
            "remote": {"remote", "遥控器"},
            "laptop": {"laptop", "computer", "电脑", "笔记本"},
        }

    def start_scan(self) -> str:
        session_id = f"scan_{uuid.uuid4().hex[:12]}"
        root = self.scan_root / session_id
        frames_dir = root / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "camera_intrinsics": self.intrinsics,
            "pose_convention": self.config.pose_convention,
            "frames": [],
        }
        dataset_path = root / "scan_session.json"
        dataset_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        session = ScanSession(session_id=session_id, root=root, frames_dir=frames_dir, dataset_path=dataset_path, payload=payload)
        self._sessions[session_id] = session
        return session_id

    def capture_scan(self, session_id: str, pose_label: str, joint_angles: list[float], frame_bgr: np.ndarray) -> int:
        session = self._get_session(session_id)
        pose = self.pose_solver.camera_pose_from_joint_angles(joint_angles)
        frame_index = len(session.payload["frames"])
        image_name = f"frame_{frame_index:04d}.png"
        image_path = session.frames_dir / image_name
        cv2.imwrite(str(image_path), frame_bgr)
        session.payload["frames"].append(
            {
                "image": image_name,
                "timestamp": time.time(),
                "pose_label": pose_label,
                "joint_angles": [float(x) for x in joint_angles],
                "R": pose.R_wc.tolist(),
                "t": pose.t_wc.tolist(),
            }
        )
        self._write_session(session)
        return frame_index

    def finalize_scan(self, session_id: str) -> dict[str, Any]:
        session = self._get_session(session_id)
        self._write_session(session)
        return {"scan_session_id": session_id, "frame_count": len(session.payload["frames"])}

    def locate_landmark(self, session_id: str, target: str) -> dict[str, Any]:
        session = self._get_session(session_id)
        if len(session.payload["frames"]) < self.config.min_frames:
            raise ValueError("scan_session_incomplete")

        observations: list[TargetObservation] = []
        selection_debug: list[dict[str, Any]] = []
        frame_sizes: list[dict[str, Any]] = []
        pose_convention = str(session.payload.get("pose_convention", self.config.pose_convention)).strip().lower()
        for frame_record in session.payload["frames"]:
            frame_name = str(frame_record["image"])
            frame_path = session.frames_dir / frame_name
            image_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                selection_debug.append(
                    {
                        "frame": frame_name,
                        "pose_label": frame_record.get("pose_label"),
                        "image_readable": False,
                        "detection_count": 0,
                        "selection_mode": None,
                        "matched_detection": None,
                    }
                )
                continue
            image_height, image_width = image_bgr.shape[:2]
            frame_sizes.append({"frame": frame_name, "width": int(image_width), "height": int(image_height)})
            detections = [{"label": det.label, "score": det.score, "bbox": det.bbox} for det in self.yolo.detect(image_bgr)]
            selected, selection_mode = self._select_detection(target, detections, image_bgr)
            selection_debug.append(
                {
                    "frame": frame_name,
                    "pose_label": frame_record.get("pose_label"),
                    "image_readable": True,
                    "image_width": int(image_width),
                    "image_height": int(image_height),
                    "detection_count": len(detections),
                    "detections": detections,
                    "selection_mode": selection_mode,
                    "matched_detection": selected,
                }
            )
            if selected is None:
                continue
            R_wc, t_wc = self._frame_extrinsics(frame_record, pose_convention)
            observations.append(
                TargetObservation(
                    frame_name=frame_name,
                    pose_label=str(frame_record.get("pose_label", "")),
                    detection=selected,
                    R_wc=R_wc,
                    t_wc=t_wc,
                )
            )

        result = triangulate_target(
            observations,
            self.intrinsics,
            TriangulationConfig(
                min_target_views=self.config.min_target_views,
                max_reprojection_error_px=self.config.max_reprojection_error_px,
                iou_threshold=self.config.iou_threshold,
                same_class_score_threshold=self.config.same_class_score_threshold,
                bbox_size_tolerance=self.config.bbox_size_tolerance,
            ),
        )
        if result is None:
            raise LandmarkLookupError(
                "target_not_found",
                "target not found",
                self._target_failure_details(target, session, observations, selection_debug, frame_sizes),
            )

        camera_xyz = result.source_observation.R_wc @ result.point_world + result.source_observation.t_wc
        return {
            "target": target,
            "landmark": {"type": "camera_point", "position": [float(v) for v in camera_xyz.tolist()]},
            "debug": {
                "source_frame": result.source_observation.frame_name,
                "source_pose_label": result.source_observation.pose_label,
                "score": result.score,
                "reprojection_error_px": result.reprojection_error_px,
                "matched_detection": result.source_observation.detection,
                "used_frames": [
                    {
                        "frame": obs.frame_name,
                        "pose_label": obs.pose_label,
                        "detection": obs.detection,
                    }
                    for obs in result.observations
                ],
                "world_point_debug": [float(v) for v in result.point_world.tolist()],
                "selection_debug": selection_debug,
            },
        }

    def _select_detection(self, target: str, detections: list[dict[str, Any]], image_bgr: np.ndarray) -> tuple[dict[str, Any] | None, str | None]:
        matched = self._select_by_alias(target, detections)
        if matched is not None:
            return matched, "yolo"
        matched = self.vlm.select_detection_for_target(image_bgr, target, detections)
        if matched is not None:
            return matched, "vlm"
        return None, None

    def _target_failure_details(
        self,
        target: str,
        session: ScanSession,
        observations: list[TargetObservation],
        selection_debug: list[dict[str, Any]],
        frame_sizes: list[dict[str, Any]],
    ) -> dict[str, Any]:
        readable_frames = [item for item in selection_debug if item.get("image_readable")]
        frames_with_detections = [item for item in readable_frames if int(item.get("detection_count", 0)) > 0]
        frames_with_target = [item for item in readable_frames if item.get("matched_detection") is not None]
        valid_observation_count = len(observations)
        min_target_views = int(self.config.min_target_views)
        intrinsics_size = self._intrinsics_image_size(session.payload.get("camera_intrinsics", self.intrinsics))
        image_size_mismatch = self._image_size_mismatch(frame_sizes, intrinsics_size)

        if not frames_with_detections:
            failure_stage = "yolo_detection"
            likely_cause = "YOLO produced no detections in any readable scan frame."
        elif not frames_with_target:
            failure_stage = "target_selection"
            likely_cause = "YOLO produced detections, but none matched the requested target label or VLM selection."
        elif valid_observation_count < min_target_views:
            failure_stage = "insufficient_target_views"
            likely_cause = f"Only {valid_observation_count} target views were selected; at least {min_target_views} are required."
        else:
            failure_stage = "geometry_triangulation"
            likely_cause = "At least two target detections were selected, but multi-view triangulation rejected the geometry."
            if image_size_mismatch:
                likely_cause += " Captured image size does not match camera intrinsics size, so calibration incompatibility is likely."

        return {
            "target": target,
            "scan_session_id": session.session_id,
            "failure_stage": failure_stage,
            "likely_cause": likely_cause,
            "frame_count": len(session.payload.get("frames", [])),
            "readable_frame_count": len(readable_frames),
            "frames_with_yolo_detections": len(frames_with_detections),
            "frames_with_selected_target": len(frames_with_target),
            "valid_observation_count": valid_observation_count,
            "min_target_views": min_target_views,
            "triangulation_config": {
                "max_reprojection_error_px": float(self.config.max_reprojection_error_px),
                "iou_threshold": float(self.config.iou_threshold),
                "same_class_score_threshold": float(self.config.same_class_score_threshold),
                "bbox_size_tolerance": float(self.config.bbox_size_tolerance),
            },
            "camera_intrinsics_size": intrinsics_size,
            "captured_frame_sizes": frame_sizes,
            "image_size_mismatch": image_size_mismatch,
            "selection_debug": selection_debug,
        }

    @staticmethod
    def _intrinsics_image_size(intrinsics: dict[str, Any]) -> dict[str, int | None]:
        width = intrinsics.get("image_width")
        height = intrinsics.get("image_height")
        return {
            "width": int(width) if isinstance(width, int | float) else None,
            "height": int(height) if isinstance(height, int | float) else None,
        }

    @staticmethod
    def _image_size_mismatch(frame_sizes: list[dict[str, Any]], intrinsics_size: dict[str, int | None]) -> bool:
        expected_width = intrinsics_size.get("width")
        expected_height = intrinsics_size.get("height")
        if expected_width is None or expected_height is None:
            return False
        return any(
            int(frame.get("width", expected_width)) != expected_width
            or int(frame.get("height", expected_height)) != expected_height
            for frame in frame_sizes
        )

    def _select_by_alias(self, target: str, detections: list[dict[str, Any]]) -> dict[str, Any] | None:
        canonical = self._canonical_label(target)
        if canonical is None:
            return None
        matches = [item for item in detections if self._normalize_label(str(item.get("label", ""))) == canonical]
        if not matches:
            return None
        return max(matches, key=lambda item: float(item.get("score", 0.0)))

    def _canonical_label(self, text: str) -> str | None:
        normalized = self._normalize_label(text)
        for canonical, aliases in self._target_aliases.items():
            if normalized in {self._normalize_label(alias) for alias in aliases}:
                return canonical
        return normalized if normalized else None

    @staticmethod
    def _normalize_label(text: str) -> str:
        return " ".join(str(text).strip().lower().replace("_", " ").split())

    @staticmethod
    def _frame_extrinsics(frame_record: dict[str, Any], pose_convention: str) -> tuple[np.ndarray, np.ndarray]:
        R = np.asarray(frame_record["R"], dtype=float)
        t = np.asarray(frame_record["t"], dtype=float)
        if pose_convention == "w2c":
            return R, t
        if pose_convention == "c2w":
            R_wc = R.T
            t_wc = -R_wc @ t
            return R_wc, t_wc
        raise ValueError(f"Unsupported pose_convention: {pose_convention}")

    def _write_session(self, session: ScanSession) -> None:
        session.dataset_path.write_text(json.dumps(session.payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _get_session(self, session_id: str) -> ScanSession:
        session = self._sessions.get(session_id)
        if session is not None:
            return session
        root = self.scan_root / session_id
        dataset_path = root / "scan_session.json"
        frames_dir = root / "frames"
        if not dataset_path.exists() or not frames_dir.exists():
            raise KeyError("scan_session_not_found")
        payload = json.loads(dataset_path.read_text(encoding="utf-8"))
        session = ScanSession(
            session_id=session_id,
            root=root,
            frames_dir=frames_dir,
            dataset_path=dataset_path,
            payload=payload,
        )
        self._sessions[session_id] = session
        return session
