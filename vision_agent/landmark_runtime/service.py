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
from vision_agent.detectors import Detection, YOLODetector
from vision_agent.intrinsics import normalize_camera_intrinsics
from vision_agent.landmark_runtime import text_landmark_pipeline as tlp
from vision_agent.landmark_runtime.robot_runtime_bridge import RobotPoseSolver
from vision_agent.vlm import VLMSummarizer


@dataclass(slots=True)
class ScanSession:
    session_id: str
    root: Path
    frames_dir: Path
    dataset_path: Path
    payload: dict[str, Any]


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
        output_dir = session.root / "bundle_outputs"
        bundle_root = tlp.run_case(
            case_root=str(session.root),
            ckpt_path=str(self.config.checkpoint_path),
            output_dir=str(output_dir),
            dataset_json_path=str(session.dataset_path),
            frames_dir_path=str(session.frames_dir),
            device=self.config.device,
            force_pose_convention=self.config.pose_convention,
            survival_threshold_px=self.config.survival_threshold_px,
        )
        metrics_path = Path(bundle_root) / "metrics.json"
        metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        results = metrics_payload.get("windows", [])

        best_payload = None
        best_score = float("-inf")
        for row in results:
            source_frame = row["frame_names"][0]
            frame_path = session.frames_dir / source_frame
            image_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                continue
            detections = [
                {"label": det.label, "score": det.score, "bbox": det.bbox}
                for det in self.yolo.detect(image_bgr)
            ]
            selected, selection_mode = self._select_detection(target, detections, image_bgr)
            if selected is None:
                continue
            candidate = self._choose_candidate(row["detail_npz"], selected["bbox"], image_bgr.shape[1], image_bgr.shape[0])
            if candidate is None:
                continue
            score = float(selected.get("score", 0.0)) + float(candidate["candidate_score"])
            if selection_mode == "yolo":
                score += 0.25
            if score <= best_score:
                continue
            best_score = score
            frame_record = next(frame for frame in session.payload["frames"] if frame["image"] == source_frame)
            frame_obj = tlp.FrameRecord(
                image_name=frame_record["image"],
                timestamp=float(frame_record["timestamp"]),
                R=np.asarray(frame_record["R"], dtype=np.float32),
                t=np.asarray(frame_record["t"], dtype=np.float32),
            )
            R_wc, t_wc, _ = tlp.interpret_pose(frame_obj, self.config.pose_convention)
            world = np.array([[candidate["x"], candidate["y"], candidate["z"]]], dtype=np.float32)
            camera_xyz = tlp.points_in_camera(R_wc, t_wc, world)[0]
            best_payload = {
                "target": target,
                "landmark": {"type": "camera_point", "position": [float(v) for v in camera_xyz.tolist()]},
                "debug": {
                    "source_frame": source_frame,
                    "score": score,
                    "selection_mode": selection_mode,
                    "matched_detection": selected,
                    "candidate_point": {
                        "x": float(candidate["x"]),
                        "y": float(candidate["y"]),
                        "z": float(candidate["z"]),
                        "source_u": float(candidate["source_u"]),
                        "source_v": float(candidate["source_v"]),
                    },
                },
            }
        if best_payload is None:
            raise LookupError("target_not_found")
        return best_payload

    def _select_detection(self, target: str, detections: list[dict[str, Any]], image_bgr: np.ndarray) -> tuple[dict[str, Any] | None, str | None]:
        matched = self._select_by_alias(target, detections)
        if matched is not None:
            return matched, "yolo"
        matched = self.vlm.select_detection_for_target(image_bgr, target, detections)
        if matched is not None:
            return matched, "vlm"
        return None, None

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

    def _choose_candidate(self, detail_npz_path: str, bbox: list[int], image_width: int, image_height: int) -> dict[str, float] | None:
        survival_threshold_px = max(float(self.config.survival_threshold_px), 1e-6)
        _detail, df = tlp.load_detail(detail_npz_path, threshold_px=survival_threshold_px)
        candidate_mask = df["all_later_valid"].to_numpy(dtype=bool) & np.isfinite(df["mean_later_err"].to_numpy())
        if candidate_mask.any():
            df = df[candidate_mask].copy()
        if df.empty:
            return None

        x0, y0, x1, y1 = [float(v) for v in bbox]
        sx = tlp.IMAGE_SIZE / max(float(image_width), 1.0)
        sy = tlp.IMAGE_SIZE / max(float(image_height), 1.0)
        bx0, by0, bx1, by1 = x0 * sx, y0 * sy, x1 * sx, y1 * sy
        in_box = (
            (df["source_u"] >= bx0)
            & (df["source_u"] <= bx1)
            & (df["source_v"] >= by0)
            & (df["source_v"] <= by1)
        )
        candidate_df = df[in_box].copy()
        if candidate_df.empty:
            center_u = 0.5 * (bx0 + bx1)
            center_v = 0.5 * (by0 + by1)
            fallback_df = df.copy()
            fallback_df["center_distance"] = np.sqrt((fallback_df["source_u"] - center_u) ** 2 + (fallback_df["source_v"] - center_v) ** 2)
            fallback_df = fallback_df.sort_values(["center_distance", "mean_later_err"], ascending=[True, True])
            if fallback_df.empty:
                return None
            top = fallback_df.iloc[0]
            return {
                "x": float(top["x"]),
                "y": float(top["y"]),
                "z": float(top["z"]),
                "source_u": float(top["source_u"]),
                "source_v": float(top["source_v"]),
                "candidate_score": float(np.exp(-float(top["mean_later_err"]) / survival_threshold_px)),
            }

        center_u = 0.5 * (bx0 + bx1)
        center_v = 0.5 * (by0 + by1)
        precision = np.exp(-candidate_df["mean_later_err"].to_numpy(dtype=float) / survival_threshold_px)
        distance = np.sqrt((candidate_df["source_u"].to_numpy(dtype=float) - center_u) ** 2 + (candidate_df["source_v"].to_numpy(dtype=float) - center_v) ** 2)
        distance_norm = distance / max(float(tlp.IMAGE_SIZE), 1.0)
        combined = precision - 0.35 * distance_norm
        candidate_df["candidate_score"] = combined
        candidate_df = candidate_df.sort_values(["candidate_score", "mean_later_err"], ascending=[False, True])
        top = candidate_df.iloc[0]
        return {
            "x": float(top["x"]),
            "y": float(top["y"]),
            "z": float(top["z"]),
            "source_u": float(top["source_u"]),
            "source_v": float(top["source_v"]),
            "candidate_score": float(top["candidate_score"]),
        }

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
