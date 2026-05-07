from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from vision_agent.config import LandmarkConfig
from vision_agent.landmark_runtime import text_landmark_pipeline as tlp
from vision_agent.landmark_runtime.robot_runtime_bridge import RobotPoseSolver


@dataclass(slots=True)
class ScanSession:
    session_id: str
    root: Path
    frames_dir: Path
    dataset_path: Path
    payload: dict[str, Any]


class LandmarkService:
    def __init__(self, config: LandmarkConfig):
        self.config = config
        self.scan_root = Path(config.scan_root)
        self.scan_root.mkdir(parents=True, exist_ok=True)
        self.pose_solver = RobotPoseSolver(
            runtime_root=config.robot_runtime_root,
            handeye_path=config.handeye_path,
            joint_names=config.joint_names,
            joint_angle_unit=config.joint_angle_unit,
        )
        self.intrinsics = json.loads(Path(config.intrinsics_path).read_text(encoding="utf-8"))
        self._sessions: dict[str, ScanSession] = {}
        self._clip_processor = None
        self._clip_model = None
        self._clip_device = torch.device(config.device if config.device else ("cuda" if torch.cuda.is_available() else "cpu"))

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
        session = self._sessions[session_id]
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
        session = self._sessions[session_id]
        self._write_session(session)
        return {"scan_session_id": session_id, "frame_count": len(session.payload["frames"])}

    def locate_landmark(self, session_id: str, target: str) -> dict[str, Any]:
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError("scan_session_not_found")
        if len(session.payload["frames"]) < self.config.min_frames:
            raise ValueError("scan_session_incomplete")
        output_dir = session.root / "bundle_outputs"
        results = tlp.run_case(
            case_root=session.root,
            ckpt_path=self.config.checkpoint_path,
            output_dir=output_dir,
            dataset_json_path=session.dataset_path,
            frames_dir_path=session.frames_dir,
            device=self._clip_device,
            force_pose_convention=self.config.pose_convention,
        )
        self._ensure_clip()
        best_payload = None
        best_score = float("-inf")
        for row in results:
            detail_npz_path = row["detail_npz"]
            _detail, _df, proposals, _sim_map, _region = tlp.propose_landmarks_from_text_region(
                detail_npz_path,
                target,
                processor=self._clip_processor,
                clip_model=self._clip_model,
                device=self._clip_device,
            )
            if proposals.empty:
                continue
            top = proposals.iloc[0]
            score = float(top["combined_score"])
            if score > best_score:
                best_score = score
                source_frame = row["frame_names"][0]
                world = np.array([[float(top["x"]), float(top["y"]), float(top["z"])]], dtype=np.float32)
                frame_record = next(frame for frame in session.payload["frames"] if frame["image"] == source_frame)
                frame_obj = tlp.FrameRecord(
                    image_name=frame_record["image"],
                    timestamp=float(frame_record["timestamp"]),
                    R=np.asarray(frame_record["R"], dtype=np.float32),
                    t=np.asarray(frame_record["t"], dtype=np.float32),
                )
                R_wc, t_wc, _ = tlp.interpret_pose(frame_obj, self.config.pose_convention)
                camera_xyz = tlp.points_in_camera(R_wc, t_wc, world)[0]
                best_payload = {
                    "target": target,
                    "landmark": {"type": "camera_point", "position": [float(v) for v in camera_xyz.tolist()]},
                    "debug": {"source_frame": source_frame, "score": score},
                }
        if best_payload is None:
            raise LookupError("target_not_found")
        return best_payload

    def _write_session(self, session: ScanSession) -> None:
        session.dataset_path.write_text(json.dumps(session.payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _ensure_clip(self) -> None:
        if self._clip_processor is not None and self._clip_model is not None:
            return
        self._clip_processor = CLIPProcessor.from_pretrained(self.config.clip_model)
        self._clip_model = CLIPModel.from_pretrained(self.config.clip_model).to(self._clip_device)
        self._clip_model.eval()
