from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 18081


@dataclass(slots=True)
class CameraConfig:
    index: int = 0
    width: int = 640
    height: int = 480
    backend: str = "auto"
    working_width: int = 540
    working_height: int = 540
    center_crop: bool = True


@dataclass(slots=True)
class DetectorConfig:
    yolo_model_path: str = "vision_agent/assets/models/yolo.pt"
    face_backend: str = "retinaface"
    retinaface_model_path: str = "vision_agent/assets/models/retinaface.onnx"
    retinaface_input_size: int = 640
    yolo_confidence: float = 0.25
    face_confidence: float = 0.5


@dataclass(slots=True)
class VLMConfig:
    provider: str = "qwen"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    model: str = "qwen-vl-max-latest"
    api_key: str = ""
    api_key_env: str = "DASHSCOPE_API_KEY"
    timeout: int = 20


@dataclass(slots=True)
class LandmarkConfig:
    checkpoint_path: str = "vision_agent/assets/checkpoints/landmark_mc2_entropy_near_160ep.pt"
    handeye_path: str = "vision_agent/assets/calibration/handeye_calibration.json"
    intrinsics_path: str = "vision_agent/assets/calibration/camera_intrinsics.json"
    scan_root: str = "vision_agent/data/scans"
    robot_runtime_root: str = "vision_agent/assets/robot_runtime"
    min_frames: int = 2
    device: str = "cpu"
    clip_model: str = "openai/clip-vit-base-patch32"
    joint_names: list[str] = field(default_factory=lambda: [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ])
    joint_angle_unit: str = "degree"
    pose_convention: str = "w2c"
    survival_threshold_px: float = 2.0
    min_target_views: int = 2
    max_reprojection_error_px: float = 12.0
    iou_threshold: float = 0.15
    same_class_score_threshold: float = 0.40
    bbox_size_tolerance: float = 0.10


@dataclass(slots=True)
class VisionAgentConfig:
    server: ServerConfig = field(default_factory=ServerConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    landmark: LandmarkConfig = field(default_factory=LandmarkConfig)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file_obj:
        return yaml.safe_load(file_obj) or {}


def load_config(path: str | Path) -> VisionAgentConfig:
    payload = load_yaml(path)
    return VisionAgentConfig(
        server=ServerConfig(**payload.get("server", {})),
        camera=CameraConfig(**payload.get("camera", {})),
        detector=DetectorConfig(**payload.get("detector", {})),
        vlm=VLMConfig(**payload.get("vlm", {})),
        landmark=LandmarkConfig(**payload.get("landmark", {})),
    )
