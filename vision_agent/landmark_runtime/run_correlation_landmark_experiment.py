from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .run_experiment import CameraPose, CubeRenderer, pose_is_valid, set_seed


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR_NAME = os.getenv("OUTPUT_DIR_NAME", "outputs_correlation_landmark_prior_v1")
OUTPUT_DIR = ROOT / OUTPUT_DIR_NAME
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
IMAGE_DIR = OUTPUT_DIR / "images"
LOG_DIR = OUTPUT_DIR / "logs"
REPORT_PATH = OUTPUT_DIR / "report.md"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
IMPLEMENTATION_SUMMARY_PATH = OUTPUT_DIR / "implementation_summary.md"

FULL_DATASET_CACHE_PATH = Path(
    os.getenv(
        "FULL_DATASET_CACHE_PATH",
        str(ROOT / OUTPUT_DIR_NAME / "dataset_full.npz"),
    )
)

SEED = int(os.getenv("SEED", "7"))
DEVICE_OVERRIDE = os.getenv("DEVICE")
TRAIN_METHOD = os.getenv("TRAIN_METHOD")
TRAIN_ONLY = os.getenv("TRAIN_ONLY", "0").strip().lower() in {"1", "true", "yes", "y", "on"}
EVAL_ONLY = os.getenv("EVAL_ONLY", "0").strip().lower() in {"1", "true", "yes", "y", "on"}
PREPARE_DATA_ONLY = os.getenv("PREPARE_DATA_ONLY", "0").strip().lower() in {"1", "true", "yes", "y", "on"}
TRAIN_SAMPLES = int(os.getenv("TRAIN_SAMPLES", "1200"))
VAL_SAMPLES = int(os.getenv("VAL_SAMPLES", "240"))
TRAIN_LIMIT = int(os.getenv("TRAIN_LIMIT", "0"))
VAL_LIMIT = int(os.getenv("VAL_LIMIT", "0"))
EPOCHS = int(os.getenv("EPOCHS", "20"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "12"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "1e-3"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "1e-4"))
CHANNELS = int(os.getenv("CHANNELS", "16"))
ENCODER_VARIANT = os.getenv("ENCODER_VARIANT", "single")
CORR_RADIUS = int(os.getenv("CORR_RADIUS", "16"))
POINT_SAMPLES = int(os.getenv("POINT_SAMPLES", "192"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "15.0"))
SURVIVAL_THRESHOLD_PX = float(os.getenv("SURVIVAL_THRESHOLD_PX", "2.0"))
VIS_CASES = int(os.getenv("VIS_CASES", "4"))
EVAL_CHUNK_SIZE = int(os.getenv("EVAL_CHUNK_SIZE", "256"))
PLANAR_MOVE_MIN = float(os.getenv("PLANAR_MOVE_MIN", "0.08"))
PLANAR_MOVE_MAX = float(os.getenv("PLANAR_MOVE_MAX", "0.24"))
SAFE_MOVE_MARGIN = float(os.getenv("SAFE_MOVE_MARGIN", "0.92"))
SAFE_SEARCH_STEPS = int(os.getenv("SAFE_SEARCH_STEPS", "5"))

IMAGE_SIZE = 128
FEATURE_STRIDE = 2
FEATURE_SIZE = IMAGE_SIZE // FEATURE_STRIDE
WINDOW = 2 * CORR_RADIUS + 1
NUM_DISPS = WINDOW * WINDOW

METHODS = ["corr_single"]
METHOD_TITLES = {"corr_single": "Correlation Single-Scale"}

FAILURE_KEYS = [
    "no_valid_frame2_match",
    "invalid_triangulation",
    "frame3_outside_test_window",
    "frame3_geometric_inconsistency",
]


@dataclass(frozen=True)
class SupportSequenceSpec:
    source_index: int
    triangulation_index: int
    test_indices: tuple[int, ...]


SUPPORT_SPEC = SupportSequenceSpec(source_index=0, triangulation_index=1, test_indices=(2,))


@dataclass
class EvalCase:
    sample_index: int
    frame1: np.ndarray
    frame2: np.ndarray
    frame3: np.ndarray
    source_img_all: np.ndarray
    source_img_survivors: np.ndarray
    match2_img_survivors: np.ndarray
    reproj3_img_survivors: np.ndarray
    match3_img_survivors: np.ndarray
    gt3_img_survivors: np.ndarray
    pred_world_survivors: np.ndarray
    gt_world_survivors: np.ndarray
    surviving_count: int
    dense_count: int
    failure_counts: dict[str, int]
    mean_survivor_error: float


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def selected_methods() -> list[str]:
    if not TRAIN_METHOD:
        return METHODS
    requested = [name.strip() for name in TRAIN_METHOD.split(",") if name.strip()]
    invalid = [name for name in requested if name not in METHODS]
    if invalid:
        raise ValueError(f"Unknown TRAIN_METHOD values: {invalid}")
    return requested


def device_for_training() -> torch.device:
    if DEVICE_OVERRIDE:
        return torch.device(DEVICE_OVERRIDE)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def experiment_config() -> dict[str, object]:
    return {
        "seed": SEED,
        "train_samples": TRAIN_SAMPLES,
        "val_samples": VAL_SAMPLES,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "channels": CHANNELS,
        "encoder_variant": ENCODER_VARIANT,
        "corr_radius": CORR_RADIUS,
        "point_samples": POINT_SAMPLES,
        "temperature": TEMPERATURE,
        "survival_threshold_px": SURVIVAL_THRESHOLD_PX,
        "eval_chunk_size": EVAL_CHUNK_SIZE,
        "planar_move_min": PLANAR_MOVE_MIN,
        "planar_move_max": PLANAR_MOVE_MAX,
        "safe_move_margin": SAFE_MOVE_MARGIN,
        "support_sequence": {
            "source_index": SUPPORT_SPEC.source_index,
            "triangulation_index": SUPPORT_SPEC.triangulation_index,
            "test_indices": list(SUPPORT_SPEC.test_indices),
        },
        "full_dataset_cache_path": str(FULL_DATASET_CACHE_PATH),
    }


def full_dataset_config() -> dict[str, object]:
    return {
        "seed": SEED,
        "train_samples": TRAIN_SAMPLES,
        "val_samples": VAL_SAMPLES,
        "image_size": IMAGE_SIZE,
        "planar_move_min": PLANAR_MOVE_MIN,
        "planar_move_max": PLANAR_MOVE_MAX,
        "safe_move_margin": SAFE_MOVE_MARGIN,
        "pure_color": True,
        "sequence_length": 3,
        "motion_type": "planar_xy_only",
    }


def subset_data(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    train_limit = TRAIN_LIMIT if TRAIN_LIMIT > 0 else None
    val_limit = VAL_LIMIT if VAL_LIMIT > 0 else None
    trimmed = {}
    for key, value in data.items():
        if key.startswith("train_") and train_limit is not None:
            trimmed[key] = value[:train_limit]
        elif key.startswith("val_") and val_limit is not None:
            trimmed[key] = value[:val_limit]
        else:
            trimmed[key] = value
    return trimmed


def camera_matrix_torch(rotation_c2w: torch.Tensor, translation_w: torch.Tensor) -> torch.Tensor:
    focal = (IMAGE_SIZE / 2.0) / math.tan(math.radians(60.0) / 2.0)
    cx = (IMAGE_SIZE - 1) / 2.0
    cy = (IMAGE_SIZE - 1) / 2.0
    k = torch.tensor(
        [[focal, 0.0, cx], [0.0, -focal, cy], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=rotation_c2w.device,
    )
    r_wc = rotation_c2w.transpose(0, 1)
    t_wc = -r_wc @ translation_w
    return k @ torch.cat([r_wc, t_wc[:, None]], dim=1)


def project_points_torch(points_world: torch.Tensor, pose_r: torch.Tensor, pose_t: torch.Tensor) -> torch.Tensor:
    focal = (IMAGE_SIZE / 2.0) / math.tan(math.radians(60.0) / 2.0)
    cx = (IMAGE_SIZE - 1) / 2.0
    cy = (IMAGE_SIZE - 1) / 2.0
    points_camera = (points_world - pose_t[None, :]) @ pose_r
    z = points_camera[:, 2].clamp_min(1e-6)
    u = focal * (points_camera[:, 0] / z) + cx
    v = cy - focal * (points_camera[:, 1] / z)
    return torch.stack([u, v], dim=1)


def points_in_camera(points_world: torch.Tensor, pose_r: torch.Tensor, pose_t: torch.Tensor) -> torch.Tensor:
    return (points_world - pose_t[None, :]) @ pose_r


def image_to_feature_coords(coords_img: torch.Tensor) -> torch.Tensor:
    return (coords_img - 1.0) / FEATURE_STRIDE


def feature_to_image_coords(coords_feat: torch.Tensor) -> torch.Tensor:
    return coords_feat * FEATURE_STRIDE + 1.0


def pooled_valid_mask(face: torch.Tensor) -> torch.Tensor:
    mask = (face >= 0).float().unsqueeze(1)
    return F.max_pool2d(mask, kernel_size=FEATURE_STRIDE, stride=FEATURE_STRIDE)[:, 0] > 0.5


def sample_map(feat: torch.Tensor, coords_xy: torch.Tensor) -> torch.Tensor:
    if coords_xy.numel() == 0:
        return torch.empty((0, feat.shape[0]), dtype=feat.dtype, device=feat.device)
    x = coords_xy[:, 0]
    y = coords_xy[:, 1]
    grid_x = 2.0 * x / max(FEATURE_SIZE - 1, 1) - 1.0
    grid_y = 2.0 * y / max(FEATURE_SIZE - 1, 1) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1).view(1, -1, 1, 2)
    sampled = F.grid_sample(feat[None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return sampled[0, :, :, 0].transpose(0, 1)


def sample_mask(mask: torch.Tensor, coords_xy: torch.Tensor) -> torch.Tensor:
    if coords_xy.numel() == 0:
        return torch.empty((0,), dtype=torch.float32, device=mask.device)
    values = sample_map(mask[None].float(), coords_xy)
    return values[:, 0]


DISP_XY = torch.stack(
    torch.meshgrid(
        torch.arange(-CORR_RADIUS, CORR_RADIUS + 1, dtype=torch.float32),
        torch.arange(-CORR_RADIUS, CORR_RADIUS + 1, dtype=torch.float32),
        indexing="ij",
    ),
    dim=-1,
).reshape(-1, 2)[:, [1, 0]]


def match_in_frame(
    feat_src: torch.Tensor,
    feat_tgt: torch.Tensor,
    tgt_valid: torch.Tensor,
    source_coords_xy: torch.Tensor,
    search_centers_xy: torch.Tensor,
    scale: torch.Tensor,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if source_coords_xy.numel() == 0:
        empty = torch.empty((0, 2), dtype=torch.float32, device=feat_src.device)
        empty_mask = torch.empty((0,), dtype=torch.bool, device=feat_src.device)
        empty_logits = torch.empty((0, NUM_DISPS), dtype=torch.float32, device=feat_src.device)
        return empty, empty_mask, empty_logits

    ref = F.normalize(sample_map(feat_src, source_coords_xy), dim=1)
    candidate_coords = search_centers_xy[:, None, :] + DISP_XY.to(feat_src.device)[None, :, :]
    flat_coords = candidate_coords.reshape(-1, 2)
    tgt_desc = F.normalize(sample_map(feat_tgt, flat_coords), dim=1).reshape(-1, NUM_DISPS, feat_tgt.shape[0])
    valid = sample_mask(tgt_valid, flat_coords).reshape(-1, NUM_DISPS) > 0.5
    in_bounds = (
        (candidate_coords[..., 0] >= 0.0)
        & (candidate_coords[..., 0] <= FEATURE_SIZE - 1)
        & (candidate_coords[..., 1] >= 0.0)
        & (candidate_coords[..., 1] <= FEATURE_SIZE - 1)
    )
    valid = valid & in_bounds
    logits = torch.einsum("nc,nkc->nk", ref, tgt_desc) * scale
    logits = logits.masked_fill(~valid, -1e4)
    valid_rows = valid.any(dim=1)

    if mode == "soft":
        safe_logits = logits.clone()
        safe_logits[~valid_rows] = 0.0
        probs = torch.softmax(safe_logits, dim=1)
        probs = probs * valid_rows[:, None].to(probs.dtype)
        matched = (probs[..., None] * candidate_coords).sum(dim=1)
        matched = torch.where(valid_rows[:, None], matched, search_centers_xy)
        return matched, valid_rows, logits
    if mode == "argmax":
        argmax = logits.argmax(dim=1)
        matched = candidate_coords[torch.arange(candidate_coords.shape[0], device=feat_src.device), argmax]
        matched[~valid_rows] = search_centers_xy[~valid_rows]
        return matched, valid_rows, logits
    raise ValueError(f"Unknown mode: {mode}")


def triangulate_torch(p1: torch.Tensor, p2: torch.Tensor, x1_img: torch.Tensor, x2_img: torch.Tensor) -> torch.Tensor:
    rows = []
    for idx in range(x1_img.shape[0]):
        a = torch.stack(
            [
                x1_img[idx, 0] * p1[2] - p1[0],
                x1_img[idx, 1] * p1[2] - p1[1],
                x2_img[idx, 0] * p2[2] - p2[0],
                x2_img[idx, 1] * p2[2] - p2[1],
            ],
            dim=0,
        )
        _, _, vh = torch.linalg.svd(a)
        homog = vh[-1]
        denom = torch.where(homog[3].abs() < 1e-6, torch.full_like(homog[3], 1e-6), homog[3])
        rows.append(homog[:3] / denom)
    return torch.stack(rows, dim=0)


def triangulate_from_pair(
    source_img: torch.Tensor,
    match2_img: torch.Tensor,
    pose1_r: torch.Tensor,
    pose1_t: torch.Tensor,
    pose2_r: torch.Tensor,
    pose2_t: torch.Tensor,
) -> torch.Tensor:
    p1 = camera_matrix_torch(pose1_r, pose1_t)
    p2 = camera_matrix_torch(pose2_r, pose2_t)
    return triangulate_torch(p1, p2, source_img, match2_img)


def reproject_to_frame(points_world: torch.Tensor, pose_r: torch.Tensor, pose_t: torch.Tensor) -> torch.Tensor:
    return project_points_torch(points_world, pose_r, pose_t)


def geometric_survival(match3_img: torch.Tensor, reproj3_img: torch.Tensor, threshold_px: float) -> torch.Tensor:
    return torch.linalg.norm(match3_img - reproj3_img, dim=1) < threshold_px


def valid_triangulation_mask(
    points_world: torch.Tensor,
    pose1_r: torch.Tensor,
    pose1_t: torch.Tensor,
    pose2_r: torch.Tensor,
    pose2_t: torch.Tensor,
    pose3_r: torch.Tensor,
    pose3_t: torch.Tensor,
) -> torch.Tensor:
    finite = torch.isfinite(points_world).all(dim=1)
    cam1 = points_in_camera(points_world, pose1_r, pose1_t)[:, 2] > 1e-4
    cam2 = points_in_camera(points_world, pose2_r, pose2_t)[:, 2] > 1e-4
    cam3 = points_in_camera(points_world, pose3_r, pose3_t)[:, 2] > 1e-4
    return finite & cam1 & cam2 & cam3


class TripletDataset(Dataset):
    def __init__(self, split: str, data: dict[str, np.ndarray]) -> None:
        self.frame1 = data[f"{split}_frame1"].astype(np.float32)
        self.frame2 = data[f"{split}_frame2"].astype(np.float32)
        self.frame3 = data[f"{split}_frame3"].astype(np.float32)
        self.depth1 = data[f"{split}_depth1"].astype(np.float32)
        self.face1 = data[f"{split}_face1"].astype(np.int16)
        self.face2 = data[f"{split}_face2"].astype(np.int16)
        self.face3 = data[f"{split}_face3"].astype(np.int16)
        self.pose1_r = data[f"{split}_pose1_r"].astype(np.float32)
        self.pose1_t = data[f"{split}_pose1_t"].astype(np.float32)
        self.pose2_r = data[f"{split}_pose2_r"].astype(np.float32)
        self.pose2_t = data[f"{split}_pose2_t"].astype(np.float32)
        self.pose3_r = data[f"{split}_pose3_r"].astype(np.float32)
        self.pose3_t = data[f"{split}_pose3_t"].astype(np.float32)

    def __len__(self) -> int:
        return len(self.frame1)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "frame1": torch.from_numpy(self.frame1[index]),
            "frame2": torch.from_numpy(self.frame2[index]),
            "frame3": torch.from_numpy(self.frame3[index]),
            "depth1": torch.from_numpy(self.depth1[index]),
            "face1": torch.from_numpy(self.face1[index]),
            "face2": torch.from_numpy(self.face2[index]),
            "face3": torch.from_numpy(self.face3[index]),
            "pose1_r": torch.from_numpy(self.pose1_r[index]),
            "pose1_t": torch.from_numpy(self.pose1_t[index]),
            "pose2_r": torch.from_numpy(self.pose2_r[index]),
            "pose2_t": torch.from_numpy(self.pose2_t[index]),
            "pose3_r": torch.from_numpy(self.pose3_r[index]),
            "pose3_t": torch.from_numpy(self.pose3_t[index]),
        }


PLANAR_DIRECTIONS = [
    np.array([1.0, 0.0, 0.0], dtype=np.float32),
    np.array([-1.0, 0.0, 0.0], dtype=np.float32),
    np.array([0.0, 1.0, 0.0], dtype=np.float32),
    np.array([0.0, -1.0, 0.0], dtype=np.float32),
]


def planar_motion(direction: np.ndarray, magnitude: float) -> np.ndarray:
    return np.array([direction[0] * magnitude, direction[1] * magnitude, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)


def render_if_valid(renderer: CubeRenderer, pose: CameraPose) -> tuple[np.ndarray, dict[str, np.ndarray | float | int]] | None:
    image, meta = renderer.render(pose)
    if not pose_is_valid(meta, renderer.image_size):
        return None
    return image, meta


def safe_triplet_for_motion(
    renderer: CubeRenderer,
    pose1: CameraPose,
    direction: np.ndarray,
    magnitude: float,
) -> tuple[CameraPose, np.ndarray, dict[str, np.ndarray | float | int], CameraPose, np.ndarray, dict[str, np.ndarray | float | int]] | None:
    motion = planar_motion(direction, magnitude)
    pose2 = renderer.apply_relative_motion(pose1, motion)
    rendered2 = render_if_valid(renderer, pose2)
    if rendered2 is None:
        return None
    img2, meta2 = rendered2
    pose3 = renderer.apply_relative_motion(pose2, motion)
    rendered3 = render_if_valid(renderer, pose3)
    if rendered3 is None:
        return None
    img3, meta3 = rendered3
    return pose2, img2, meta2, pose3, img3, meta3


def choose_safe_planar_triplet(
    renderer: CubeRenderer,
    pose1: CameraPose,
    rng: np.random.Generator,
) -> tuple[CameraPose, np.ndarray, dict[str, np.ndarray | float | int], CameraPose, np.ndarray, dict[str, np.ndarray | float | int]] | None:
    directions = list(PLANAR_DIRECTIONS)
    rng.shuffle(directions)
    for direction in directions:
        base_triplet = safe_triplet_for_motion(renderer, pose1, direction, PLANAR_MOVE_MIN)
        if base_triplet is None:
            continue
        low = PLANAR_MOVE_MIN
        high = PLANAR_MOVE_MAX
        for _ in range(SAFE_SEARCH_STEPS):
            mid = 0.5 * (low + high)
            if safe_triplet_for_motion(renderer, pose1, direction, mid) is not None:
                low = mid
            else:
                high = mid
        safe_upper = min(PLANAR_MOVE_MAX, low * SAFE_MOVE_MARGIN)
        if safe_upper <= PLANAR_MOVE_MIN:
            return base_triplet
        for _ in range(4):
            magnitude = float(rng.uniform(PLANAR_MOVE_MIN, safe_upper))
            triplet = safe_triplet_for_motion(renderer, pose1, direction, magnitude)
            if triplet is not None:
                return triplet
        return safe_triplet_for_motion(renderer, pose1, direction, safe_upper)
    return None


def generate_triplet_dataset(renderer: CubeRenderer) -> dict[str, np.ndarray]:
    if FULL_DATASET_CACHE_PATH.exists():
        cached = np.load(FULL_DATASET_CACHE_PATH, allow_pickle=True)
        if "__config_json__" in cached.files:
            cached_config = json.loads(str(cached["__config_json__"].item()))
            if cached_config == full_dataset_config():
                print(f"Loading triplet dataset from {FULL_DATASET_CACHE_PATH}")
                return {key: cached[key] for key in cached.files if key != "__config_json__"}

    total = TRAIN_SAMPLES + VAL_SAMPLES
    rng = np.random.default_rng(SEED)
    frame1 = np.zeros((total, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    frame2 = np.zeros_like(frame1)
    frame3 = np.zeros_like(frame1)
    depth1 = np.zeros((total, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    face1 = np.full((total, IMAGE_SIZE, IMAGE_SIZE), -1, dtype=np.int16)
    face2 = np.full_like(face1, -1)
    face3 = np.full_like(face1, -1)
    pose1_r = np.zeros((total, 3, 3), dtype=np.float32)
    pose1_t = np.zeros((total, 3), dtype=np.float32)
    pose2_r = np.zeros((total, 3, 3), dtype=np.float32)
    pose2_t = np.zeros((total, 3), dtype=np.float32)
    pose3_r = np.zeros((total, 3, 3), dtype=np.float32)
    pose3_t = np.zeros((total, 3), dtype=np.float32)

    idx = 0
    attempts = 0
    progress = tqdm(total=total, desc="Generating prior-structured triplet dataset", leave=False)
    while idx < total:
        attempts += 1
        p1 = renderer.sample_pose(rng)
        img1, meta1 = renderer.render(p1)
        if not pose_is_valid(meta1, renderer.image_size):
            continue

        triplet = choose_safe_planar_triplet(renderer, p1, rng)
        if triplet is None:
            continue
        p2, img2, meta2, p3, img3, meta3 = triplet

        frame1[idx] = np.transpose(img1, (2, 0, 1)).astype(np.float32)
        frame2[idx] = np.transpose(img2, (2, 0, 1)).astype(np.float32)
        frame3[idx] = np.transpose(img3, (2, 0, 1)).astype(np.float32)
        depth1[idx] = np.asarray(meta1["depth_buffer"], dtype=np.float32)
        face1[idx] = np.asarray(meta1["face_buffer"], dtype=np.int16)
        face2[idx] = np.asarray(meta2["face_buffer"], dtype=np.int16)
        face3[idx] = np.asarray(meta3["face_buffer"], dtype=np.int16)
        pose1_r[idx] = p1.rotation_c2w
        pose1_t[idx] = p1.translation_w
        pose2_r[idx] = p2.rotation_c2w
        pose2_t[idx] = p2.translation_w
        pose3_r[idx] = p3.rotation_c2w
        pose3_t[idx] = p3.translation_w
        idx += 1
        progress.update(1)
    progress.close()
    print(f"Accepted {total} triplets after {attempts} pose proposals.")

    payload = {
        "train_frame1": frame1[:TRAIN_SAMPLES],
        "train_frame2": frame2[:TRAIN_SAMPLES],
        "train_frame3": frame3[:TRAIN_SAMPLES],
        "train_depth1": depth1[:TRAIN_SAMPLES],
        "train_face1": face1[:TRAIN_SAMPLES],
        "train_face2": face2[:TRAIN_SAMPLES],
        "train_face3": face3[:TRAIN_SAMPLES],
        "train_pose1_r": pose1_r[:TRAIN_SAMPLES],
        "train_pose1_t": pose1_t[:TRAIN_SAMPLES],
        "train_pose2_r": pose2_r[:TRAIN_SAMPLES],
        "train_pose2_t": pose2_t[:TRAIN_SAMPLES],
        "train_pose3_r": pose3_r[:TRAIN_SAMPLES],
        "train_pose3_t": pose3_t[:TRAIN_SAMPLES],
        "val_frame1": frame1[TRAIN_SAMPLES:],
        "val_frame2": frame2[TRAIN_SAMPLES:],
        "val_frame3": frame3[TRAIN_SAMPLES:],
        "val_depth1": depth1[TRAIN_SAMPLES:],
        "val_face1": face1[TRAIN_SAMPLES:],
        "val_face2": face2[TRAIN_SAMPLES:],
        "val_face3": face3[TRAIN_SAMPLES:],
        "val_pose1_r": pose1_r[TRAIN_SAMPLES:],
        "val_pose1_t": pose1_t[TRAIN_SAMPLES:],
        "val_pose2_r": pose2_r[TRAIN_SAMPLES:],
        "val_pose2_t": pose2_t[TRAIN_SAMPLES:],
        "val_pose3_r": pose3_r[TRAIN_SAMPLES:],
        "val_pose3_t": pose3_t[TRAIN_SAMPLES:],
        "__config_json__": np.array(json.dumps(full_dataset_config()), dtype=np.str_),
    }
    np.savez_compressed(FULL_DATASET_CACHE_PATH, **payload)
    return {key: value for key, value in payload.items() if key != "__config_json__"}


class SingleScaleEncoder(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, channels, kernel_size=7, padding=3)
        self.act = nn.GELU()
        self.pool = nn.MaxPool2d(2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.pool(self.act(self.conv(images)))


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


class PyramidFusionEncoder(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        c = channels
        self.stem_conv = nn.Conv2d(3, c, kernel_size=7, padding=3)
        self.stem_act = nn.GELU()
        self.stem_pool = nn.MaxPool2d(2)

        self.down1 = ConvBlock(c, c * 2, stride=2)      # 32x32
        self.down2 = ConvBlock(c * 2, c * 4, stride=2)  # 16x16
        self.down3 = ConvBlock(c * 4, c * 4, stride=2)  # 8x8
        self.down4 = ConvBlock(c * 4, c * 4, stride=2)  # 4x4

        self.proj0 = nn.Conv2d(c, c, kernel_size=1)
        self.proj1 = nn.Conv2d(c * 2, c, kernel_size=1)
        self.proj2 = nn.Conv2d(c * 4, c, kernel_size=1)
        self.proj3 = nn.Conv2d(c * 4, c, kernel_size=1)
        self.proj4 = nn.Conv2d(c * 4, c, kernel_size=1)
        self.fuse = nn.Sequential(
            nn.Conv2d(c * 5, c * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(c * 2, c, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x0 = self.stem_pool(self.stem_act(self.stem_conv(images)))  # 64x64
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x4 = self.down4(x3)

        target_size = x0.shape[-2:]
        feats = [
            self.proj0(x0),
            F.interpolate(self.proj1(x1), size=target_size, mode="bilinear", align_corners=True),
            F.interpolate(self.proj2(x2), size=target_size, mode="bilinear", align_corners=True),
            F.interpolate(self.proj3(x3), size=target_size, mode="bilinear", align_corners=True),
            F.interpolate(self.proj4(x4), size=target_size, mode="bilinear", align_corners=True),
        ]
        return self.fuse(torch.cat(feats, dim=1))


class CorrelationTripletModel(nn.Module):
    def __init__(self, method: str, channels: int = CHANNELS, encoder_variant: str | None = None) -> None:
        super().__init__()
        if method != "corr_single":
            raise ValueError(f"Unknown method: {method}")
        self.method = method
        self.encoder_variant = encoder_variant or ENCODER_VARIANT
        if self.encoder_variant == "single":
            self.encoder = SingleScaleEncoder(channels)
        elif self.encoder_variant == "pyramid_fusion":
            self.encoder = PyramidFusionEncoder(channels)
        else:
            raise ValueError(f"Unknown ENCODER_VARIANT: {self.encoder_variant}")
        self.logit_scale = nn.Parameter(torch.tensor(math.log(TEMPERATURE), dtype=torch.float32))

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)

    def correlation_scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(1.0, 100.0)


def source_world_from_cell(
    depth1: torch.Tensor,
    face1: torch.Tensor,
    pose1_r: torch.Tensor,
    pose1_t: torch.Tensor,
    cell_y: int,
    cell_x: int,
    renderer: CubeRenderer,
) -> torch.Tensor | None:
    ys = [cell_y * FEATURE_STRIDE, cell_y * FEATURE_STRIDE + 1]
    xs = [cell_x * FEATURE_STRIDE, cell_x * FEATURE_STRIDE + 1]
    worlds = []
    pose = CameraPose(pose1_r.detach().cpu().numpy(), pose1_t.detach().cpu().numpy())
    for py in ys:
        for px in xs:
            if py >= IMAGE_SIZE or px >= IMAGE_SIZE:
                continue
            if int(face1[py, px].item()) < 0:
                continue
            depth = float(depth1[py, px].item())
            if not math.isfinite(depth) or depth <= renderer.near:
                continue
            worlds.append(torch.from_numpy(renderer.backproject_pixel(px + 0.5, py + 0.5, depth, pose)).to(depth1.device))
    if not worlds:
        return None
    return torch.stack(worlds, dim=0).mean(dim=0)


def sample_training_candidates(
    depth1: torch.Tensor,
    face1: torch.Tensor,
    valid1: torch.Tensor,
    valid2: torch.Tensor,
    valid3: torch.Tensor,
    pose1_r: torch.Tensor,
    pose1_t: torch.Tensor,
    pose2_r: torch.Tensor,
    pose2_t: torch.Tensor,
    pose3_r: torch.Tensor,
    pose3_t: torch.Tensor,
    renderer: CubeRenderer,
    generator: torch.Generator,
) -> torch.Tensor:
    coords = torch.nonzero(valid1, as_tuple=False)
    if len(coords) == 0:
        return torch.empty((0, 2), dtype=torch.float32, device=valid1.device)

    order = torch.randperm(len(coords), generator=generator, device=valid1.device)
    coords = coords[order]
    src_list = []
    for yx in coords:
        if len(src_list) >= POINT_SAMPLES:
            break
        y = int(yx[0].item())
        x = int(yx[1].item())
        world = source_world_from_cell(depth1, face1, pose1_r, pose1_t, y, x, renderer)
        if world is None:
            continue
        gt2_img = project_points_torch(world[None, :], pose2_r, pose2_t)[0]
        gt3_img = project_points_torch(world[None, :], pose3_r, pose3_t)[0]
        gt2_feat = image_to_feature_coords(gt2_img)
        gt3_feat = image_to_feature_coords(gt3_img)
        if not (0.0 <= gt2_feat[0] < FEATURE_SIZE and 0.0 <= gt2_feat[1] < FEATURE_SIZE):
            continue
        if not (0.0 <= gt3_feat[0] < FEATURE_SIZE and 0.0 <= gt3_feat[1] < FEATURE_SIZE):
            continue
        if max(abs(float(gt2_feat[0] - x)), abs(float(gt2_feat[1] - y))) > CORR_RADIUS:
            continue
        if float(sample_mask(valid2, gt2_feat[None])[0].item()) <= 0.5:
            continue
        if float(sample_mask(valid3, gt3_feat[None])[0].item()) <= 0.5:
            continue
        src_list.append(torch.tensor([float(x), float(y)], dtype=torch.float32, device=valid1.device))

    if not src_list:
        return torch.empty((0, 2), dtype=torch.float32, device=valid1.device)
    return torch.stack(src_list, dim=0)


def build_dense_candidate_grid(device: torch.device) -> torch.Tensor:
    ys, xs = torch.meshgrid(
        torch.arange(FEATURE_SIZE, dtype=torch.float32, device=device),
        torch.arange(FEATURE_SIZE, dtype=torch.float32, device=device),
        indexing="ij",
    )
    return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=1)


def compute_batch_loss(
    model: CorrelationTripletModel,
    batch: dict[str, torch.Tensor],
    renderer: CubeRenderer,
    generator: torch.Generator,
) -> tuple[torch.Tensor, dict[str, float]]:
    frame1 = batch["frame1"]
    frame2 = batch["frame2"]
    frame3 = batch["frame3"]
    depth1 = batch["depth1"]
    face1 = batch["face1"]
    face2 = batch["face2"]
    face3 = batch["face3"]
    pose1_r = batch["pose1_r"]
    pose1_t = batch["pose1_t"]
    pose2_r = batch["pose2_r"]
    pose2_t = batch["pose2_t"]
    pose3_r = batch["pose3_r"]
    pose3_t = batch["pose3_t"]

    feat1 = model.encode(frame1)
    feat2 = model.encode(frame2)
    feat3 = model.encode(frame3)
    valid1 = pooled_valid_mask(face1)
    valid2 = pooled_valid_mask(face2)
    valid3 = pooled_valid_mask(face3)
    scale = model.correlation_scale()

    losses = []
    point_count = 0
    for b in range(frame1.shape[0]):
        src_feat = sample_training_candidates(
            depth1[b],
            face1[b],
            valid1[b],
            valid2[b],
            valid3[b],
            pose1_r[b],
            pose1_t[b],
            pose2_r[b],
            pose2_t[b],
            pose3_r[b],
            pose3_t[b],
            renderer,
            generator,
        )
        if src_feat.shape[0] == 0:
            continue

        match2_feat, valid_match2, _ = match_in_frame(feat1[b], feat2[b], valid2[b], src_feat, src_feat, scale, mode="soft")
        if not valid_match2.any():
            continue
        src_feat = src_feat[valid_match2]
        match2_feat = match2_feat[valid_match2]

        src_img = feature_to_image_coords(src_feat)
        match2_img = feature_to_image_coords(match2_feat)
        pred_world = triangulate_from_pair(src_img, match2_img, pose1_r[b], pose1_t[b], pose2_r[b], pose2_t[b])
        valid_world = valid_triangulation_mask(pred_world, pose1_r[b], pose1_t[b], pose2_r[b], pose2_t[b], pose3_r[b], pose3_t[b])
        if not valid_world.any():
            continue
        src_feat = src_feat[valid_world]
        pred_world = pred_world[valid_world]

        reproj3_img = reproject_to_frame(pred_world, pose3_r[b], pose3_t[b])
        reproj3_feat = image_to_feature_coords(reproj3_img)
        center_in_bounds = (
            (reproj3_feat[:, 0] >= 0.0)
            & (reproj3_feat[:, 0] <= FEATURE_SIZE - 1)
            & (reproj3_feat[:, 1] >= 0.0)
            & (reproj3_feat[:, 1] <= FEATURE_SIZE - 1)
        )
        if not center_in_bounds.any():
            continue
        src_feat = src_feat[center_in_bounds]
        reproj3_feat = reproj3_feat[center_in_bounds]
        reproj3_img = reproj3_img[center_in_bounds]

        match3_feat, valid_match3, _ = match_in_frame(feat1[b], feat3[b], valid3[b], src_feat, reproj3_feat, scale, mode="soft")
        if not valid_match3.any():
            continue
        match3_img = feature_to_image_coords(match3_feat[valid_match3])
        reproj3_img = reproj3_img[valid_match3]

        error = F.smooth_l1_loss(match3_img, reproj3_img, reduction="none").mean(dim=1)
        losses.append(error.mean())
        point_count += int(error.numel())

    if not losses:
        zero = frame1.sum() * 0.0
        return zero, {"reprojection_loss": 0.0, "point_count": 0.0}
    loss = torch.stack(losses).mean()
    return loss, {"reprojection_loss": float(loss.item()), "point_count": float(point_count)}


def evaluate_training_loss(
    model: CorrelationTripletModel,
    loader: DataLoader,
    device: torch.device,
    renderer: CubeRenderer,
    generator: torch.Generator,
) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "reprojection_loss": 0.0, "point_count": 0.0}
    seen = 0
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss, metrics = compute_batch_loss(model, batch, renderer, generator)
            batch_size = batch["frame1"].shape[0]
            seen += batch_size
            totals["loss"] += float(loss.item()) * batch_size
            for key, value in metrics.items():
                totals[key] += float(value) * batch_size
    return {key: value / max(seen, 1) for key, value in totals.items()}


def train_one_method(
    method: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    renderer: CubeRenderer,
) -> tuple[CorrelationTripletModel, dict[str, float], list[dict[str, float]]]:
    model = CorrelationTripletModel(method=method, channels=CHANNELS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best_state = None
    best_val = float("inf")
    history = []
    generator = torch.Generator(device=device if device.type == "cuda" else "cpu")
    generator.manual_seed(SEED + 17)

    for epoch in range(EPOCHS):
        model.train()
        train_totals = {"loss": 0.0, "reprojection_loss": 0.0, "point_count": 0.0}
        seen = 0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = compute_batch_loss(model, batch, renderer, generator)
            loss.backward()
            optimizer.step()

            batch_size = batch["frame1"].shape[0]
            seen += batch_size
            train_totals["loss"] += float(loss.item()) * batch_size
            for key, value in metrics.items():
                train_totals[key] += float(value) * batch_size

        val_metrics = evaluate_training_loss(model, val_loader, device, renderer, generator)
        record = {"epoch": epoch + 1}
        for key, value in train_totals.items():
            record[f"train_{key}"] = value / max(seen, 1)
        for key, value in val_metrics.items():
            record[f"val_{key}"] = value
        history.append(record)
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    final_metrics = evaluate_training_loss(model, val_loader, device, renderer, generator)
    return model, final_metrics, history


def gt_world_for_sources(
    src_feat: torch.Tensor,
    depth1: torch.Tensor,
    face1: torch.Tensor,
    pose1_r: torch.Tensor,
    pose1_t: torch.Tensor,
    renderer: CubeRenderer,
) -> tuple[torch.Tensor, torch.Tensor]:
    worlds = []
    valid = []
    for coord in src_feat:
        x = int(round(float(coord[0].item())))
        y = int(round(float(coord[1].item())))
        world = source_world_from_cell(depth1, face1, pose1_r, pose1_t, y, x, renderer)
        if world is None:
            worlds.append(torch.zeros(3, dtype=torch.float32, device=src_feat.device))
            valid.append(False)
        else:
            worlds.append(world)
            valid.append(True)
    if not worlds:
        return torch.empty((0, 3), dtype=torch.float32, device=src_feat.device), torch.empty((0,), dtype=torch.bool, device=src_feat.device)
    return torch.stack(worlds, dim=0), torch.tensor(valid, dtype=torch.bool, device=src_feat.device)


def evaluate_item(
    model: CorrelationTripletModel,
    item: dict[str, torch.Tensor],
    renderer: CubeRenderer,
) -> tuple[dict[str, float], EvalCase]:
    frame1 = item["frame1"]
    frame2 = item["frame2"]
    frame3 = item["frame3"]
    depth1 = item["depth1"]
    face1 = item["face1"]
    face2 = item["face2"]
    face3 = item["face3"]
    pose1_r = item["pose1_r"]
    pose1_t = item["pose1_t"]
    pose2_r = item["pose2_r"]
    pose2_t = item["pose2_t"]
    pose3_r = item["pose3_r"]
    pose3_t = item["pose3_t"]

    feat1 = model.encode(frame1[None])[0]
    feat2 = model.encode(frame2[None])[0]
    feat3 = model.encode(frame3[None])[0]
    valid2 = pooled_valid_mask(face2[None])[0]
    valid3 = pooled_valid_mask(face3[None])[0]
    scale = model.correlation_scale()

    dense_src_feat = build_dense_candidate_grid(frame1.device)
    dense_count = int(dense_src_feat.shape[0])
    failure_counts = {key: 0 for key in FAILURE_KEYS}

    survivor_sources = []
    survivor_match2 = []
    survivor_reproj3 = []
    survivor_match3 = []
    survivor_pred_world = []
    survivor_gt_world = []
    survivor_gt3 = []
    survivor_errors = []
    valid_frame2_total = 0

    for start in range(0, dense_count, EVAL_CHUNK_SIZE):
        src_feat = dense_src_feat[start : start + EVAL_CHUNK_SIZE]
        match2_feat, valid_match2, _ = match_in_frame(feat1, feat2, valid2, src_feat, src_feat, scale, mode="argmax")
        failure_counts["no_valid_frame2_match"] += int((~valid_match2).sum().item())
        valid_frame2_total += int(valid_match2.sum().item())
        if not valid_match2.any():
            continue

        src_valid = src_feat[valid_match2]
        match2_valid = match2_feat[valid_match2]
        src_img = feature_to_image_coords(src_valid)
        match2_img = feature_to_image_coords(match2_valid)
        pred_world = triangulate_from_pair(src_img, match2_img, pose1_r, pose1_t, pose2_r, pose2_t)
        valid_world = valid_triangulation_mask(pred_world, pose1_r, pose1_t, pose2_r, pose2_t, pose3_r, pose3_t)
        failure_counts["invalid_triangulation"] += int((~valid_world).sum().item())
        if not valid_world.any():
            continue

        src_valid = src_valid[valid_world]
        match2_valid = match2_valid[valid_world]
        match2_img = match2_img[valid_world]
        pred_world = pred_world[valid_world]

        reproj3_img = reproject_to_frame(pred_world, pose3_r, pose3_t)
        reproj3_feat = image_to_feature_coords(reproj3_img)
        center_in_bounds = (
            (reproj3_feat[:, 0] >= 0.0)
            & (reproj3_feat[:, 0] <= FEATURE_SIZE - 1)
            & (reproj3_feat[:, 1] >= 0.0)
            & (reproj3_feat[:, 1] <= FEATURE_SIZE - 1)
        )
        failure_counts["frame3_outside_test_window"] += int((~center_in_bounds).sum().item())
        if not center_in_bounds.any():
            continue

        src_valid = src_valid[center_in_bounds]
        match2_valid = match2_valid[center_in_bounds]
        match2_img = match2_img[center_in_bounds]
        pred_world = pred_world[center_in_bounds]
        reproj3_feat = reproj3_feat[center_in_bounds]
        reproj3_img = reproj3_img[center_in_bounds]

        match3_feat, valid_match3, _ = match_in_frame(feat1, feat3, valid3, src_valid, reproj3_feat, scale, mode="argmax")
        failure_counts["frame3_outside_test_window"] += int((~valid_match3).sum().item())
        if not valid_match3.any():
            continue

        src_valid = src_valid[valid_match3]
        match2_valid = match2_valid[valid_match3]
        match2_img = match2_img[valid_match3]
        pred_world = pred_world[valid_match3]
        reproj3_img = reproj3_img[valid_match3]
        match3_img = feature_to_image_coords(match3_feat[valid_match3])

        survive = geometric_survival(match3_img, reproj3_img, SURVIVAL_THRESHOLD_PX)
        failure_counts["frame3_geometric_inconsistency"] += int((~survive).sum().item())
        if not survive.any():
            continue

        src_survive = src_valid[survive]
        match2_survive = match2_img[survive]
        pred_world_survive = pred_world[survive]
        reproj3_survive = reproj3_img[survive]
        match3_survive = match3_img[survive]

        gt_world_chunk, gt_valid_chunk = gt_world_for_sources(src_survive, depth1, face1, pose1_r, pose1_t, renderer)
        gt3_chunk = reproject_to_frame(gt_world_chunk, pose3_r, pose3_t)
        gt_valid_chunk = gt_valid_chunk & torch.isfinite(gt_world_chunk).all(dim=1)
        if gt_valid_chunk.any():
            pred_eval = pred_world_survive[gt_valid_chunk]
            gt_eval = gt_world_chunk[gt_valid_chunk]
            gt3_eval = gt3_chunk[gt_valid_chunk]
            per_point_error = torch.linalg.norm(pred_eval - gt_eval, dim=1)
            survivor_pred_world.append(pred_eval.detach().cpu().numpy())
            survivor_gt_world.append(gt_eval.detach().cpu().numpy())
            survivor_gt3.append(gt3_eval.detach().cpu().numpy())
            survivor_errors.append(per_point_error.detach().cpu().numpy())
        survivor_sources.append(feature_to_image_coords(src_survive).detach().cpu().numpy())
        survivor_match2.append(match2_survive.detach().cpu().numpy())
        survivor_reproj3.append(reproj3_survive.detach().cpu().numpy())
        survivor_match3.append(match3_survive.detach().cpu().numpy())

    def concat_or_empty(arrays: list[np.ndarray], dim2: int) -> np.ndarray:
        if not arrays:
            return np.empty((0, dim2), dtype=np.float32)
        return np.concatenate(arrays, axis=0)

    source_img_survivors = concat_or_empty(survivor_sources, 2)
    match2_img_survivors = concat_or_empty(survivor_match2, 2)
    reproj3_img_survivors = concat_or_empty(survivor_reproj3, 2)
    match3_img_survivors = concat_or_empty(survivor_match3, 2)
    pred_world_survivors = concat_or_empty(survivor_pred_world, 3)
    gt_world_survivors = concat_or_empty(survivor_gt_world, 3)
    gt3_img_survivors = concat_or_empty(survivor_gt3, 2)
    all_errors = np.concatenate(survivor_errors, axis=0) if survivor_errors else np.empty((0,), dtype=np.float32)
    reproj_errors = (
        np.linalg.norm(match3_img_survivors - reproj3_img_survivors, axis=1)
        if len(match3_img_survivors)
        else np.empty((0,), dtype=np.float32)
    )

    surviving_count = int(len(source_img_survivors))
    survival_rate = float(surviving_count / max(dense_count, 1))
    gt_eval_count = int(len(all_errors))
    metrics = {
        "dense_candidate_count": float(dense_count),
        "valid_frame2_count": float(valid_frame2_total),
        "surviving_count": float(surviving_count),
        "survival_rate": survival_rate,
        "triangulation_mae": float(np.mean(all_errors)) if gt_eval_count > 0 else float("nan"),
        "frame3_reprojection_match_error": float(np.mean(reproj_errors)) if len(reproj_errors) > 0 else float("nan"),
        "gt_evaluable_survivor_count": float(gt_eval_count),
    }
    for key in FAILURE_KEYS:
        metrics[key] = float(failure_counts[key])

    case = EvalCase(
        sample_index=-1,
        frame1=frame1.detach().cpu().numpy(),
        frame2=frame2.detach().cpu().numpy(),
        frame3=frame3.detach().cpu().numpy(),
        source_img_all=feature_to_image_coords(dense_src_feat).detach().cpu().numpy(),
        source_img_survivors=source_img_survivors,
        match2_img_survivors=match2_img_survivors,
        reproj3_img_survivors=reproj3_img_survivors,
        match3_img_survivors=match3_img_survivors,
        gt3_img_survivors=gt3_img_survivors,
        pred_world_survivors=pred_world_survivors,
        gt_world_survivors=gt_world_survivors,
        surviving_count=surviving_count,
        dense_count=dense_count,
        failure_counts=failure_counts,
        mean_survivor_error=float(np.mean(all_errors)) if gt_eval_count > 0 else float("nan"),
    )
    return metrics, case


def evaluate_method(
    method: str,
    model: CorrelationTripletModel,
    dataset: TripletDataset,
    device: torch.device,
    renderer: CubeRenderer,
) -> tuple[dict[str, float], list[EvalCase]]:
    aggregate = {key: [] for key in ["dense_candidate_count", "valid_frame2_count", "surviving_count", "survival_rate", "triangulation_mae", "frame3_reprojection_match_error", "gt_evaluable_survivor_count"] + FAILURE_KEYS}
    cases: list[EvalCase] = []
    model.eval()
    with torch.no_grad():
        for idx in range(len(dataset)):
            item = {key: value.to(device) for key, value in dataset[idx].items()}
            result, case = evaluate_item(model, item, renderer)
            for key in aggregate:
                if math.isfinite(result[key]):
                    aggregate[key].append(result[key])
            case.sample_index = idx
            cases.append(case)
    reduced = {key: float(np.mean(values)) if values else float("nan") for key, values in aggregate.items()}
    reduced["method"] = method
    return reduced, cases


def choose_case_examples(cases: list[EvalCase]) -> list[EvalCase]:
    if not cases:
        return []
    best = max(cases, key=lambda case: case.surviving_count)
    worst = min(cases, key=lambda case: case.surviving_count)
    chosen = [best]
    if worst.sample_index != best.sample_index:
        chosen.append(worst)
    return chosen[:VIS_CASES]


def set_axes_equal(ax) -> None:
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])
    radius = 0.5 * max(x_range, y_range, z_range, 1e-3)
    x_mid = np.mean(x_limits)
    y_mid = np.mean(y_limits)
    z_mid = np.mean(z_limits)
    ax.set_xlim3d([x_mid - radius, x_mid + radius])
    ax.set_ylim3d([y_mid - radius, y_mid + radius])
    ax.set_zlim3d([z_mid - radius, z_mid + radius])


def plot_case_grid(method: str, cases: list[EvalCase], path: Path) -> None:
    chosen = choose_case_examples(cases)
    rows = len(chosen)
    if rows == 0:
        return
    fig = plt.figure(figsize=(15, 5.0 * rows), constrained_layout=True)
    grid = fig.add_gridspec(rows, 4)
    for row, case in enumerate(chosen):
        ax0 = fig.add_subplot(grid[row, 0])
        ax1 = fig.add_subplot(grid[row, 1])
        ax2 = fig.add_subplot(grid[row, 2])
        ax3 = fig.add_subplot(grid[row, 3], projection="3d")

        ax0.imshow(np.transpose(case.frame1, (1, 2, 0)))
        ax0.scatter(case.source_img_all[:, 0], case.source_img_all[:, 1], s=3, c="lightgray", alpha=0.35)
        if len(case.source_img_survivors):
            ax0.scatter(case.source_img_survivors[:, 0], case.source_img_survivors[:, 1], s=14, c="#ff7043")
        ax0.set_title(
            f"sample {case.sample_index}\nframe1 dense candidates ({case.surviving_count}/{case.dense_count} survive)"
        )
        ax0.axis("off")

        ax1.imshow(np.transpose(case.frame2, (1, 2, 0)))
        if len(case.match2_img_survivors):
            ax1.scatter(case.match2_img_survivors[:, 0], case.match2_img_survivors[:, 1], s=14, c="#29b6f6")
        ax1.set_title("frame2 strict matches used for triangulation")
        ax1.axis("off")

        ax2.imshow(np.transpose(case.frame3, (1, 2, 0)))
        if len(case.gt3_img_survivors):
            ax2.scatter(case.gt3_img_survivors[:, 0], case.gt3_img_survivors[:, 1], facecolors="none", edgecolors="lime", s=36, linewidths=1.0, label="GT")
        if len(case.reproj3_img_survivors):
            ax2.scatter(case.reproj3_img_survivors[:, 0], case.reproj3_img_survivors[:, 1], c="#29b6f6", s=18, label="reproj")
        if len(case.match3_img_survivors):
            ax2.scatter(case.match3_img_survivors[:, 0], case.match3_img_survivors[:, 1], c="#ff7043", marker="x", s=20, linewidths=1.0, label="strict match")
        ax2.set_title("frame3 reprojection vs independent match")
        ax2.axis("off")
        if row == 0 and (len(case.match3_img_survivors) or len(case.reproj3_img_survivors) or len(case.gt3_img_survivors)):
            ax2.legend(loc="lower right", fontsize=8, frameon=True)

        if len(case.pred_world_survivors) and len(case.gt_world_survivors):
            ax3.scatter(case.gt_world_survivors[:, 0], case.gt_world_survivors[:, 1], case.gt_world_survivors[:, 2], c="lime", s=18, label="GT 3D")
            ax3.scatter(case.pred_world_survivors[:, 0], case.pred_world_survivors[:, 1], case.pred_world_survivors[:, 2], c="#ff7043", s=16, marker="x", label="pred 3D")
            for gt, pred in zip(case.gt_world_survivors, case.pred_world_survivors):
                ax3.plot([gt[0], pred[0]], [gt[1], pred[1]], [gt[2], pred[2]], color="gray", alpha=0.25, linewidth=0.8)
            set_axes_equal(ax3)
        ax3.set_title(f"3D comparison\nmean survivor err={case.mean_survivor_error:.3f}")
        ax3.set_xlabel("x")
        ax3.set_ylabel("y")
        ax3.set_zlabel("z")
        if row == 0 and len(case.pred_world_survivors) and len(case.gt_world_survivors):
            ax3.legend(loc="upper left", fontsize=8)

    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_checkpoint(method: str, model: CorrelationTripletModel, train_metrics: dict[str, float], history: list[dict[str, float]]) -> None:
    torch.save(
        {
            "config": experiment_config(),
            "method": method,
            "state_dict": model.state_dict(),
            "train_metrics": train_metrics,
            "history": history,
        },
        CHECKPOINT_DIR / f"{method}.pt",
    )


def load_checkpoint(method: str, device: torch.device) -> tuple[CorrelationTripletModel, dict[str, float], list[dict[str, float]]]:
    payload = torch.load(CHECKPOINT_DIR / f"{method}.pt", map_location="cpu")
    model = CorrelationTripletModel(
        method=method,
        channels=payload["config"]["channels"],
        encoder_variant=payload["config"].get("encoder_variant", "single"),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    return model, payload["train_metrics"], payload["history"]


def build_report(
    methods: list[str],
    train_metrics: dict[str, dict[str, float]],
    eval_metrics: dict[str, dict[str, float]],
    case_images: dict[str, str],
) -> str:
    lines = [
        "# Prior-Structured 3-Frame Sparse Reconstruction",
        "",
        "## Setup",
        "",
        "- Environment: pure-color cube.",
        "- Known camera motion with 3 selected visible frames.",
        "- Motion constraint: only local-camera-plane translation (`tx/ty`), no `tz`, no rotation.",
        f"- Per-step planar motion range: `{PLANAR_MOVE_MIN:.2f} ~ {PLANAR_MOVE_MAX:.2f}` (further clipped by per-pose safe limits).",
        "- Dense-candidate-first pipeline: every pooled grid location in `frame1` is a candidate at evaluation time.",
        "- Chosen triangulation pair: `frame1` and `frame2`.",
        "- `frame3` observation is defined independently for the same `frame1` source candidate.",
        "- Matching rule: bounded local correspondence with cosine similarity.",
        "- Training uses a soft differentiable relaxation of bounded local matching.",
        "- Evaluation uses strict local-window `argmax`.",
        f"- Geometric survival rule: keep a candidate iff `||m_geom(frame3) - m_match(frame3)|| < {SURVIVAL_THRESHOLD_PX:.1f} px`.",
        "- No detector head, uncertainty weighting, entropy regularization, top-k prefilter, or pyramid main model.",
        "",
        "## Main Model",
        "",
        "- `Correlation Single-Scale`: `Conv7x7(3->16) + GELU + MaxPool2d(2)` shared local patch encoder.",
        "",
        "## Metrics",
        "",
        "| method | val loss | dense candidates / image | valid frame2 matches / image | surviving landmarks / image | survival rate | 3D MAE on GT-evaluable survivors | frame3 reprojection-vs-match error |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in methods:
        lines.append(
            f"| {METHOD_TITLES[method]} | {train_metrics[method]['loss']:.4f} | "
            f"{eval_metrics[method]['dense_candidate_count']:.1f} | {eval_metrics[method]['valid_frame2_count']:.1f} | "
            f"{eval_metrics[method]['surviving_count']:.1f} | {eval_metrics[method]['survival_rate']:.4f} | "
            f"{eval_metrics[method]['triangulation_mae']:.4f} | {eval_metrics[method]['frame3_reprojection_match_error']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Failure Breakdown",
            "",
            "| method | no valid frame2 match | invalid triangulation | frame3 outside test window | frame3 geometric inconsistency |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for method in methods:
        lines.append(
            f"| {METHOD_TITLES[method]} | {eval_metrics[method]['no_valid_frame2_match']:.1f} | "
            f"{eval_metrics[method]['invalid_triangulation']:.1f} | {eval_metrics[method]['frame3_outside_test_window']:.1f} | "
            f"{eval_metrics[method]['frame3_geometric_inconsistency']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Qualitative Cases",
            "",
            "The case figure shows, for representative images, the dense grid in `frame1`, the strict `frame2` matches used for triangulation, the `frame3` reprojection versus the independently matched `frame3` location, and the resulting 3D comparison against GT for the survivors that are GT-evaluable.",
            "",
        ]
    )
    for method in methods:
        lines.extend(
            [
                f"### {METHOD_TITLES[method]}",
                "",
                f"![{METHOD_TITLES[method]} cases](images/{case_images[method]})",
                "",
            ]
        )
    lines.extend(
        [
            "## Notes",
            "",
            "- GT visibility is used only for dataset filtering in the current slice.",
            "- GT depth / GT 3D are used only for evaluation metrics and visual diagnostics.",
            "- The reported 3D MAE is computed only on surviving landmarks whose source cell has a valid synthetic GT world point.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_implementation_summary() -> str:
    return "\n".join(
        [
            "# Prior-Structured 3-Frame Sparse Reconstruction Summary",
            "",
            "## Core Definition",
            "",
            "- source candidate: a dense-grid location in `frame1`",
            "- triangulation pair: `frame1` and `frame2`",
            "- test frame: `frame3`",
            "- frame-3 observation is defined independently for the same `frame1` source candidate",
            "- final landmarks are exactly the dense candidates that survive geometric testing",
            "",
            "## Minimal Slice",
            "",
            "- known camera motion",
            "- 3 selected visible frames",
            "- no explicit visibility modeling at inference time",
            "- no detector head",
            "- no uncertainty/confidence weighting",
            "- no entropy regularization",
            "- no pyramid or multi-scale main model",
            "",
            "## Matching Rule",
            "",
            "- bounded local correspondence in a fixed window",
            "- descriptor comparator: cosine similarity",
            "- training uses a differentiable soft relaxation",
            "- evaluation and reporting use strict local-window `argmax`",
            "",
            "## Geometric Survival",
            "",
            "1. Match a `frame1` source candidate to `frame2` in a bounded local window.",
            "2. Triangulate a 3D point from the `frame1` source pixel and the matched `frame2` pixel.",
            "3. Reproject that 3D point into `frame3`.",
            "4. Independently match the same `frame1` source candidate in `frame3` inside a bounded local window centered at the reprojection.",
            f"5. Keep the candidate as a landmark iff the frame-3 reprojection error is smaller than `{SURVIVAL_THRESHOLD_PX:.1f} px` in original image coordinates.",
            "",
            "## GT Usage",
            "",
            "- GT visibility is used only for dataset filtering in the current slice",
            "- GT depth / GT geometry are used only for evaluation metrics",
            "- GT signals are never part of inference-time landmark matching or survival",
            "",
        ]
    )


def main() -> None:
    ensure_dirs()
    set_seed(SEED)
    device = device_for_training()
    renderer = CubeRenderer(image_size=IMAGE_SIZE, use_textures=False)
    IMPLEMENTATION_SUMMARY_PATH.write_text(build_implementation_summary(), encoding="utf-8")

    data = subset_data(generate_triplet_dataset(renderer))
    if PREPARE_DATA_ONLY:
        print("Prepare-data-only mode enabled; exiting after dataset generation.")
        return

    train_ds = TripletDataset("train", data)
    val_ds = TripletDataset("val", data)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    methods = selected_methods()

    models: dict[str, CorrelationTripletModel] = {}
    train_metrics: dict[str, dict[str, float]] = {}
    histories: dict[str, list[dict[str, float]]] = {}
    for method in methods:
        if not EVAL_ONLY:
            model, metrics, history = train_one_method(method, train_loader, val_loader, device, renderer)
            save_checkpoint(method, model, metrics, history)
        else:
            model, metrics, history = load_checkpoint(method, device)
        models[method] = model
        train_metrics[method] = metrics
        histories[method] = history

    if TRAIN_ONLY:
        print("Training-only mode enabled; skipping evaluation.")
        return

    eval_metrics: dict[str, dict[str, float]] = {}
    case_images: dict[str, str] = {}
    for method in methods:
        metrics, cases = evaluate_method(method, models[method], val_ds, device, renderer)
        eval_metrics[method] = metrics
        image_name = f"{method}_survival_cases.png"
        plot_case_grid(method, cases, IMAGE_DIR / image_name)
        case_images[method] = image_name

    report = build_report(methods, train_metrics, eval_metrics, case_images)
    REPORT_PATH.write_text(report, encoding="utf-8")
    METRICS_PATH.write_text(
        json.dumps(
            {
                "config": experiment_config(),
                "train_metrics": train_metrics,
                "eval_metrics": eval_metrics,
                "histories": histories,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Implementation summary written to {IMPLEMENTATION_SUMMARY_PATH}")
    print(f"Report written to {REPORT_PATH}")
    print(f"Metrics written to {METRICS_PATH}")


if __name__ == "__main__":
    main()
