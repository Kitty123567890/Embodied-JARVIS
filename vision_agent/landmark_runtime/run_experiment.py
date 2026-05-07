from __future__ import annotations

import base64
import copy
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR_NAME = os.getenv("OUTPUT_DIR_NAME", "outputs")
OUTPUT_DIR = ROOT / OUTPUT_DIR_NAME
IMAGE_DIR = OUTPUT_DIR / "images"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
LOG_DIR = OUTPUT_DIR / "logs"
REPORT_PATH = OUTPUT_DIR / "report.md"
BASE64_REPORT_PATH = OUTPUT_DIR / "report_base64.md"
INLINE_REPORT_PATH = OUTPUT_DIR / "report_inline_base64.md"
EVAL_MARKDOWN_PATH = OUTPUT_DIR / "evaluation_results.md"
METRICS_PATH = OUTPUT_DIR / "metrics.json"

def env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


SEED = env_int("SEED", 7)
IMAGE_SIZE = env_int("IMAGE_SIZE", 128)
TRAIN_SAMPLES = env_int("TRAIN_SAMPLES", 1800)
VAL_SAMPLES = env_int("VAL_SAMPLES", 360)
EPOCHS = env_int("EPOCHS", 200)
BATCH_SIZE = env_int("BATCH_SIZE", 64)
CHANNELS = env_int("CHANNELS", 16)
LEARNING_RATE = env_float("LEARNING_RATE", 2e-3)
FEATURE_LOSS_WEIGHT = 0.5
EDGE_LOSS_WEIGHT = 1.0
CORNER_LOSS_WEIGHT = 1.0
PROBE_EPOCHS = env_int("PROBE_EPOCHS", 40)
MATCH_TOPK = env_int("MATCH_TOPK", 24)
MATCH_RADIUS = env_int("MATCH_RADIUS", 5)
SHOW_PROGRESS = env_bool("SHOW_PROGRESS", False)
TRANSLATION_MAG_MIN = env_float("TRANSLATION_MAG_MIN", 0.10)
TRANSLATION_MAG_MAX = env_float("TRANSLATION_MAG_MAX", 0.30)
FIRST_LAYER_KERNEL_SIZE = env_int("FIRST_LAYER_KERNEL_SIZE", 7)
FIRST_LAYER_PADDING = FIRST_LAYER_KERNEL_SIZE // 2
ACTION_HEAD_VARIANT = os.getenv("ACTION_HEAD_VARIANT", "stacked_local_7x7_pool")
TRAIN_METHOD = os.getenv("TRAIN_METHOD")
TRAIN_ONLY = env_bool("TRAIN_ONLY", False)
EVAL_ONLY = env_bool("EVAL_ONLY", False)
PREPARE_DATA_ONLY = env_bool("PREPARE_DATA_ONLY", False)
DEVICE_OVERRIDE = os.getenv("DEVICE")
DATASET_CACHE = OUTPUT_DIR / "dataset_cache_edge_corner.npz"
DOF_NAMES = ["tx", "ty", "tz", "rx", "ry", "rz"]
METHODS = [
    "action_prediction",
    "action_only",
    "reconstruction_only",
    "prediction_decoder",
]
METHOD_TITLES = {
    "action_prediction": "Action + Prediction",
    "action_only": "Action Only",
    "reconstruction_only": "Reconstruction Only",
    "prediction_decoder": "Prediction + Decoder",
}


def selected_methods() -> list[str]:
    if not TRAIN_METHOD:
        return METHODS
    requested = [name.strip() for name in TRAIN_METHOD.split(",") if name.strip()]
    invalid = [name for name in requested if name not in METHODS]
    if invalid:
        raise ValueError(f"Unknown TRAIN_METHOD values: {invalid}")
    return requested


@dataclass
class CameraPose:
    rotation_c2w: np.ndarray
    translation_w: np.ndarray


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def device_for_training() -> torch.device:
    if DEVICE_OVERRIDE:
        return torch.device(DEVICE_OVERRIDE)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CubeRenderer:
    def __init__(self, image_size: int = 32, fov_degrees: float = 60.0, use_textures: bool = True) -> None:
        self.image_size = image_size
        self.use_textures = use_textures
        self.near = 0.1
        self.cx = (image_size - 1) / 2.0
        self.cy = (image_size - 1) / 2.0
        fov = math.radians(fov_degrees)
        self.focal = (image_size / 2.0) / math.tan(fov / 2.0)
        self.light_direction = self._normalize(np.array([0.5, 0.8, 1.0], dtype=np.float32))
        self.ambient = 0.45
        self.diffuse = 0.55
        self.background = np.array([0.04, 0.04, 0.06], dtype=np.float32)

        self.vertices = np.array(
            [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.faces = [
            [4, 5, 6, 7],
            [0, 1, 2, 3],
            [0, 4, 7, 3],
            [1, 5, 6, 2],
            [3, 7, 6, 2],
            [0, 4, 5, 1],
        ]
        self.face_normals = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=np.float32,
        )
        self.face_colors = np.array(
            [
                [0.95, 0.31, 0.27],
                [0.27, 0.65, 0.97],
                [0.98, 0.76, 0.23],
                [0.24, 0.82, 0.46],
                [0.84, 0.35, 0.95],
                [0.97, 0.54, 0.16],
            ],
            dtype=np.float32,
        )
        self.face_uv = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _normalize(vector: np.ndarray) -> np.ndarray:
        return vector / (np.linalg.norm(vector) + 1e-8)

    def rodrigues(self, rotvec: np.ndarray) -> np.ndarray:
        theta = np.linalg.norm(rotvec)
        if theta < 1e-8:
            return np.eye(3, dtype=np.float32)
        axis = rotvec / theta
        x, y, z = axis
        k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float32)
        ident = np.eye(3, dtype=np.float32)
        return ident + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)

    def look_at(self, position: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
        if target is None:
            target = np.zeros(3, dtype=np.float32)
        forward = self._normalize(target - position)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(np.dot(forward, world_up)) > 0.95:
            world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = self._normalize(np.cross(forward, world_up))
        up = self._normalize(np.cross(right, forward))
        return np.stack([right, up, forward], axis=1).astype(np.float32)

    def sample_pose(self, rng: np.random.Generator) -> CameraPose:
        radius = rng.uniform(3.6, 4.4)
        azimuth = rng.uniform(0.0, 2.0 * math.pi)
        elevation = rng.uniform(math.radians(-28.0), math.radians(28.0))
        position = np.array(
            [
                radius * math.cos(elevation) * math.cos(azimuth),
                radius * math.sin(elevation),
                radius * math.cos(elevation) * math.sin(azimuth),
            ],
            dtype=np.float32,
        )
        rotation = self.look_at(position)
        jitter = rng.normal(0.0, 0.06, size=3).astype(np.float32)
        rotation = rotation @ self.rodrigues(jitter)
        return CameraPose(rotation, position)

    def sample_relative_motion(self, rng: np.random.Generator) -> np.ndarray:
        direction = self._normalize(rng.normal(0.0, 1.0, size=3).astype(np.float32))
        magnitude = rng.uniform(TRANSLATION_MAG_MIN, TRANSLATION_MAG_MAX)
        translation = direction * magnitude
        rotation = np.clip(rng.normal(0.0, 0.10, size=3).astype(np.float32), -0.18, 0.18)
        return np.concatenate([translation, rotation], axis=0).astype(np.float32)

    def apply_relative_motion(self, pose: CameraPose, motion: np.ndarray) -> CameraPose:
        translation_local = motion[:3]
        rotation_local = motion[3:]
        next_translation = pose.translation_w + pose.rotation_c2w @ translation_local
        next_rotation = pose.rotation_c2w @ self.rodrigues(rotation_local)
        return CameraPose(next_rotation.astype(np.float32), next_translation.astype(np.float32))

    def project(self, points_camera: np.ndarray) -> np.ndarray:
        u = self.focal * (points_camera[:, 0] / points_camera[:, 2]) + self.cx
        v = self.cy - self.focal * (points_camera[:, 1] / points_camera[:, 2])
        return np.stack([u, v], axis=1)

    @staticmethod
    def edge_fn(a: np.ndarray, b: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x - a[0]) * (b[1] - a[1]) - (y - a[1]) * (b[0] - a[0])

    def textured_face_color(
        self,
        face_id: int,
        base_color: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
    ) -> np.ndarray:
        pi = np.pi
        if face_id == 0:
            checker = ((np.floor(u * 8.0) + np.floor(v * 8.0)) % 2.0).astype(np.float32)
            wave = 0.5 + 0.5 * np.sin(2.0 * pi * (5.0 * u + 3.0 * v))
            texture = 0.35 + 0.35 * checker + 0.30 * wave
            accent = np.stack([wave, 1.0 - checker * 0.4, 0.7 + 0.3 * checker], axis=-1)
        elif face_id == 1:
            rings = 0.5 + 0.5 * np.sin(18.0 * pi * np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2))
            spokes = 0.5 + 0.5 * np.cos(10.0 * np.arctan2(v - 0.5, u - 0.5))
            texture = 0.30 + 0.40 * rings + 0.30 * spokes
            accent = np.stack([0.7 + 0.3 * spokes, rings, 0.8 + 0.2 * (1.0 - rings)], axis=-1)
        elif face_id == 2:
            stripes = 0.5 + 0.5 * np.sin(16.0 * pi * u)
            cross = 0.5 + 0.5 * np.sin(8.0 * pi * v + 2.0 * pi * u)
            texture = 0.30 + 0.45 * stripes + 0.25 * cross
            accent = np.stack([0.8 + 0.2 * cross, 0.6 + 0.4 * stripes, 1.0 - 0.3 * stripes], axis=-1)
        elif face_id == 3:
            grid = ((np.floor(u * 6.0) % 2.0) == (np.floor(v * 6.0) % 2.0)).astype(np.float32)
            diagonal = 0.5 + 0.5 * np.cos(14.0 * pi * (u - v))
            texture = 0.28 + 0.37 * grid + 0.35 * diagonal
            accent = np.stack([diagonal, 0.75 + 0.25 * grid, 0.65 + 0.35 * (1.0 - grid)], axis=-1)
        elif face_id == 4:
            maze = 0.5 + 0.5 * np.sin(10.0 * pi * u) * np.cos(12.0 * pi * v)
            blobs = np.exp(-18.0 * ((u - 0.25) ** 2 + (v - 0.7) ** 2)) + np.exp(-20.0 * ((u - 0.72) ** 2 + (v - 0.28) ** 2))
            texture = np.clip(0.25 + 0.45 * maze + 0.40 * blobs, 0.0, 1.0)
            accent = np.stack([0.8 + 0.2 * blobs, 0.7 + 0.3 * maze, 0.75 + 0.25 * (1.0 - maze)], axis=-1)
        else:
            woven = 0.5 + 0.5 * np.sin(12.0 * pi * (u + 0.15 * np.sin(6.0 * pi * v)))
            bands = 0.5 + 0.5 * np.cos(10.0 * pi * v)
            texture = 0.25 + 0.40 * woven + 0.35 * bands
            accent = np.stack([0.85 + 0.15 * bands, woven, 0.7 + 0.3 * (1.0 - woven)], axis=-1)

        shaded = np.clip(texture[..., None] * base_color[None, None, :] * accent, 0.0, 1.0)
        return shaded.astype(np.float32)

    def rasterize_triangle(
        self,
        projected: np.ndarray,
        depth_values: np.ndarray,
        uv_coords: np.ndarray,
        base_color: np.ndarray,
        face_id: int,
        image: np.ndarray,
        depth_buffer: np.ndarray,
        face_buffer: np.ndarray,
    ) -> None:
        min_x = max(int(np.floor(projected[:, 0].min())), 0)
        max_x = min(int(np.ceil(projected[:, 0].max())), self.image_size - 1)
        min_y = max(int(np.floor(projected[:, 1].min())), 0)
        max_y = min(int(np.ceil(projected[:, 1].max())), self.image_size - 1)
        if min_x > max_x or min_y > max_y:
            return

        xs = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5
        grid_x, grid_y = np.meshgrid(xs, ys)

        denom = self.edge_fn(projected[0], projected[1], projected[2, 0], projected[2, 1])
        if abs(float(denom)) < 1e-8:
            return
        w0 = self.edge_fn(projected[1], projected[2], grid_x, grid_y) / denom
        w1 = self.edge_fn(projected[2], projected[0], grid_x, grid_y) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            return

        z = w0 * depth_values[0] + w1 * depth_values[1] + w2 * depth_values[2]
        uv = (
            w0[..., None] * uv_coords[0][None, None, :]
            + w1[..., None] * uv_coords[1][None, None, :]
            + w2[..., None] * uv_coords[2][None, None, :]
        )
        if self.use_textures:
            shaded_color = self.textured_face_color(face_id, base_color, uv[..., 0], uv[..., 1])
        else:
            shaded_color = np.broadcast_to(base_color[None, None, :], uv.shape[:-1] + (3,)).astype(np.float32)
        region_depth = depth_buffer[min_y : max_y + 1, min_x : max_x + 1]
        region_face = face_buffer[min_y : max_y + 1, min_x : max_x + 1]
        region_img = image[min_y : max_y + 1, min_x : max_x + 1]

        update = inside & (z > self.near) & (z < region_depth)
        if not update.any():
            return
        region_depth[update] = z[update]
        region_face[update] = face_id
        region_img[update] = shaded_color[update]

    def render(self, pose: CameraPose) -> tuple[np.ndarray, dict[str, np.ndarray | float | int]]:
        image = np.broadcast_to(self.background, (self.image_size, self.image_size, 3)).copy()
        depth_buffer = np.full((self.image_size, self.image_size), np.inf, dtype=np.float32)
        face_buffer = np.full((self.image_size, self.image_size), -1, dtype=np.int32)

        vertices_camera = (self.vertices - pose.translation_w[None, :]) @ pose.rotation_c2w
        if np.any(vertices_camera[:, 2] <= self.near):
            return image.astype(np.float32), {
                "coverage": 0.0,
                "num_visible_faces": 0,
                "face_counts": np.zeros(6, dtype=np.int32),
                "center": np.array([self.cx, self.cy], dtype=np.float32),
                "face_buffer": face_buffer.copy(),
                "depth_buffer": depth_buffer.copy(),
            }

        projected = self.project(vertices_camera)
        for face_id, indices in enumerate(self.faces):
            quad = projected[indices]
            z_values = vertices_camera[indices, 2]
            normal = self.face_normals[face_id]
            intensity = self.ambient + self.diffuse * max(0.0, float(np.dot(normal, self.light_direction)))
            color = np.clip(self.face_colors[face_id] * intensity, 0.0, 1.0)
            self.rasterize_triangle(
                quad[[0, 1, 2]],
                z_values[[0, 1, 2]],
                self.face_uv[[0, 1, 2]],
                color,
                face_id,
                image,
                depth_buffer,
                face_buffer,
            )
            self.rasterize_triangle(
                quad[[0, 2, 3]],
                z_values[[0, 2, 3]],
                self.face_uv[[0, 2, 3]],
                color,
                face_id,
                image,
                depth_buffer,
                face_buffer,
            )

        occupied = face_buffer >= 0
        face_counts = np.bincount(face_buffer[occupied], minlength=6) if occupied.any() else np.zeros(6, dtype=np.int32)
        if occupied.any():
            ys, xs = np.where(occupied)
            center = np.array([xs.mean(), ys.mean()], dtype=np.float32)
        else:
            center = np.array([self.cx, self.cy], dtype=np.float32)
        return image.astype(np.float32), {
            "coverage": float(occupied.mean()),
            "num_visible_faces": int((face_counts > 0).sum()),
            "face_counts": face_counts.astype(np.int32),
            "center": center,
            "face_buffer": face_buffer.copy(),
            "depth_buffer": depth_buffer.copy(),
        }

    def backproject_pixel(self, u: float, v: float, depth: float, pose: CameraPose) -> np.ndarray:
        x = ((u - self.cx) / self.focal) * depth
        y = -((v - self.cy) / self.focal) * depth
        point_camera = np.array([x, y, depth], dtype=np.float32)
        return pose.translation_w + pose.rotation_c2w @ point_camera

    def camera_matrix(self, pose: CameraPose) -> np.ndarray:
        r_wc = pose.rotation_c2w.T
        t_wc = -r_wc @ pose.translation_w
        k = np.array(
            [
                [self.focal, 0.0, self.cx],
                # Match the image-space convention used in project()/backproject_pixel():
                # image y increases downward, while camera y increases upward.
                [0.0, -self.focal, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        return k @ np.concatenate([r_wc, t_wc[:, None]], axis=1)


def pose_is_valid(metadata: dict[str, np.ndarray | float | int], image_size: int) -> bool:
    coverage = float(metadata["coverage"])
    num_visible_faces = int(metadata["num_visible_faces"])
    center = np.asarray(metadata["center"], dtype=np.float32)
    image_center = np.array([(image_size - 1) / 2.0, (image_size - 1) / 2.0], dtype=np.float32)
    centered = float(np.linalg.norm(center - image_center)) < 5.5
    return coverage > 0.10 and num_visible_faces >= 2 and centered


def dilate_binary(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius <= 0:
        return mask.astype(np.float32)
    padded = np.pad(mask.astype(np.float32), radius, mode="constant")
    out = np.zeros_like(mask, dtype=np.float32)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out = np.maximum(out, padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]])
    return out


def face_buffer_to_boundary_corner(face_buffer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    occupied = face_buffer >= 0
    boundary = np.zeros_like(face_buffer, dtype=np.float32)
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shifted = np.full_like(face_buffer, -1)
        src_y0 = max(0, -dy)
        src_y1 = face_buffer.shape[0] - max(0, dy)
        src_x0 = max(0, -dx)
        src_x1 = face_buffer.shape[1] - max(0, dx)
        dst_y0 = max(0, dy)
        dst_y1 = dst_y0 + (src_y1 - src_y0)
        dst_x0 = max(0, dx)
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = face_buffer[src_y0:src_y1, src_x0:src_x1]
        boundary = np.maximum(boundary, ((shifted >= 0) & occupied & (shifted != face_buffer)).astype(np.float32))

    corner = np.zeros_like(boundary, dtype=np.float32)
    padded = np.pad(face_buffer, 1, mode="constant", constant_values=-1)
    for y in range(face_buffer.shape[0]):
        for x in range(face_buffer.shape[1]):
            if not occupied[y, x]:
                continue
            patch = padded[y : y + 3, x : x + 3]
            unique_faces = np.unique(patch[patch >= 0])
            if len(unique_faces) >= 3:
                corner[y, x] = 1.0
    corner = dilate_binary(corner, radius=1)
    return boundary.astype(np.float32), corner.astype(np.float32)


def generate_dataset(renderer: CubeRenderer, train_samples: int, val_samples: int, seed: int) -> dict[str, np.ndarray]:
    dataset_config = current_dataset_config()
    if DATASET_CACHE.exists():
        cached = np.load(DATASET_CACHE)
        cached_config = None
        if "__config_json__" in cached.files:
            cached_config = json.loads(str(cached["__config_json__"].item()))
        if cached_config == dataset_config:
            print(f"Loading cached dataset from {DATASET_CACHE}")
            return {key: cached[key] for key in cached.files if key != "__config_json__"}
        print(f"Ignoring dataset cache at {DATASET_CACHE} due to config mismatch.")

    rng = np.random.default_rng(seed)
    total = train_samples + val_samples
    current = np.zeros((total, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    nxt = np.zeros_like(current)
    actions = np.zeros((total, 6), dtype=np.float32)
    current_edges = np.zeros((total, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    current_corners = np.zeros_like(current_edges)
    current_depth = np.zeros((total, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    next_depth = np.zeros_like(current_depth)
    current_face = np.full((total, IMAGE_SIZE, IMAGE_SIZE), -1, dtype=np.int16)
    next_face = np.full_like(current_face, -1)
    current_pose_r = np.zeros((total, 3, 3), dtype=np.float32)
    current_pose_t = np.zeros((total, 3), dtype=np.float32)
    next_pose_r = np.zeros((total, 3, 3), dtype=np.float32)
    next_pose_t = np.zeros((total, 3), dtype=np.float32)

    progress = tqdm(total=total, desc="Generating dataset", leave=False, disable=not SHOW_PROGRESS)
    index = 0
    attempts = 0
    while index < total:
        attempts += 1
        pose = renderer.sample_pose(rng)
        current_image, current_meta = renderer.render(pose)
        if not pose_is_valid(current_meta, renderer.image_size):
            continue
        motion = renderer.sample_relative_motion(rng)
        next_pose = renderer.apply_relative_motion(pose, motion)
        next_image, next_meta = renderer.render(next_pose)
        if not pose_is_valid(next_meta, renderer.image_size):
            continue

        boundary, corner = face_buffer_to_boundary_corner(np.asarray(current_meta["face_buffer"], dtype=np.int32))
        current[index] = np.transpose(current_image, (2, 0, 1))
        nxt[index] = np.transpose(next_image, (2, 0, 1))
        actions[index] = motion
        current_edges[index, 0] = boundary
        current_corners[index, 0] = corner
        current_depth[index] = np.asarray(current_meta["depth_buffer"], dtype=np.float32)
        next_depth[index] = np.asarray(next_meta["depth_buffer"], dtype=np.float32)
        current_face[index] = np.asarray(current_meta["face_buffer"], dtype=np.int16)
        next_face[index] = np.asarray(next_meta["face_buffer"], dtype=np.int16)
        current_pose_r[index] = pose.rotation_c2w
        current_pose_t[index] = pose.translation_w
        next_pose_r[index] = next_pose.rotation_c2w
        next_pose_t[index] = next_pose.translation_w
        index += 1
        progress.update(1)

    progress.close()
    print(f"Accepted {total} samples after {attempts} pose proposals.")

    data = {
        "train_current": current[:train_samples],
        "train_next": nxt[:train_samples],
        "train_actions": actions[:train_samples],
        "train_edge": current_edges[:train_samples],
        "train_corner": current_corners[:train_samples],
        "val_current": current[train_samples:],
        "val_next": nxt[train_samples:],
        "val_actions": actions[train_samples:],
        "val_edge": current_edges[train_samples:],
        "val_corner": current_corners[train_samples:],
        "val_current_depth": current_depth[train_samples:],
        "val_next_depth": next_depth[train_samples:],
        "val_current_face": current_face[train_samples:],
        "val_next_face": next_face[train_samples:],
        "val_current_pose_r": current_pose_r[train_samples:],
        "val_current_pose_t": current_pose_t[train_samples:],
        "val_next_pose_r": next_pose_r[train_samples:],
        "val_next_pose_t": next_pose_t[train_samples:],
        "__config_json__": np.array(json.dumps(dataset_config), dtype=np.str_),
    }
    np.savez_compressed(DATASET_CACHE, **data)
    return {key: value for key, value in data.items() if key != "__config_json__"}


class ReconstructionHead(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        hidden = max(16, in_channels * 4)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=FIRST_LAYER_KERNEL_SIZE, padding=FIRST_LAYER_PADDING),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class ComparisonModel(nn.Module):
    def __init__(self, method: str, channels: int = CHANNELS) -> None:
        super().__init__()
        self.method = method
        self.channels = channels
        if ACTION_HEAD_VARIANT not in {"stacked_local_7x7_pool", "legacy_global", "legacy_stride2_global"}:
            raise ValueError(f"Unsupported ACTION_HEAD_VARIANT: {ACTION_HEAD_VARIANT}")
        fusion_channels = max(8, channels * 2)
        motion_embed_channels = max(4, channels)
        pred_hidden = max(8, channels * 2)
        global_channels = max(16, fusion_channels * 2)
        pooled_spatial = IMAGE_SIZE // 2

        self.encoder_conv = nn.Conv2d(3, channels, kernel_size=FIRST_LAYER_KERNEL_SIZE, padding=FIRST_LAYER_PADDING)
        self.encoder_act = nn.GELU()
        self.encoder_pool = nn.MaxPool2d(2)

        if method in {"action_prediction", "action_only"}:
            if ACTION_HEAD_VARIANT in {"legacy_global", "legacy_stride2_global"}:
                fusion_stride = 2 if ACTION_HEAD_VARIANT == "legacy_stride2_global" else 1
                local_stride = 2 if ACTION_HEAD_VARIANT == "legacy_stride2_global" else 1
                if ACTION_HEAD_VARIANT == "legacy_stride2_global":
                    pooled_spatial //= 4
                self.fusion_conv = nn.Conv2d(
                    channels * 2,
                    fusion_channels,
                    kernel_size=FIRST_LAYER_KERNEL_SIZE,
                    stride=fusion_stride,
                    padding=FIRST_LAYER_PADDING,
                )
                self.fusion_act = nn.GELU()
                self.action_local_conv = nn.Conv2d(
                    fusion_channels,
                    fusion_channels,
                    kernel_size=5,
                    stride=local_stride,
                    padding=2,
                )
                self.action_local_act = nn.GELU()
                self.action_global_conv = nn.Conv2d(fusion_channels, global_channels, kernel_size=pooled_spatial)
                self.action_global_act = nn.GELU()
                self.use_action_pool = False
            else:
                self.use_action_pool = True
                self.fusion_conv = nn.Conv2d(
                    channels * 2,
                    fusion_channels,
                    kernel_size=FIRST_LAYER_KERNEL_SIZE,
                    stride=1,
                    padding=FIRST_LAYER_PADDING,
                )
                self.fusion_act = nn.GELU()
                self.action_down_conv1 = nn.Conv2d(
                    fusion_channels,
                    pred_hidden,
                    kernel_size=FIRST_LAYER_KERNEL_SIZE,
                    stride=2,
                    padding=FIRST_LAYER_PADDING,
                )
                self.action_down_act1 = nn.GELU()
                self.action_down_conv2 = nn.Conv2d(
                    pred_hidden,
                    global_channels,
                    kernel_size=FIRST_LAYER_KERNEL_SIZE,
                    stride=2,
                    padding=FIRST_LAYER_PADDING,
                )
                self.action_down_act2 = nn.GELU()
                self.action_pool = nn.AdaptiveAvgPool2d(1)
            self.action_head = nn.Linear(global_channels, 6)

        if method in {"action_prediction", "prediction_decoder"}:
            self.motion_projector = nn.Sequential(
                nn.Linear(6, pred_hidden),
                nn.GELU(),
                nn.Linear(pred_hidden, motion_embed_channels),
                nn.GELU(),
            )
            self.pred_conv1 = nn.Conv2d(
                channels + motion_embed_channels,
                pred_hidden,
                kernel_size=FIRST_LAYER_KERNEL_SIZE,
                padding=FIRST_LAYER_PADDING,
            )
            self.pred_act = nn.GELU()
            self.pred_conv2 = nn.Conv2d(pred_hidden, channels, kernel_size=5, padding=2)

        if method in {"reconstruction_only", "prediction_decoder"}:
            self.reconstruction_head = ReconstructionHead(channels)

    def prepool(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder_act(self.encoder_conv(images))

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder_pool(self.prepool(images))

    def action_from_pair(self, feat_current: torch.Tensor, feat_next: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fused = self.fusion_act(self.fusion_conv(torch.cat([feat_current, feat_next], dim=1)))
        if ACTION_HEAD_VARIANT in {"legacy_global", "legacy_stride2_global"}:
            action_local = self.action_local_act(self.action_local_conv(fused))
            action_vector = self.action_global_act(self.action_global_conv(action_local)).flatten(1)
        else:
            action_local = self.action_down_act1(self.action_down_conv1(fused))
            action_local = self.action_down_act2(self.action_down_conv2(action_local))
            if self.use_action_pool:
                action_vector = self.action_pool(action_local).flatten(1)
            else:
                action_vector = self.action_global_act(self.action_global_conv(action_local)).flatten(1)
        action_prediction = self.action_head(action_vector)
        return fused, action_prediction

    def predict_next_feature(self, feat_current: torch.Tensor, motion_source: torch.Tensor) -> torch.Tensor:
        motion_embedding = self.motion_projector(motion_source)
        motion_embedding = motion_embedding[:, :, None, None].expand(-1, -1, feat_current.shape[2], feat_current.shape[3])
        pred_input = torch.cat([feat_current, motion_embedding], dim=1)
        return self.pred_conv2(self.pred_act(self.pred_conv1(pred_input)))

    def forward(
        self,
        current: torch.Tensor,
        nxt: torch.Tensor,
        normalized_action: torch.Tensor,
    ) -> dict[str, torch.Tensor | None]:
        pre_current = self.prepool(current)
        feat_current = self.encoder_pool(pre_current)
        pre_next = self.prepool(nxt)
        feat_next = self.encoder_pool(pre_next)

        outputs: dict[str, torch.Tensor | None] = {
            "pre_current": pre_current,
            "pre_next": pre_next,
            "feat_current": feat_current,
            "feat_next": feat_next,
            "fused": None,
            "action": None,
            "pred_feat": None,
            "reconstruction": None,
            "edge_logits": None,
            "corner_logits": None,
        }

        if self.method in {"action_prediction", "action_only"}:
            fused, action_pred = self.action_from_pair(feat_current, feat_next)
            outputs["fused"] = fused
            outputs["action"] = action_pred

        if self.method == "action_prediction":
            assert outputs["action"] is not None
            outputs["pred_feat"] = self.predict_next_feature(feat_current, outputs["action"])
        elif self.method == "prediction_decoder":
            outputs["pred_feat"] = self.predict_next_feature(feat_current, normalized_action)
            outputs["reconstruction"] = self.reconstruction_head(outputs["pred_feat"])

        if self.method == "reconstruction_only":
            outputs["reconstruction"] = self.reconstruction_head(feat_current)

        return outputs


def build_dataloaders(data: dict[str, np.ndarray], batch_size: int) -> tuple[DataLoader, DataLoader, np.ndarray, np.ndarray]:
    action_mean = data["train_actions"].mean(axis=0).astype(np.float32)
    action_std = data["train_actions"].std(axis=0).astype(np.float32) + 1e-6

    train_actions = ((data["train_actions"] - action_mean) / action_std).astype(np.float32)
    val_actions = ((data["val_actions"] - action_mean) / action_std).astype(np.float32)

    train_ds = TensorDataset(
        torch.from_numpy(data["train_current"]),
        torch.from_numpy(data["train_next"]),
        torch.from_numpy(train_actions),
        torch.from_numpy(data["train_edge"]),
        torch.from_numpy(data["train_corner"]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(data["val_current"]),
        torch.from_numpy(data["val_next"]),
        torch.from_numpy(val_actions),
        torch.from_numpy(data["val_edge"]),
        torch.from_numpy(data["val_corner"]),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, action_mean, action_std


def weighted_bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    pos = targets.sum().item()
    neg = targets.numel() - pos
    pos_weight = torch.tensor(neg / max(pos, 1.0), device=logits.device, dtype=torch.float32)
    return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)


def compute_method_loss(
    method: str,
    outputs: dict[str, torch.Tensor | None],
    normalized_action: torch.Tensor,
    current: torch.Tensor,
    nxt: torch.Tensor,
    edge: torch.Tensor,
    corner: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    loss = torch.tensor(0.0, device=current.device)
    metrics = {"action_loss": 0.0, "pred_loss": 0.0, "recon_loss": 0.0, "edge_loss": 0.0, "corner_loss": 0.0}

    if method in {"action_prediction", "action_only"}:
        assert outputs["action"] is not None
        action_loss = F.mse_loss(outputs["action"], normalized_action)
        loss = loss + action_loss
        metrics["action_loss"] = float(action_loss.item())

    if method == "action_prediction":
        assert outputs["pred_feat"] is not None and outputs["feat_next"] is not None
        pred_loss = F.mse_loss(outputs["pred_feat"], outputs["feat_next"].detach())
        loss = loss + FEATURE_LOSS_WEIGHT * pred_loss
        metrics["pred_loss"] = float(pred_loss.item())

    if method == "reconstruction_only":
        assert outputs["reconstruction"] is not None
        recon_loss = F.mse_loss(outputs["reconstruction"], current)
        loss = loss + recon_loss
        metrics["recon_loss"] = float(recon_loss.item())
    elif method == "prediction_decoder":
        assert outputs["pred_feat"] is not None and outputs["reconstruction"] is not None
        pred_loss = F.mse_loss(outputs["pred_feat"], outputs["feat_next"].detach())
        recon_loss = F.mse_loss(outputs["reconstruction"], nxt)
        loss = loss + FEATURE_LOSS_WEIGHT * pred_loss + recon_loss
        metrics["pred_loss"] = float(pred_loss.item())
        metrics["recon_loss"] = float(recon_loss.item())

    return loss, metrics


def method_checkpoint_path(method: str) -> Path:
    return CHECKPOINT_DIR / f"{method}.pt"


def current_experiment_config() -> dict[str, object]:
    return {
        "seed": SEED,
        "image_size": IMAGE_SIZE,
        "train_samples": TRAIN_SAMPLES,
        "val_samples": VAL_SAMPLES,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "channels": CHANNELS,
        "learning_rate": LEARNING_RATE,
        "feature_loss_weight": FEATURE_LOSS_WEIGHT,
        "edge_loss_weight": EDGE_LOSS_WEIGHT,
        "corner_loss_weight": CORNER_LOSS_WEIGHT,
        "first_layer_kernel_size": FIRST_LAYER_KERNEL_SIZE,
        "action_head_variant": ACTION_HEAD_VARIANT,
        "translation_mag_min": TRANSLATION_MAG_MIN,
        "translation_mag_max": TRANSLATION_MAG_MAX,
        "methods": METHODS,
    }


def current_dataset_config() -> dict[str, object]:
    return {
        "seed": SEED,
        "image_size": IMAGE_SIZE,
        "train_samples": TRAIN_SAMPLES,
        "val_samples": VAL_SAMPLES,
        "translation_mag_min": TRANSLATION_MAG_MIN,
        "translation_mag_max": TRANSLATION_MAG_MAX,
    }


def evaluate_method(
    model: ComparisonModel,
    method: str,
    loader: DataLoader,
    device: torch.device,
    action_mean: np.ndarray,
    action_std: np.ndarray,
) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "action_loss": 0.0, "pred_loss": 0.0, "recon_loss": 0.0, "edge_loss": 0.0, "corner_loss": 0.0}
    samples = 0
    preds = []
    gts = []

    with torch.no_grad():
        for current, nxt, action, edge, corner in loader:
            current = current.to(device)
            nxt = nxt.to(device)
            action = action.to(device)
            edge = edge.to(device)
            corner = corner.to(device)

            outputs = model(current, nxt, action)
            loss, metrics = compute_method_loss(method, outputs, action, current, nxt, edge, corner)

            batch = current.shape[0]
            totals["loss"] += float(loss.item()) * batch
            for key, value in metrics.items():
                totals[key] += value * batch
            samples += batch

            if outputs["action"] is not None:
                preds.append(outputs["action"].detach().cpu().numpy() * action_std + action_mean)
                gts.append(action.detach().cpu().numpy() * action_std + action_mean)

    result = {key: value / max(samples, 1) for key, value in totals.items()}
    if preds:
        pred = np.concatenate(preds, axis=0)
        gt = np.concatenate(gts, axis=0)
        rmse = np.sqrt(np.mean((pred - gt) ** 2, axis=0))
        result["translation_rmse"] = float(np.sqrt(np.mean(rmse[:3] ** 2)))
        result["rotation_rmse"] = float(np.sqrt(np.mean(rmse[3:] ** 2)))
    else:
        result["translation_rmse"] = float("nan")
        result["rotation_rmse"] = float("nan")
    if method in {"reconstruction_only", "prediction_decoder"}:
        result["reconstruction_psnr"] = float(-10.0 * math.log10(max(result["recon_loss"], 1e-8)))
    return result


def train_one_method(
    method: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    action_mean: np.ndarray,
    action_std: np.ndarray,
) -> tuple[ComparisonModel, dict[str, float], list[dict[str, float]]]:
    model = ComparisonModel(method=method, channels=CHANNELS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(EPOCHS):
        model.train()
        running = {"loss": 0.0, "action_loss": 0.0, "pred_loss": 0.0, "recon_loss": 0.0, "edge_loss": 0.0, "corner_loss": 0.0}
        seen = 0
        progress = tqdm(train_loader, desc=f"Training {method} {epoch + 1}/{EPOCHS}", leave=False, disable=not SHOW_PROGRESS)
        for current, nxt, action, edge, corner in progress:
            current = current.to(device)
            nxt = nxt.to(device)
            action = action.to(device)
            edge = edge.to(device)
            corner = corner.to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(current, nxt, action)
            loss, metrics = compute_method_loss(method, outputs, action, current, nxt, edge, corner)
            loss.backward()
            optimizer.step()

            batch = current.shape[0]
            seen += batch
            running["loss"] += float(loss.item()) * batch
            for key, value in metrics.items():
                running[key] += value * batch

        val_metrics = evaluate_method(model, method, val_loader, device, action_mean, action_std)
        record = {"epoch": epoch + 1, **{f"train_{k}": v / max(seen, 1) for k, v in running.items()}, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(record)
        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    best_metrics = evaluate_method(model, method, val_loader, device, action_mean, action_std)
    return model, best_metrics, history


def load_or_train_method(
    method: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    action_mean: np.ndarray,
    action_std: np.ndarray,
) -> tuple[ComparisonModel, dict[str, float], list[dict[str, float]], bool]:
    path = method_checkpoint_path(method)
    if path.exists():
        payload = torch.load(path, map_location="cpu")
        if payload.get("config") == current_experiment_config():
            model = ComparisonModel(method=method, channels=CHANNELS).to(device)
            model.load_state_dict(payload["state_dict"])
            return model, payload["metrics"], payload["history"], True

    model, metrics, history = train_one_method(method, train_loader, val_loader, device, action_mean, action_std)
    torch.save(
        {
            "config": current_experiment_config(),
            "method": method,
            "state_dict": model.state_dict(),
            "metrics": metrics,
            "history": history,
        },
        path,
    )
    return model, metrics, history, False


def load_checkpointed_method(method: str, device: torch.device) -> tuple[ComparisonModel, dict[str, float], list[dict[str, float]]]:
    path = method_checkpoint_path(method)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint missing for {method}: {path}")

    payload = torch.load(path, map_location="cpu")
    if payload.get("config") != current_experiment_config():
        raise RuntimeError(
            f"Checkpoint config mismatch for {method}. "
            f"Expected {current_experiment_config()}, got {payload.get('config')}"
        )

    model = ComparisonModel(method=method, channels=CHANNELS).to(device)
    model.load_state_dict(payload["state_dict"])
    return model, payload["metrics"], payload["history"]


def extract_prepool_features(model: ComparisonModel, images: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = torch.from_numpy(images[start : start + batch_size]).to(device)
            outputs.append(model.prepool(batch).detach().cpu().numpy())
    return np.concatenate(outputs, axis=0)


class LinearProbe(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.head = nn.Conv2d(channels, 2, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)


def best_f1_from_scores(targets: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, _ = precision_recall_curve(targets, scores)
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-8)
    return float(np.nanmax(f1))


def train_probe(
    train_features: np.ndarray,
    train_edge: np.ndarray,
    train_corner: np.ndarray,
    val_features: np.ndarray,
    val_edge: np.ndarray,
    val_corner: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    probe = LinearProbe(train_features.shape[1]).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=LEARNING_RATE)
    train_ds = TensorDataset(
        torch.from_numpy(train_features),
        torch.from_numpy(np.concatenate([train_edge, train_corner], axis=1)),
    )
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
    best_state = copy.deepcopy(probe.state_dict())
    best_loss = float("inf")

    for _ in range(PROBE_EPOCHS):
        probe.train()
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            logits = probe(features)
            edge_loss = weighted_bce(logits[:, :1], labels[:, :1])
            corner_loss = weighted_bce(logits[:, 1:], labels[:, 1:])
            loss = edge_loss + corner_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        probe.eval()
        with torch.no_grad():
            val_logits = probe(torch.from_numpy(val_features).to(device))
            val_labels = torch.from_numpy(np.concatenate([val_edge, val_corner], axis=1)).to(device)
            val_loss = weighted_bce(val_logits[:, :1], val_labels[:, :1]) + weighted_bce(val_logits[:, 1:], val_labels[:, 1:])
        if float(val_loss.item()) < best_loss:
            best_loss = float(val_loss.item())
            best_state = copy.deepcopy(probe.state_dict())

    probe.load_state_dict(best_state)
    probe.eval()
    with torch.no_grad():
        scores = torch.sigmoid(probe(torch.from_numpy(val_features).to(device))).cpu().numpy()
    edge_scores = scores[:, 0].reshape(-1)
    corner_scores = scores[:, 1].reshape(-1)
    edge_targets = val_edge.reshape(-1)
    corner_targets = val_corner.reshape(-1)
    return {
        "probe_edge_ap": float(average_precision_score(edge_targets, edge_scores)),
        "probe_edge_f1": best_f1_from_scores(edge_targets, edge_scores),
        "probe_corner_ap": float(average_precision_score(corner_targets, corner_scores)),
        "probe_corner_f1": best_f1_from_scores(corner_targets, corner_scores),
    }


def best_single_kernel_metrics(features: np.ndarray, edge: np.ndarray, corner: np.ndarray) -> dict[str, float | int]:
    edge_targets = edge.reshape(-1)
    corner_targets = corner.reshape(-1)
    best_edge_ap = -1.0
    best_corner_ap = -1.0
    best_edge_kernel = 0
    best_corner_kernel = 0
    for index in range(features.shape[1]):
        scores = features[:, index].reshape(-1)
        edge_ap = float(average_precision_score(edge_targets, scores))
        corner_ap = float(average_precision_score(corner_targets, scores))
        if edge_ap > best_edge_ap:
            best_edge_ap = edge_ap
            best_edge_kernel = index
        if corner_ap > best_corner_ap:
            best_corner_ap = corner_ap
            best_corner_kernel = index
    return {
        "best_edge_kernel_ap": best_edge_ap,
        "best_corner_kernel_ap": best_corner_ap,
        "best_edge_kernel_index": best_edge_kernel,
        "best_corner_kernel_index": best_corner_kernel,
    }


def evaluate_landmark_matching(
    renderer: CubeRenderer,
    model: ComparisonModel,
    data: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, float]:
    current_feat = extract_prepool_features(model, data["val_current"], device)
    next_feat = extract_prepool_features(model, data["val_next"], device)

    endpoint_errors = []
    match_success = []
    point_errors = []
    triangulation_success = 0
    total_points = 0

    for i in range(len(data["val_current"])):
        cur = current_feat[i]
        nxt = next_feat[i]
        conf = np.linalg.norm(cur, axis=0)
        valid = (data["val_current_face"][i] >= 0) & np.isfinite(data["val_current_depth"][i])
        candidates = np.argwhere(valid)
        if len(candidates) == 0:
            continue
        scores = conf[valid]
        order = np.argsort(scores)[::-1][:MATCH_TOPK]
        selected = candidates[order]

        pose_cur = CameraPose(data["val_current_pose_r"][i], data["val_current_pose_t"][i])
        pose_next = CameraPose(data["val_next_pose_r"][i], data["val_next_pose_t"][i])
        p1 = renderer.camera_matrix(pose_cur)
        p2 = renderer.camera_matrix(pose_next)

        for y, x in selected:
            depth = float(data["val_current_depth"][i, y, x])
            if not np.isfinite(depth) or depth <= renderer.near:
                continue
            world = renderer.backproject_pixel(x + 0.5, y + 0.5, depth, pose_cur)
            point_next_camera = (world - pose_next.translation_w) @ pose_next.rotation_c2w
            if point_next_camera[2] <= renderer.near:
                continue
            gt_uv = renderer.project(point_next_camera[None, :])[0]
            gt_x = float(gt_uv[0])
            gt_y = float(gt_uv[1])
            if not (0.0 <= gt_x < IMAGE_SIZE and 0.0 <= gt_y < IMAGE_SIZE):
                continue

            y0 = max(0, y - MATCH_RADIUS)
            y1 = min(IMAGE_SIZE, y + MATCH_RADIUS + 1)
            x0 = max(0, x - MATCH_RADIUS)
            x1 = min(IMAGE_SIZE, x + MATCH_RADIUS + 1)
            local_feat = nxt[:, y0:y1, x0:x1].reshape(CHANNELS, -1).T
            local_valid = (data["val_next_face"][i, y0:y1, x0:x1] >= 0).reshape(-1)
            if not local_valid.any():
                continue
            ref = cur[:, y, x]
            local_norm = np.linalg.norm(local_feat, axis=1) + 1e-8
            ref_norm = np.linalg.norm(ref) + 1e-8
            similarity = (local_feat @ ref) / (local_norm * ref_norm)
            similarity[~local_valid] = -1e9
            best = int(np.argmax(similarity))
            dy, dx = divmod(best, x1 - x0)
            pred_y = y0 + dy
            pred_x = x0 + dx

            epe = float(np.linalg.norm(np.array([pred_x + 0.5 - gt_x, pred_y + 0.5 - gt_y], dtype=np.float32)))
            endpoint_errors.append(epe)
            match_success.append(1.0 if epe <= 1.5 else 0.0)
            total_points += 1

            x1h = np.array([x + 0.5, y + 0.5, 1.0], dtype=np.float32)
            x2h = np.array([pred_x + 0.5, pred_y + 0.5, 1.0], dtype=np.float32)
            a = np.stack(
                [
                    x1h[0] * p1[2] - p1[0],
                    x1h[1] * p1[2] - p1[1],
                    x2h[0] * p2[2] - p2[0],
                    x2h[1] * p2[2] - p2[1],
                ],
                axis=0,
            )
            _, _, vh = np.linalg.svd(a)
            homog = vh[-1]
            if abs(float(homog[3])) < 1e-8:
                continue
            pred_world = homog[:3] / homog[3]
            point_errors.append(float(np.linalg.norm(pred_world - world)))
            triangulation_success += 1

    return {
        "match_count": float(total_points),
        "match_epe": float(np.mean(endpoint_errors)) if endpoint_errors else float("nan"),
        "match_success@1.5px": float(np.mean(match_success)) if match_success else float("nan"),
        "triangulation_count": float(triangulation_success),
        "triangulation_mae": float(np.mean(point_errors)) if point_errors else float("nan"),
    }


def select_representative_index(edge: np.ndarray, corner: np.ndarray) -> int:
    scores = edge.reshape(len(edge), -1).sum(axis=1) + 2.0 * corner.reshape(len(corner), -1).sum(axis=1)
    return int(np.argmax(scores))


def feature_maps_to_pca_rgb(feature_maps: list[np.ndarray]) -> list[np.ndarray]:
    flattened = [fm.transpose(1, 2, 0).reshape(-1, fm.shape[0]) for fm in feature_maps]
    matrix = np.concatenate(flattened, axis=0)
    n_components = min(3, matrix.shape[1])
    pca_matrix = np.zeros((matrix.shape[0], 3), dtype=np.float32)
    if n_components > 0:
        centered = matrix - matrix.mean(axis=0, keepdims=True)
        u, s, vh = np.linalg.svd(centered, full_matrices=False)
        projected = centered @ vh[:n_components].T
        projected = projected.astype(np.float32)
        for c in range(n_components):
            channel = projected[:, c]
            channel = (channel - channel.min()) / max(float(channel.max() - channel.min()), 1e-8)
            pca_matrix[:, c] = channel
    outputs = []
    cursor = 0
    for fm in feature_maps:
        size = fm.shape[1] * fm.shape[2]
        rgb = pca_matrix[cursor : cursor + size].reshape(fm.shape[1], fm.shape[2], 3)
        outputs.append(rgb)
        cursor += size
    return outputs


def tensor_from_image(image: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(image[None, ...]).to(device)


def compute_action_contributions(
    model: ComparisonModel,
    current_image: np.ndarray,
    next_image: np.ndarray,
    dof_index: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    current = tensor_from_image(current_image, device)
    nxt = tensor_from_image(next_image, device)

    pre_current = model.prepool(current)
    pre_current.retain_grad()
    feat_current = model.encoder_pool(pre_current)
    feat_current.retain_grad()
    feat_next = model.encode(nxt)
    fused, action_pred = model.action_from_pair(feat_current, feat_next)
    fused.retain_grad()

    model.zero_grad(set_to_none=True)
    action_pred[0, dof_index].backward()

    fused_contrib = (fused.grad * fused).abs().sum(dim=1)[0].detach().cpu().numpy()
    fused_contrib = fused_contrib - fused_contrib.min()
    fused_contrib = fused_contrib / max(float(fused_contrib.max()), 1e-8)

    current_contrib = (pre_current.grad * pre_current).abs().sum(dim=1)[0].detach().cpu().numpy()
    current_contrib = current_contrib - current_contrib.min()
    current_contrib = current_contrib / max(float(current_contrib.max()), 1e-8)

    return fused.detach().cpu().numpy()[0], fused_contrib, current_contrib


def plot_label_example(image: np.ndarray, edge: np.ndarray, corner: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    axes[0].imshow(np.transpose(image, (1, 2, 0)))
    axes[0].set_title("Current frame")
    axes[1].imshow(edge[0], cmap="gray")
    axes[1].set_title("Boundary GT")
    axes[2].imshow(corner[0], cmap="gray")
    axes[2].set_title("Corner GT")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_metric_bars(results: dict[str, dict[str, float]], metric_names: list[str], title: str, path: Path) -> None:
    methods = list(results.keys())
    x = np.arange(len(methods))
    width = 0.18 if len(metric_names) >= 4 else 0.22
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for idx, metric in enumerate(metric_names):
        values = [results[m][metric] for m in methods]
        ax.bar(x + (idx - (len(metric_names) - 1) / 2.0) * width, values, width=width, label=metric)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_TITLES[m] for m in methods], rotation=20, ha="right")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_top_kernel_views(
    method: str,
    model: ComparisonModel,
    images: np.ndarray,
    kernel_indices: dict[str, int],
    device: torch.device,
    path: Path,
) -> None:
    chosen = np.linspace(0, len(images) - 1, num=5, dtype=int)
    fig, axes = plt.subplots(3, 5, figsize=(15, 8))
    model.eval()
    with torch.no_grad():
        for col, idx in enumerate(chosen):
            image = images[idx]
            pre = model.prepool(tensor_from_image(image, device)).detach().cpu().numpy()[0]
            axes[0, col].imshow(np.transpose(image, (1, 2, 0)))
            axes[0, col].set_title(f"View {col + 1}")
            axes[1, col].imshow(pre[kernel_indices["edge"]], cmap="inferno")
            axes[2, col].imshow(pre[kernel_indices["corner"]], cmap="inferno")
            for row in range(3):
                axes[row, col].axis("off")
    axes[1, 0].set_ylabel(f"Edge k={kernel_indices['edge']}")
    axes[2, 0].set_ylabel(f"Corner k={kernel_indices['corner']}")
    fig.suptitle(f"{METHOD_TITLES[method]} top kernels across views")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_action_case_study(
    model: ComparisonModel,
    renderer: CubeRenderer,
    device: torch.device,
    path: Path,
) -> None:
    case_specs = [
        ("tx +0.20", 0, np.array([0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)),
        ("tz +0.20", 2, np.array([0.0, 0.0, 0.20, 0.0, 0.0, 0.0], dtype=np.float32)),
        ("rx +0.12", 3, np.array([0.0, 0.0, 0.0, 0.12, 0.0, 0.0], dtype=np.float32)),
        ("rz +0.12", 5, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.12], dtype=np.float32)),
    ]
    rng = np.random.default_rng(SEED + 301)
    base_pose = renderer.sample_pose(rng)
    for _ in range(200):
        candidate = renderer.sample_pose(rng)
        image, meta = renderer.render(candidate)
        if pose_is_valid(meta, renderer.image_size):
            base_pose = candidate
            break
    current_image, _ = renderer.render(base_pose)
    current_chw = np.transpose(current_image, (2, 0, 1)).astype(np.float32)

    fig, axes = plt.subplots(4, 5, figsize=(15.5, 10.5))
    axes[0, 0].imshow(np.transpose(current_chw, (1, 2, 0)))
    axes[0, 0].set_title("Current frame")
    axes[1, 0].axis("off")
    axes[2, 0].axis("off")
    axes[3, 0].axis("off")
    axes[1, 0].text(0.5, 0.5, "Fused\nPCA", ha="center", va="center", fontsize=12)
    axes[2, 0].text(0.5, 0.5, "Fused\ncontribution", ha="center", va="center", fontsize=12)
    axes[3, 0].text(0.5, 0.5, "Current feat\ncontribution", ha="center", va="center", fontsize=12)
    axes[0, 0].axis("off")

    for col, (title, dof_index, motion) in enumerate(case_specs, start=1):
        next_pose = renderer.apply_relative_motion(base_pose, motion)
        next_image, _ = renderer.render(next_pose)
        next_chw = np.transpose(next_image, (2, 0, 1)).astype(np.float32)
        fused, fused_contrib, current_contrib = compute_action_contributions(model, current_chw, next_chw, dof_index, device)
        pca_rgb = feature_maps_to_pca_rgb([fused])[0]

        axes[0, col].imshow(np.transpose(next_chw, (1, 2, 0)))
        axes[0, col].set_title(title)
        axes[1, col].imshow(np.clip(pca_rgb, 0.0, 1.0))
        h2 = axes[2, col].imshow(fused_contrib, cmap="magma")
        h3 = axes[3, col].imshow(current_contrib, cmap="magma")
        for row in range(4):
            axes[row, col].axis("off")
        fig.colorbar(h2, ax=axes[2, col], fraction=0.046, pad=0.04)
        fig.colorbar(h3, ax=axes[3, col], fraction=0.046, pad=0.04)

    fig.suptitle("Action single-axis case study with fused/current contribution maps")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def metrics_table(results: dict[str, dict[str, float]], methods: list[str] | None = None) -> str:
    methods = METHODS if methods is None else methods
    lines = [
        "| method | edge probe AP | edge probe F1 | corner probe AP | corner probe F1 | best kernel edge AP | best kernel corner AP | match EPE | match success@1.5px | triangulation MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in methods:
        item = results[method]
        lines.append(
            "| "
            f"{METHOD_TITLES[method]} | "
            f"{item['probe_edge_ap']:.4f} | "
            f"{item['probe_edge_f1']:.4f} | "
            f"{item['probe_corner_ap']:.4f} | "
            f"{item['probe_corner_f1']:.4f} | "
            f"{item['best_edge_kernel_ap']:.4f} | "
            f"{item['best_corner_kernel_ap']:.4f} | "
            f"{item['match_epe']:.4f} | "
            f"{item['match_success@1.5px']:.4f} | "
            f"{item['triangulation_mae']:.4f} |"
        )
    return "\n".join(lines)


def auxiliary_table(results: dict[str, dict[str, float]], methods: list[str] | None = None) -> str:
    methods = METHODS if methods is None else methods
    lines = [
        "| method | translation RMSE | rotation RMSE | pred loss | recon loss | recon PSNR |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in methods:
        item = results[method]
        lines.append(
            "| "
            f"{METHOD_TITLES[method]} | "
            f"{item.get('translation_rmse', float('nan')):.4f} | "
            f"{item.get('rotation_rmse', float('nan')):.4f} | "
            f"{item.get('pred_loss', float('nan')):.4f} | "
            f"{item.get('recon_loss', float('nan')):.4f} | "
            f"{item.get('reconstruction_psnr', float('nan')):.2f} |"
        )
    return "\n".join(lines)


def build_base64_report() -> str:
    lines = ["# Base64 Images", ""]
    for image_path in sorted(IMAGE_DIR.glob("*.png")):
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        lines.extend([f"## {image_path.name}", "", encoded, ""])
    return "\n".join(lines)


def build_inline_base64_report(report_text: str) -> str:
    pattern = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<path>images/[^)]+)\)")

    def replace(match: re.Match[str]) -> str:
        image_path = OUTPUT_DIR / match.group("path")
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return f"![{match.group('alt')}](data:image/png;base64,{encoded})"

    return pattern.sub(replace, report_text)


def build_report(
    train_metrics: dict[str, dict[str, float]],
    comparison_results: dict[str, dict[str, float]],
    label_example: str,
    edge_bars: str,
    match_bars: str,
    action_case: str,
    appendix_images: dict[str, str],
) -> str:
    best_edge = max(METHODS, key=lambda name: comparison_results[name]["probe_edge_ap"])
    best_corner = max(METHODS, key=lambda name: comparison_results[name]["probe_corner_ap"])
    best_match = min(METHODS, key=lambda name: comparison_results[name]["match_epe"])

    lines = [
        "# 边界 / 角点 Kernel 对比实验（C=16）",
        "",
        "## 实验目标",
        "",
        "比较 4 种训练目标下，encoder 第一层卷积是否更容易学出能抓边界、角点的 kernel，并评估这些高激活点作为 landmark 时，对相邻帧匹配与三角化的帮助。",
        "",
        "## 比较方法",
        "",
        "- `Action + Prediction`：相邻帧回归 6 DoF action，同时预测下一帧 feature。",
        "- `Action Only`：只做相邻帧 action 回归。",
        "- `Reconstruction Only`：单帧 autoencoder，重建当前帧图像。",
        "- `Prediction + Decoder`：输入当前帧 feature 与真值 action，先预测下一帧 feature，再通过 decoder 解码到下一帧图像，并在图像层面监督。",
        "",
        "## 模型配置",
        "",
        f"- 图像分辨率：`{IMAGE_SIZE}x{IMAGE_SIZE}`，固定 encoder channel 数 `C={CHANNELS}`。",
        f"- Encoder：`Conv2d(3->16, kernel={FIRST_LAYER_KERNEL_SIZE}, padding={FIRST_LAYER_PADDING}) + GELU + MaxPool2d(2)`。",
        f"- 所有分支的第一层卷积统一为 `{FIRST_LAYER_KERNEL_SIZE}x{FIRST_LAYER_KERNEL_SIZE}`：encoder、action fusion、prediction head 首层、decoder 首层。",
        "- Action head：首层融合卷积后接局部 `5x5` 卷积，再接全局感受野卷积与线性 6 DoF 回归。",
        f"- Prediction head：动作嵌入 broadcast 到当前帧 pooled feature 上，经过 `{FIRST_LAYER_KERNEL_SIZE}x{FIRST_LAYER_KERNEL_SIZE} + GELU + 5x5` 预测下一帧 feature。",
        f"- Reconstruction head：pooled feature 或预测的下一帧 feature 经过 `{FIRST_LAYER_KERNEL_SIZE}x{FIRST_LAYER_KERNEL_SIZE}` 首层卷积和上采样 decoder 解码成图像。",
        f"- 训练轮数：主模型统一 `{EPOCHS}` 轮，batch size `{BATCH_SIZE}`，Adam 学习率 `{LEARNING_RATE}`。",
        "",
        "## 边界 / 角点真值",
        "",
        "- 边界：由渲染得到的 `face_buffer` 在 4 邻域内发生面 id 变化的位置。",
        "- 角点：局部 `3x3` 邻域内出现 3 个及以上可见面的像素，再做半径 1 的轻微膨胀。",
        "",
        f"![Label example](images/{label_example})",
        "",
        "## 主结果",
        "",
        metrics_table(comparison_results),
        "",
        "## 任务辅助指标",
        "",
        auxiliary_table(train_metrics),
        "",
        "## 观察",
        "",
        f"- 边界 probe AP 最好的方法是 `{METHOD_TITLES[best_edge]}`。",
        f"- 角点 probe AP 最好的方法是 `{METHOD_TITLES[best_corner]}`。",
        f"- 用高激活点做局部匹配时，match EPE 最低的方法是 `{METHOD_TITLES[best_match]}`。",
        "- `probe` 指标衡量 frozen feature 线性可解码出边界/角点的程度；`best kernel AP` 衡量单个 kernel 是否已经显式变成边界或角点检测器。",
        "- `match EPE / success / triangulation MAE` 直接衡量这些高激活点被当作 landmark 后，对跨帧匹配和三维恢复是否真的有用。",
        "",
        "## 边界 / 角点定量对比图",
        "",
        f"![Edge corner comparison](images/{edge_bars})",
        "",
        "## 最终任务：匹配与三角化",
        "",
        "做法：对每个模型取相邻两帧的 encoder pre-pool feature map，用 feature 向量范数作为置信度，选取当前帧高激活点作为 landmark；随后在下一帧的局部邻域内做 feature 相似度匹配，最后用已知两帧相机位姿做线性三角化，评估匹配误差和三维点误差。",
        "",
        f"![Matching triangulation comparison](images/{match_bars})",
        "",
        "## Action 单轴 case study",
        "",
        "以下 case study 以 `Action + Prediction` 为例，除了 fused feature 的 PCA 与 contribution map 外，再增加一行显示当前帧 feature map 上的 action contribution。",
        "",
        f"![Action case study](images/{action_case})",
        "",
        "## 附录：各方法最像边界 / 角点的 kernel",
        "",
    ]

    for method in METHODS:
        lines.extend(
            [
                f"### {METHOD_TITLES[method]}",
                "",
                f"![{METHOD_TITLES[method]} top kernels](images/{appendix_images[method]})",
                "",
            ]
        )

    lines.extend(
        [
            "## 原始文件",
            "",
            f"- 评估摘要 Markdown：`{EVAL_MARKDOWN_PATH.name}`",
            f"- Markdown 报告：`{REPORT_PATH.name}`",
            f"- base64 图像文档：`{BASE64_REPORT_PATH.name}`",
            f"- 可直接分享的内嵌图片 Markdown：`{INLINE_REPORT_PATH.name}`",
            f"- 指标 JSON：`{METRICS_PATH.name}`",
        ]
    )
    return "\n".join(lines)


def build_evaluation_markdown(
    train_metrics: dict[str, dict[str, float]],
    comparison_results: dict[str, dict[str, float]],
    methods: list[str],
) -> str:
    lines = [
        "# Evaluation Results",
        "",
        "## Run Config",
        "",
        f"- Image size: `{IMAGE_SIZE}x{IMAGE_SIZE}`",
        f"- Channels: `{CHANNELS}`",
        f"- Epochs: `{EPOCHS}`",
        f"- Batch size: `{BATCH_SIZE}`",
        f"- First-layer conv kernel: `{FIRST_LAYER_KERNEL_SIZE}x{FIRST_LAYER_KERNEL_SIZE}`",
        "",
        "## Frozen Feature Metrics",
        "",
        metrics_table(comparison_results, methods),
        "",
        "## Training / Auxiliary Metrics",
        "",
        auxiliary_table(train_metrics, methods),
        "",
        "## Checkpoints",
        "",
    ]
    for method in methods:
        lines.append(f"- `{METHOD_TITLES[method]}`: `{method_checkpoint_path(method).name}`")
    return "\n".join(lines)


def evaluate_models(
    renderer: CubeRenderer,
    data: dict[str, np.ndarray],
    models: dict[str, ComparisonModel],
    train_metrics: dict[str, dict[str, float]],
    histories: dict[str, list[dict[str, float]]],
    device: torch.device,
) -> None:
    comparison_results: dict[str, dict[str, float]] = {}
    appendix_images: dict[str, str] = {}

    for method in METHODS:
        print(f"Evaluating frozen features for {method}")
        train_feat = extract_prepool_features(models[method], data["train_current"], device)
        val_feat = extract_prepool_features(models[method], data["val_current"], device)
        probe_metrics = train_probe(
            train_features=train_feat,
            train_edge=data["train_edge"],
            train_corner=data["train_corner"],
            val_features=val_feat,
            val_edge=data["val_edge"],
            val_corner=data["val_corner"],
            device=device,
        )
        kernel_metrics = best_single_kernel_metrics(val_feat, data["val_edge"], data["val_corner"])
        match_metrics = evaluate_landmark_matching(renderer, models[method], data, device)
        comparison_results[method] = {
            **train_metrics[method],
            **probe_metrics,
            **kernel_metrics,
            **match_metrics,
        }

        appendix_name = f"{method}_top_kernels.png"
        plot_top_kernel_views(
            method=method,
            model=models[method],
            images=data["val_current"],
            kernel_indices={
                "edge": int(kernel_metrics["best_edge_kernel_index"]),
                "corner": int(kernel_metrics["best_corner_kernel_index"]),
            },
            device=device,
            path=IMAGE_DIR / appendix_name,
        )
        appendix_images[method] = appendix_name

    sample_index = select_representative_index(data["val_edge"], data["val_corner"])
    label_example_name = "label_example.png"
    plot_label_example(
        image=data["val_current"][sample_index],
        edge=data["val_edge"][sample_index],
        corner=data["val_corner"][sample_index],
        path=IMAGE_DIR / label_example_name,
    )

    edge_bars_name = "edge_corner_metric_bars.png"
    plot_metric_bars(
        comparison_results,
        metric_names=["probe_edge_ap", "probe_corner_ap", "best_edge_kernel_ap", "best_corner_kernel_ap"],
        title="Boundary / corner quality across methods",
        path=IMAGE_DIR / edge_bars_name,
    )

    match_bars_name = "matching_triangulation_bars.png"
    plot_metric_bars(
        comparison_results,
        metric_names=["match_epe", "match_success@1.5px", "triangulation_mae"],
        title="Landmark matching / triangulation across methods",
        path=IMAGE_DIR / match_bars_name,
    )

    action_case_name = "action_case_study_action_prediction.png"
    plot_action_case_study(models["action_prediction"], renderer, device, IMAGE_DIR / action_case_name)

    report = build_report(
        train_metrics=train_metrics,
        comparison_results=comparison_results,
        label_example=label_example_name,
        edge_bars=edge_bars_name,
        match_bars=match_bars_name,
        action_case=action_case_name,
        appendix_images=appendix_images,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")
    EVAL_MARKDOWN_PATH.write_text(
        build_evaluation_markdown(train_metrics=train_metrics, comparison_results=comparison_results, methods=METHODS),
        encoding="utf-8",
    )
    BASE64_REPORT_PATH.write_text(build_base64_report(), encoding="utf-8")
    INLINE_REPORT_PATH.write_text(build_inline_base64_report(report), encoding="utf-8")

    payload = {
        "config": current_experiment_config(),
        "train_metrics": train_metrics,
        "comparison_results": comparison_results,
        "histories": histories,
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Evaluation markdown written to {EVAL_MARKDOWN_PATH}")
    print(f"Markdown report written to {REPORT_PATH}")
    print(f"Base64 report written to {BASE64_REPORT_PATH}")
    print(f"Inline base64 report written to {INLINE_REPORT_PATH}")
    print(f"Metrics written to {METRICS_PATH}")


def main() -> None:
    ensure_dirs()
    set_seed(SEED)
    device = device_for_training()
    methods = selected_methods()
    print(f"Using device: {device}")
    print(f"Selected methods: {methods}")

    renderer = CubeRenderer(image_size=IMAGE_SIZE)
    data = generate_dataset(renderer, TRAIN_SAMPLES, VAL_SAMPLES, seed=SEED)
    if PREPARE_DATA_ONLY:
        print(f"Dataset cache ready at {DATASET_CACHE}")
        return

    train_loader, val_loader, action_mean, action_std = build_dataloaders(data, batch_size=BATCH_SIZE)
    models: dict[str, ComparisonModel] = {}
    train_metrics: dict[str, dict[str, float]] = {}
    histories: dict[str, list[dict[str, float]]] = {}

    if EVAL_ONLY:
        for method in METHODS:
            print(f"Loading checkpoint for {method}")
            model, metrics, history = load_checkpointed_method(method=method, device=device)
            models[method] = model
            train_metrics[method] = metrics
            histories[method] = history
        evaluate_models(renderer, data, models, train_metrics, histories, device)
        return

    for method in methods:
        print(f"Preparing {method}")
        model, metrics, history, loaded = load_or_train_method(
            method=method,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            action_mean=action_mean,
            action_std=action_std,
        )
        models[method] = model
        train_metrics[method] = metrics
        histories[method] = history
        print(f"{'Loaded' if loaded else 'Finished'} {method}: loss={metrics['loss']:.4f}")

    if TRAIN_ONLY:
        print("Training-only mode enabled; skipping aggregate evaluation.")
        return

    if methods != METHODS:
        raise RuntimeError("Aggregate evaluation requires all methods. Use EVAL_ONLY=1 after training per-method checkpoints.")

    evaluate_models(renderer, data, models, train_metrics, histories, device)


if __name__ == "__main__":
    main()
