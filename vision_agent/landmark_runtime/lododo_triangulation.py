from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


@dataclass(slots=True)
class TriangulationConfig:
    min_target_views: int = 2
    max_reprojection_error_px: float = 12.0
    iou_threshold: float = 0.15
    same_class_score_threshold: float = 0.40
    bbox_size_tolerance: float = 0.10


@dataclass(slots=True)
class TargetObservation:
    frame_name: str
    pose_label: str
    detection: dict[str, Any]
    R_wc: np.ndarray
    t_wc: np.ndarray


@dataclass(slots=True)
class TriangulatedLandmark:
    point_world: np.ndarray
    source_observation: TargetObservation
    observations: list[TargetObservation]
    reprojection_error_px: float
    score: float


def triangulate_target(
    observations: list[TargetObservation],
    intrinsics: dict[str, Any],
    config: TriangulationConfig,
) -> TriangulatedLandmark | None:
    valid_observations = [obs for obs in observations if _valid_bbox(obs.detection.get("bbox"))]
    if len(valid_observations) < config.min_target_views:
        return None

    best: TriangulatedLandmark | None = None
    max_views = len(valid_observations)
    min_views = max(2, int(config.min_target_views))
    for view_count in range(max_views, min_views - 1, -1):
        for group in combinations(valid_observations, view_count):
            candidate = _triangulate_group(list(group), intrinsics, config)
            if candidate is None:
                continue
            if best is None or candidate.score > best.score:
                best = candidate

    return best


def _triangulate_group(
    observations: list[TargetObservation],
    intrinsics: dict[str, Any],
    config: TriangulationConfig,
) -> TriangulatedLandmark | None:
    points_norm = [_normalized_bbox_center(obs.detection["bbox"], intrinsics) for obs in observations]
    if any(point is None for point in points_norm):
        return None

    rows = []
    for obs, point_norm in zip(observations, points_norm):
        u, v = point_norm
        projection = np.concatenate([obs.R_wc.astype(float), obs.t_wc.reshape(3, 1).astype(float)], axis=1)
        rows.append(u * projection[2] - projection[0])
        rows.append(v * projection[2] - projection[1])
    matrix = np.stack(rows, axis=0)
    try:
        _u, _s, vh = np.linalg.svd(matrix)
    except np.linalg.LinAlgError:
        return None
    homogeneous = vh[-1]
    if abs(float(homogeneous[3])) < 1e-9:
        return None
    point_world = (homogeneous[:3] / homogeneous[3]).astype(float)
    if not np.isfinite(point_world).all():
        return None

    camera_points = [(obs.R_wc @ point_world + obs.t_wc).astype(float) for obs in observations]
    if any((not np.isfinite(point).all()) or float(point[2]) <= 1e-4 for point in camera_points):
        return None

    reprojection_error_px = _mean_reprojection_error_px(point_world, observations, intrinsics)
    if not np.isfinite(reprojection_error_px) or reprojection_error_px > config.max_reprojection_error_px:
        return None

    source_observation = max(observations, key=lambda obs: float(obs.detection.get("score", 0.0)))
    detection_score = float(np.mean([float(obs.detection.get("score", 0.0)) for obs in observations]))
    geometry_score = _mean_geometry_match_score(observations, config)
    error_score = 1.0 / (1.0 + reprojection_error_px)
    score = detection_score + geometry_score + error_score + 0.1 * len(observations)

    return TriangulatedLandmark(
        point_world=point_world,
        source_observation=source_observation,
        observations=observations,
        reprojection_error_px=float(reprojection_error_px),
        score=float(score),
    )


def _normalized_bbox_center(bbox: list[int] | tuple[int, ...], intrinsics: dict[str, Any]) -> tuple[float, float] | None:
    if not _valid_bbox(bbox):
        return None
    x0, y0, x1, y1 = [float(value) for value in bbox]
    center = np.array([[[0.5 * (x0 + x1), 0.5 * (y0 + y1)]]], dtype=np.float32)
    K = np.array(
        [
            [float(intrinsics["fx"]), 0.0, float(intrinsics["cx"])],
            [0.0, float(intrinsics["fy"]), float(intrinsics["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    distortion = np.array(intrinsics.get("distortion", []), dtype=np.float32)
    if distortion.size and cv2 is not None:
        undistorted = cv2.undistortPoints(center, K, distortion)
        return float(undistorted[0, 0, 0]), float(undistorted[0, 0, 1])
    return (
        float((center[0, 0, 0] - K[0, 2]) / K[0, 0]),
        float((center[0, 0, 1] - K[1, 2]) / K[1, 1]),
    )


def _mean_reprojection_error_px(
    point_world: np.ndarray,
    observations: list[TargetObservation],
    intrinsics: dict[str, Any],
) -> float:
    errors = []
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])
    for obs in observations:
        camera_point = obs.R_wc @ point_world + obs.t_wc
        z = float(camera_point[2])
        if z <= 1e-9:
            return float("inf")
        projected = np.array([fx * float(camera_point[0]) / z + cx, fy * float(camera_point[1]) / z + cy], dtype=float)
        observed = np.array(_bbox_center_px(obs.detection["bbox"]), dtype=float)
        errors.append(float(np.linalg.norm(projected - observed)))
    return float(np.mean(errors)) if errors else float("inf")


def _mean_geometry_match_score(observations: list[TargetObservation], config: TriangulationConfig) -> float:
    if len(observations) < 2:
        return 0.0
    scores = []
    for first, second in combinations(observations, 2):
        scores.append(_geometry_match_score(first.detection, second.detection, config))
    return float(np.mean(scores)) if scores else 0.0


def _geometry_match_score(first: dict[str, Any], second: dict[str, Any], config: TriangulationConfig) -> float:
    first_bbox = first["bbox"]
    second_bbox = second["bbox"]
    iou = _bbox_iou(first_bbox, second_bbox)
    size_score = _bbox_size_similarity(first_bbox, second_bbox)
    label_bonus = 0.25 if _normalize_label(first.get("label", "")) == _normalize_label(second.get("label", "")) else 0.0
    if iou >= config.iou_threshold:
        return min(1.0, iou + 0.5 * size_score + label_bonus)
    if size_score < max(0.0, 1.0 - config.bbox_size_tolerance):
        return 0.5 * size_score + label_bonus
    return 0.5 * size_score + label_bonus


def _bbox_center_px(bbox: list[int] | tuple[int, ...]) -> tuple[float, float]:
    x0, y0, x1, y1 = [float(value) for value in bbox]
    return 0.5 * (x0 + x1), 0.5 * (y0 + y1)


def _bbox_size_similarity(first: list[int] | tuple[int, ...], second: list[int] | tuple[int, ...]) -> float:
    fw, fh = _bbox_size(first)
    sw, sh = _bbox_size(second)
    width_ratio = min(fw, sw) / max(fw, sw) if max(fw, sw) > 0 else 0.0
    height_ratio = min(fh, sh) / max(fh, sh) if max(fh, sh) > 0 else 0.0
    return float(0.5 * (width_ratio + height_ratio))


def _bbox_size(bbox: list[int] | tuple[int, ...]) -> tuple[float, float]:
    x0, y0, x1, y1 = [float(value) for value in bbox]
    return max(0.0, x1 - x0), max(0.0, y1 - y0)


def _bbox_iou(first: list[int] | tuple[int, ...], second: list[int] | tuple[int, ...]) -> float:
    ax0, ay0, ax1, ay1 = [float(value) for value in first]
    bx0, by0, bx1, by1 = [float(value) for value in second]
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    intersection = iw * ih
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0


def _valid_bbox(bbox: Any) -> bool:
    if not isinstance(bbox, list | tuple) or len(bbox) != 4:
        return False
    try:
        x0, y0, x1, y1 = [float(value) for value in bbox]
    except (TypeError, ValueError):
        return False
    return np.isfinite([x0, y0, x1, y1]).all() and x1 > x0 and y1 > y0


def _normalize_label(text: Any) -> str:
    return " ".join(str(text).strip().lower().replace("_", " ").split())
