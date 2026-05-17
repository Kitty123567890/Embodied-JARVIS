from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence


HAND_EYE_PATH = Path(__file__).with_name("hand_eye.json")


def load_t_base_camera(path: str | Path = HAND_EYE_PATH) -> list[list[float]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    matrix = payload.get("T_base_camera")
    if not _is_4x4_matrix(matrix):
        raise ValueError("T_base_camera must be a 4x4 numeric matrix")
    return [[float(value) for value in row] for row in matrix]


def camera_to_base(point_camera: Sequence[float], hand_eye_path: str | Path = HAND_EYE_PATH) -> list[float]:
    if len(point_camera) != 3:
        raise ValueError("point_camera must be [x, y, z]")
    point_h = [float(point_camera[0]), float(point_camera[1]), float(point_camera[2]), 1.0]
    transform = load_t_base_camera(hand_eye_path)
    return [round(sum(row[index] * point_h[index] for index in range(4)), 6) for row in transform[:3]]


def _is_4x4_matrix(value: object) -> bool:
    if not isinstance(value, list) or len(value) != 4:
        return False
    for row in value:
        if not isinstance(row, list) or len(row) != 4:
            return False
        if not all(isinstance(item, int | float) for item in row):
            return False
    return True

