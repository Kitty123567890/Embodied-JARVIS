from __future__ import annotations


def normalize_camera_intrinsics(intr: dict) -> dict:
    if not isinstance(intr, dict):
        raise ValueError("camera_intrinsics must be an object")
    if {"fx", "fy", "cx", "cy"}.issubset(intr):
        normalized = dict(intr)
        if "distortion" not in normalized and "dist_coeffs" in normalized:
            normalized["distortion"] = normalized["dist_coeffs"]
        normalized.setdefault("distortion", [0.0, 0.0, 0.0, 0.0, 0.0])
        return normalized

    camera_matrix = intr.get("camera_matrix")
    if isinstance(camera_matrix, list) and len(camera_matrix) >= 3:
        try:
            normalized = dict(intr)
            normalized["fx"] = float(camera_matrix[0][0])
            normalized["fy"] = float(camera_matrix[1][1])
            normalized["cx"] = float(camera_matrix[0][2])
            normalized["cy"] = float(camera_matrix[1][2])
            normalized["distortion"] = intr.get("distortion", intr.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0]))
            return normalized
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"invalid camera_matrix in camera_intrinsics: {exc}") from exc

    raise ValueError("camera_intrinsics must contain fx/fy/cx/cy or camera_matrix")
