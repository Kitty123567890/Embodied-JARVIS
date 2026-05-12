from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


if np is not None:
    from vision_agent.landmark_runtime.lododo_triangulation import (
        TargetObservation,
        TriangulationConfig,
        triangulate_target,
    )

    try:
        from vision_agent.landmark_runtime.service import LandmarkService
    except Exception:  # pragma: no cover
        LandmarkService = None
else:
    TargetObservation = None
    TriangulationConfig = None
    triangulate_target = None
    LandmarkService = None


INTRINSICS = {
    "fx": 500.0,
    "fy": 500.0,
    "cx": 320.0,
    "cy": 240.0,
    "distortion": [],
}


def bbox_for(point_world, R_wc, t_wc) -> list[int]:
    camera_point = R_wc @ point_world + t_wc
    u = INTRINSICS["fx"] * camera_point[0] / camera_point[2] + INTRINSICS["cx"]
    v = INTRINSICS["fy"] * camera_point[1] / camera_point[2] + INTRINSICS["cy"]
    return [int(round(u - 20)), int(round(v - 15)), int(round(u + 20)), int(round(v + 15))]


@unittest.skipIf(np is None, "numpy is required for lododo triangulation tests")
class LododoTriangulationTests(unittest.TestCase):
    def test_triangulates_target_from_two_camera_poses(self):
        point_world = np.array([0.0, 0.0, 2.0], dtype=float)
        R1 = np.eye(3, dtype=float)
        t1 = np.zeros(3, dtype=float)
        R2 = np.eye(3, dtype=float)
        t2 = np.array([-0.2, 0.0, 0.0], dtype=float)

        observations = [
            TargetObservation("frame_0000.png", "scan_view_front", {"label": "cup", "score": 0.9, "bbox": bbox_for(point_world, R1, t1)}, R1, t1),
            TargetObservation("frame_0001.png", "scan_view_minus_y", {"label": "cup", "score": 0.8, "bbox": bbox_for(point_world, R2, t2)}, R2, t2),
        ]

        result = triangulate_target(observations, INTRINSICS, TriangulationConfig(max_reprojection_error_px=1.0))

        self.assertIsNotNone(result)
        assert result is not None
        np.testing.assert_allclose(result.point_world, point_world, atol=0.02)
        self.assertLess(result.reprojection_error_px, 1.0)

    def test_rejects_single_view(self):
        point_world = np.array([0.0, 0.0, 2.0], dtype=float)
        R = np.eye(3, dtype=float)
        t = np.zeros(3, dtype=float)
        observations = [
            TargetObservation("frame_0000.png", "scan_view_front", {"label": "cup", "score": 0.9, "bbox": bbox_for(point_world, R, t)}, R, t)
        ]

        result = triangulate_target(observations, INTRINSICS, TriangulationConfig(min_target_views=2))

        self.assertIsNone(result)


class FakeYolo:
    def __init__(self, detections):
        self.detections = detections
        self.index = 0

    def detect(self, _image_bgr):
        detections = self.detections[self.index]
        self.index += 1
        return [SimpleNamespace(label=item["label"], score=item["score"], bbox=item["bbox"]) for item in detections]


class FakeVLM:
    def select_detection_for_target(self, _image_bgr, _target, _detections):
        return None


@unittest.skipIf(np is None or cv2 is None or LandmarkService is None, "numpy and cv2 are required for LandmarkService image IO")
class LandmarkServiceLododoBackendTests(unittest.TestCase):
    def test_locate_landmark_returns_camera_point_from_yolo_triangulation(self):
        point_world = np.array([0.0, 0.0, 2.0], dtype=float)
        R1 = np.eye(3, dtype=float)
        t1 = np.zeros(3, dtype=float)
        R2 = np.eye(3, dtype=float)
        t2 = np.array([-0.2, 0.0, 0.0], dtype=float)
        detections = [
            [{"label": "cup", "score": 0.9, "bbox": bbox_for(point_world, R1, t1)}],
            [{"label": "cup", "score": 0.8, "bbox": bbox_for(point_world, R2, t2)}],
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "scan_001"
            frames = root / "frames"
            frames.mkdir(parents=True)
            cv2.imwrite(str(frames / "frame_0000.png"), np.zeros((480, 640, 3), dtype=np.uint8))
            cv2.imwrite(str(frames / "frame_0001.png"), np.zeros((480, 640, 3), dtype=np.uint8))
            payload = {
                "camera_intrinsics": INTRINSICS,
                "pose_convention": "w2c",
                "frames": [
                    {"image": "frame_0000.png", "timestamp": 1.0, "pose_label": "scan_view_front", "R": R1.tolist(), "t": t1.tolist()},
                    {"image": "frame_0001.png", "timestamp": 2.0, "pose_label": "scan_view_minus_y", "R": R2.tolist(), "t": t2.tolist()},
                ],
            }
            (root / "scan_session.json").write_text(json.dumps(payload), encoding="utf-8")

            service = object.__new__(LandmarkService)
            service.config = SimpleNamespace(
                min_frames=2,
                min_target_views=2,
                max_reprojection_error_px=1.0,
                iou_threshold=0.15,
                same_class_score_threshold=0.40,
                bbox_size_tolerance=0.10,
                pose_convention="w2c",
            )
            service.yolo = FakeYolo(detections)
            service.vlm = FakeVLM()
            service.scan_root = Path(temp_dir)
            service.intrinsics = INTRINSICS
            service._sessions = {}
            service._target_aliases = {"cup": {"cup", "杯子"}}

            located = service.locate_landmark("scan_001", "杯子")

        self.assertEqual(located["landmark"]["type"], "camera_point")
        np.testing.assert_allclose(located["landmark"]["position"], [0.0, 0.0, 2.0], atol=0.02)
        self.assertEqual(located["debug"]["source_frame"], "frame_0000.png")
        self.assertEqual(len(located["debug"]["used_frames"]), 2)


if __name__ == "__main__":
    unittest.main()
