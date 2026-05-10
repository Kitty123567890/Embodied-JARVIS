from __future__ import annotations

import unittest

from vision_agent.intrinsics import normalize_camera_intrinsics


class LandmarkIntrinsicsTests(unittest.TestCase):
    def test_normalizes_opencv_camera_matrix_format(self):
        intr = normalize_camera_intrinsics(
            {
                "camera_matrix": [
                    [989.1, 0.0, 237.7],
                    [0.0, 983.8, 276.9],
                    [0.0, 0.0, 1.0],
                ],
                "dist_coeffs": [0.1, -0.2, 0.01, 0.02, 0.0],
            }
        )

        self.assertEqual(intr["fx"], 989.1)
        self.assertEqual(intr["fy"], 983.8)
        self.assertEqual(intr["cx"], 237.7)
        self.assertEqual(intr["cy"], 276.9)
        self.assertEqual(intr["distortion"], [0.1, -0.2, 0.01, 0.02, 0.0])

    def test_rejects_unusable_format(self):
        with self.assertRaisesRegex(ValueError, "camera_intrinsics"):
            normalize_camera_intrinsics({"model": "unknown"})


if __name__ == "__main__":
    unittest.main()
