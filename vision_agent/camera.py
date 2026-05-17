from __future__ import annotations

import platform
import threading
from dataclasses import dataclass

import cv2
import numpy as np

from vision_agent.config import CameraConfig


@dataclass(slots=True)
class FrameData:
    image_bgr: np.ndarray
    width: int
    height: int


class CameraManager:
    def __init__(self, config: CameraConfig):
        self.config = config
        self._capture = None
        self._lock = threading.Lock()

    def _ensure_open(self) -> cv2.VideoCapture:
        with self._lock:
            if self._capture is None:
                cap = cv2.VideoCapture(self.config.index, self._backend_flag())
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
                self._capture = cap
            return self._capture

    def _backend_flag(self) -> int:
        backend = str(getattr(self.config, "backend", "auto") or "auto").strip().lower()
        if backend == "dshow":
            return cv2.CAP_DSHOW
        if backend == "msmf":
            return cv2.CAP_MSMF
        if backend == "v4l2":
            return cv2.CAP_V4L2
        if backend == "any":
            return cv2.CAP_ANY
        if platform.system().lower().startswith("win"):
            return cv2.CAP_DSHOW
        return cv2.CAP_ANY

    def capture_frame(self) -> FrameData:
        cap = self._ensure_open()
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to capture frame from camera")
        frame = self._to_working_frame(frame)
        h, w = frame.shape[:2]
        return FrameData(image_bgr=frame, width=w, height=h)

    def _to_working_frame(self, frame: np.ndarray) -> np.ndarray:
        target_w = int(getattr(self.config, "working_width", 0) or 0)
        target_h = int(getattr(self.config, "working_height", 0) or 0)
        if target_w <= 0 or target_h <= 0:
            return frame
        processed = frame
        if bool(getattr(self.config, "center_crop", True)):
            h, w = processed.shape[:2]
            crop_size = min(h, w)
            y0 = (h - crop_size) // 2
            x0 = (w - crop_size) // 2
            processed = processed[y0 : y0 + crop_size, x0 : x0 + crop_size]
        if (processed.shape[1], processed.shape[0]) == (target_w, target_h):
            return processed
        return cv2.resize(processed, (target_w, target_h), interpolation=cv2.INTER_AREA)

    def close(self) -> None:
        with self._lock:
            if self._capture is not None:
                self._capture.release()
                self._capture = None
