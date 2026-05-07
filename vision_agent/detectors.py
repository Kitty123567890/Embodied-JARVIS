from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision_agent.config import DetectorConfig

try:
    import onnxruntime as ort  # type: ignore
except Exception:  # pragma: no cover
    ort = None

try:
    from ultralytics import YOLO  # type: ignore
except Exception:  # pragma: no cover
    YOLO = None


@dataclass(slots=True)
class Detection:
    label: str
    score: float
    bbox: list[int]


class YOLODetector:
    def __init__(self, config: DetectorConfig):
        self.config = config
        self._model = None
        path = Path(config.yolo_model_path)
        if YOLO is not None and path.exists():
            self._model = YOLO(str(path))

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        if self._model is None:
            return []
        results = self._model.predict(image_bgr, conf=self.config.yolo_confidence, verbose=False)
        detections: list[Detection] = []
        for result in results:
            names = getattr(result, "names", {})
            for box in result.boxes:
                cls = int(box.cls[0].item())
                xyxy = box.xyxy[0].tolist()
                detections.append(
                    Detection(
                        label=str(names.get(cls, cls)),
                        score=float(box.conf[0].item()),
                        bbox=[int(round(v)) for v in xyxy],
                    )
                )
        return detections


class RetinaFaceDetector:
    def __init__(self, config: DetectorConfig):
        self.config = config
        self._session = None
        self._input_name = None
        path = Path(config.retinaface_model_path)
        if ort is not None and path.exists():
            self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self._input_name = self._session.get_inputs()[0].name

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        if self._session is None or self._input_name is None:
            return []
        inp, scale_w, scale_h = self._preprocess(image_bgr)
        outputs = self._session.run(None, {self._input_name: inp})
        if len(outputs) < 3:
            return []
        loc, conf, _landms = outputs[:3]
        priors = self._prior_box(self.config.retinaface_input_size, self.config.retinaface_input_size)
        boxes = self._decode_boxes(loc[0], priors)
        scores = conf[0][:, 1]
        boxes[:, [0, 2]] *= scale_w
        boxes[:, [1, 3]] *= scale_h
        keep = scores >= self.config.face_confidence
        if not np.any(keep):
            return []
        boxes = boxes[keep]
        scores = scores[keep]
        order = scores.argsort()[::-1]
        boxes = boxes[order]
        scores = scores[order]
        keep_indices = self._nms(boxes, scores, 0.4)
        detections: list[Detection] = []
        for idx in keep_indices:
            x1, y1, x2, y2 = boxes[idx]
            detections.append(
                Detection(
                    label="face",
                    score=float(scores[idx]),
                    bbox=[int(max(0, round(x1))), int(max(0, round(y1))), int(max(0, round(x2))), int(max(0, round(y2)))],
                )
            )
        return detections

    def _preprocess(self, image_bgr: np.ndarray) -> tuple[np.ndarray, float, float]:
        h, w = image_bgr.shape[:2]
        target = self.config.retinaface_input_size
        resized = cv2.resize(image_bgr, (target, target))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb -= np.array([104, 117, 123], dtype=np.float32)
        chw = np.transpose(rgb, (2, 0, 1))[None, ...]
        return chw, w / float(target), h / float(target)

    @staticmethod
    def _prior_box(width: int, height: int) -> np.ndarray:
        min_sizes = [[16, 32], [64, 128], [256, 512]]
        steps = [8, 16, 32]
        anchors: list[list[float]] = []
        for min_sizes_i, step in zip(min_sizes, steps):
            feat_h = math.ceil(height / step)
            feat_w = math.ceil(width / step)
            for i in range(feat_h):
                for j in range(feat_w):
                    for min_size in min_sizes_i:
                        s_kx = min_size / width
                        s_ky = min_size / height
                        cx = (j + 0.5) * step / width
                        cy = (i + 0.5) * step / height
                        anchors.append([cx, cy, s_kx, s_ky])
        return np.asarray(anchors, dtype=np.float32)

    @staticmethod
    def _decode_boxes(loc: np.ndarray, priors: np.ndarray) -> np.ndarray:
        variances = [0.1, 0.2]
        boxes = np.concatenate(
            (
                priors[:, :2] + loc[:, :2] * variances[0] * priors[:, 2:],
                priors[:, 2:] * np.exp(loc[:, 2:] * variances[1]),
            ),
            axis=1,
        )
        boxes[:, :2] -= boxes[:, 2:] / 2
        boxes[:, 2:] += boxes[:, :2]
        return boxes

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        keep: list[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr <= threshold)[0]
            order = order[inds + 1]
        return keep
