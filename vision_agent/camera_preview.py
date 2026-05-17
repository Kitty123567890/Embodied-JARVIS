from __future__ import annotations

import argparse
import time

import cv2

from vision_agent.camera import CameraManager
from vision_agent.config import load_config
from vision_agent.detectors import Detection, YOLODetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview the configured vision camera.")
    parser.add_argument("--config", default="config/vision.local.yaml", help="Vision YAML config path")
    parser.add_argument("--window", default="Embodied-JARVIS Camera", help="Preview window title")
    parser.add_argument("--no-yolo", action="store_true", help="Disable YOLO overlay")
    args = parser.parse_args()

    config = load_config(args.config)
    camera = CameraManager(config.camera)
    yolo = None if args.no_yolo else YOLODetector(config.detector)
    frame_count = 0
    last_time = time.time()
    fps = 0.0

    print(
        "camera preview: "
        f"index={config.camera.index}, size={config.camera.width}x{config.camera.height}, backend={config.camera.backend}"
    )
    if yolo is None:
        print("yolo overlay: disabled")
    elif yolo._model is None:
        print(f"yolo overlay: unavailable, model not loaded from {config.detector.yolo_model_path}")
    else:
        print(f"yolo overlay: {config.detector.yolo_model_path}, conf={config.detector.yolo_confidence}")
    print("press q or Esc to exit")
    try:
        while True:
            frame = camera.capture_frame().image_bgr
            detections = yolo.detect(frame) if yolo is not None else []
            draw_detections(frame, detections)
            frame_count += 1
            now = time.time()
            elapsed = now - last_time
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                last_time = now
            overlay = f"{config.camera.index} {frame.shape[1]}x{frame.shape[0]} {fps:.1f} FPS"
            cv2.putText(frame, overlay, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow(args.window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in {27, ord("q")}:
                break
    finally:
        camera.close()
        cv2.destroyAllWindows()


def draw_detections(frame, detections: list[Detection]) -> None:
    for det in detections:
        x0, y0, x1, y1 = det.bbox
        color = (0, 200, 255)
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
        label = f"{det.label} {det.score:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_text = max(y0, text_h + baseline + 4)
        cv2.rectangle(frame, (x0, y_text - text_h - baseline - 4), (x0 + text_w + 6, y_text + baseline - 2), color, -1)
        cv2.putText(frame, label, (x0 + 3, y_text - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)


if __name__ == "__main__":
    main()
