from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

try:
    import cv2
    import numpy as np
except Exception:  # pragma: no cover
    cv2 = None
    np = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main_agent.clients.http import JsonHttpClient
from main_agent.clients.mechanical_client import MechanicalClient
from main_agent.clients.vision_client import VisionClient
from main_agent.tool_executor import ToolExecutor, _status_joint_angles


def main() -> None:
    parser = argparse.ArgumentParser(description="Detailed target tracking debug.")
    parser.add_argument("target", help="Target name, e.g. bottle or 瓶子")
    parser.add_argument("--config", default="config/app.yaml", help="Main app YAML config path")
    parser.add_argument("--iterations", type=int, default=30, help="Maximum tracking/debug loop iterations")
    parser.add_argument("--poll-interval-sec", type=float, default=None, help="Override tracking poll interval")
    parser.add_argument("--dry-run", action="store_true", help="Compute actions but do not send move_joints")
    parser.add_argument("--show", action="store_true", help="Show the live camera debug image from vision-agent")
    args = parser.parse_args()
    if args.show and (cv2 is None or np is None):
        raise RuntimeError("--show requires opencv-python and numpy")

    config = load_yaml(args.config)
    request_id = f"debug_track_{uuid.uuid4().hex[:8]}"
    vision_cfg = config.get("vision_agent", {})
    mechanical_cfg = config.get("mechanical_agent", {})
    tracking_cfg = dict(config.get("tracking", {}))
    if args.poll_interval_sec is not None:
        tracking_cfg["poll_interval_sec"] = args.poll_interval_sec

    vision = VisionClient(JsonHttpClient(vision_cfg.get("base_url", "http://127.0.0.1:18081"), timeout=float(vision_cfg.get("timeout", 5.0))))
    mechanical = MechanicalClient(JsonHttpClient(mechanical_cfg.get("base_url", "http://127.0.0.1:18082"), timeout=float(mechanical_cfg.get("timeout", 5.0))))
    executor = ToolExecutor(
        vision,
        mechanical,
        default_speed=float(config.get("robot", {}).get("touch_speed", 0.2)),
        tracking_config=tracking_cfg,
    )

    print_json(
        {
            "request_id": request_id,
            "target": args.target,
            "iterations": args.iterations,
            "dry_run": args.dry_run,
            "show": args.show,
            "vision_base_url": vision.http.base_url,
            "mechanical_base_url": mechanical.http.base_url,
            "tracking_config_loaded": tracking_cfg,
            "tracking_config_effective": asdict(executor.tracking_config),
        }
    )

    scan_direction = 1.0
    scan_hold_angles = None
    tracking_reference_angles = None
    for iteration in range(1, max(int(args.iterations), 1) + 1):
        loop_started = time.perf_counter()

        observation = vision.observe_target(request_id, args.target, include_image=args.show)
        if args.show:
            show_debug_image(observation, window_name=f"track debug: {args.target}")
        found = bool(observation.get("found"))

        status = mechanical.get_status(request_id)
        current_angles = _status_joint_angles(status)
        if current_angles is None:
            print_json({"stop_reason": "mechanical status did not contain joint_angles"})
            return

        if found:
            if scan_hold_angles is not None:
                executor._tracking_pid.reset()
                tracking_reference_angles = None
            scan_hold_angles = None
            reference_angles = executor._tracking_reference_angles(current_angles, tracking_reference_angles)
            next_angles, pid_debug = executor._tracking_next_joint_angles(reference_angles, observation, return_debug=True)
            tracking_reference_angles = [float(value) for value in next_angles]
            mode = "track"
            scan_debug = None
        else:
            executor._tracking_pid.reset()
            tracking_reference_angles = None
            reference_angles = [float(value) for value in current_angles]
            if scan_hold_angles is None:
                scan_hold_angles = [float(value) for value in current_angles]
            previous_scan_direction = scan_direction
            next_angles, scan_direction = executor._tracking_scan_joint_angles(scan_hold_angles, current_angles[0], scan_direction)
            next_angles[1:] = [round(float(value), 6) for value in current_angles[1:]]
            scan_hold_angles = [float(value) for value in next_angles]
            pid_debug = None
            mode = "scan"
            scan_debug = {
                "message": "未识别到目标",
                "previous_scan_direction": previous_scan_direction,
                "next_scan_direction": scan_direction,
                "scan_step_deg": executor.tracking_config.scan_step_deg,
            }

        within_limits = executor._tracking_angles_within_limits(next_angles)
        if not within_limits:
            print_json(
                frame_debug_payload(
                    iteration=iteration,
                    mode=mode,
                    observation=observation,
                    current_angles=current_angles,
                    reference_angles=reference_angles,
                    next_angles=next_angles,
                    pid_debug=pid_debug,
                    scan_debug=scan_debug,
                    within_limits=within_limits,
                    dry_run=args.dry_run,
                    command_sent=False,
                    elapsed_sec=time.perf_counter() - loop_started,
                    stop_reason="next joint command would exceed configured tracking limits",
                )
            )
            return
        command_sent = False
        if next_angles != current_angles and not args.dry_run:
            mechanical.command(request_id, "move_joints", {"joint_angles": next_angles, "speed": executor.tracking_config.speed})
            command_sent = True

        elapsed = time.perf_counter() - loop_started
        print_json(
            frame_debug_payload(
                iteration=iteration,
                mode=mode,
                observation=observation,
                current_angles=current_angles,
                reference_angles=reference_angles,
                next_angles=next_angles,
                pid_debug=pid_debug,
                scan_debug=scan_debug,
                within_limits=within_limits,
                dry_run=args.dry_run,
                command_sent=command_sent,
                elapsed_sec=elapsed,
            )
        )
        sleep_sec = max(float(executor.tracking_config.poll_interval_sec) - elapsed, 0.0)
        if sleep_sec > 0:
            time.sleep(sleep_sec)
        if args.show and cv2.waitKey(1) & 0xFF in (27, ord("q")):
            print_json({"message": "Preview closed by user."})
            break

    print_json({"iterations": args.iterations, "message": "Reached iteration limit."})
    if args.show:
        cv2.destroyAllWindows()


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file_obj:
        return yaml.safe_load(file_obj) or {}


def print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def frame_debug_payload(
    iteration: int,
    mode: str,
    observation: dict[str, Any],
    current_angles: list[float],
    reference_angles: list[float],
    next_angles: list[float],
    pid_debug: dict[str, Any] | None,
    scan_debug: dict[str, Any] | None,
    within_limits: bool,
    dry_run: bool,
    command_sent: bool,
    elapsed_sec: float,
    stop_reason: str | None = None,
) -> dict[str, Any]:
    command = None
    if next_angles != current_angles:
        command = {
            "cmd": "move_joints",
            "joint_angles": next_angles,
        }
    payload = {
        "iteration": iteration,
        "mode": mode,
        "found": bool(observation.get("found")),
        "observation": compact_observation(observation),
        "current_joint_angles": round_float_list(current_angles),
        "reference_joint_angles": round_float_list(reference_angles),
        "next_joint_angles": round_float_list(next_angles),
        "joint_delta": round_float_list([next_value - current_value for next_value, current_value in zip(next_angles, current_angles)]),
        "reference_delta": round_float_list([next_value - reference_value for next_value, reference_value in zip(next_angles, reference_angles)]),
        "pid": pid_debug,
        "scan": scan_debug,
        "within_limits": within_limits,
        "dry_run": dry_run,
        "command_sent": command_sent,
        "command": command,
        "elapsed_sec": round(float(elapsed_sec), 6),
    }
    if stop_reason is not None:
        payload["stop_reason"] = stop_reason
    return payload


def compact_observation(observation: dict[str, Any]) -> dict[str, Any]:
    return {
        "target": observation.get("target"),
        "found": observation.get("found"),
        "frame_size": observation.get("frame_size"),
        "selection_mode": observation.get("selection_mode"),
        "bbox_center": observation.get("bbox_center"),
        "offset": observation.get("offset"),
        "matched_detection": observation.get("matched_detection"),
        "detections": observation.get("detections"),
    }


def round_float_list(values: list[float]) -> list[float]:
    return [round(float(value), 6) for value in values]


def show_debug_image(observation: dict[str, Any], window_name: str) -> None:
    encoded = observation.get("debug_image_jpeg_b64")
    if not isinstance(encoded, str) or not encoded:
        return
    image_bytes = base64.b64decode(encoded)
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None:
        return
    cv2.imshow(window_name, image)


if __name__ == "__main__":
    main()
