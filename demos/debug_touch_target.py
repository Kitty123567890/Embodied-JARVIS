from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main_agent.clients.http import JsonHttpClient
from main_agent.clients.mechanical_client import MechanicalClient
from main_agent.clients.vision_client import VisionClient
from main_agent.errors import HttpServiceError
from main_agent.tool_executor import DEFAULT_SCAN_CAPTURE_REPEATS, DEFAULT_SCAN_POSE_SEQUENCE, max_joint_error_deg


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file_obj:
        return yaml.safe_load(file_obj) or {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug the full touch-target pipeline step by step.")
    parser.add_argument("target", help="Target name, e.g. 杯子")
    parser.add_argument("--config", default="config/app.yaml", help="Main app YAML config path")
    parser.add_argument("--request-id", default=None, help="Override request id")
    parser.add_argument("--speed", type=float, default=None, help="Override touch speed")
    parser.add_argument("--captures-per-pose", type=int, default=None, help="Capture this many frames at each scan pose")
    parser.add_argument("--vision-timeout", type=float, default=None, help="Override vision service HTTP timeout in seconds")
    parser.add_argument("--pose-tolerance-deg", type=float, default=None, help="Max joint-angle error before capturing")
    parser.add_argument("--pose-timeout-sec", type=float, default=None, help="Max seconds to wait for each scan pose")
    parser.add_argument("--scan-settle-sec", type=float, default=None, help="Extra seconds to wait after pose is reached")
    parser.add_argument("--skip-context", action="store_true", help="Skip GET /context")
    args = parser.parse_args()

    config = load_yaml(args.config)
    request_id = args.request_id or f"debug_touch_{uuid.uuid4().hex[:8]}"
    vision_cfg = config.get("vision_agent", {})
    mechanical_cfg = config.get("mechanical_agent", {})
    scan_poses = vision_cfg.get("scan_pose_sequence") or DEFAULT_SCAN_POSE_SEQUENCE
    captures_per_pose = args.captures_per_pose if args.captures_per_pose is not None else int(vision_cfg.get("scan_capture_repeats", DEFAULT_SCAN_CAPTURE_REPEATS))
    captures_per_pose = max(int(captures_per_pose), 1)
    touch_speed = args.speed if args.speed is not None else float(config.get("robot", {}).get("touch_speed", 0.2))
    vision_timeout = args.vision_timeout if args.vision_timeout is not None else float(vision_cfg.get("timeout", 180.0))
    pose_tolerance_deg = args.pose_tolerance_deg if args.pose_tolerance_deg is not None else float(vision_cfg.get("scan_pose_tolerance_deg", 2.0))
    pose_timeout_sec = args.pose_timeout_sec if args.pose_timeout_sec is not None else float(vision_cfg.get("scan_pose_timeout_sec", 8.0))
    scan_settle_sec = args.scan_settle_sec if args.scan_settle_sec is not None else float(vision_cfg.get("scan_settle_sec", 0.5))
    scan_poll_interval_sec = float(vision_cfg.get("scan_poll_interval_sec", 0.25))

    vision = VisionClient(JsonHttpClient(vision_cfg.get("base_url", "http://127.0.0.1:18081"), timeout=vision_timeout))
    mechanical = MechanicalClient(JsonHttpClient(mechanical_cfg.get("base_url", "http://127.0.0.1:18082"), timeout=float(mechanical_cfg.get("timeout", 5.0))))

    print_header("debug touch target")
    print_json(
        {
            "request_id": request_id,
            "target": args.target,
            "vision_base_url": vision.http.base_url,
            "vision_timeout": vision.http.timeout,
            "mechanical_base_url": mechanical.http.base_url,
            "mechanical_timeout": mechanical.http.timeout,
            "scan_poses": scan_poses,
            "captures_per_pose": captures_per_pose,
            "expected_scan_frames": len(scan_poses) * captures_per_pose,
            "pose_tolerance_deg": pose_tolerance_deg,
            "pose_timeout_sec": pose_timeout_sec,
            "scan_settle_sec": scan_settle_sec,
            "touch_speed": touch_speed,
        }
    )

    try:
        if not args.skip_context:
            context = run_step("vision.get_context", lambda: vision.get_context(request_id))
            print_context_summary(context)

        mech_status = run_step("mechanical.get_status.before_scan", lambda: mechanical.get_status(request_id))
        print_json({"robot_state": mech_status.get("robot_state"), "joint_angles": mech_status.get("joint_angles")})

        scan = run_step("vision.scan_start", lambda: vision.scan_start(request_id))
        scan_session_id = scan["scan_session_id"]
        print_json({"scan_session_id": scan_session_id})

        scan_outputs = []
        for pose_label in scan_poses:
            print_header(f"scan pose: {pose_label}")
            mech_step = run_step(f"mechanical.{pose_label}", lambda pose_label=pose_label: mechanical.command(request_id, pose_label, {}))
            robot_state = run_step(
                "mechanical.wait_for_pose",
                lambda pose_label=pose_label, mech_step=mech_step: wait_for_pose(
                    mechanical,
                    request_id,
                    pose_label,
                    extract_joint_angles(mech_step),
                    pose_tolerance_deg,
                    pose_timeout_sec,
                    scan_poll_interval_sec,
                    scan_settle_sec,
                ),
            )
            for capture_index in range(captures_per_pose):
                capture = run_step(
                    f"vision.scan_capture[{capture_index + 1}/{captures_per_pose}]",
                    lambda pose_label=pose_label, robot_state=robot_state: vision.scan_capture(
                        request_id,
                        scan_session_id,
                        pose_label,
                        robot_state,
                    ),
                )
                scan_outputs.append({
                    "pose_label": pose_label,
                    "capture_index": capture_index,
                    "mechanical": mech_step,
                    "robot_state": robot_state,
                    "capture": capture,
                })
                print_json(
                    {
                        "pose_label": pose_label,
                        "capture_index": capture_index,
                        "joint_angles": robot_state.get("joint_angles"),
                        "frame_index": capture.get("frame_index"),
                    }
                )

        finalize = run_step("vision.scan_finalize", lambda: vision.scan_finalize(request_id, scan_session_id))
        print_json(finalize)

        vision_data = run_step("vision.locate_landmark", lambda: vision.locate_landmark(request_id, args.target, scan_session_id))
        print_json(vision_data)

        landmark = vision_data["landmark"]
        move_result = run_step(
            "mechanical.move_to_landmark",
            lambda: mechanical.command(request_id, "move_to_landmark", {"landmark": landmark, "speed": touch_speed}),
        )
        print_json(move_result)
        print_header("debug touch target completed")
    except HttpServiceError as exc:
        print_header("debug touch target failed")
        print_json(
            {
                "code": exc.payload.code,
                "message": exc.payload.message,
                "details": exc.payload.details,
            }
        )
        raise SystemExit(1)
    except Exception as exc:
        print_header("debug touch target crashed")
        print_json({"type": type(exc).__name__, "message": str(exc)})
        raise


def run_step(name: str, func: Callable[[], Any]) -> Any:
    print_header(name)
    start = time.perf_counter()
    try:
        result = func()
    except Exception as exc:
        elapsed = time.perf_counter() - start
        print_json({"step": name, "ok": False, "elapsed_sec": round(elapsed, 3), "error_type": type(exc).__name__, "error": str(exc)})
        raise
    elapsed = time.perf_counter() - start
    print_json({"step": name, "ok": True, "elapsed_sec": round(elapsed, 3)})
    return result


def wait_for_pose(
    mechanical: MechanicalClient,
    request_id: str,
    pose_label: str,
    target_angles: list[float] | None,
    tolerance_deg: float,
    timeout_sec: float,
    poll_interval_sec: float,
    settle_sec: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + max(float(timeout_sec), 0.0)
    last_status: dict[str, Any] = {}
    last_actual: list[float] | None = None
    last_error: float | None = None
    poll_count = 0
    while True:
        poll_count += 1
        last_status = mechanical.get_status(request_id)
        last_actual = extract_joint_angles(last_status)
        last_error = max_joint_error_deg(last_actual, target_angles)
        if last_error is None or last_error <= tolerance_deg:
            if settle_sec > 0:
                time.sleep(settle_sec)
            last_status["scan_pose_wait"] = {
                "pose_label": pose_label,
                "poll_count": poll_count,
                "target_joint_angles": format_joint_angles(target_angles),
                "actual_joint_angles": format_joint_angles(last_actual),
                "max_error_deg": None if last_error is None else round(last_error, 3),
                "settle_sec": settle_sec,
            }
            return last_status
        if time.monotonic() >= deadline:
            raise HttpServiceError(
                "scan_pose_not_reached",
                f"scan pose {pose_label} not reached within {timeout_sec:.1f}s",
                {
                    "pose_label": pose_label,
                    "target_joint_angles": format_joint_angles(target_angles),
                    "actual_joint_angles": format_joint_angles(last_actual),
                    "max_error_deg": round(last_error, 3),
                    "timeout_sec": timeout_sec,
                    "tolerance_deg": tolerance_deg,
                },
            )
        time.sleep(min(max(float(poll_interval_sec), 0.01), max(deadline - time.monotonic(), 0.0)))


def extract_joint_angles(payload: dict[str, Any]) -> list[float] | None:
    joint_angles = payload.get("joint_angles")
    if joint_angles is None and isinstance(payload.get("data"), dict):
        joint_angles = payload["data"].get("joint_angles")
    if not isinstance(joint_angles, list | tuple):
        return None
    if not all(isinstance(value, int | float) for value in joint_angles):
        return None
    return [float(value) for value in joint_angles]


def format_joint_angles(joint_angles: list[float] | None) -> list[float] | None:
    if joint_angles is None:
        return None
    return [round(float(value), 3) for value in joint_angles]


def print_context_summary(context: dict[str, Any]) -> None:
    print_json(
        {
            "scene_summary": context.get("scene_summary"),
            "frame_size": context.get("frame_size"),
            "detections": context.get("detections", [])[:10],
            "person": context.get("person"),
            "behavior": context.get("behavior"),
        }
    )


def print_header(title: str) -> None:
    print(f"\n=== {title} ===")


def print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
