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


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug the current Embodied-JARVIS YOLO tri-view touch pipeline.")
    parser.add_argument("target", help="Target name, e.g. 杯子")
    parser.add_argument("--config", default="config/config.example.yaml", help="Main app YAML config path")
    parser.add_argument("--request-id", default=None, help="Override request id")
    parser.add_argument("--speed", type=float, default=None, help="Override touch speed")
    parser.add_argument("--captures-per-pose", type=int, default=None, help="Capture this many frames at each scan pose")
    parser.add_argument("--vision-timeout", type=float, default=None, help="Override vision service HTTP timeout in seconds")
    parser.add_argument("--pose-tolerance-deg", type=float, default=None, help="Max joint-angle error before capturing")
    parser.add_argument("--pose-timeout-sec", type=float, default=None, help="Max seconds to wait for each scan pose")
    parser.add_argument("--poll-interval-sec", type=float, default=None, help="Seconds between mechanical status polls")
    parser.add_argument("--scan-settle-sec", type=float, default=None, help="Extra seconds to wait after pose is reached")
    parser.add_argument("--scan-root", default=None, help="Local vision scan root for printing scan_session.json")
    parser.add_argument("--skip-context", action="store_true", help="Skip GET /context")
    parser.add_argument("--skip-move", action="store_true", help="Stop after locating the camera_point")
    parser.add_argument("--use-default-tri-view", action="store_true", help="Ignore config scan_pose_sequence and use current built-in tri-view poses")
    args = parser.parse_args()

    config = load_yaml(args.config)
    request_id = args.request_id or f"debug_touch_{uuid.uuid4().hex[:8]}"
    vision_cfg = config.get("vision_agent", {})
    mechanical_cfg = config.get("mechanical_agent", {})

    scan_poses = list(DEFAULT_SCAN_POSE_SEQUENCE if args.use_default_tri_view else vision_cfg.get("scan_pose_sequence") or DEFAULT_SCAN_POSE_SEQUENCE)
    captures_per_pose = args.captures_per_pose if args.captures_per_pose is not None else int(vision_cfg.get("scan_capture_repeats", DEFAULT_SCAN_CAPTURE_REPEATS))
    captures_per_pose = max(int(captures_per_pose), 1)
    touch_speed = args.speed if args.speed is not None else float(config.get("robot", {}).get("touch_speed", 0.2))
    vision_timeout = args.vision_timeout if args.vision_timeout is not None else float(vision_cfg.get("timeout", 180.0))
    pose_tolerance_deg = args.pose_tolerance_deg if args.pose_tolerance_deg is not None else float(vision_cfg.get("scan_pose_tolerance_deg", 2.0))
    pose_timeout_sec = args.pose_timeout_sec if args.pose_timeout_sec is not None else float(vision_cfg.get("scan_pose_timeout_sec", 8.0))
    poll_interval_sec = args.poll_interval_sec if args.poll_interval_sec is not None else float(vision_cfg.get("scan_poll_interval_sec", 0.25))
    scan_settle_sec = args.scan_settle_sec if args.scan_settle_sec is not None else float(vision_cfg.get("scan_settle_sec", 0.5))
    scan_root = Path(args.scan_root or "vision_agent/data/scans")

    vision = VisionClient(JsonHttpClient(vision_cfg.get("base_url", "http://127.0.0.1:18081"), timeout=vision_timeout))
    mechanical = MechanicalClient(JsonHttpClient(mechanical_cfg.get("base_url", "http://127.0.0.1:18082"), timeout=float(mechanical_cfg.get("timeout", 5.0))))

    print_banner("Embodied-JARVIS current touch-target debug")
    print_json(
        {
            "request_id": request_id,
            "target": args.target,
            "current_chain": [
                "mechanical scan_view_* poses",
                "vision scan_capture saves image + Embodied FK camera pose",
                "vision locate_landmark reruns YOLO on scan frames",
                "lododo-style multi-view bbox matching + triangulation",
                "vision returns camera_point",
                "mechanical converts camera_point to base and moves",
            ],
            "config_path": str(Path(args.config)),
            "vision": {"base_url": vision.http.base_url, "timeout": vision.http.timeout},
            "mechanical": {"base_url": mechanical.http.base_url, "timeout": mechanical.http.timeout},
            "scan": {
                "poses": scan_poses,
                "captures_per_pose": captures_per_pose,
                "expected_frames": len(scan_poses) * captures_per_pose,
                "pose_tolerance_deg": pose_tolerance_deg,
                "pose_timeout_sec": pose_timeout_sec,
                "poll_interval_sec": poll_interval_sec,
                "scan_settle_sec": scan_settle_sec,
                "local_scan_root": str(scan_root),
            },
            "touch": {"speed": touch_speed, "skip_move": args.skip_move},
        }
    )

    try:
        if not args.skip_context:
            context = run_step("vision.get_context", lambda: vision.get_context(request_id))
            print_context_summary(context)

        before_status = run_step("mechanical.get_status.before_scan", lambda: mechanical.get_status(request_id))
        print_robot_status(before_status)

        scan = run_step("vision.scan_start", lambda: vision.scan_start(request_id))
        scan_session_id = scan["scan_session_id"]
        print_json({"scan_session_id": scan_session_id, "local_session_path": str(scan_root / scan_session_id)})

        capture_rows = run_scan_views(
            vision=vision,
            mechanical=mechanical,
            request_id=request_id,
            scan_session_id=scan_session_id,
            scan_poses=scan_poses,
            captures_per_pose=captures_per_pose,
            pose_tolerance_deg=pose_tolerance_deg,
            pose_timeout_sec=pose_timeout_sec,
            poll_interval_sec=poll_interval_sec,
            scan_settle_sec=scan_settle_sec,
        )

        print_banner("scan capture summary")
        print_json(
            {
                "scan_session_id": scan_session_id,
                "captured_frames": len(capture_rows),
                "captures": [
                    {
                        "pose_label": row["pose_label"],
                        "capture_index": row["capture_index"],
                        "frame_index": row["capture"].get("frame_index"),
                        "joint_angles": row["robot_state"].get("joint_angles"),
                        "max_error_deg": row["robot_state"].get("scan_pose_wait", {}).get("max_error_deg"),
                    }
                    for row in capture_rows
                ],
            }
        )
        print_scan_session_snapshot(scan_root, scan_session_id)

        finalize = run_step("vision.scan_finalize", lambda: vision.scan_finalize(request_id, scan_session_id))
        print_json(finalize)

        vision_data = run_step("vision.locate_landmark.current_yolo_triangulation", lambda: vision.locate_landmark(request_id, args.target, scan_session_id))
        print_locate_summary(vision_data)

        if args.skip_move:
            print_banner("skip move requested")
            print_json({"landmark": vision_data.get("landmark"), "message": "Stopped after current vision chain."})
            return

        landmark = vision_data["landmark"]
        move_result = run_step(
            "mechanical.move_to_landmark.camera_point_to_base",
            lambda: mechanical.command(request_id, "move_to_landmark", {"landmark": landmark, "speed": touch_speed}),
        )
        print_move_summary(move_result)

        after_status = run_step("mechanical.get_status.after_move", lambda: mechanical.get_status(request_id))
        print_robot_status(after_status)
        print_banner("debug touch target completed")
    except HttpServiceError as exc:
        print_banner("debug touch target failed")
        service_details = {}
        if isinstance(exc.payload.details, dict):
            error_payload = exc.payload.details.get("error")
            if isinstance(error_payload, dict) and isinstance(error_payload.get("details"), dict):
                service_details = error_payload["details"]
        print_json(
            {
                "code": exc.payload.code,
                "message": exc.payload.message,
                "diagnosis": service_details,
                "details": exc.payload.details,
            }
        )
        raise SystemExit(1)
    except Exception as exc:
        print_banner("debug touch target crashed")
        print_json({"type": type(exc).__name__, "message": str(exc)})
        raise


def run_scan_views(
    vision: VisionClient,
    mechanical: MechanicalClient,
    request_id: str,
    scan_session_id: str,
    scan_poses: list[str],
    captures_per_pose: int,
    pose_tolerance_deg: float,
    pose_timeout_sec: float,
    poll_interval_sec: float,
    scan_settle_sec: float,
) -> list[dict[str, Any]]:
    capture_rows: list[dict[str, Any]] = []
    for pose_index, pose_label in enumerate(scan_poses):
        print_banner(f"scan pose {pose_index + 1}/{len(scan_poses)}: {pose_label}")
        mechanical_response = run_step(f"mechanical.command.{pose_label}", lambda pose_label=pose_label: mechanical.command(request_id, pose_label, {}))
        print_mechanical_response(mechanical_response)

        target_angles = extract_joint_angles(mechanical_response)
        robot_state = run_step(
            f"mechanical.wait_for_pose.{pose_label}",
            lambda pose_label=pose_label, target_angles=target_angles: wait_for_pose(
                mechanical=mechanical,
                request_id=request_id,
                pose_label=pose_label,
                target_angles=target_angles,
                tolerance_deg=pose_tolerance_deg,
                timeout_sec=pose_timeout_sec,
                poll_interval_sec=poll_interval_sec,
                settle_sec=scan_settle_sec,
            ),
        )
        print_robot_status(robot_state)

        for capture_index in range(captures_per_pose):
            capture = run_step(
                f"vision.scan_capture.{pose_label}.{capture_index + 1}/{captures_per_pose}",
                lambda pose_label=pose_label, robot_state=robot_state: vision.scan_capture(
                    request_id,
                    scan_session_id,
                    pose_label,
                    robot_state,
                ),
            )
            row = {
                "pose_label": pose_label,
                "capture_index": capture_index,
                "mechanical": mechanical_response,
                "robot_state": robot_state,
                "capture": capture,
            }
            capture_rows.append(row)
            print_json(
                {
                    "captured": True,
                    "pose_label": pose_label,
                    "capture_index": capture_index,
                    "frame_index": capture.get("frame_index"),
                    "joint_angles_sent_to_vision": robot_state.get("joint_angles"),
                }
            )
    return capture_rows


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
    polls: list[dict[str, Any]] = []

    while True:
        poll_start = time.perf_counter()
        last_status = mechanical.get_status(request_id)
        last_actual = extract_joint_angles(last_status)
        last_error = max_joint_error_deg(last_actual, target_angles)
        poll = {
            "poll_index": len(polls) + 1,
            "elapsed_sec": round(time.perf_counter() - poll_start, 3),
            "target_joint_angles": format_joint_angles(target_angles),
            "actual_joint_angles": format_joint_angles(last_actual),
            "max_error_deg": None if last_error is None else round(last_error, 3),
            "robot_state": last_status.get("robot_state"),
        }
        polls.append(poll)
        print_json({"pose_wait_poll": poll})

        if last_error is None or last_error <= tolerance_deg:
            if settle_sec > 0:
                time.sleep(settle_sec)
            last_status["scan_pose_wait"] = {
                "pose_label": pose_label,
                "poll_count": len(polls),
                "target_joint_angles": format_joint_angles(target_angles),
                "actual_joint_angles": format_joint_angles(last_actual),
                "max_error_deg": None if last_error is None else round(last_error, 3),
                "tolerance_deg": tolerance_deg,
                "settle_sec": settle_sec,
                "polls": polls,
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
                    "max_error_deg": None if last_error is None else round(last_error, 3),
                    "timeout_sec": timeout_sec,
                    "tolerance_deg": tolerance_deg,
                    "polls": polls,
                },
            )

        time.sleep(min(max(float(poll_interval_sec), 0.01), max(deadline - time.monotonic(), 0.0)))


def run_step(name: str, func: Callable[[], Any]) -> Any:
    print_banner(name)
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


def print_scan_session_snapshot(scan_root: Path, scan_session_id: str) -> None:
    session_path = scan_root / scan_session_id / "scan_session.json"
    print_banner("local scan_session.json snapshot")
    if not session_path.exists():
        print_json({"available": False, "path": str(session_path), "reason": "file not found on this process filesystem"})
        return
    try:
        payload = json.loads(session_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print_json({"available": False, "path": str(session_path), "error": f"{type(exc).__name__}: {exc}"})
        return

    frames = payload.get("frames", [])
    print_json(
        {
            "available": True,
            "path": str(session_path),
            "pose_convention": payload.get("pose_convention"),
            "camera_intrinsics": payload.get("camera_intrinsics"),
            "frame_count": len(frames),
            "frames": [
                {
                    "image": frame.get("image"),
                    "pose_label": frame.get("pose_label"),
                    "joint_angles": frame.get("joint_angles"),
                    "R_first_row": (frame.get("R") or [[]])[0],
                    "t": frame.get("t"),
                }
                for frame in frames
            ],
        }
    )


def print_context_summary(context: dict[str, Any]) -> None:
    print_banner("context summary")
    print_json(
        {
            "scene_summary": context.get("scene_summary"),
            "frame_size": context.get("frame_size"),
            "detections_count": len(context.get("detections", [])),
            "detections_first_10": context.get("detections", [])[:10],
            "person": context.get("person"),
            "behavior": context.get("behavior"),
        }
    )


def print_locate_summary(vision_data: dict[str, Any]) -> None:
    print_banner("current locate_landmark summary")
    debug = vision_data.get("debug", {})
    print_json(
        {
            "target": vision_data.get("target"),
            "landmark": vision_data.get("landmark"),
            "triangulation": {
                "source_frame": debug.get("source_frame"),
                "source_pose_label": debug.get("source_pose_label"),
                "score": debug.get("score"),
                "reprojection_error_px": debug.get("reprojection_error_px"),
                "world_point_debug": debug.get("world_point_debug"),
            },
            "matched_detection": debug.get("matched_detection"),
            "used_frames": debug.get("used_frames"),
            "selection_debug": debug.get("selection_debug"),
        }
    )


def print_move_summary(move_result: dict[str, Any]) -> None:
    print_banner("move_to_landmark summary")
    data = move_result.get("data", {})
    print_json(
        {
            "status": move_result.get("status"),
            "message": move_result.get("message"),
            "point_base": data.get("point_base"),
            "joint_angles": data.get("joint_angles"),
            "ik_error_m": data.get("ik_error_m"),
            "reached_position": data.get("reached_position"),
            "move": data.get("move"),
            "raw": move_result,
        }
    )


def print_mechanical_response(response: dict[str, Any]) -> None:
    print_banner("mechanical command response")
    print_json(
        {
            "status": response.get("status"),
            "message": response.get("message"),
            "joint_angles": extract_joint_angles(response),
            "raw": response,
        }
    )


def print_robot_status(status: dict[str, Any]) -> None:
    print_banner("robot status")
    print_json(
        {
            "robot_state": status.get("robot_state"),
            "joint_angles": status.get("joint_angles"),
            "scan_pose_wait": status.get("scan_pose_wait"),
            "raw": status,
        }
    )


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


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file_obj:
        return yaml.safe_load(file_obj) or {}


def print_banner(title: str) -> None:
    print(f"\n=== {title} ===")


def print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False))


if __name__ == "__main__":
    main()
