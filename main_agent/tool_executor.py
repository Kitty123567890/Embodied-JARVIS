from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from main_agent.clients.mechanical_client import MechanicalClient
from main_agent.clients.vision_client import VisionClient
from main_agent.errors import HttpServiceError
from main_agent.llm_decider import ToolCall


MECHANICAL_COMMAND_MAP = {
    "mechanical.home": "home",
    "mechanical.stop": "stop",
    "mechanical.look_front": "look_front",
    "mechanical.look_left": "look_left",
    "mechanical.look_right": "look_right",
    "mechanical.look_up": "look_up",
    "mechanical.look_down": "look_down",
}

DEFAULT_SCAN_POSE_SEQUENCE = [
    "look_left_up",
    "look_left",
    "look_left_down",
    "look_front_up",
    "look_front",
    "look_front_down",
    "look_right_up",
    "look_right",
    "look_right_down",
]
DEFAULT_SCAN_CAPTURE_REPEATS = 1
DEFAULT_SCAN_POSE_TOLERANCE_DEG = 2.0
DEFAULT_SCAN_POSE_TIMEOUT_SEC = 8.0
DEFAULT_SCAN_POLL_INTERVAL_SEC = 0.25
DEFAULT_SCAN_SETTLE_SEC = 0.5

USER_RECOVERABLE_MESSAGES = {
    "target_not_found": "我没有在当前画面里找到{target}，请把它放到我能看到的位置，或者换一个目标。",
    "scan_session_incomplete": "我还没有获得足够的观察画面，请重新让我扫描目标。",
    "camera_unavailable": "摄像头当前不可用，请检查摄像头连接后再试。",
    "ik_failed": "我看到了{target}，但这个位置机械臂当前够不到。",
    "unsupported_landmark_type": "我拿到的目标坐标格式暂时不能用于机械臂控制。",
    "invalid_request": "这次动作指令格式不完整，请换一种说法再试。",
    "scan_pose_not_reached": "机械臂没有在限定时间内到达扫描姿态，请检查机械臂是否卡住或降低移动速度。",
}


@dataclass(slots=True)
class ExecutionSummary:
    outputs: list[dict[str, Any]]
    appended_reply: str = ""


class ToolExecutor:
    def __init__(
        self,
        vision_client: VisionClient,
        mechanical_client: MechanicalClient,
        default_speed: float = 0.2,
        scan_pose_sequence: list[str] | None = None,
        scan_capture_repeats: int = DEFAULT_SCAN_CAPTURE_REPEATS,
        scan_pose_tolerance_deg: float = DEFAULT_SCAN_POSE_TOLERANCE_DEG,
        scan_pose_timeout_sec: float = DEFAULT_SCAN_POSE_TIMEOUT_SEC,
        scan_poll_interval_sec: float = DEFAULT_SCAN_POLL_INTERVAL_SEC,
        scan_settle_sec: float = DEFAULT_SCAN_SETTLE_SEC,
    ):
        self.vision_client = vision_client
        self.mechanical_client = mechanical_client
        self.default_speed = default_speed
        self.scan_pose_sequence = scan_pose_sequence or DEFAULT_SCAN_POSE_SEQUENCE
        self.scan_capture_repeats = max(int(scan_capture_repeats), 1)
        self.scan_pose_tolerance_deg = float(scan_pose_tolerance_deg)
        self.scan_pose_timeout_sec = float(scan_pose_timeout_sec)
        self.scan_poll_interval_sec = float(scan_poll_interval_sec)
        self.scan_settle_sec = float(scan_settle_sec)

    def execute(self, request_id: str, tool_calls: list[ToolCall]) -> ExecutionSummary:
        outputs: list[dict[str, Any]] = []
        reply_parts: list[str] = []
        for tool_call in tool_calls:
            if tool_call.name in MECHANICAL_COMMAND_MAP:
                result = self.mechanical_client.command(request_id, MECHANICAL_COMMAND_MAP[tool_call.name], tool_call.arguments)
                outputs.append({"tool": tool_call.name, "result": result})
                reply_parts.append(result.get("message", "动作已执行"))
                continue
            if tool_call.name == "robot.touch_target":
                target = tool_call.arguments["target"]
                try:
                    scan = self.vision_client.scan_start(request_id)
                    scan_session_id = scan["scan_session_id"]
                    scan_outputs = []
                    for pose_label in self.scan_pose_sequence:
                        mech_step = self.mechanical_client.command(request_id, pose_label, {})
                        robot_state = self._wait_for_scan_pose(request_id, pose_label, mech_step)
                        for capture_index in range(self.scan_capture_repeats):
                            capture = self.vision_client.scan_capture(request_id, scan_session_id, pose_label, robot_state)
                            scan_outputs.append({
                                "pose_label": pose_label,
                                "capture_index": capture_index,
                                "mechanical": mech_step,
                                "robot_state": robot_state,
                                "capture": capture,
                            })
                    finalize = self.vision_client.scan_finalize(request_id, scan_session_id)
                    vision_data = self.vision_client.locate_landmark(request_id, target, scan_session_id)
                    mech_result = self.mechanical_client.command(
                        request_id,
                        "move_to_landmark",
                        {
                            "landmark": vision_data["landmark"],
                            "speed": tool_call.arguments.get("speed", self.default_speed),
                        },
                    )
                    outputs.append(
                        {
                            "tool": tool_call.name,
                            "target": target,
                            "scan_session_id": scan_session_id,
                            "scan": scan_outputs,
                            "finalize": finalize,
                            "vision": vision_data,
                            "result": mech_result,
                        }
                    )
                    reply_parts.append(f"已尝试接触{target}。")
                except HttpServiceError as exc:
                    user_message = user_recoverable_message(exc.payload.code, target)
                    if user_message is None:
                        raise
                    outputs.append(
                        {
                            "tool": tool_call.name,
                            "target": target,
                            "result": "failed",
                            "error": {
                                "code": exc.payload.code,
                                "message": exc.payload.message,
                                "details": exc.payload.details,
                            },
                        }
                    )
                    reply_parts.append(user_message)
                continue
            outputs.append({"tool": tool_call.name, "result": "skipped"})
        return ExecutionSummary(outputs=outputs, appended_reply=" ".join(reply_parts).strip())

    def _wait_for_scan_pose(self, request_id: str, pose_label: str, mechanical_result: dict[str, Any]) -> dict[str, Any]:
        target_angles = _target_joint_angles(mechanical_result)
        deadline = _deadline_after(self.scan_pose_timeout_sec)
        last_status: dict[str, Any] = {}
        last_actual: list[float] | None = None
        last_error: float | None = None

        while True:
            last_status = self.mechanical_client.get_status(request_id)
            last_actual = _status_joint_angles(last_status)
            reached, last_error = _pose_wait_should_accept(last_actual, target_angles, self.scan_pose_tolerance_deg)
            if reached:
                _pose_wait_settle(self.scan_settle_sec)
                return _extract_pose_wait_result(last_status, last_error)
            if not _should_continue_waiting(deadline):
                raise _pose_wait_timeout(
                    pose_label,
                    target_angles,
                    last_actual,
                    last_error,
                    self.scan_pose_timeout_sec,
                    self.scan_pose_tolerance_deg,
                )
            _pose_wait_sleep_until_next_poll(deadline, self.scan_poll_interval_sec)


def user_recoverable_message(code: str, target: str) -> str | None:
    template = USER_RECOVERABLE_MESSAGES.get(code)
    if template is None:
        return None
    return template.format(target=target)


def _extract_joint_angles(payload: dict[str, Any]) -> list[float] | None:
    joint_angles = payload.get("joint_angles")
    if joint_angles is None and isinstance(payload.get("data"), dict):
        joint_angles = payload["data"].get("joint_angles")
    if not isinstance(joint_angles, list | tuple):
        return None
    if not all(isinstance(value, int | float) for value in joint_angles):
        return None
    return [float(value) for value in joint_angles]


def max_joint_error_deg(actual: list[float] | None, target: list[float] | None) -> float | None:
    if actual is None or target is None or len(actual) != len(target):
        return None
    return max(abs(float(a) - float(t)) for a, t in zip(actual, target))


def _format_joint_angles(joint_angles: list[float] | None) -> list[float] | None:
    if joint_angles is None:
        return None
    return [round(float(value), 3) for value in joint_angles]


def _scan_pose_not_reached_error(
    pose_label: str,
    target_angles: list[float] | None,
    actual_angles: list[float] | None,
    max_error: float | None,
    timeout_sec: float,
    tolerance_deg: float,
) -> HttpServiceError:
    return HttpServiceError(
        "scan_pose_not_reached",
        f"scan pose {pose_label} not reached within {timeout_sec:.1f}s",
        {
            "pose_label": pose_label,
            "target_joint_angles": _format_joint_angles(target_angles),
            "actual_joint_angles": _format_joint_angles(actual_angles),
            "max_error_deg": None if max_error is None else round(max_error, 3),
            "timeout_sec": timeout_sec,
            "tolerance_deg": tolerance_deg,
        },
    )


def _sleep_non_negative(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)


def _status_joint_angles(status: dict[str, Any]) -> list[float] | None:
    return _extract_joint_angles(status)


def _target_joint_angles(mechanical_result: dict[str, Any]) -> list[float] | None:
    return _extract_joint_angles(mechanical_result)


def _scan_pose_reached(actual: list[float] | None, target: list[float] | None, tolerance_deg: float) -> tuple[bool, float | None]:
    error = max_joint_error_deg(actual, target)
    if error is None:
        return True, None
    return error <= tolerance_deg, error


def _deadline_after(seconds: float) -> float:
    return time.monotonic() + max(float(seconds), 0.0)


def _now() -> float:
    return time.monotonic()


def _wait_interval(seconds: float) -> None:
    _sleep_non_negative(max(float(seconds), 0.01))


def _extract_pose_wait_result(status: dict[str, Any], max_error: float | None) -> dict[str, Any]:
    result = dict(status)
    if max_error is not None:
        result["scan_pose_max_error_deg"] = round(max_error, 3)
    return result


def _should_continue_waiting(deadline: float) -> bool:
    return _now() < deadline


def _remaining_sleep(deadline: float, interval_sec: float) -> float:
    return min(max(float(interval_sec), 0.01), max(deadline - _now(), 0.0))


def _pose_wait_details(target_angles: list[float] | None, actual_angles: list[float] | None, max_error: float | None) -> dict[str, Any]:
    return {
        "target_joint_angles": _format_joint_angles(target_angles),
        "actual_joint_angles": _format_joint_angles(actual_angles),
        "max_error_deg": None if max_error is None else round(max_error, 3),
    }


def _pose_wait_has_target(target_angles: list[float] | None) -> bool:
    return target_angles is not None


def _pose_wait_should_accept(actual_angles: list[float] | None, target_angles: list[float] | None, tolerance_deg: float) -> tuple[bool, float | None]:
    if not _pose_wait_has_target(target_angles):
        return True, None
    return _scan_pose_reached(actual_angles, target_angles, tolerance_deg)


def _pose_wait_timeout(
    pose_label: str,
    target_angles: list[float] | None,
    actual_angles: list[float] | None,
    max_error: float | None,
    timeout_sec: float,
    tolerance_deg: float,
) -> HttpServiceError:
    return _scan_pose_not_reached_error(pose_label, target_angles, actual_angles, max_error, timeout_sec, tolerance_deg)


def _pose_wait_sleep_until_next_poll(deadline: float, interval_sec: float) -> None:
    sleep_sec = _remaining_sleep(deadline, interval_sec)
    if sleep_sec > 0:
        time.sleep(sleep_sec)


def _pose_wait_settle(settle_sec: float) -> None:
    _sleep_non_negative(float(settle_sec))
