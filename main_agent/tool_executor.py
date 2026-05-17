from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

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
    "scan_view_front",
    "scan_view_minus_y",
    "scan_view_plus_y",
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


@dataclass(slots=True)
class TrackingConfig:
    enabled: bool = True
    poll_interval_sec: float = 0.5
    deadband_x: float = 0.12
    deadband_y: float = 0.12
    pan_step_deg: float = 2.0
    pitch_step_deg: float = 1.5
    pid_kp_x: float = 5.0
    pid_ki_x: float = 0.0
    pid_kd_x: float = 0.0
    pid_kp_y: float = 3.75
    pid_ki_y: float = 0.0
    pid_kd_y: float = 0.0
    pid_integral_limit: float = 1.0
    pid_max_step_deg_x: float = 3.0
    pid_max_step_deg_y: float = 2.0
    scan_step_deg: float = 3.0
    max_lost_frames: int = 5
    speed: float = 0.2
    shoulder_pan_min: float = -45.0
    shoulder_pan_max: float = 45.0
    shoulder_lift_min: float = -45.0
    shoulder_lift_max: float = 45.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "TrackingConfig":
        data = dict(payload or {})
        limits = data.pop("joint_limits", {}) if isinstance(data.get("joint_limits"), dict) else {}
        if isinstance(limits.get("shoulder_pan"), list | tuple) and len(limits["shoulder_pan"]) == 2:
            data["shoulder_pan_min"] = limits["shoulder_pan"][0]
            data["shoulder_pan_max"] = limits["shoulder_pan"][1]
        if isinstance(limits.get("shoulder_lift"), list | tuple) and len(limits["shoulder_lift"]) == 2:
            data["shoulder_lift_min"] = limits["shoulder_lift"][0]
            data["shoulder_lift_max"] = limits["shoulder_lift"][1]
        allowed = {field for field in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in data.items() if key in allowed})


@dataclass(slots=True)
class TrackingPIDState:
    integral_x: float = 0.0
    integral_y: float = 0.0
    last_error_x: float | None = None
    last_error_y: float | None = None
    last_time: float | None = None

    def reset(self) -> None:
        self.integral_x = 0.0
        self.integral_y = 0.0
        self.last_error_x = None
        self.last_error_y = None
        self.last_time = None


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
        vlm_capture_count: int = 5,
        vlm_capture_interval_sec: float = 0.2,
        tracking_config: dict[str, Any] | None = None,
        tracking_notify: Callable[[str, str], Any] | None = None,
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
        self.vlm_capture_count = max(int(vlm_capture_count), 1)
        self.vlm_capture_interval_sec = max(float(vlm_capture_interval_sec), 0.0)
        self.tracking_config = TrackingConfig.from_dict(tracking_config)
        self.tracking_notify = tracking_notify
        self._tracking_lock = threading.Lock()
        self._tracking_stop = threading.Event()
        self._tracking_thread: threading.Thread | None = None
        self._tracking_target: str | None = None
        self._tracking_pid = TrackingPIDState()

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
            if tool_call.name == "robot.track_target":
                target = tool_call.arguments["target"]
                result = self.start_tracking(request_id, target)
                outputs.append({"tool": tool_call.name, "target": target, "result": result})
                reply_parts.append(result["message"])
                continue
            if tool_call.name == "robot.stop_tracking":
                result = self.stop_tracking("用户要求停止跟踪")
                outputs.append({"tool": tool_call.name, "result": result})
                reply_parts.append(result["message"])
                continue
            if tool_call.name == "vision.ask_vlm":
                prompt = tool_call.arguments["prompt"]
                result = self.vision_client.ask_vlm(
                    request_id,
                    prompt,
                    self.vlm_capture_count,
                    self.vlm_capture_interval_sec,
                )
                outputs.append({"tool": tool_call.name, "prompt": prompt, "result": result})
                reply_parts.append(result.get("answer", "我暂时无法理解当前画面。"))
                continue
            outputs.append({"tool": tool_call.name, "result": "skipped"})
        return ExecutionSummary(outputs=outputs, appended_reply=" ".join(reply_parts).strip())

    def start_tracking(self, request_id: str, target: str) -> dict[str, Any]:
        if not self.tracking_config.enabled:
            return {"status": "failed", "message": "目标追踪功能未启用。"}
        self.stop_tracking("启动新的目标追踪")
        self._tracking_pid.reset()
        stop_event = threading.Event()
        with self._tracking_lock:
            self._tracking_stop = stop_event
            self._tracking_target = target
            self._tracking_thread = threading.Thread(
                target=self._tracking_loop,
                args=(request_id, target, stop_event),
                daemon=True,
            )
            self._tracking_thread.start()
        return {"status": "running", "message": f"开始跟踪{target}。"}

    def stop_tracking(self, reason: str = "停止跟踪") -> dict[str, Any]:
        with self._tracking_lock:
            thread = self._tracking_thread
            target = self._tracking_target
            self._tracking_stop.set()
            self._tracking_thread = None
            self._tracking_target = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        if target:
            return {"status": "stopped", "message": f"已停止跟踪{target}。", "reason": reason}
        return {"status": "stopped", "message": "当前没有正在跟踪的目标。", "reason": reason}

    def _tracking_loop(self, request_id: str, target: str, stop_event: threading.Event) -> None:
        reason = ""
        scan_direction = 1.0
        scan_hold_angles: list[float] | None = None
        tracking_reference_angles: list[float] | None = None
        try:
            while not stop_event.is_set():
                observation = self.vision_client.observe_target(request_id, target)
                status = self.mechanical_client.get_status(request_id)
                current = _status_joint_angles(status)
                if current is None or len(current) < 2:
                    reason = "无法读取机械臂关节状态，已停止跟踪。"
                    break
                if observation.get("found"):
                    if scan_hold_angles is not None:
                        self._tracking_pid.reset()
                        tracking_reference_angles = None
                    scan_hold_angles = None
                    reference_angles = self._tracking_reference_angles(current, tracking_reference_angles)
                    next_angles = self._tracking_next_joint_angles(reference_angles, observation)
                    tracking_reference_angles = [float(value) for value in next_angles]
                else:
                    self._tracking_pid.reset()
                    tracking_reference_angles = None
                    if scan_hold_angles is None:
                        scan_hold_angles = [float(value) for value in current]
                    next_angles, scan_direction = self._tracking_scan_joint_angles(scan_hold_angles, current[0], scan_direction)
                    next_angles[1:] = [round(float(value), 6) for value in current[1:]]
                    scan_hold_angles = [float(value) for value in next_angles]
                if next_angles == current:
                    _sleep_with_stop(stop_event, self.tracking_config.poll_interval_sec)
                    continue
                if not self._tracking_angles_within_limits(next_angles):
                    reason = "达到安全边界，已停止跟踪。"
                    break
                self.mechanical_client.command(
                    request_id,
                    "move_joints",
                    {"joint_angles": next_angles, "speed": self.tracking_config.speed},
                )
                _sleep_with_stop(stop_event, self.tracking_config.poll_interval_sec)
        except Exception as exc:
            reason = f"目标追踪异常，已停止跟踪：{exc}"
        finally:
            with self._tracking_lock:
                if self._tracking_thread is threading.current_thread():
                    self._tracking_thread = None
                    self._tracking_target = None
                    self._tracking_stop = threading.Event()
            if reason:
                self._notify_tracking_stop(request_id, reason)

    def _tracking_next_joint_angles(
        self,
        current: list[float],
        observation: dict[str, Any],
        dt: float | None = None,
        return_debug: bool = False,
    ) -> list[float] | tuple[list[float], dict[str, Any]]:
        offset = observation.get("offset") if isinstance(observation.get("offset"), dict) else {}
        offset_x = float(offset.get("x", 0.0) or 0.0)
        offset_y = float(offset.get("y", 0.0) or 0.0)
        next_angles = [float(value) for value in current]
        effective_dt = self._tracking_pid_dt(dt)
        pan_delta, pan_debug = self._tracking_pid_axis(
            axis="x",
            error=offset_x,
            deadband=self.tracking_config.deadband_x,
            dt=effective_dt,
            kp=self.tracking_config.pid_kp_x,
            ki=self.tracking_config.pid_ki_x,
            kd=self.tracking_config.pid_kd_x,
            max_step_deg=self.tracking_config.pid_max_step_deg_x,
            return_debug=return_debug,
        )
        lift_delta, lift_debug = self._tracking_pid_axis(
            axis="y",
            error=offset_y,
            deadband=self.tracking_config.deadband_y,
            dt=effective_dt,
            kp=self.tracking_config.pid_kp_y,
            ki=self.tracking_config.pid_ki_y,
            kd=self.tracking_config.pid_kd_y,
            max_step_deg=self.tracking_config.pid_max_step_deg_y,
            return_debug=return_debug,
        )
        next_angles[0] += pan_delta
        next_angles[1] += lift_delta
        rounded_next = [round(value, 6) for value in next_angles]
        if not return_debug:
            return rounded_next
        return rounded_next, {
            "dt_sec": round(effective_dt, 6),
            "offset": {"x": offset_x, "y": offset_y},
            "axes": {
                "shoulder_pan": pan_debug,
                "shoulder_lift": lift_debug,
            },
        }

    def _tracking_reference_angles(self, current: list[float], last_commanded: list[float] | None) -> list[float]:
        if last_commanded is None or len(last_commanded) != len(current):
            return [float(value) for value in current]
        return [float(value) for value in last_commanded]

    def _tracking_pid_dt(self, dt: float | None) -> float:
        now = time.monotonic()
        if dt is None:
            if self._tracking_pid.last_time is None:
                effective_dt = float(self.tracking_config.poll_interval_sec)
            else:
                effective_dt = now - self._tracking_pid.last_time
        else:
            effective_dt = float(dt)
        self._tracking_pid.last_time = now
        return max(effective_dt, 1e-3)

    def _tracking_pid_axis(
        self,
        axis: str,
        error: float,
        deadband: float,
        dt: float,
        kp: float,
        ki: float,
        kd: float,
        max_step_deg: float,
        return_debug: bool = False,
    ) -> tuple[float, dict[str, Any] | None]:
        integral_before, last_error = self._tracking_get_pid_axis(axis)
        if abs(error) <= abs(float(deadband)):
            self._tracking_set_pid_axis(axis, integral=0.0, last_error=0.0)
            return 0.0, self._tracking_pid_axis_debug(
                error=error,
                deadband=deadband,
                dt=dt,
                kp=kp,
                ki=ki,
                kd=kd,
                max_step_deg=max_step_deg,
                integral_before=integral_before,
                integral_after=0.0,
                last_error=last_error,
                derivative=0.0,
                p_term=0.0,
                i_term=0.0,
                d_term=0.0,
                raw_output=0.0,
                output=0.0,
                in_deadband=True,
            ) if return_debug else None

        integral = integral_before
        integral += error * dt
        integral_limit = abs(float(self.tracking_config.pid_integral_limit))
        if integral_limit > 0:
            integral = max(-integral_limit, min(integral_limit, integral))
        derivative = 0.0 if last_error is None else (error - last_error) / dt
        p_term = float(kp) * error
        i_term = float(ki) * integral
        d_term = float(kd) * derivative
        raw_output = p_term + i_term + d_term
        output = raw_output
        max_step = abs(float(max_step_deg))
        if max_step > 0:
            output = max(-max_step, min(max_step, output))
        self._tracking_set_pid_axis(axis, integral=integral, last_error=error)
        return output, self._tracking_pid_axis_debug(
            error=error,
            deadband=deadband,
            dt=dt,
            kp=kp,
            ki=ki,
            kd=kd,
            max_step_deg=max_step_deg,
            integral_before=integral_before,
            integral_after=integral,
            last_error=last_error,
            derivative=derivative,
            p_term=p_term,
            i_term=i_term,
            d_term=d_term,
            raw_output=raw_output,
            output=output,
            in_deadband=False,
        ) if return_debug else None

    def _tracking_pid_axis_debug(
        self,
        error: float,
        deadband: float,
        dt: float,
        kp: float,
        ki: float,
        kd: float,
        max_step_deg: float,
        integral_before: float,
        integral_after: float,
        last_error: float | None,
        derivative: float,
        p_term: float,
        i_term: float,
        d_term: float,
        raw_output: float,
        output: float,
        in_deadband: bool,
    ) -> dict[str, Any]:
        return {
            "error": round(float(error), 6),
            "deadband": round(float(deadband), 6),
            "in_deadband": in_deadband,
            "dt_sec": round(float(dt), 6),
            "kp": round(float(kp), 6),
            "ki": round(float(ki), 6),
            "kd": round(float(kd), 6),
            "integral_before": round(float(integral_before), 6),
            "integral_after": round(float(integral_after), 6),
            "integral_limit": round(float(self.tracking_config.pid_integral_limit), 6),
            "last_error": None if last_error is None else round(float(last_error), 6),
            "derivative": round(float(derivative), 6),
            "p_term_deg": round(float(p_term), 6),
            "i_term_deg": round(float(i_term), 6),
            "d_term_deg": round(float(d_term), 6),
            "raw_output_deg": round(float(raw_output), 6),
            "max_step_deg": round(float(max_step_deg), 6),
            "output_deg": round(float(output), 6),
        }

    def _tracking_get_pid_axis(self, axis: str) -> tuple[float, float | None]:
        if axis == "x":
            return self._tracking_pid.integral_x, self._tracking_pid.last_error_x
        return self._tracking_pid.integral_y, self._tracking_pid.last_error_y

    def _tracking_set_pid_axis(self, axis: str, integral: float, last_error: float | None) -> None:
        if axis == "x":
            self._tracking_pid.integral_x = integral
            self._tracking_pid.last_error_x = last_error
            return
        self._tracking_pid.integral_y = integral
        self._tracking_pid.last_error_y = last_error

    def _tracking_angles_within_limits(self, angles: list[float]) -> bool:
        return (
            self.tracking_config.shoulder_pan_min <= float(angles[0]) <= self.tracking_config.shoulder_pan_max
            and self.tracking_config.shoulder_lift_min <= float(angles[1]) <= self.tracking_config.shoulder_lift_max
        )

    def _tracking_scan_joint_angles(self, hold_angles: list[float], current_pan: float, scan_direction: float) -> tuple[list[float], float]:
        next_angles = [float(value) for value in hold_angles]
        direction = 1.0 if scan_direction >= 0 else -1.0
        candidate_pan = float(current_pan) + direction * abs(float(self.tracking_config.scan_step_deg))
        if candidate_pan > self.tracking_config.shoulder_pan_max:
            direction = -1.0
            candidate_pan = float(current_pan) + direction * abs(float(self.tracking_config.scan_step_deg))
        elif candidate_pan < self.tracking_config.shoulder_pan_min:
            direction = 1.0
            candidate_pan = float(current_pan) + direction * abs(float(self.tracking_config.scan_step_deg))
        next_angles[0] = max(self.tracking_config.shoulder_pan_min, min(self.tracking_config.shoulder_pan_max, candidate_pan))
        return [round(value, 6) for value in next_angles], direction

    def _notify_tracking_stop(self, request_id: str, message: str) -> None:
        if self.tracking_notify is None:
            return
        try:
            self.tracking_notify(message, request_id)
        except Exception:
            pass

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


def _sleep_with_stop(stop_event: threading.Event, seconds: float) -> None:
    stop_event.wait(max(float(seconds), 0.0))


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
