from __future__ import annotations

from typing import Any

from machanical_control_agent.kinematics import SO101KinematicsSolver
from machanical_control_agent.robot_driver import (
    RobotDriverError,
    create_driver,
    load_config,
    load_poses,
    validate_joint_angles,
    validate_speed,
)
from machanical_control_agent.transform import camera_to_base


STATUS_VALUES = {"success", "failed", "running", "stopped"}


class ControlAgent:
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = load_config() if config is None else dict(config)
        self.default_speed = float(self.config.get("default_speed", 0.2))
        self.poses = load_poses()
        self.driver = create_driver(self.config, self.poses)
        self._kinematics: SO101KinematicsSolver | None = None

    @property
    def kinematics(self) -> SO101KinematicsSolver:
        if self._kinematics is None:
            self._kinematics = SO101KinematicsSolver(
                error_threshold_m=float(self.config.get("ik_error_threshold_m", 0.03)),
                max_iterations=int(self.config.get("ik_max_iterations", 160)),
            )
        return self._kinematics

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        request_id = str(request.get("request_id", "unknown")) if isinstance(request, dict) else "unknown"
        try:
            if not isinstance(request, dict):
                return failed_response("unknown", "invalid_request", "request must be a JSON object")
            cmd = request.get("cmd")
            params = request.get("params", {})
            if not isinstance(cmd, str) or not cmd:
                return failed_response(request_id, "invalid_request", "cmd must be a non-empty string")
            if not isinstance(params, dict):
                return failed_response(request_id, "invalid_request", "params must be an object")

            if cmd == "get_status":
                return success_response(request_id, "status returned", self.driver.get_status())
            if cmd == "stop":
                data = self.driver.stop()
                return success_response(request_id, "stop completed", data)
            if cmd == "home":
                data = self.driver.home(self.poses["home"])
                return success_response(request_id, "home completed", data)
            if cmd == "move_joints":
                return self._move_joints(request_id, params)
            if cmd in self.poses:
                return self._move_to_pose(request_id, cmd, params)
            if cmd == "move_to_landmark":
                return self._move_to_landmark(request_id, params)
            return failed_response(request_id, "tool_not_supported", f"unsupported cmd: {cmd}")
        except (KeyError, TypeError, ValueError) as exc:
            return failed_response(request_id, "invalid_request", str(exc))
        except RobotDriverError as exc:
            return failed_response(request_id, exc.code, str(exc), exc.details)
        except Exception as exc:
            return failed_response(request_id, "mechanical_execution_failed", f"{type(exc).__name__}: {exc}")

    def _move_joints(self, request_id: str, params: dict[str, Any]) -> dict[str, Any]:
        joint_angles = validate_joint_angles(params.get("joint_angles"))
        speed = validate_speed(params.get("speed"), self.default_speed)
        data = self.driver.move_joints(joint_angles, speed)
        return success_response(request_id, "move_joints completed", data)

    def _move_to_pose(self, request_id: str, pose_name: str, params: dict[str, Any]) -> dict[str, Any]:
        speed = validate_speed(params.get("speed"), self.default_speed)
        data = self.driver.move_joints(self.poses[pose_name], speed)
        return success_response(request_id, f"{pose_name} completed", data)

    def _move_to_landmark(self, request_id: str, params: dict[str, Any]) -> dict[str, Any]:
        landmark = params.get("landmark")
        if not isinstance(landmark, dict):
            return failed_response(request_id, "invalid_request", "landmark is required")
        if landmark.get("type") != "camera_point":
            return failed_response(request_id, "unsupported_landmark_type", "only camera_point landmark is supported")
        position = landmark.get("position")
        if not isinstance(position, list | tuple) or len(position) != 3:
            return failed_response(request_id, "invalid_request", "landmark.position must be [x, y, z]")

        speed = validate_speed(params.get("speed"), self.default_speed)
        try:
            point_base = camera_to_base(position)
        except ValueError as exc:
            code = "calibration_invalid" if "T_base_camera" in str(exc) else "invalid_request"
            return failed_response(request_id, code, str(exc))
        status = self.driver.get_status()
        try:
            ik_result = self.kinematics.solve(point_base, current_joint_angles=status.get("joint_angles"))
        except ModuleNotFoundError as exc:
            return failed_response(
                request_id,
                "ik_dependency_missing",
                f"IK dependency missing: {exc.name}",
                {"point_base": point_base, "missing_module": exc.name},
            )
        except FileNotFoundError as exc:
            return failed_response(
                request_id,
                "ik_solver_unavailable",
                f"IK runtime asset missing: {exc}",
                {"point_base": point_base},
            )
        except Exception as exc:
            return failed_response(
                request_id,
                "ik_solver_unavailable",
                f"IK solver unavailable: {type(exc).__name__}: {exc}",
                {"point_base": point_base},
            )
        if ik_result is None:
            return failed_response(
                request_id,
                "ik_failed",
                "target out of reachable workspace",
                {"point_base": point_base},
            )

        move_data = self.driver.move_joints(ik_result.joint_angles, speed)
        return success_response(
            request_id,
            "moved to landmark",
            {
                "point_base": point_base,
                "joint_angles": ik_result.joint_angles,
                "ik_error_m": ik_result.error_m,
                "reached_position": ik_result.reached_position,
                "move": move_data,
            },
        )


def success_response(request_id: str, message: str, data: dict[str, Any]) -> dict[str, Any]:
    return {"request_id": request_id, "status": "success", "message": message, "data": data}


def failed_response(
    request_id: str,
    code: str,
    message: str,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "status": "failed",
        "message": message,
        "data": data or {},
        "error": {"code": code, "message": message, "details": data or {}},
    }


def dispatch(request: dict[str, Any]) -> dict[str, Any]:
    return ControlAgent().handle(request)
