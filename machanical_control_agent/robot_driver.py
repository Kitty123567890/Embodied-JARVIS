from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence


CONFIG_PATH = Path(__file__).with_name("config.json")
POSES_PATH = Path(__file__).with_name("poses.json")
JOINT_COUNT = 6

DEFAULT_CONFIG: dict[str, Any] = {
    "host": "127.0.0.1",
    "port": 18082,
    "use_mock": False,
    "serial_port": "COM5",
    "baud_rate": 1000000,
    "serial_timeout": 1.0,
    "default_speed": 0.2,
    "allow_real_hardware": True,
    "dry_run": False,
    "real_speed": 500,
    "real_acc": 1000,
    "calibration_path": "machanical_control_agent/calibration.json",
}

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CALIBRATION_ALIASES = {
    "arm_shoulder_pan": "shoulder_pan",
    "arm_shoulder_lift": "shoulder_lift",
    "arm_elbow_flex": "elbow_flex",
    "arm_wrist_flex": "wrist_flex",
    "arm_wrist_roll": "wrist_roll",
    "arm_gripper": "gripper",
}
DEFAULT_SERVO_IDS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "wrist_roll": 5,
    "gripper": 6,
}
DEFAULT_TICK_RANGES = {
    "shoulder_pan": [976, 3024],
    "shoulder_lift": [976, 3024],
    "elbow_flex": [976, 3024],
    "wrist_flex": [976, 3024],
    "wrist_roll": [129, 3867],
    "gripper": [1455, 2914],
}
DEFAULT_MIDDLE_TICKS = {
    "shoulder_pan": 2000,
    "shoulder_lift": 2000,
    "elbow_flex": 2000,
    "wrist_flex": 2000,
    "wrist_roll": 3024,
    "gripper": 2000,
}


class RobotDriverError(RuntimeError):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    config_path = Path(path)
    if config_path.exists():
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("config.json must contain an object")
        config.update(loaded)
    return config


def load_poses(path: str | Path = POSES_PATH) -> dict[str, list[float]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("poses.json must contain an object")
    poses: dict[str, list[float]] = {}
    for name, angles in payload.items():
        poses[str(name)] = validate_joint_angles(angles)
    return poses


def validate_joint_angles(joint_angles: object) -> list[float]:
    if not isinstance(joint_angles, list | tuple) or len(joint_angles) != JOINT_COUNT:
        raise ValueError(f"joint_angles must contain {JOINT_COUNT} values")
    if not all(isinstance(value, int | float) for value in joint_angles):
        raise ValueError("joint_angles values must be numeric")
    return [round(float(value), 6) for value in joint_angles]


def validate_speed(speed: object, default_speed: float) -> float:
    if speed is None:
        return default_speed
    if not isinstance(speed, int | float):
        raise ValueError("speed must be numeric")
    speed_float = float(speed)
    if speed_float <= 0:
        raise ValueError("speed must be positive")
    return speed_float


class MockRobotDriver:
    def __init__(self, home_pose: Sequence[float], default_speed: float = 0.2) -> None:
        self.robot_state = "idle"
        self.joint_angles = [float(value) for value in home_pose]
        self.default_speed = float(default_speed)

    def get_status(self) -> dict[str, Any]:
        return {
            "robot_state": self.robot_state,
            "joint_angles": list(self.joint_angles),
            "driver": "mock",
        }

    def move_joints(self, joint_angles: Sequence[float], speed: float | None = None) -> dict[str, Any]:
        effective_speed = self.default_speed if speed is None else float(speed)
        self.robot_state = "running"
        self.joint_angles = [round(float(value), 6) for value in joint_angles]
        self.robot_state = "idle"
        return {"joint_angles": list(self.joint_angles), "speed": effective_speed}

    def home(self, home_pose: Sequence[float]) -> dict[str, Any]:
        return self.move_joints(home_pose, self.default_speed)

    def stop(self) -> dict[str, Any]:
        self.robot_state = "stopped"
        return {"robot_state": self.robot_state, "joint_angles": list(self.joint_angles)}


class SafeRealRobotDriver:
    def __init__(self, config: dict[str, Any], home_pose: Sequence[float]) -> None:
        self.config = dict(config)
        self.robot_state = "real_hardware_blocked"
        self.joint_angles = [float(value) for value in home_pose]

    def get_status(self) -> dict[str, Any]:
        return {
            "robot_state": self.robot_state,
            "joint_angles": list(self.joint_angles),
            "driver": "safe_real_blocked",
            "dry_run": bool(self.config.get("dry_run", True)),
            "allow_real_hardware": bool(self.config.get("allow_real_hardware", False)),
            "serial_port": self.config.get("serial_port", "COM3"),
            "message": "real hardware motion is blocked by the safe default driver",
        }

    def move_joints(self, joint_angles: Sequence[float], speed: float | None = None) -> dict[str, Any]:
        self.robot_state = "real_hardware_blocked"
        return {
            "blocked": True,
            "joint_angles": [float(value) for value in joint_angles],
            "speed": speed,
            "reason": "real hardware driver is not enabled in this implementation path",
        }

    def home(self, home_pose: Sequence[float]) -> dict[str, Any]:
        return self.move_joints(home_pose, self.config.get("default_speed", 0.2))

    def stop(self) -> dict[str, Any]:
        self.robot_state = "stopped"
        return {"blocked": False, "robot_state": self.robot_state, "joint_angles": list(self.joint_angles)}


class RealSerialRobotDriver:
    def __init__(self, config: dict[str, Any], home_pose: Sequence[float]) -> None:
        self.config = dict(config)
        self.serial_port = str(config.get("serial_port", "COM5"))
        self.baud_rate = int(config.get("baud_rate", 1000000))
        self.timeout = float(config.get("serial_timeout", 1.0))
        self.default_speed = float(config.get("default_speed", 0.2))
        self.real_speed = int(config.get("real_speed", 500))
        self.real_acc = int(config.get("real_acc", 1000))
        self.allow_real_hardware = bool(config.get("allow_real_hardware", False))
        self.dry_run = bool(config.get("dry_run", True))
        self.robot_state = "disconnected"
        self.joint_angles = [float(value) for value in home_pose]
        self.serial = None
        self.connection_error: str | None = None
        self.calibration = load_arm_calibration(config.get("calibration_path"))
        self.connect()

    def connect(self) -> None:
        if not self.allow_real_hardware or self.dry_run:
            self.robot_state = "real_hardware_blocked"
            self.connection_error = "allow_real_hardware must be true and dry_run must be false"
            return
        try:
            import serial  # type: ignore
        except Exception as exc:
            self.robot_state = "serial_dependency_missing"
            self.connection_error = f"pyserial unavailable: {type(exc).__name__}: {exc}"
            return
        try:
            self.serial = serial.Serial(self.serial_port, self.baud_rate, timeout=self.timeout)
            self.robot_state = "idle"
            self.connection_error = None
        except Exception as exc:
            self.serial = None
            self.robot_state = "serial_connection_failed"
            self.connection_error = f"{type(exc).__name__}: {exc}"

    def get_status(self) -> dict[str, Any]:
        status = {
            "robot_state": self.robot_state,
            "joint_angles": list(self.joint_angles),
            "driver": "real_serial",
            "serial_port": self.serial_port,
            "baud_rate": self.baud_rate,
            "connected": self.serial is not None and bool(getattr(self.serial, "is_open", False)),
            "connection_error": self.connection_error,
            "allow_real_hardware": self.allow_real_hardware,
            "dry_run": self.dry_run,
        }
        if status["connected"]:
            try:
                read_angles = self.read_joint_angles()
                if read_angles:
                    self.joint_angles = read_angles
                    status["joint_angles"] = list(read_angles)
            except RobotDriverError as exc:
                status["read_error"] = {"code": exc.code, "message": str(exc), "details": exc.details}
        return status

    def move_joints(self, joint_angles: Sequence[float], speed: float | None = None) -> dict[str, Any]:
        self._ensure_ready()
        target_angles = validate_joint_angles(list(joint_angles))
        command = self._angles_to_command(target_angles)
        self.robot_state = "running"
        self._sync_write_goal_positions(command)
        self.joint_angles = list(target_angles)
        self.robot_state = "idle"
        return {
            "joint_angles": list(self.joint_angles),
            "serial_port": self.serial_port,
            "speed": self.real_speed if speed is None else speed,
            "servo_speed": self.real_speed,
            "servo_acc": self.real_acc,
            "command_ticks": command,
        }

    def home(self, home_pose: Sequence[float]) -> dict[str, Any]:
        return self.move_joints(home_pose, self.default_speed)

    def stop(self) -> dict[str, Any]:
        if self.serial is not None and getattr(self.serial, "is_open", False):
            for servo_id in self.calibration["ids"].values():
                self._write_packet(int(servo_id), 0x03, [0x28, 0x00])
        self.robot_state = "stopped"
        return {"robot_state": self.robot_state, "joint_angles": list(self.joint_angles), "serial_port": self.serial_port}

    def close(self) -> None:
        if self.serial is not None and getattr(self.serial, "is_open", False):
            self.serial.close()

    def read_joint_angles(self) -> list[float]:
        self._ensure_ready()
        ids = [self.calibration["ids"][name] for name in JOINT_NAMES]
        self._sync_read(0x38, 2, ids)
        responses = self._read_status_packets(len(ids))
        ticks_by_id = {servo_id: payload[0] | (payload[1] << 8) for servo_id, payload in responses.items() if len(payload) >= 2}
        angles = []
        for name in JOINT_NAMES:
            servo_id = self.calibration["ids"][name]
            tick = ticks_by_id.get(servo_id)
            if tick is None:
                angles.append(self.joint_angles[JOINT_NAMES.index(name)])
                continue
            angles.append(round(self._tick_to_angle(name, tick), 6))
        return angles

    def _ensure_ready(self) -> None:
        if not self.allow_real_hardware or self.dry_run:
            raise RobotDriverError(
                "real_hardware_blocked",
                "real hardware command blocked by config",
                {"allow_real_hardware": self.allow_real_hardware, "dry_run": self.dry_run},
            )
        if self.serial is None or not getattr(self.serial, "is_open", False):
            self.connect()
        if self.serial is None or not getattr(self.serial, "is_open", False):
            raise RobotDriverError(
                "serial_connection_failed",
                f"failed to open serial port {self.serial_port}",
                {"serial_port": self.serial_port, "error": self.connection_error},
            )

    def _angles_to_command(self, joint_angles: Sequence[float]) -> dict[str, int]:
        command = {}
        for name, angle in zip(JOINT_NAMES, joint_angles):
            tick = self._angle_to_tick(name, float(angle))
            lo, hi = self.calibration["ranges"][name]
            if tick < lo or tick > hi:
                raise RobotDriverError(
                    "joint_limit_exceeded",
                    f"{name} angle {angle} deg maps to tick {tick}, outside [{lo}, {hi}]",
                    {"joint": name, "angle": float(angle), "tick": tick, "range": [lo, hi]},
                )
            command[name] = tick
        return command

    def _angle_to_tick(self, joint_name: str, angle_deg: float) -> int:
        direction = -1 if int(self.calibration["drive_mode"].get(joint_name, 0)) else 1
        return int(round(direction * angle_deg * 4096.0 / 360.0 + self.calibration["middle"][joint_name]))

    def _tick_to_angle(self, joint_name: str, tick: int) -> float:
        direction = -1 if int(self.calibration["drive_mode"].get(joint_name, 0)) else 1
        return direction * (float(tick) - float(self.calibration["middle"][joint_name])) * 360.0 / 4096.0

    def _sync_write_goal_positions(self, command: dict[str, int]) -> None:
        data = [0xFE, 4 + 8 * len(command), 0x83, 0x29, 0x07]
        for name in JOINT_NAMES:
            servo_id = self.calibration["ids"][name]
            pos = int(command[name])
            data.extend(
                [
                    servo_id,
                    self.real_acc & 0xFF,
                    pos & 0xFF,
                    (pos >> 8) & 0xFF,
                    0x00,
                    0x00,
                    self.real_speed & 0xFF,
                    (self.real_speed >> 8) & 0xFF,
                ]
            )
        self._write_raw([0xFF, 0xFF] + data + [checksum([0xFF, 0xFF] + data)])

    def _sync_read(self, address: int, size: int, ids: Sequence[int]) -> None:
        data = [0xFE, 4 + len(ids), 0x82, address, size, *[int(item) for item in ids]]
        self._write_raw([0xFF, 0xFF] + data + [checksum([0xFF, 0xFF] + data)])

    def _write_packet(self, servo_id: int, command: int, params: Sequence[int]) -> None:
        data = [servo_id, len(params) + 2, command, *[int(item) & 0xFF for item in params]]
        self._write_raw([0xFF, 0xFF] + data + [checksum([0xFF, 0xFF] + data)])

    def _write_raw(self, data: Sequence[int]) -> None:
        try:
            self.serial.write(bytes(int(item) & 0xFF for item in data))
        except Exception as exc:
            raise RobotDriverError("servo_command_failed", f"failed to write servo command: {exc}") from exc

    def _read_status_packets(self, expected_count: int) -> dict[int, list[int]]:
        packets: dict[int, list[int]] = {}
        deadline_reads = max(64, expected_count * 16)
        buffer: list[int] = []
        try:
            for _ in range(deadline_reads):
                chunk = self.serial.read(1)
                if not chunk:
                    continue
                buffer.append(int(chunk[0]))
                while len(buffer) >= 6:
                    if buffer[0] != 0xFF or buffer[1] != 0xFF:
                        buffer.pop(0)
                        continue
                    servo_id = buffer[2]
                    length = buffer[3]
                    frame_len = length + 4
                    if len(buffer) < frame_len:
                        break
                    frame = buffer[:frame_len]
                    del buffer[:frame_len]
                    if checksum(frame[:-1]) != frame[-1]:
                        continue
                    error_code = frame[4]
                    if error_code != 0:
                        raise RobotDriverError("servo_read_failed", f"servo {servo_id} returned error {error_code}")
                    packets[servo_id] = frame[5:-1]
                    if len(packets) >= expected_count:
                        return packets
        except RobotDriverError:
            raise
        except Exception as exc:
            raise RobotDriverError("servo_read_failed", f"failed to read servo response: {exc}") from exc
        return packets


def checksum(data: Sequence[int]) -> int:
    total = sum(int(item) & 0xFF for item in data[2:])
    return (~total) & 0xFF


def load_arm_calibration(path_value: Any) -> dict[str, dict[str, Any]]:
    calibration = {
        "ids": dict(DEFAULT_SERVO_IDS),
        "ranges": {name: list(value) for name, value in DEFAULT_TICK_RANGES.items()},
        "drive_mode": {name: 0 for name in JOINT_NAMES},
        "middle": dict(DEFAULT_MIDDLE_TICKS),
    }
    if not path_value:
        return calibration
    path = Path(str(path_value))
    if not path.is_absolute():
        project_root = Path(__file__).resolve().parents[1]
        path = project_root / path
    if not path.exists():
        return calibration
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return calibration
    for key, value in raw.items():
        if not isinstance(value, dict):
            continue
        name = key if key in JOINT_NAMES else CALIBRATION_ALIASES.get(key)
        if name not in JOINT_NAMES:
            continue
        if "id" in value:
            calibration["ids"][name] = int(value["id"])
        if "range_min" in value and "range_max" in value:
            calibration["ranges"][name] = [int(value["range_min"]), int(value["range_max"])]
        if "drive_mode" in value:
            calibration["drive_mode"][name] = int(value["drive_mode"])
    return calibration


def create_driver(config: dict[str, Any], poses: dict[str, list[float]]) -> MockRobotDriver | RealSerialRobotDriver | SafeRealRobotDriver:
    home_pose = poses.get("home", [0, 20, 35, 0, 15, 0])
    if config.get("use_mock", True):
        return MockRobotDriver(home_pose=home_pose, default_speed=float(config.get("default_speed", 0.2)))
    if config.get("allow_real_hardware", False) and not config.get("dry_run", True):
        return RealSerialRobotDriver(config=config, home_pose=home_pose)
    return SafeRealRobotDriver(config=config, home_pose=home_pose)
