from __future__ import annotations

import json
from pathlib import Path
import unittest
from dataclasses import dataclass

from machanical_control_agent.control_agent import ControlAgent
from machanical_control_agent.robot_driver import (
    DEFAULT_MIDDLE_TICKS,
    JOINT_NAMES,
    CALIBRATION_ALIASES,
    RobotDriverError,
    create_driver,
    load_config,
    load_poses,
)
from machanical_control_agent.transform import camera_to_base


@dataclass(slots=True)
class FakeIKResult:
    joint_angles: list[float]
    error_m: float
    reached_position: list[float]


class FakeKinematics:
    def __init__(self, result: FakeIKResult | None):
        self.result = result
        self.calls = []

    def solve(self, point_base, current_joint_angles=None):
        self.calls.append((point_base, current_joint_angles))
        return self.result


class MissingDependencyKinematics:
    def solve(self, point_base, current_joint_angles=None):
        raise ModuleNotFoundError("No module named 'numpy'", name="numpy")


def mock_config():
    return {"use_mock": True, "default_speed": 0.2}


class MechanicalAgentTests(unittest.TestCase):
    def test_get_status_and_preset_pose(self):
        agent = ControlAgent(config=mock_config())

        look = agent.handle({"request_id": "req-1", "cmd": "look_left", "params": {}})
        status = agent.handle({"request_id": "req-2", "cmd": "get_status", "params": {}})

        self.assertEqual(look["status"], "success")
        self.assertEqual(look["data"]["joint_angles"], [-20.0, 25.0, 35.0, 0.0, 10.0, 0.0])
        self.assertEqual(status["data"]["robot_state"], "idle")
        self.assertEqual(status["data"]["joint_angles"], [-20.0, 25.0, 35.0, 0.0, 10.0, 0.0])

    def test_stop_returns_stopped_status(self):
        agent = ControlAgent(config=mock_config())

        response = agent.handle({"request_id": "req-stop", "cmd": "stop", "params": {}})

        self.assertEqual(response["status"], "success")
        self.assertEqual(response["request_id"], "req-stop")
        self.assertEqual(response["data"]["robot_state"], "stopped")

    def test_move_joints_validates_joint_count(self):
        agent = ControlAgent(config=mock_config())

        response = agent.handle({"request_id": "req-bad", "cmd": "move_joints", "params": {"joint_angles": [1, 2]}})

        self.assertEqual(response["status"], "failed")
        self.assertEqual(response["error"]["code"], "invalid_request")

    def test_unknown_command_uses_error_contract(self):
        agent = ControlAgent(config=mock_config())

        response = agent.handle({"request_id": "req-unknown", "cmd": "dance", "params": {}})

        self.assertEqual(response["status"], "failed")
        self.assertEqual(response["error"]["code"], "tool_not_supported")

    def test_camera_to_base_uses_hand_eye_matrix(self):
        self.assertEqual(camera_to_base([0.12, -0.03, 0.40]), [0.22, -0.03, 0.6])

    def test_move_to_landmark_runs_transform_ik_and_move(self):
        agent = ControlAgent(config=mock_config())
        agent._kinematics = FakeKinematics(
            FakeIKResult(
                joint_angles=[5.0, 28.0, 42.0, 0.0, 12.0, 0.0],
                error_m=0.01,
                reached_position=[0.219, -0.031, 0.599],
            )
        )

        response = agent.handle(
            {
                "request_id": "req-landmark",
                "cmd": "move_to_landmark",
                "params": {"landmark": {"type": "camera_point", "position": [0.12, -0.03, 0.40]}, "speed": 0.3},
            }
        )

        self.assertEqual(response["status"], "success")
        self.assertEqual(response["message"], "moved to landmark")
        self.assertEqual(response["data"]["point_base"], [0.22, -0.03, 0.6])
        self.assertEqual(response["data"]["joint_angles"], [5.0, 28.0, 42.0, 0.0, 12.0, 0.0])
        self.assertEqual(response["data"]["move"]["speed"], 0.3)

    def test_move_to_landmark_returns_failed_when_ik_fails(self):
        agent = ControlAgent(config=mock_config())
        agent._kinematics = FakeKinematics(None)

        response = agent.handle(
            {
                "request_id": "req-ik-fail",
                "cmd": "move_to_landmark",
                "params": {"landmark": {"type": "camera_point", "position": [10.0, 0.0, 0.0]}},
            }
        )

        self.assertEqual(response["status"], "failed")
        self.assertEqual(response["error"]["code"], "ik_failed")
        self.assertIn("point_base", response["data"])

    def test_move_to_landmark_reports_ik_dependency_missing(self):
        agent = ControlAgent(config=mock_config())
        agent._kinematics = MissingDependencyKinematics()

        response = agent.handle(
            {
                "request_id": "req-ik-dep",
                "cmd": "move_to_landmark",
                "params": {"landmark": {"type": "camera_point", "position": [0.12, -0.03, 0.40]}},
            }
        )

        self.assertEqual(response["status"], "failed")
        self.assertEqual(response["error"]["code"], "ik_dependency_missing")
        self.assertEqual(response["data"]["missing_module"], "numpy")

    def test_http_payload_is_json_serializable(self):
        agent = ControlAgent(config=mock_config())
        payload = agent.handle({"request_id": "req-json", "cmd": "get_status", "params": {}})

        encoded = json.dumps(payload, ensure_ascii=False)

        self.assertIn("status returned", encoded)

    def test_default_config_uses_real_serial_com5(self):
        config = load_config()

        self.assertFalse(config["use_mock"])
        self.assertEqual(config["serial_port"], "COM5")
        self.assertTrue(config["allow_real_hardware"])
        self.assertFalse(config["dry_run"])
        self.assertEqual(config["calibration_path"], "machanical_control_agent/calibration.json")

    def test_home_pose_matches_calibration_midpoints(self):
        poses = load_poses()
        calibration = json.loads(Path("machanical_control_agent/calibration.json").read_text(encoding="utf-8"))
        normalized = {CALIBRATION_ALIASES.get(key, key): value for key, value in calibration.items()}
        expected = []
        for joint_name in JOINT_NAMES:
            item = normalized[joint_name]
            midpoint_tick = (float(item["range_min"]) + float(item["range_max"])) / 2.0
            direction = -1.0 if int(item.get("drive_mode", 0)) else 1.0
            expected.append(round(direction * (midpoint_tick - DEFAULT_MIDDLE_TICKS[joint_name]) * 360.0 / 4096.0, 6))

        self.assertEqual(poses["home"], expected)

    def test_lododo_tri_view_scan_poses_are_available(self):
        poses = load_poses()

        self.assertEqual(poses["scan_view_front"], [11.25, -33.486328, 38.496094, 76.464844, -3.251953, -42.363281])
        self.assertEqual(poses["scan_view_minus_y"], [-8.75, -33.486328, 38.496094, 76.464844, -3.251953, -42.363281])
        self.assertEqual(poses["scan_view_plus_y"], [21.25, -33.486328, 38.496094, 76.464844, -3.251953, -42.363281])

    def test_real_driver_reports_serial_connection_failure_without_crashing(self):
        config = {
            "use_mock": False,
            "allow_real_hardware": True,
            "dry_run": False,
            "serial_port": "__missing_port__",
            "serial_timeout": 0.01,
        }
        driver = create_driver(config, {"home": [0, 20, 35, 0, 15, 0]})
        status = driver.get_status()

        self.assertEqual(status["driver"], "real_serial")
        self.assertFalse(status["connected"])
        with self.assertRaises(RobotDriverError) as cm:
            driver.move_joints([0, 20, 35, 0, 15, 0])
        self.assertEqual(cm.exception.code, "serial_connection_failed")


if __name__ == "__main__":
    unittest.main()
