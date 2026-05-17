from __future__ import annotations

import importlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DEFAULT_RUNTIME_DIR = PROJECT_ROOT / "vision_agent" / "assets" / "robot_runtime"
JOINT_ORDER = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


@dataclass(slots=True)
class IKResult:
    joint_angles: list[float]
    error_m: float
    target_position: list[float]
    reached_position: list[float]
    joint_values_rad: dict[str, float]


class SO101KinematicsSolver:
    def __init__(
        self,
        runtime_dir: str | Path = DEFAULT_RUNTIME_DIR,
        error_threshold_m: float = 0.03,
        max_iterations: int = 160,
    ) -> None:
        self.runtime_dir = Path(runtime_dir).resolve()
        self.error_threshold_m = float(error_threshold_m)
        self.max_iterations = int(max_iterations)
        if str(self.runtime_dir) not in sys.path:
            sys.path.insert(0, str(self.runtime_dir))
        self.np = importlib.import_module("numpy")
        self.visualize = importlib.import_module("visualize_so101")
        self.tip_offset = self.np.asarray(self.visualize.DEFAULT_JAW_TIP_OFFSET, dtype=float)
        _, joints = self.visualize.parse_urdf_like(str(self.runtime_dir / "so101_follower.urdf.xacro"))
        self.joints = joints
        children_map, parent_links, child_links, joint_by_name = self.visualize.build_tree(joints)
        self.children_map = children_map
        self.joint_by_name = joint_by_name
        roots = sorted(parent_links - child_links)
        self.root_link = "world" if "world" in parent_links else roots[0]
        self.solve_joint_names = list(self.visualize.IK_JOINT_NAMES)
        self.default_joint_values = {
            joint.name: float(self.visualize.default_joint_value(joint))
            for joint in joints
            if joint.joint_type in {"revolute", "continuous"}
        }

    def solve(self, point_base: Sequence[float], current_joint_angles: Sequence[float] | None = None) -> IKResult | None:
        if len(point_base) != 3:
            raise ValueError("point_base must be [x, y, z]")
        target = self.np.asarray([float(point_base[0]), float(point_base[1]), float(point_base[2])], dtype=float)
        initial = self._initial_joint_values(current_joint_angles)
        solved_subset, error = self.visualize.solve_position_ik(
            root_link=self.root_link,
            children_map=self.children_map,
            joint_by_name=self.joint_by_name,
            target=target,
            tip_link="jaw_link",
            tip_offset=self.tip_offset,
            solve_joint_names=self.solve_joint_names,
            initial_joint_values=initial,
            max_iterations=self.max_iterations,
        )
        full_values = dict(self.default_joint_values)
        full_values.update(solved_subset)
        if current_joint_angles is not None and len(current_joint_angles) == len(JOINT_ORDER):
            full_values["gripper"] = math.radians(float(current_joint_angles[5]))
        else:
            full_values.setdefault("gripper", 0.0)

        reached, _, _ = self.visualize.get_tip_position(
            self.root_link,
            self.children_map,
            full_values,
            "jaw_link",
            self.tip_offset,
        )
        error = float(self.np.linalg.norm(target - reached))
        if error > self.error_threshold_m:
            return None
        return IKResult(
            joint_angles=self._to_degrees(full_values),
            error_m=round(error, 6),
            target_position=[round(float(value), 6) for value in target],
            reached_position=[round(float(value), 6) for value in reached],
            joint_values_rad={name: round(float(full_values[name]), 8) for name in JOINT_ORDER if name in full_values},
        )

    def _initial_joint_values(self, current_joint_angles: Sequence[float] | None) -> dict[str, float]:
        values = dict(self.default_joint_values)
        if current_joint_angles is None or len(current_joint_angles) != len(JOINT_ORDER):
            return values
        for name, angle_deg in zip(JOINT_ORDER, current_joint_angles):
            values[name] = math.radians(float(angle_deg))
        return values

    @staticmethod
    def _to_degrees(joint_values: dict[str, float]) -> list[float]:
        return [round(math.degrees(float(joint_values.get(name, 0.0))), 6) for name in JOINT_ORDER]


def solve_ik(
    point_base: Sequence[float],
    current_joint_angles: Sequence[float] | None = None,
    error_threshold_m: float = 0.03,
    max_iterations: int = 160,
) -> IKResult | None:
    solver = SO101KinematicsSolver(error_threshold_m=error_threshold_m, max_iterations=max_iterations)
    return solver.solve(point_base, current_joint_angles=current_joint_angles)
