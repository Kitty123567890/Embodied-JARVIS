from __future__ import annotations

import importlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(slots=True)
class CameraPose:
    R_wc: np.ndarray
    t_wc: np.ndarray


class RobotPoseSolver:
    def __init__(self, runtime_root: str | Path, handeye_path: str | Path, joint_names: list[str], joint_angle_unit: str = "degree") -> None:
        self.runtime_root = Path(runtime_root).resolve()
        self.handeye_path = Path(handeye_path).resolve()
        self.joint_names = joint_names
        self.joint_angle_unit = joint_angle_unit
        if str(self.runtime_root) not in sys.path:
            sys.path.insert(0, str(self.runtime_root))
        visualize = importlib.import_module("visualize_so101")
        _, joints = visualize.parse_urdf_like(str(self.runtime_root / "so101_follower.urdf.xacro"))
        children_map, parent_links, child_links, _joint_by_name = visualize.build_tree(joints)
        self.visualize = visualize
        self.children_map = children_map
        self.root_link = "world" if "world" in parent_links else sorted(parent_links - child_links)[0]
        self.default_joint_values = {joint.name: float(visualize.default_joint_value(joint)) for joint in joints if joint.joint_type in {"revolute", "continuous"}}
        payload = json.loads(self.handeye_path.read_text(encoding="utf-8"))
        self.mounted_link = payload["mounted_link"]
        self.link_T_camera = np.asarray(payload["link_T_camera"], dtype=float)

    def camera_pose_from_joint_angles(self, joint_angles: list[float]) -> CameraPose:
        if len(joint_angles) != len(self.joint_names):
            raise ValueError(f"Expected {len(self.joint_names)} joint angles, got {len(joint_angles)}")
        joint_values = dict(self.default_joint_values)
        for name, value in zip(self.joint_names, joint_angles):
            numeric = float(value)
            if self.joint_angle_unit == "degree":
                numeric = math.radians(numeric)
            joint_values[name] = numeric
        link_frames, _joint_frames = self.visualize.compute_fk(self.root_link, self.children_map, joint_values)
        if self.mounted_link not in link_frames:
            raise RuntimeError(f"Mounted link '{self.mounted_link}' not found in FK frames")
        world_T_camera = link_frames[self.mounted_link] @ self.link_T_camera
        camera_T_world = np.linalg.inv(world_T_camera)
        return CameraPose(R_wc=camera_T_world[:3, :3].astype(float), t_wc=camera_T_world[:3, 3].astype(float))
