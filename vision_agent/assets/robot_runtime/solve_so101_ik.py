import argparse
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from robot_geometry import DEFAULT_JAW_TIP_OFFSET


@dataclass
class Joint:
    name: str
    joint_type: str
    parent: str
    child: str
    xyz: np.ndarray
    rpy: np.ndarray
    axis: np.ndarray
    lower: float | None
    upper: float | None


DEFAULT_ZERO_POSE = {
    "gripper": 0.0,
    "wrist_roll": 0.0,
    "wrist_flex": 1.22,
    "elbow_flex": 0.92,
    "shoulder_lift": -1.2265625,
    "shoulder_pan": 0.0,
}
SIM_JOINT_OFFSETS = {
    "gripper": -math.pi /2,
}
SIM_JOINT_DIRECTIONS = {}

# 真实机械臂与当前简化模型存在约 90 度的末端轴向偏差，这里按 jaw_link 局部 +Y 作为爪尖前向。
DEFAULT_JAW_TIP_OFFSET = np.array([0.0, 0.083, 0.0], dtype=float)


def parse_xyz(text: str | None) -> np.ndarray:
    if not text:
        return np.zeros(3, dtype=float)
    return np.array([float(v) for v in text.split()], dtype=float)


def rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
    return rz @ ry @ rx


def make_transform(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rpy_to_matrix(rpy)
    transform[:3, 3] = xyz
    return transform


def rotation_about_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.array(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm == 0:
        return np.eye(4, dtype=float)

    axis = axis / norm
    x, y, z = axis
    c = math.cos(angle)
    s = math.sin(angle)
    one_c = 1 - c

    rot = np.array(
        [
            [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
            [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
            [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
        ],
        dtype=float,
    )

    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rot
    return transform


def parse_urdf_like(path: str) -> tuple[list[str], list[Joint]]:
    tree = ET.parse(path)
    root = tree.getroot()

    links = [link.attrib["name"] for link in root.findall("link")]
    joints: list[Joint] = []

    for joint in root.findall("joint"):
        origin = joint.find("origin")
        axis = joint.find("axis")
        limit = joint.find("limit")
        parent = joint.find("parent")
        child = joint.find("child")

        joints.append(
            Joint(
                name=joint.attrib["name"],
                joint_type=joint.attrib.get("type", "fixed"),
                parent=parent.attrib["link"],
                child=child.attrib["link"],
                xyz=parse_xyz(origin.attrib.get("xyz") if origin is not None else None),
                rpy=parse_xyz(origin.attrib.get("rpy") if origin is not None else None),
                axis=parse_xyz(axis.attrib.get("xyz") if axis is not None else None),
                lower=float(limit.attrib["lower"]) if limit is not None and "lower" in limit.attrib else None,
                upper=float(limit.attrib["upper"]) if limit is not None and "upper" in limit.attrib else None,
            )
        )

    return links, joints


def build_tree(joints: list[Joint]) -> tuple[dict[str, list[Joint]], set[str], set[str], dict[str, Joint]]:
    children: dict[str, list[Joint]] = {}
    parent_links = set()
    child_links = set()
    joint_by_name: dict[str, Joint] = {}

    for joint in joints:
        children.setdefault(joint.parent, []).append(joint)
        parent_links.add(joint.parent)
        child_links.add(joint.child)
        joint_by_name[joint.name] = joint

    return children, parent_links, child_links, joint_by_name


def compute_fk(
    root_link: str,
    children_map: dict[str, list[Joint]],
    joint_values: dict[str, float],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    link_frames: dict[str, np.ndarray] = {root_link: np.eye(4, dtype=float)}
    joint_frames: dict[str, np.ndarray] = {}

    def visit(link_name: str) -> None:
        parent_frame = link_frames[link_name]
        for joint in children_map.get(link_name, []):
            origin_tf = make_transform(joint.xyz, joint.rpy)
            motion_tf = np.eye(4, dtype=float)

            if joint.joint_type in {"revolute", "continuous"}:
                sim_angle = (
                    joint_values.get(joint.name, 0.0) * SIM_JOINT_DIRECTIONS.get(joint.name, 1.0)
                    + SIM_JOINT_OFFSETS.get(joint.name, 0.0)
                )
                motion_tf = rotation_about_axis(joint.axis, sim_angle)

            joint_frame = parent_frame @ origin_tf
            child_frame = joint_frame @ motion_tf
            joint_frames[joint.name] = joint_frame
            link_frames[joint.child] = child_frame
            visit(joint.child)

    visit(root_link)
    return link_frames, joint_frames


def point_in_link_frame(link_frame: np.ndarray, local_point: np.ndarray) -> np.ndarray:
    homogeneous = np.ones(4, dtype=float)
    homogeneous[:3] = local_point
    return (link_frame @ homogeneous)[:3]


def get_end_effector_position(
    root_link: str,
    children_map: dict[str, list[Joint]],
    joint_values: dict[str, float],
    tip_link: str,
    tip_offset: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    link_frames, joint_frames = compute_fk(root_link, children_map, joint_values)
    tip_position = point_in_link_frame(link_frames[tip_link], tip_offset)
    return tip_position, link_frames, joint_frames


def geometric_jacobian(
    root_link: str,
    children_map: dict[str, list[Joint]],
    joint_by_name: dict[str, Joint],
    joint_names: list[str],
    joint_values: dict[str, float],
    tip_link: str,
    tip_offset: np.ndarray,
) -> np.ndarray:
    tip_position, _, joint_frames = get_end_effector_position(
        root_link, children_map, joint_values, tip_link, tip_offset
    )
    jacobian = np.zeros((3, len(joint_names)), dtype=float)

    for index, joint_name in enumerate(joint_names):
        joint = joint_by_name[joint_name]
        joint_origin = joint_frames[joint_name][:3, 3]
        axis_local = joint.axis
        axis_norm = np.linalg.norm(axis_local)
        if axis_norm == 0:
            continue
        axis_world = joint_frames[joint_name][:3, :3] @ (axis_local / axis_norm)
        jacobian[:, index] = np.cross(axis_world, tip_position - joint_origin)

    return jacobian


def point_geometric_jacobian(
    joint_names: list[str],
    joint_by_name: dict[str, Joint],
    joint_frames: dict[str, np.ndarray],
    point_world: np.ndarray,
) -> np.ndarray:
    jacobian = np.zeros((3, len(joint_names)), dtype=float)

    for index, joint_name in enumerate(joint_names):
        joint = joint_by_name[joint_name]
        axis_local = joint.axis
        axis_norm = np.linalg.norm(axis_local)
        if axis_norm == 0:
            continue

        joint_origin = joint_frames[joint_name][:3, 3]
        axis_world = joint_frames[joint_name][:3, :3] @ (axis_local / axis_norm)
        jacobian[:, index] = np.cross(axis_world, point_world - joint_origin)

    return jacobian


def link_parallel_ground_error(
    start_position: np.ndarray,
    end_position: np.ndarray,
) -> np.ndarray:
    link_vector = end_position - start_position
    return np.array([link_vector[2]], dtype=float)


def link_parallel_ground_jacobian(
    joint_names: list[str],
    joint_by_name: dict[str, Joint],
    joint_frames: dict[str, np.ndarray],
    start_position: np.ndarray,
    end_position: np.ndarray,
) -> np.ndarray:
    end_jacobian = point_geometric_jacobian(joint_names, joint_by_name, joint_frames, end_position)
    start_jacobian = point_geometric_jacobian(joint_names, joint_by_name, joint_frames, start_position)
    link_vector_jacobian = end_jacobian - start_jacobian
    return link_vector_jacobian[2:3, :]


def clip_to_limits(joint_values: dict[str, float], joint_by_name: dict[str, Joint]) -> dict[str, float]:
    clipped = dict(joint_values)
    for name, value in clipped.items():
        joint = joint_by_name[name]
        if joint.lower is not None:
            value = max(value, joint.lower)
        if joint.upper is not None:
            value = min(value, joint.upper)
        clipped[name] = value
    return clipped


def solve_position_ik(
    root_link: str,
    children_map: dict[str, list[Joint]],
    joint_by_name: dict[str, Joint],
    target: np.ndarray,
    tip_link: str,
    tip_offset: np.ndarray,
    solve_joint_names: list[str],
    initial_joint_values: dict[str, float] | None = None,
    max_iterations: int = 120,
    tolerance: float = 1e-4,
    damping: float = 1e-4,
    max_step: float = 0.35,
) -> tuple[dict[str, float], float, int]:
    joint_values = {
        name: (
            initial_joint_values[name]
            if initial_joint_values is not None and name in initial_joint_values
            else DEFAULT_ZERO_POSE.get(name, 0.0)
        )
        for name in solve_joint_names
    }
    joint_values = clip_to_limits(joint_values, joint_by_name)

    best_values = dict(joint_values)
    best_error = float("inf")

    for iteration in range(max_iterations):
        current_position, link_frames, joint_frames = get_end_effector_position(
            root_link, children_map, joint_values, tip_link, tip_offset
        )
        error = target - current_position
        error_norm = float(np.linalg.norm(error))

        if error_norm < best_error:
            best_error = error_norm
            best_values = dict(joint_values)

        if error_norm < tolerance:
            return joint_values, error_norm, iteration + 1

        jacobian = geometric_jacobian(
            root_link,
            children_map,
            joint_by_name,
            solve_joint_names,
            joint_values,
            tip_link,
            tip_offset,
        )
        normal_matrix = jacobian.T @ jacobian + damping * np.eye(len(solve_joint_names), dtype=float)
        step = np.linalg.solve(normal_matrix, jacobian.T @ error)

        step_norm = float(np.linalg.norm(step))
        if step_norm > max_step:
            step = step * (max_step / step_norm)

        updated = dict(joint_values)
        for name, delta in zip(solve_joint_names, step):
            updated[name] += float(delta)

        joint_values = clip_to_limits(updated, joint_by_name)

    return best_values, best_error, max_iterations


def print_solution(
    joint_values: dict[str, float],
    tip_position: np.ndarray,
    target: np.ndarray,
    tip_offset: np.ndarray,
) -> None:
    payload = {
        "target_xyz": [float(v) for v in target],
        "jaw_tip_offset_xyz_in_jaw_link": [float(v) for v in tip_offset],
        "solved_joint_values": {name: float(value) for name, value in joint_values.items()},
        "reached_tip_xyz": [float(v) for v in tip_position],
        "position_error_norm": float(np.linalg.norm(target - tip_position)),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def plot_solution(
    root_link: str,
    joints: list[Joint],
    children_map: dict[str, list[Joint]],
    joint_values: dict[str, float],
    tip_link: str,
    tip_offset: np.ndarray,
    target: np.ndarray,
) -> None:
    link_frames, joint_frames = compute_fk(root_link, children_map, joint_values)
    tip_position = point_in_link_frame(link_frames[tip_link], tip_offset)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    all_points = [target, tip_position]
    for joint in joints:
        parent_pos = link_frames[joint.parent][:3, 3]
        joint_pos = joint_frames[joint.name][:3, 3]
        child_pos = link_frames[joint.child][:3, 3]
        all_points.extend([parent_pos, joint_pos, child_pos])

        ax.plot(
            [parent_pos[0], joint_pos[0]],
            [parent_pos[1], joint_pos[1]],
            [parent_pos[2], joint_pos[2]],
            color="tab:blue",
            linewidth=2,
        )
        ax.plot(
            [joint_pos[0], child_pos[0]],
            [joint_pos[1], child_pos[1]],
            [joint_pos[2], child_pos[2]],
            color="tab:orange",
            linewidth=2,
        )
        ax.scatter(joint_pos[0], joint_pos[1], joint_pos[2], color="tab:red", s=35)
        ax.text(joint_pos[0], joint_pos[1], joint_pos[2], joint.name, fontsize=8)

    ax.scatter(target[0], target[1], target[2], color="magenta", s=70, label="target")
    ax.scatter(tip_position[0], tip_position[1], tip_position[2], color="green", s=70, label="jaw tip")
    ax.legend()

    points = np.array(all_points, dtype=float)
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = (mins + maxs) / 2.0
    radius = max((maxs - mins).max() / 2.0, 0.05)

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("SO101 IK Result")
    ax.grid(True)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve SO101 jaw tip position IK from the simplified xacro.")
    parser.add_argument(
        "--file",
        default="so101_follower.urdf.xacro",
        help="Path to the simplified URDF/Xacro file.",
    )
    parser.add_argument(
        "--target",
        nargs=3,
        type=float,
        required=True,
        metavar=("X", "Y", "Z"),
        help="Target point in meters, using world_to_base as the origin.",
    )
    parser.add_argument(
        "--jaw-tip-offset",
        nargs=3,
        type=float,
        default=DEFAULT_JAW_TIP_OFFSET.tolist(),
        metavar=("DX", "DY", "DZ"),
        help="Local jaw tip offset in jaw_link coordinates.",
    )
    parser.add_argument(
        "--include-gripper",
        action="store_true",
        help="Also solve the gripper opening angle. By default gripper stays at the preferred pose.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Plot the solved pose and the target point.",
    )
    args = parser.parse_args()

    _, joints = parse_urdf_like(args.file)
    children_map, parent_links, child_links, joint_by_name = build_tree(joints)
    roots = sorted(parent_links - child_links)
    root_link = "world" if "world" in parent_links else roots[0]

    solve_joint_names = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
    ]
    if args.include_gripper:
        solve_joint_names.append("gripper")

    target = np.array(args.target, dtype=float)
    tip_offset = np.array(args.jaw_tip_offset, dtype=float)

    solved_joint_values, best_error, iterations = solve_position_ik(
        root_link=root_link,
        children_map=children_map,
        joint_by_name=joint_by_name,
        target=target,
        tip_link="jaw_link",
        tip_offset=tip_offset,
        solve_joint_names=solve_joint_names,
        initial_joint_values=DEFAULT_ZERO_POSE,
    )

    full_joint_values = dict(DEFAULT_ZERO_POSE)
    full_joint_values.update(solved_joint_values)
    full_joint_values["wrist_roll"] = 0.0
    tip_position, _, _ = get_end_effector_position(
        root_link, children_map, full_joint_values, "jaw_link", tip_offset
    )

    print_solution(full_joint_values, tip_position, target, tip_offset)
    print(f"iterations={iterations}, best_error={best_error:.6f} m")

    if args.plot:
        plot_solution(root_link, joints, children_map, full_joint_values, "jaw_link", tip_offset, target)


if __name__ == "__main__":
    main()
