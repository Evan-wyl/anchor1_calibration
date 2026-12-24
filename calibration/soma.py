"""Read a SOMA T-pose BVH, including local joint axes, from its first motion frame."""
from pathlib import Path

import numpy as np

from .sparse_human import (
    H_PRIME_LINK_NAMES, _axis_angle_xyzw, _quat_mul_xyzw, _quat_rotate_xyzw,
    facing_quaternion_xyzw,
)
from .sparse_human_calibration import _generate_v6_scaler_from_soma_rest


def read_zero_frame(path, facing):
    # End Sites carry no channels. Read actual channels: the BVH hierarchy's
    # OFFSET alone need not include the rest rotation of the joint.
    stack, joints, parents = [], {}, {}
    with Path(path).open() as stream:
        for line in stream:
            parts = line.split()
            if not parts:
                continue
            tag = parts[0]
            if tag in ("ROOT", "JOINT"):
                name = parts[1]
                if name in joints:
                    raise ValueError(f"Duplicate BVH joint: {name}")
                parents[name] = stack[-1] if stack else None
                joints[name] = {}
            elif tag == "End":
                name = None
            elif tag == "{":
                stack.append(name)
            elif tag == "}":
                stack.pop()
            elif tag == "OFFSET" and stack[-1]:
                joints[stack[-1]]["offset"] = np.asarray(parts[1:4], dtype=float)
            elif tag == "CHANNELS":
                joints[stack[-1]]["channels"] = parts[2:]
            elif tag == "MOTION":
                break
        if not stream.readline().startswith("Frames:") or not stream.readline().startswith("Frame Time:"):
            raise ValueError("Expected BVH MOTION and a T-pose frame")
        values = np.array(stream.readline().split(), dtype=float)
    if len(values) != sum(len(j["channels"]) for j in joints.values()) or not np.isfinite(values).all():
        raise ValueError("Invalid BVH frame size or values")
    pos, quat = {}, {}
    cursor = 0
    for name, spec in joints.items():
        parent = parents[name]
        p = spec["offset"].copy()
        q = np.array([0., 0., 0., 1.])
        for channel in spec["channels"]:
            axis = "XYZ".index(channel[0])
            if channel.endswith("position"):
                p[axis] = values[cursor]
            elif channel.endswith("rotation"):
                q = _quat_mul_xyzw(q, _axis_angle_xyzw(np.eye(3)[axis], values[cursor]))
            else:
                raise ValueError(f"Unsupported BVH channel {channel}")
            cursor += 1
        base = quat[parent] if parent else facing_quaternion_xyzw(facing)
        pos[name] = (pos[parent] if parent else 0) + _quat_rotate_xyzw(base, p * 0.01)
        quat[name] = _quat_mul_xyzw(base, q)
    return pos, quat, parents


def calibrate_soma(path, robot, facing="Maya"):
    pos, quat, parents = read_zero_frame(path, facing)
    missing = set(H_PRIME_LINK_NAMES) - pos.keys()
    if missing:
        raise ValueError(f"Missing SOMA joints: {sorted(missing)}")

    for side, sign in (("Left", 1), ("Right", -1)):
        reach = pos[side + "Hand"] - pos[side + "Arm"]
        if sign * reach[1] < 0.8 * np.linalg.norm(reach):
            raise ValueError("Expected a T-pose with left arm toward +Y. Check frame 0 and --facing.")

    def skipped(name, parent):
        chain = []
        current = parents[name]
        while current != parent:
            if current is None:
                raise ValueError(f"{parent} is not an ancestor of {name}")
            chain.append(current)
            current = parents[current]
        return chain[::-1]

    ground = [n for n in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase") if n in pos]
    return _generate_v6_scaler_from_soma_rest(
        pos, quat, robot=robot, rest_root_quaternion_xyzw=quat["Hips"],
        use_link_rest_rotations=True, skipped_source_chain=skipped,
        source_skeleton_metadata=dict(schema="soma_bvh", facing_direction=facing,
                                      ground_joints=ground, source=Path(path).name),
        source_label="SOMA", root_ground_joint_names=ground,
    )
