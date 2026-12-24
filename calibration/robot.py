"""Robot-specific geometry for the 14-link Anchor calibration."""
import json
from pathlib import Path

import numpy as np

from .sparse_human import H_PRIME_LINK_NAMES, _normalize_quaternion_xyzw


class RobotProfile:
    """World-frame T-pose in metres, xyzw. Z=0 is the support plane."""

    def __init__(self, data):
        self.robot_type = data["robot_type"]
        self.body_mapping = data["body_mapping"]
        self.fixed_anchor_joints = set(data.get("fixed_anchor_joints", ["LeftArm", "RightArm"]))
        self.anchor_source = data.get("anchor_source", "robot_tpose_parent_local")
        if not self.robot_type or set(self.body_mapping) != set(H_PRIME_LINK_NAMES):
            raise ValueError("Expected robot_type and all 14 Anchor body mappings")
        if not self.fixed_anchor_joints <= {"LeftArm", "RightArm"}:
            raise ValueError("Only LeftArm and RightArm support fixed shoulder anchors")
        self._poses = {}
        for name, link in self.body_mapping.items():
            if link not in data["tpose"]:
                raise ValueError(f"Missing robot pose for {name}: {link}")
            p, q = (np.asarray(x, dtype=float) for x in data["tpose"][link])
            if p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all():
                raise ValueError(f"Invalid XYZ / xyzw for {link}")
            self._poses[name] = (p, _normalize_quaternion_xyzw(q, source=link))
        if self.position("Hips")[2] <= 0:
            raise ValueError("Robot pelvis must be above the ground")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def position(self, name):
        return self._poses[name][0]

    def quaternion(self, name):
        return self._poses[name][1]
