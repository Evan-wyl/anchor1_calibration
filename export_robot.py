"""Generate a static robot profile from a MuJoCo model and a named joint pose."""
import argparse
import json
from pathlib import Path

import numpy as np

from calibration.robot import RobotProfile


def export_robot(model_path, spec):
    import mujoco as mj

    model = mj.MjModel.from_xml_path(str(model_path))
    data = mj.MjData(model)
    for name, value in spec["joint_positions"].items():
        joint = model.joint(name)
        if int(joint.type[0]) not in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)):
            raise ValueError(f"{name} must be a hinge or slide joint")
        if joint.limited[0] and not joint.range[0] <= value <= joint.range[1]:
            raise ValueError(f"{name} is outside its joint limits")
        data.joint(name).qpos[0] = value
    mj.mj_forward(model, data)
    profile = {key: spec[key] for key in ("robot_type", "body_mapping", "fixed_anchor_joints")}
    profile["tpose"] = {}
    for name in spec["body_mapping"].values():
        body = data.body(name)
        pos = body.xpos.copy()
        pos[2] -= spec["floor_z_m"]
        profile["tpose"][name] = [pos.tolist(), np.roll(body.xquat, -1).tolist()]
    RobotProfile(profile)
    return profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.model.resolve(), args.spec.resolve()):
        parser.error("Output must not replace either input")
    profile = export_robot(args.model, json.loads(args.spec.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n")
