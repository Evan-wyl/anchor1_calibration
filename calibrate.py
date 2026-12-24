"""Offline calibration for Anchor v6 and the bundled HumanToRobotScaler."""
import argparse
import json
from pathlib import Path

import numpy as np

from calibration.pico_body import PICO_SKIPPED_SOURCE_CHAIN, pico_rest_pose_from_offsets
from calibration.robot import RobotProfile
from calibration.soma import calibrate_soma
from calibration.sparse_human_calibration import (
    generate_v6_scaler_config, generate_v6_scaler_config_from_rest_pose,
    parse_pns_bvh_skeleton, write_scaler_config,
)

ROOT = Path(__file__).resolve().parent


def calibrate_pico(path, robot):
    # Read only the source skeleton, never the old robot's scales or offsets.
    source = json.loads(Path(path).read_text())["source_skeleton"]
    if source["schema"] != "pico_smpl_24_v1":
        raise ValueError("Expected a PICO 24-joint skeleton profile")
    offsets = np.asarray([[0, 0, 0], *source["nonroot_local_offsets_m"]], dtype=float)
    if offsets.shape != (24, 3) or not np.isfinite(offsets).all():
        raise ValueError("Expected 23 finite non-root PICO offsets")
    positions, rotations = pico_rest_pose_from_offsets(
        offsets, transform=source["pico_frame"], world_yaw_rad=np.deg2rad(source["world_yaw_deg"])
    )
    return generate_v6_scaler_config_from_rest_pose(
        positions, rotations, robot=robot, offset_reference_quaternion=rotations["Hips"],
        skipped_source_chain=PICO_SKIPPED_SOURCE_CHAIN, source_skeleton=source,
    )


def warp_config(config):
    # The unmodified Warp constructor looks up both keys even for a 14-link target.
    # They must not enter joint_scales or the effector list.
    offsets = dict(config["joint_offsets"])
    for side in ("Left", "Right"):
        offsets.setdefault(side + "Toe", [[0., 0., 0.], [0., 0., 0., 1.]])
    return {**config, "joint_offsets": offsets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", type=Path, default=ROOT / "robots/unitree_g1.json")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smpl", type=Path, help="SMPL rest skeleton NPZ")
    source.add_argument("--pico", type=Path, help="PICO JSON with source_skeleton")
    source.add_argument("--pns", type=Path, help="Axis/PNS 59-joint BVH")
    source.add_argument("--soma", type=Path, help="SOMA BVH with a T-pose first frame")
    parser.add_argument("--facing", choices=["Maya", "Mujoco"], default="Maya", help="BVH axis convention")
    parser.add_argument("--format", choices=["warp", "anchor"], default="warp")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.robot.resolve(), (args.smpl or args.pico or args.pns or args.soma).resolve()):
        parser.error("Output must differ from robot and human inputs")
    try:
        robot = RobotProfile.load(args.robot)
        if args.smpl:
            from calibration.smpl import calibrate_smpl, load_rest
            config = calibrate_smpl(load_rest(args.smpl), robot)
        elif args.pico:
            config = calibrate_pico(args.pico, robot)
        elif args.pns:
            config = generate_v6_scaler_config(
                parse_pns_bvh_skeleton(args.pns), robot=robot, facing_direction=args.facing
            )
        else:
            config = calibrate_soma(args.soma, robot, args.facing)
        if args.format == "warp":
            config = warp_config(config)
        write_scaler_config(config, args.output)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
    print(f"{robot.robot_type}  root_scale={config['root_scale']:.8f}  {args.output}")


if __name__ == "__main__":
    main()
