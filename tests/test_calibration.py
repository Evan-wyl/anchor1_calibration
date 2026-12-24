import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from calibrate import ROOT, calibrate_pico, warp_config
from calibration.robot import RobotProfile
from calibration.pico_body import pico_rest_pose_from_offsets
from calibration.soma import calibrate_soma, read_zero_frame
from calibration.sparse_human import H_PRIME_LINK_NAMES, HumanToHPrimeMapper
from calibration.sparse_human_calibration import H_PRIME_PARENTS

PICO = ROOT / "examples/pico_smpl_fk.json"
ROBOT = ROOT / "robots/unitree_g1.json"


def rest():
    src = json.loads(PICO.read_text())["source_skeleton"]
    return pico_rest_pose_from_offsets(
        np.array([[0., 0., 0.], *src["nonroot_local_offsets_m"]]),
        transform=src["pico_frame"], world_yaw_rad=np.deg2rad(src["world_yaw_deg"]),
    )


class CalibrationTest(unittest.TestCase):
    def test_g1_reference(self):
        reference = json.loads(PICO.read_text())
        cfg = calibrate_pico(PICO, RobotProfile.load(ROBOT))
        self.assertAlmostEqual(cfg["root_scale"], reference["root_scale"])
        for key in ("joint_scales", "pelvis_relative_joint_scales"):
            for name, value in reference[key].items():
                self.assertAlmostEqual(value, cfg[key][name])
        for name, offsets in reference["joint_offsets"].items():
            for x, y in zip(cfg["joint_offsets"][name], offsets):
                np.testing.assert_allclose(x, y, atol=2e-6)
        for name, fields in reference["joint_segment_transforms"].items():
            actual = cfg["joint_segment_transforms"][name]
            self.assertEqual(fields["mode"], actual["mode"])
            for key in ("scale", "align_quat", "anchor_offset"):
                if key in fields:
                    np.testing.assert_allclose(fields[key], actual[key], atol=2e-6)
        self.assertNotIn("LeftToe", cfg["joint_offsets"])
        self.assertIn("LeftToe", warp_config(cfg)["joint_offsets"])

    def test_new_robot(self):
        profile = json.loads(ROBOT.read_text())
        profile["robot_type"] = "scaled_fixture"
        profile["body_mapping"] = {k: "alt_" + v for k, v in profile["body_mapping"].items()}
        profile["tpose"] = {"alt_" + k: [np.array(p)*1.3, q] for k, (p,q) in profile["tpose"].items()}
        robot = RobotProfile(profile)
        cfg = calibrate_pico(PICO, robot)
        self.assertEqual(cfg["robot_type"], "scaled_fixture")
        self.assertAlmostEqual(cfg["root_scale"], 1.3 * json.loads(PICO.read_text())["root_scale"])
        p, q = HumanToHPrimeMapper(cfg).map_global_pose(*rest())
        expected = np.stack([robot.position(k) for k in H_PRIME_LINK_NAMES])
        np.testing.assert_allclose(p-p[0], expected-expected[0], atol=2e-6)
        np.testing.assert_allclose(q, [robot.quaternion(k) for k in H_PRIME_LINK_NAMES], atol=2e-6)

    def test_bad_geometry(self):
        profile = json.loads(ROBOT.read_text())
        profile["tpose"]["pelvis"][1] = [0]*4
        with self.assertRaises(ValueError):
            RobotProfile(profile)

    def test_soma_link_rotations(self):
        # Synthetic centimetre BVH, left shoulder rotated around the arm axis.
        positions, _ = rest()
        hierarchy, frame = ["HIERARCHY"], []
        def joint(name, parent):
            offset = positions[name] - (positions[parent] if parent else 0)
            xyz = " ".join(str(v) for v in 100 * offset[[1,2,0]])
            hierarchy.extend([("JOINT " if parent else "ROOT ") + name, "{", "OFFSET "+xyz,
                              "CHANNELS 3 Xrotation Yrotation Zrotation"])
            frame.append("20 0 0" if name == "LeftArm" else "0 0 0")
            for child, ancestor in H_PRIME_PARENTS.items():
                if ancestor == name:
                    joint(child, name)
            hierarchy.append("}")
        joint("Hips", "")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.bvh"
            path.write_text("\n".join(hierarchy+["MOTION","Frames: 1","Frame Time: 0.02"," ".join(frame)]))
            robot = RobotProfile.load(ROBOT)
            cfg = calibrate_soma(path, robot)
            p, q, _ = read_zero_frame(path, "Maya")
            xyz, rotations = HumanToHPrimeMapper(cfg).map_global_pose(p, q)
            np.testing.assert_allclose(rotations, [robot.quaternion(k) for k in H_PRIME_LINK_NAMES], atol=2e-6)
            target = np.stack([robot.position(k) for k in H_PRIME_LINK_NAMES])
            np.testing.assert_allclose(xyz-xyz[0], target-target[0], atol=2e-6)

    def test_pns_height(self):
        from calibration.constants import BVH_JOINT_NAMES
        from calibration.sparse_human_calibration import (
            _PNS_CANONICAL_OFFSET_DIRECTIONS, profile_from_axis_samples, generate_v6_scaler_config,
        )
        offsets = np.ones((59, 3))
        offsets[0] = [0, 100, 0]
        for i, name in enumerate(BVH_JOINT_NAMES):
            if name in _PNS_CANONICAL_OFFSET_DIRECTIONS:
                axis = np.array(_PNS_CANONICAL_OFFSET_DIRECTIONS[name])
                offsets[i] = axis / np.linalg.norm(axis) * 20
        profile = profile_from_axis_samples(np.repeat(offsets[None], 8, axis=0), joint_names=BVH_JOINT_NAMES)
        robot = RobotProfile.load(ROBOT)
        cfg = generate_v6_scaler_config(profile, robot=robot)
        height = cfg["source_skeleton"]["root_to_foot_height_m"] + .078
        self.assertAlmostEqual(cfg["root_scale"], robot.position("Hips")[2] / height)
