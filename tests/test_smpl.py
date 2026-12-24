from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from calibrate import ROOT, RobotProfile
from calibration.smpl import Motion, calibrate_smpl, convert, read_motion, world_pose
from calibration.sparse_human import H_PRIME_LINK_NAMES, HumanToHPrimeMapper
from calibration.constants import SMPL_PARENT_INDICES


@unittest.skipUnless(find_spec("scipy"), "Install requirements-motion.txt")
class MotionTest(unittest.TestCase):
    def setUp(self):
        # Use the rounded public fixture, so tests require no downloaded data.
        offsets = json.loads((ROOT / "examples/pico_smpl_fk.json").read_text())["source_skeleton"]
        self.rest = np.zeros((24, 3))
        for i, delta in enumerate(offsets["nonroot_local_offsets_m"], 1):
            self.rest[i] = self.rest[SMPL_PARENT_INDICES[i]] + delta
        self.robot = RobotProfile.load(ROOT / "robots/unitree_g1.json")
        self.cfg = calibrate_smpl(self.rest, self.robot)

    def test_amass_tpose(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "clip.npz"
            height = -self.rest[[7, 8, 10, 11], 1].min()
            np.savez(path, root_orient=np.full((1, 3), 2*np.pi/(3*np.sqrt(3))),
                     pose_body=np.zeros((1, 63)), trans=[[0, 0, height]], mocap_frame_rate=120)
            motion = read_motion(path)
        out, _, mode = convert(motion, self.rest, self.cfg)
        self.assertEqual((mode, out["fps"]), ("fk", 120))
        self.assertEqual(out["global_translation"].shape, (1, 14, 3))
        self.assertEqual(out["global_rotation"].shape, (1, 14, 4))
        for i, name in enumerate(H_PRIME_LINK_NAMES):
            np.testing.assert_allclose(out["global_translation"][0, i], self.robot.position(name), atol=2e-6)
            self.assertAlmostEqual(abs(out["global_rotation"][0, i] @ self.robot.quaternion(name)), 1, places=6)
        with self.assertRaises(ValueError):
            convert(motion, self.rest, self.cfg, "stored")
        with self.assertRaises(ValueError):
            convert(motion, self.rest + .01, self.cfg)

    def test_sonic_paths_and_batch(self):
        pose = np.zeros((3, 72))
        trans = np.array([[0, 1, 2], [0, 2, 3], [1, 2, 4]])
        joints = np.tile(self.rest[:, [0, 2, 1]], (3, 1, 1))
        joints[:, :, 1] *= -1
        motion = Motion(pose, trans, 50, "smpl", joints, "sonic")
        out, (pos, quat), mode = convert(motion, self.rest, self.cfg)
        self.assertEqual(mode, "stored")
        np.testing.assert_allclose(pos[0, 0], [0, -2, 1])
        fk, _, _ = convert(motion, self.rest, self.cfg, "fk")
        np.testing.assert_allclose(out["global_translation"], fk["global_translation"], atol=1e-6)
        pose[:, 48] = [0, .6, -.9]
        fk, (pos, quat), _ = convert(motion, self.rest, self.cfg, "fk")
        mapper = HumanToHPrimeMapper(self.cfg)
        for i in range(3):
            p, q = mapper.map_global_pose(dict(zip(H_PRIME_LINK_NAMES, pos[i])),
                                          dict(zip(H_PRIME_LINK_NAMES, quat[i])))
            np.testing.assert_allclose(p, fk["global_translation"][i], atol=1e-6)
            np.testing.assert_allclose(abs((q * fk["global_rotation"][i]).sum(-1)), 1, atol=1e-6)
        pose[1, 49] = 1
        with self.assertRaises(ValueError):
            world_pose(motion, self.rest, "stored")
