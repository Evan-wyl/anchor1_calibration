"""Run with PYTHONPATH=soma_scaler and Warp installed."""
import tempfile
import unittest
import numpy as np

from test_calibration import PICO, ROBOT, rest
from calibrate import calibrate_pico, warp_config, RobotProfile
from calibration.sparse_human import H_PRIME_LINK_NAMES, HumanToHPrimeMapper
from calibration.sparse_human_calibration import H_PRIME_PARENTS, write_scaler_config


class WarpTest(unittest.TestCase):
    def test_warp_against_numpy(self):
        try:
            import warp as wp
        except ImportError:
            self.skipTest("Optional Warp dependency is missing")
        import sys
        from calibrate import ROOT
        sys.path.insert(0, str(ROOT / "soma_scaler"))
        self.addCleanup(sys.path.remove, str(ROOT / "soma_scaler"))
        from soma_retargeter.animation.skeleton import Skeleton
        from soma_retargeter.animation.animation_buffer import AnimationBuffer
        from soma_retargeter.robotics.human_to_robot_scaler import HumanToRobotScaler

        wp.init()
        names = list(H_PRIME_LINK_NAMES)
        parents = [names.index(H_PRIME_PARENTS[n]) if H_PRIME_PARENTS[n] else -1 for n in names]
        p, q = rest()
        frames = []
        cfg = warp_config(calibrate_pico(PICO, RobotProfile.load(ROBOT)))
        mapper = HumanToHPrimeMapper(cfg)
        expected = []
        for dz in (0, 0.12):
            poses = dict(p, LeftFoot=p["LeftFoot"] + [0,0,dz])
            from calibration.sparse_human import _quat_inverse_xyzw, _quat_rotate_xyzw
            local = [np.r_[poses["Hips"], q["Hips"]]]
            for name in names[1:]:
                parent = H_PRIME_PARENTS[name]
                delta = _quat_rotate_xyzw(_quat_inverse_xyzw(q[parent]), poses[name]-poses[parent])
                local.append(np.r_[delta, 0., 0., 0., 1.])
            frames.append(local)
            expected.append(np.column_stack(mapper.map_global_pose(poses, q)))
        frames = np.asarray(frames, dtype=np.float32)
        with wp.ScopedDevice("cpu"), tempfile.TemporaryDirectory() as folder:
            skel = Skeleton(len(names), names, parents, frames[0])
            clip = AnimationBuffer(skel, 2, 50., frames)
            path = write_scaler_config(cfg, folder+"/scaler.json")
            scaler = HumanToRobotScaler(skel, 1.70, path)
            self.assertEqual(scaler.effector_names(), names)
            actual = scaler.compute_effectors_from_buffer(clip, True)
            np.testing.assert_allclose(actual, expected, atol=2e-6)
