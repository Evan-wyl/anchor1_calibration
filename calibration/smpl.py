"""SMPL rest calibration and offline motion adapters for Anchor v6."""
from hashlib import sha256
from typing import NamedTuple

import numpy as np

from .constants import SMPL_PARENT_INDICES
from .pico_body import PICO_TO_SOMA, PICO_SKIPPED_SOURCE_CHAIN
from .sparse_human import H_PRIME_LINK_NAMES, HumanToHPrimeMapper
from .sparse_human_calibration import _generate_v6_scaler_from_soma_rest

# SMPL and SMPL-X share the pelvis through the wrists (0..21).
LINKS = [PICO_TO_SOMA[name] for name in H_PRIME_LINK_NAMES]
Y_TO_Z = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])


def load_rest(path):
    with np.load(path, allow_pickle=False) as data:
        joints = np.asarray(data["rest_joints_m"], dtype=float)
        if not np.array_equal(data["parent_indices"], SMPL_PARENT_INDICES):
            raise ValueError("Expected the SMPL 24-joint parent order")
    if joints.shape != (24, 3) or not np.isfinite(joints).all():
        raise ValueError("Expected 24 finite XYZ rest joints in meters")
    return joints


def signature(rest):
    return sha256(np.asarray(rest, dtype="<f8").tobytes()).hexdigest()


def calibrate_smpl(rest, robot):
    # Canonical facing, left, up (+Z,+X,+Y) become (+X,+Y,+Z).
    xyz = (rest - rest[0])[:, [2, 0, 1]]
    xyz[:, 2] -= xyz[[7, 8, 10, 11], 2].min()
    indices = dict(PICO_TO_SOMA, LeftToeBase=10, RightToeBase=11)
    q = np.full(4, 0.5)
    return _generate_v6_scaler_from_soma_rest(
        {name: xyz[i] for name, i in indices.items()}, dict.fromkeys(indices, q),
        robot=robot, rest_root_quaternion_xyzw=q,
        skipped_source_chain=lambda name, parent: list(PICO_SKIPPED_SOURCE_CHAIN.get(name, ())),
        source_skeleton_metadata={"schema": "smpl_24_v1", "rest_sha256": signature(rest)},
        source_label="SMPL",
        root_ground_joint_names=("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"),
    )


class Motion(NamedTuple):
    pose: np.ndarray
    trans: np.ndarray
    fps: float
    model: str
    stored: np.ndarray | None
    format: str


def read_motion(path):
    """Return local axis angles, translation, frame rate, model and optional joints."""
    if path.suffix.lower() == ".pkl":
        import joblib
        data = joblib.load(path)  # Trusted SONIC clips only.
        return Motion(data["pose_aa"], data["transl"], data["fps"], "smpl", data.get("smpl_joints"), "sonic")
    if path.suffix.lower() != ".npz":
        raise ValueError("Expected a SONIC .pkl or AMASS .npz")
    with np.load(path, allow_pickle=False) as data:
        if "root_orient" in data and "pose_body" in data:
            if data["root_orient"].shape != (len(data["pose_body"]), 3) or data["pose_body"].shape[1:] != (63,):
                raise ValueError("Expected T x 3 root_orient and T x 63 pose_body")
            pose = np.concatenate([data["root_orient"], data["pose_body"]], axis=1)
        else:
            pose = data["poses"]
        rate = "mocap_frame_rate" if "mocap_frame_rate" in data else "mocap_framerate"
        model = {66: "smplx", 72: "smpl", 156: "smplh", 165: "smplx"}.get(pose.shape[-1])
        if model is None:
            raise ValueError("Unsupported AMASS pose layout")
        return Motion(pose, data["trans"], data[rate], model, None, "amass")


def world_pose(motion, rest, mode):
    from scipy.spatial.transform import Rotation

    pose, trans, rate, _, stored, _ = motion
    trans = np.asarray(trans, dtype=float)
    pose = np.asarray(pose, dtype=float)
    if trans.ndim != 2 or trans.shape[1] != 3 or not len(trans):
        raise ValueError("Expected a nonempty T x 3 translation")
    n = len(trans)
    if pose.ndim == 3 and pose.shape[-1] == 3:
        pose = pose.reshape(len(pose), -1)
    if pose.ndim != 2 or len(pose) != n or pose.shape[1] < 66 or pose.shape[1] % 3:
        raise ValueError("Expected at least 22 local rotation vectors per frame")
    if not np.isfinite(pose).all() or not np.isfinite(trans).all() or not np.isfinite(float(rate)) or float(rate) <= 0:
        raise ValueError("Expected finite motion data and a positive frame rate")
    if mode == "auto":
        mode = "stored" if stored is not None else "fk"
    if mode not in ("fk", "stored") or (mode == "stored" and stored is None):
        raise ValueError("Stored mode requires SONIC smpl_joints. Use fk for pose-only clips")

    rotations = Rotation.from_rotvec(pose[:, :66].reshape(-1, 3)).as_matrix().reshape(n, 22, 3, 3)
    # SONIC translates the native rest pelvis in Y-up. AMASS is already Z-up.
    basis = Y_TO_Z if motion.format == "sonic" else np.eye(3)
    rotations[:, 0] = basis @ rotations[:, 0]
    if mode == "stored":
        joints = np.asarray(stored, dtype=float)
        if (joints.ndim != 3 or len(joints) != n or joints.shape[1] < 22
                or joints.shape[2] != 3 or not np.isfinite(joints).all()):
            raise ValueError("Expected finite T x J x 3 smpl_joints with J >= 22")
        if not np.allclose(joints[:, 0], rest[0], atol=1e-4):
            raise ValueError("Expected SONIC joints centered on the untranslated rest pelvis")
        # Relative vectors in smpl_filtered have already been rotated to Z-up.
        points = joints[:, :22] - joints[:, :1]
        points += ((trans + joints[:, 0]) @ basis.T)[:, None]
    else:
        points = np.empty((n, 22, 3))
        points[:, 0] = (trans + rest[0]) @ basis.T
    samples = np.linspace(0, n - 1, min(n, 8), dtype=int)
    for i, parent in enumerate(SMPL_PARENT_INDICES[1:22], 1):
        if mode == "fk":
            points[:, i] = points[:, parent] + rotations[:, parent] @ (rest[i] - rest[parent])
        else:
            measured = points[samples, i] - points[samples, parent]
            expected = rotations[samples, parent] @ (rest[i] - rest[parent])
            if not np.allclose(measured, expected, atol=1e-3):
                raise ValueError("Stored positions disagree with the rest skeleton or pose. Use fk")
        rotations[:, i] = rotations[:, parent] @ rotations[:, i]
    quat = Rotation.from_matrix(rotations[:, LINKS].reshape(-1, 3, 3)).as_quat()
    return points[:, LINKS], quat.reshape(n, len(LINKS), 4), mode


def convert(motion, rest, config, mode="auto"):
    if config["source_skeleton"].get("rest_sha256") != signature(rest):
        raise ValueError("Regenerate the scaler with --smpl using the same rest skeleton")
    pos, quat, used = world_pose(motion, rest, mode)
    names = list(H_PRIME_LINK_NAMES)
    xyz, xyzw = HumanToHPrimeMapper(config).map_global_pose(
        dict(zip(names, pos.transpose(1, 0, 2))), dict(zip(names, quat.transpose(1, 0, 2)))
    )
    # Keep adjacent quaternion representatives in the same hemisphere.
    dots = np.sum(xyzw[1:] * xyzw[:-1], axis=-1)
    xyzw[1:] *= np.cumprod(np.where(dots < 0, -1, 1), axis=0)[..., None]
    result = dict(fps=float(motion.fps), global_translation=xyz, global_rotation=xyzw,
                  body_names=names, robot_type=config["robot_type"],
                  source_type=motion.model, scale_mode=config["scale_mode"])
    return result, (pos, quat), used
