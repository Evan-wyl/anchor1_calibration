# anchor1_calibration

Generate an Anchor v6 motion scaling configuration from a human rest skeleton and a robot T-pose. The default example maps a PICO SMPL-FK skeleton to the Unitree G1.

The output JSON describes how to transform human poses into 14 robot target poses (H′). A downstream inverse kinematics (IK) solver or control policy converts these targets into robot joint angles.

## Attribution and changes

The calibration algorithm and G1 example are adapted from **[Archon Robotics / Anchor 1](https://github.com/ArchonRobotics/anchor)** at [commit 3295445](https://github.com/ArchonRobotics/anchor/tree/329544575d65952e9825adc61dbc24b330531ed2). We thank the original authors. Please retain the applicable copyright and license notices when reusing or redistributing this work.

- [calibration/](calibration/) contains the calibration, mapping, PICO skeleton, and constants modules copied from Anchor’s [deploy/utils/teleop](https://github.com/ArchonRobotics/anchor/tree/329544575d65952e9825adc61dbc24b330531ed2/deploy/utils/teleop). We adjusted imports, removed dependencies on communication and device runtimes, and moved robot geometry into separate profiles. The G1 body names and reference poses come from the original `H_PRIME_TO_G1_LINK` and `G1_TPOSE`. The new SOMA BVH reader supports a separate rest rotation for each joint.
- [examples/pico_smpl_fk.json](examples/pico_smpl_fk.json) is a copy of Anchor’s configuration of the same name. Calibration reads only its `source_skeleton` field. See [LICENSE-Anchor](LICENSE-Anchor) and [NOTICE-Anchor](NOTICE-Anchor) for the upstream code and configuration. The repository’s own license remains in [LICENSE](LICENSE).
- [soma_scaler/](soma_scaler/) is an unmodified copy of Anchor’s entire [external_dependencies/soma_scaler](https://github.com/ArchonRobotics/anchor/tree/329544575d65952e9825adc61dbc24b330531ed2/external_dependencies/soma_scaler) directory. It contains the scaler subset of [NVIDIA SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter). See the [source revision and file hashes](soma_scaler/SOURCE.json) and [license](soma_scaler/LICENSE).

## Run the G1 example

Run the following commands from the repository root with Python 3.10 or later. Offline calibration requires only NumPy.

```bash
python3 -m pip install -r requirements.txt
python3 calibrate.py --robot robots/unitree_g1.json --pico examples/pico_smpl_fk.json --output outputs/pico_to_unitree_g1.json
```

Expect `root_scale ≈ 0.8478164`. Compare your result with the [example output](examples/pico_to_unitree_g1.json). Rounding in the saved skeleton parameters can cause small differences from the configuration generated during the original PICO capture.

Choose the output format to match the downstream mapper.

- `--format warp` (default) adds identity transforms for `LeftToe` and `RightToe` to `joint_offsets`. The bundled Warp constructor reads both keys. The output still contains 14 target poses.
- `--format anchor` exports the original 14-point configuration without the extra toe entries.

Both formats support offline calibration. Use the upstream Anchor tools for live operator capture.

## Choose a human skeleton

Select one input per run. Joint names, bone lengths, local axes, and the world coordinate transform must match the motion data you plan to process.

- `--pico` reads a saved PICO skeleton. The lowest point among the feet and toes defines the ground reference for pelvis height.
- `--pns` reads a 59-joint Axis/PNS BVH hierarchy and uses Anchor’s ground reference of 78 mm below the lower foot joint.
- `--soma` reads a BVH file with SOMA joint names and **a T-pose in the first frame**. Use standard line-oriented BVH with positions in centimeters and angles in degrees. The reader applies rotations in the order declared by `CHANNELS`. The lowest foot or available `ToeBase` joint defines the ground plane. For each body, the calibration computes the rotation offset by multiplying the inverse of the human joint’s global rest rotation by the corresponding robot body rotation.

The SOMA reader checks whether both arms extend sideways. Verify the rest pose as well. A walking frame or a zero frame with bent elbows is unsuitable for calibration.

Supply your own BVH files for these examples.

```bash
python3 calibrate.py --soma data/soma_tpose.bvh --facing Maya --output outputs/soma_to_unitree_g1.json
python3 calibrate.py --pns data/axis.bvh --facing Maya --output outputs/pns_to_unitree_g1.json
```

`--facing Maya` maps source coordinates `(X, Y, Z)` to `(Z, X, Y)`. `--facing Mujoco` maps them to `(X, -Z, Y)`. The scaler expects +X forward, +Y left, and +Z up. Use `human_height=1.70` and `scale_animation=True` to apply the calibrated scales without an additional height multiplier.

## Add another robot

### Use a static T-pose

1. Copy [robots/unitree_g1.json](robots/unitree_g1.json). Keep Anchor’s 14-point human skeleton topology.
2. Set `robot_type`, `body_mapping`, and `tpose` for the new robot. Remove the G1-specific `anchor_source` field.
3. Store each body pose as `[[x,y,z],[qx,qy,qz,qw]]`. Use meters and the world axes described above. Set the support plane to Z = 0, keep the pelvis above it, and extend both arms horizontally.
4. For fixed shoulder anchors, keep the corresponding arm names in `fixed_anchor_joints`. The source skeleton must also have a clavicle chain that the mapping skips. Set the list to `[]` to use segment scaling at both shoulders.

### Extract the T-pose from MuJoCo MJCF

Start with the [G1 joint pose example](examples/g1_mjcf_spec.json). Specify the 14 body names, joint positions, shoulder anchor settings, and floor height. Unspecified joints and the floating base retain the model’s `qpos0` values. Use radians for hinge joints and meters for slide joints. Supply the complete model and its mesh assets.

```bash
python3 -m pip install mujoco
python3 export_robot.py --model models/g1_29dof_rev_1_0.xml --spec examples/g1_mjcf_spec.json --output robots/g1_fk.json
python3 calibrate.py --robot robots/g1_fk.json --pico examples/pico_smpl_fk.json --output outputs/pico_to_g1_fk.json
```

Robots with different skeleton topologies, missing end effectors, or unusual shoulder mechanisms may require changes to the mapping algorithm. This tool does not generate IK weights, joint limits, or control policies.

## Run regression tests

```bash
python3 -m unittest discover -s tests -v
```

The tests cover G1 reference parameters, changes to robot dimensions and body names, rest coordinate frames, PNS height calibration, and invalid inputs.

To include the Warp comparison, run the following commands in a Python 3.12 environment. The test runs on the CPU and requires no GPU.

```bash
python3 -m pip install -r soma_scaler/requirements.txt
PYTHONPATH=soma_scaler python3 -B -m unittest discover -s tests -v
```
