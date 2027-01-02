# Testing Guide

Map of the test suite for agents working in `myo_sim`.

## Test Categories

| File | What it tests | When to run |
|---|---|---|
| `test_physics_fatigue.py` | Exact 3CC-r steps and NumPy/torch parity, including zero-column state for empty muscle selections | After fatigue changes; install the `torch` extra to run both backends |
| `test_keyframe_import.py` | Imported keyframes compile and reset activation, controls and mocap state exactly like native MJCF, including omitted-field defaults | After `build.utils.add_keyframes` changes |
| `test_torch_fatigue_reset_ownership.py` | Reset vectors viewing live compartments, selected rows, subsequent steps and preserved input gradients | After Torch fatigue reset changes; requires optional Torch, with CUDA cases skipped without a device |
| `test_torch_fatigue_restore.py` | Failed Torch checkpoint loads preserve live compartments and the next fatigue step; valid broadcasting and buffer references are retained | After Torch fatigue restore changes; requires the optional `torch` extra, with CUDA cases skipped without a device |
| `test_spec_edit.py` | `delete_joint`, `delete_tendon` and `immobilize_subtree` remove exactly the dependent tendons, equalities, actuators and sensors, keep unrelated elements and leave the spec compilable, including on a composed arm hand | After `build/spec_edit.py` changes |
| `test_sims.py` | Static XML models load without error via `mujoco.MjModel.from_xml_path` | Always before PR |
| `test_build_registry.py` | `BuildStrategy` enum fields, `MODEL_REGISTRY` completeness | After `compose.py` changes |
| `test_xml_inertia_precision.py` | Edited planar inertias roundtrip without balancing; native frames and body order are retained | After serializer changes |
| `test_contact_paths.py` | Contacts are centralized in `contacts/`, not embedded in `assets/` | After XML or `compose.py` changes |
| `test_sensor_includes.py` | `add_sensors` imports the supported sensor tags as native MJCF does and rejects any other tag without adding a sensor | After `build/utils.py` sensor changes |
| `test_wrap_side_sites.py` | `TMAJ`, `LAT2` and `SUP` keep their MuJoCo 3 lengths on every supported MuJoCo | After arm wrap changes or a MuJoCo update |
| `test_mirror_symmetry.py` | Body positions and joint axes are bilateral reflections across the sagittal plane | After arm chain or mirror rule changes |
| `test_chest_ownership.py` | `chest_r` in torso chain, not arm chain; no `chest_l` in bilateral models; `chest_r` stays massless and `myofullbody` totals ~84.3 kg | After chain XML changes |
| `test_markersets.py` | Every marker-set overlay in `models/markersets/` is valid MJCF with confidence classes, builds on `myofullbody` and is left/right symmetric; missing bodies raise or are skipped | After marker-set, site or chain changes |
| `test_markerset_ik.py` | Inverse kinematics with native primitives (mocap targets plus `connect` equalities on the marker sites) recovers a known whole-body pose from each marker set: marker RMS below 3 mm, observed main joints within 2 degrees | After marker-set, joint or coupling changes |
| `test_physics_muscle_strength.py` | Active/passive force scaling, selected-muscle scaling, automatic force resolution, spec equivalence, coupled MVC torque probes and bounded strength calibration | After strength-transform or MVC-calibration changes |
| `test_physics_body_mass.py` | Selected mass modes, mass-centre shift, native refreshed constants, automatic-force preservation and input ownership | After mass-transform changes |
| `test_physics_activation_dynamics.py` | `mjDYN_MUSCLE` rise/relaxation time-constant scaling, spec equivalence, ODE trajectory response and input validation | After activation-dynamics changes |
| `test_physics_joint_mechanics.py` | Independent 1-DOF joint damping/stiffness/ROM copy transforms, `mjEQ_JOINT` exclusion, automatic-force preservation and input ownership | After joint-mechanics changes |
| `test_fragment_registry.py` | FragmentRegistry legacy entries and all composed `myo_sim.load()` names build and forward | After `__init__.py` changes |
| `test_passive_torso_build.py` | Passive torso scaffold builds without error | After torso XML or compose changes |
| `test_legs_abdomen_build.py` | `myolegs_abdomen` model builds without error | After legs or abdomen changes |
| `test_leg_muscle_symmetry.py` | In `myolegs` and `myolegs26`, leg muscle moment arms are symmetric between left and right, and equal hip angles give mirrored legs | After `myolegs` or `myolegs26` XML changes |
| `test_torso_muscle_symmetry.py` | Torso muscle moment arms are symmetric between left and right | After `myotorso` XML changes |
| `test_scaling.py` | `scale_spec` rules on synthetic specs, `myolegs` and `myofullbody`: exact similarity, per-axis factors, refusals, couplings, ties, keyframes, OpenSim files, point fits, refit, checks | After `scaling*.py` or `opensim_scales.py` changes, and after adding bodies, joints or tendon types |
| `test_scaling_ball.py`, `test_scaling_fixed_muscle.py`, `test_scaling_refit.py`, `test_scaling_validation.py` | Ball-joint moment arms, muscles on fixed tendons, the wrap paths the refit compares, and inputs the checks refuse | After `scaling*.py` changes |
| `test_scale_groups.py` | `default_scale_groups` and `inherited_scales` on a synthetic tree, `myolegs` and `myofullbody` | After changes to the groups or to body-tree inheritance in `scaling.py` |
| `test_opensim_comparison.py` | `scale_spec` on `myolegs` against stored OpenSim `ModelScaler` results on Rajagopal2016 (no OpenSim needed), with mutation checks of the bounds | After scaling or leg geometry changes; regenerate the reference with `scripts/validate_opensim_scaling.py` only if OpenSim's side changes |
| `test_opensim_pose_comparison.py` | The same over a pose grid: moment arms, fibre length, tendon force and torque of six leg muscles, joint centres and sole points against a stored OpenSim half, with mutation checks of the bounds and a self-regression of the myo_sim half; per-body mass and inertia ratios against OpenSim, the affine inertia rule, and the root and torso axis mapping | After scaling or leg geometry changes; run `scripts/validate_opensim_scaling.py --refresh-myo-sim` after a deliberate change on the myo_sim side |
| `test_model_stability.py` | Every composed model steps without going non-finite; `myofullbody` survives random-activation rollouts (3 seeds) from qpos0 and from a stored state where BIClong grazed its former elbow wrap | After XML, tendon or wrap changes |
| `test_muscle_operating_range.py` | Every muscle actuator across composed models has valid lengthrange/gain parameters, active contractile force inside `[lmin, lmax]` at its reference pose and across ROM, and non-zero moment-arm coupling | After muscle, tendon, wrap or joint-range changes |
| `test_tendon_path_continuity.py` | No arm tendon length jumps by more than 1 mm per 1e-3 rad over the elbow range plus 0.13 rad past each limit, for 9 forearm rotations | After arm tendon, wrap or sidesite changes |
| `test_warp_parity.py` | Every tendon length in `myohands` and `myoarms` matches between CPU MuJoCo and mujoco-warp over random postures (to 1e-5 m) | After tendon or wrap changes; skipped without mujoco-warp or a CUDA device, and an expected failure on mujoco-warp < 3.16 for tendons with a sidesite inside their wrap geom |
| `test_warp_version_warning.py` | `load_spec()` warns once when mujoco-warp < 3.16 is installed and the model has arm or hand tendons; silent otherwise |
| `test_postures.py` | The posture keyframes: JSON matches its script, couplings hold, only the feet touch at t = 0, joint speeds over 50 ms, muscle lengths, attach and spec editing, with `qpos0` as negative control | After joint, coupling, contact or `compose.py` changes |
| `test_equivalence.py` | `myofullbody` joint and actuator counts match musclemimic reference spec | Manual only — needs musclemimic reference values |
| `test_bimanual_muscle_symmetry.py` | Bimanual arm muscle moment arms are symmetric | After arm XML changes; slow, so only CI runs it by default |

## Fast Gate (Run Before Every PR)

CI installs the locked development environment, then overrides MuJoCo with the
matrix's floor or newest supported release (`>=3.11,<4.3`). Its version report and
pytest commands use `uv run --no-sync` so uv does not restore the locked MuJoCo
version before the checks. Keep that flag on commands after the matrix override.

The `optional-backends` job runs the `test_physics_*` and `test_torch_*` files with
PyTorch (CPU) and JAX installed. The other jobs skip the tests that need them. No CI
job has a GPU, so the CUDA cases run only locally.

Run this before opening or updating a PR. It skips the manual-only `test_equivalence.py` and the slow bimanual symmetry test, which CI runs:

```bash
uv run pytest tests/ -x -n auto \
  --ignore=tests/test_equivalence.py \
  --ignore=tests/test_bimanual_muscle_symmetry.py
```

The `-x` flag stops on first failure. The `-n auto` flag runs in parallel across available CPUs.

To run a single test file:

```bash
uv run pytest tests/test_build_registry.py -v
```

## How to Add a Regression Test for a New Model

**New static XML entry point** (a standalone model loaded via `mujoco.MjModel.from_xml_path`): add its path (relative to `MODELS_DIR`) to the `model_paths` list in `tests/test_sims.py`.

**New composed model** (built via `build_spec()`): add an entry to the `expected` dict in `test_every_registered_model_has_build_strategy` in `tests/test_build_registry.py`. If the model is bilateral (has left and right arms), also add its name to the `@pytest.mark.parametrize` decorator in `tests/test_mirror_symmetry.py`.

**New muscle symmetry check**: use `discover_bilateral_suffix_pairs()` from `tests/muscle_symmetry_checks.py` to find left/right muscle pairs automatically. Do not hardcode pairs in the test — that will cause the test to silently miss new muscles.

## Analysis Scripts (Not Pytest)

These scripts produce diagnostic plots and are not collected by pytest. Run them manually when investigating muscle mechanics.

```bash
cd tests && uv run python debug_muscle_leg.py
cd tests && uv run python debug_muscle_torso.py
cd tests && uv run python debug_muscle_bimanual.py
```

Output goes to `tests/output/muscle_analysis/`. The scripts use helpers from `muscle_analysis_utils.py`:

- `compute_moment_arm_curve` / `compute_force_length_curve` — sweep joint angles and record muscle properties.
- `parse_model_joint_equalities` / `apply_eq_constraints` — resolve MuJoCo joint equality constraints before computing forward kinematics.
- `plot_pair` — compare left/right muscle pairs visually.
