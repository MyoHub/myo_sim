import mujoco
import numpy as np
import pytest
from muscle_analysis_utils import parse_model_joint_equalities
from muscle_symmetry_checks import (
    MuscleSymmetryPair,
    compare_muscle_pair,
    discover_bilateral_suffix_pairs,
)

import myo_sim

# myolegs26 only: the via points vasti_l_vas_int_l-P4 and hamstrings_l_semimem_l-P2 are not mirrored.
UNMIRRORED_MUSCLES = {"hamstrings_r", "vasti_r"}


@pytest.fixture(scope="module", params=("myolegs", "myolegs26"))
def leg_model_context(request):
    model, data = myo_sim.load(request.param)
    eq_map = parse_model_joint_equalities(model)
    return model, data, eq_map


@pytest.fixture(scope="module")
def discovered_leg_pairs(leg_model_context):
    model, data, eq_map = leg_model_context
    pairs = discover_bilateral_suffix_pairs(
        model,
        data,
        eq_map,
        right_muscle_suffix="_r",
        left_muscle_suffix="_l",
        right_joint_suffix="_r",
        left_joint_suffix="_l",
        limit=None,
    )
    pairs = [pair for pair in pairs if pair.right_muscle not in UNMIRRORED_MUSCLES]
    assert pairs
    return pairs


def test_discovered_leg_muscle_pairs_have_symmetric_curves(leg_model_context, discovered_leg_pairs):
    model, data, eq_map = leg_model_context
    failures = []
    checked_pairs = []
    for pair in discovered_leg_pairs:
        checked_pairs.append(pair)
        summary = compare_muscle_pair(model, data, eq_map, pair)
        if not summary["ok"]:
            failures.append((pair.label, summary))

    assert checked_pairs
    assert not failures


def test_equal_hip_angles_mirror_the_legs(
    leg_model_context: tuple[mujoco.MjModel, mujoco.MjData, dict],
    discovered_leg_pairs: list[MuscleSymmetryPair],
) -> None:
    model, data, _ = leg_model_context
    muscles = {(pair.right_muscle, pair.left_muscle) for pair in discovered_leg_pairs}
    pelvis = data.body("pelvis")
    rng = np.random.default_rng(0)
    mujoco.mj_resetData(model, data)
    for _ in range(50):
        for joint in ("hip_flexion", "hip_adduction", "hip_rotation"):
            angle = rng.uniform(*model.joint(f"{joint}_r").range)
            data.joint(f"{joint}_r").qpos = data.joint(f"{joint}_l").qpos = angle
        mujoco.mj_forward(model, data)
        for body in ("femur", "tibia", "talus", "calcn", "toes"):
            right, left = ((data.body(f"{body}_{side}").xpos - pelvis.xpos) @ pelvis.xmat.reshape(3, 3) for side in "rl")
            np.testing.assert_allclose(left, right * [1, 1, -1], atol=1e-9, err_msg=body)
        for right, left in muscles:
            np.testing.assert_allclose(data.actuator(left).length, data.actuator(right).length, atol=1e-6, err_msg=left)
