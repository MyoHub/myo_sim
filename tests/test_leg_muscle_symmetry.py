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
    assert pairs
    return pairs


def _in_pelvis(data: mujoco.MjData, points: np.ndarray) -> np.ndarray:
    pelvis = data.body("pelvis")
    return (points - pelvis.xpos) @ pelvis.xmat.reshape(3, 3)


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
    rng = np.random.default_rng(0)
    mujoco.mj_resetData(model, data)
    for _ in range(50):
        for joint in ("hip_flexion", "hip_adduction", "hip_rotation"):
            angle = rng.uniform(*model.joint(f"{joint}_r").range)
            data.joint(f"{joint}_r").qpos = data.joint(f"{joint}_l").qpos = angle
        mujoco.mj_forward(model, data)
        for body in ("femur", "tibia", "talus", "calcn", "toes"):
            right, left = (_in_pelvis(data, data.body(f"{body}_{side}").xpos) for side in "rl")
            np.testing.assert_allclose(left, right * [1, 1, -1], atol=1e-9, err_msg=body)
        for right, left in muscles:
            np.testing.assert_allclose(data.actuator(left).length, data.actuator(right).length, atol=1e-6, err_msg=left)


def test_myolegs26_toes_and_touch_sites_are_mirrored() -> None:
    model, data = myo_sim.load("myolegs26")
    mujoco.mj_forward(model, data)

    def box_corners(name: str) -> np.ndarray:
        signs = np.stack(np.meshgrid(*[[-1, 1]] * 3), axis=-1).reshape(-1, 3)
        site = data.site(name)
        return _in_pelvis(data, site.xpos + signs * model.site(name).size @ site.xmat.reshape(3, 3).T)

    right, left = (_in_pelvis(data, data.body(f"toes_{side}").xipos) for side in "rl")
    np.testing.assert_allclose(left, right * [1, 1, -1], atol=1e-9)
    for site in ("foot_touch", "toes_touch"):
        mirrored = box_corners(f"r_{site}") * [1, 1, -1]
        distance = np.linalg.norm(box_corners(f"l_{site}")[:, None] - mirrored[None], axis=-1)
        assert distance.min(axis=1).max() < 1e-9, site
