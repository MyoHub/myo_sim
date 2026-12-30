# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Selected mass transforms match native recompilation and retain muscle force."""

import mujoco
import numpy as np
import pytest

from myo_sim.physics.body_mass import scale_body_mass, shift_body_com
from myo_sim.physics.joint_mechanics import scale_joint_mechanics


def _model(arm_mass: float = 3.0, *, statistic: str = "") -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(f"""<mujoco><compiler angle="radian"/>
      {statistic}
      <worldbody><body name="torso"><geom size=".1" mass="20"/>
        <body name="arm"><joint name="elbow" axis="0 1 0" range="0 3"/>
          <geom type="capsule" size=".04" fromto="0 0 0 1 0 0" mass="{arm_mass}"/>
          <body name="child" pos="1 0 0"><joint name="dependent" range="0 6"/>
            <geom size=".05" mass="1"/></body></body></body>
        <body name="object"><geom size=".1" mass="2"/></body>
        <body name="attachment"/>
      </worldbody><equality><joint joint1="dependent" joint2="elbow" polycoef="0 2 0 0 0"/></equality>
      <actuator><muscle name="automatic" joint="elbow" gear="-1" lengthrange="-3 0" force="-1"/>
        <muscle name="explicit" joint="elbow" lengthrange="0 3" force="80"/>
        <motor name="motor" joint="elbow" gear="3"/></actuator></mujoco>""")


def _data(model: mujoco.MjModel, activation: float) -> mujoco.MjData:
    data = mujoco.MjData(model)
    data.qpos[:] = [0.1, 0.2]
    data.act[:] = activation
    data.ctrl[:] = activation
    mujoco.mj_forward(model, data)
    return data


def test_partial_mass_modes_are_distinct_and_preserve_automatic_strength() -> None:
    original = _model()
    ratio = scale_body_mass(original, participant_mass=90, reference_mass=60, bodies=["arm"])
    represented = scale_body_mass(original, represented_mass=6, bodies=["arm"])
    assert ratio is not original
    assert ratio.body("arm").mass[0] == pytest.approx(4.5)
    assert represented.body("arm").mass[0] == pytest.approx(6)
    for scaled in (ratio, represented):
        for name in ("torso", "child", "object", "attachment"):
            np.testing.assert_array_equal(scaled.body(name).mass, original.body(name).mass)
            np.testing.assert_array_equal(scaled.body(name).inertia, original.body(name).inertia)
        for activation in (0.0, 0.4, 1.0):
            np.testing.assert_allclose(
                _data(scaled, activation).actuator_force, _data(original, activation).actuator_force, rtol=1e-12
            )
        assert scaled.actuator_gainprm[0, 2] > 0
        assert scaled.actuator_biasprm[0, 2] > 0
        for field in ("body_ipos", "body_iquat", "body_pos", "geom_size", "actuator_forcerange"):
            np.testing.assert_array_equal(getattr(scaled, field), getattr(original, field))
        np.testing.assert_array_equal(scaled.actuator_gainprm[-1], original.actuator_gainprm[-1])
        np.testing.assert_array_equal(scaled.actuator_biasprm[-1], original.actuator_biasprm[-1])


def test_refreshed_constants_match_native_recompilation_with_joint_coupling() -> None:
    original = _model()
    before = {
        name: getattr(original, name).copy()
        for name in ("body_mass", "body_inertia", "body_subtreemass", "actuator_acc0", "actuator_gainprm", "actuator_biasprm")
    }
    scaled = scale_body_mass(original, represented_mass=6, bodies=["arm"])
    native = _model(arm_mass=6)
    for field in ("body_mass", "body_inertia", "body_subtreemass", "body_invweight0", "actuator_acc0"):
        np.testing.assert_allclose(getattr(scaled, field), getattr(native, field), rtol=1e-12, atol=1e-12)
    scaled_data = _data(scaled, 0.4)
    native_data = _data(native, 0.4)
    scaled_m = scaled_data.M if hasattr(scaled_data, "M") else scaled_data.qM
    native_m = native_data.M if hasattr(native_data, "M") else native_data.qM
    np.testing.assert_allclose(scaled_m, native_m, rtol=1e-12)
    assert scaled.stat.meanmass == pytest.approx(native.stat.meanmass)
    if hasattr(native.stat, "meaninertia"):
        assert scaled.stat.meaninertia == pytest.approx(native.stat.meaninertia)
    explicit_stat = mujoco.MjModel.from_xml_string(
        '<mujoco><statistic meanmass="99"/><worldbody><body name="a"><geom size=".1" mass="1"/></body></worldbody></mujoco>'
    )
    assert scale_body_mass(explicit_stat, represented_mass=2).stat.meanmass == pytest.approx(99)
    assert scaled.body_subtreemass[scaled.body("torso").id] == pytest.approx(27)
    assert scaled.body_subtreemass[scaled.body("arm").id] == pytest.approx(7)
    assert not np.array_equal(scaled.actuator_acc0, original.actuator_acc0)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(original, name), value)


def test_default_selection_includes_fixed_bodies_and_empty_muscle_models() -> None:
    original = _model()
    scaled = scale_body_mass(original, represented_mass=52)
    np.testing.assert_allclose(scaled.body_mass, 2 * original.body_mass, rtol=1e-12)
    np.testing.assert_allclose(scaled.body_inertia, 2 * original.body_inertia, rtol=1e-12)
    no_muscle = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="a"><geom size=".1" mass="1"/></body></worldbody></mujoco>'
    )
    assert scale_body_mass(no_muscle, represented_mass=2).body("a").mass[0] == pytest.approx(2)


@pytest.mark.parametrize("statistic", ["", '<statistic meanmass="7" meaninertia="2" meansize="3" extent="5" center="1 2 3"/>'])
def test_mass_scaling_preserves_statistics_like_native_recompilation(statistic: str) -> None:
    original = _model(statistic=statistic)
    scaled = scale_body_mass(original, represented_mass=6, bodies=["arm"])
    native = _model(arm_mass=6, statistic=statistic)
    for field in ("meanmass", "meaninertia", "meansize", "extent", "center"):
        if hasattr(native.stat, field):
            np.testing.assert_allclose(getattr(scaled.stat, field), getattr(native.stat, field), rtol=1e-12)


@pytest.mark.parametrize("transform", ["mass", "mechanics"])
def test_model_transforms_preserve_runtime_connect_anchors(transform: str) -> None:
    original = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="link"><joint name="hinge" damping=".1"/>'
        '<geom size=".1" mass="1"/></body><body name="target" pos="1 0 0"/></worldbody>'
        '<equality><connect body1="link" body2="target" anchor=".2 0 0"/></equality></mujoco>'
    )
    # A grasp may change either local anchor after compilation.
    original.eq_data[0, 3:6] = [-0.7, 0.1, 0.0]
    before = original.eq_data.copy()
    scaled = (
        scale_body_mass(original, represented_mass=2, bodies=["link"])
        if transform == "mass"
        else scale_joint_mechanics(original, damping=2)
    )
    np.testing.assert_array_equal(original.eq_data, before)
    np.testing.assert_array_equal(scaled.eq_data, before)
    errors = []
    for model in (original, scaled):
        data = mujoco.MjData(model)
        data.qpos[:] = 0.25
        mujoco.mj_forward(model, data)
        errors.append(data.efc_pos.copy())
    assert np.linalg.norm(errors[0]) > 0.1
    np.testing.assert_array_equal(errors[1], errors[0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"represented_mass": 6, "participant_mass": 90, "reference_mass": 60},
        {"participant_mass": 90},
        {"reference_mass": 60},
        {"represented_mass": 0},
        {"represented_mass": -1},
        {"represented_mass": np.nan},
        {"represented_mass": np.inf},
        {"participant_mass": 90, "reference_mass": 0},
        {"participant_mass": np.inf, "reference_mass": 60},
        {"represented_mass": 6, "bodies": []},
        {"represented_mass": 6, "bodies": ["world"]},
        {"represented_mass": 6, "bodies": ["arm", "arm"]},
        {"represented_mass": 6, "bodies": ["attachment"]},
        {"represented_mass": 6, "bodies": ["missing"]},
    ],
)
def test_invalid_mass_modes_and_body_selections_leave_source_unchanged(kwargs: dict) -> None:
    original = _model()
    before = original.body_mass.copy()
    gain = original.actuator_gainprm.copy()
    with pytest.raises((ValueError, KeyError)):
        scale_body_mass(original, **kwargs)
    np.testing.assert_array_equal(original.body_mass, before)
    np.testing.assert_array_equal(original.actuator_gainprm, gain)


def _with_mass_centres(torso: np.ndarray, arm: np.ndarray) -> mujoco.MjModel:
    """Free torso and an arm with explicit inertias, two colliding geoms and a site each."""
    torso_pos, arm_pos = (" ".join(map(str, pos)) for pos in (torso, arm))
    return mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody><body name="torso"><freejoint/>
      <inertial pos="{torso_pos}" mass="20" diaginertia=".5 .4 .3"/>
      <geom type="box" size=".1 .2 .3"/><geom size=".05" pos=".3 0 0"/><site/>
      <body name="arm" pos="0 0 .4"><joint axis="0 1 0"/>
        <inertial pos="{arm_pos}" quat=".9 .1 .3 0" mass="3" diaginertia=".05 .04 .03"/>
        <geom size=".04" pos=".2 0 0" quat=".9 .1 .3 0"/><geom size=".03" pos=".5 0 0"/><site pos=".2 0 0"/>
      </body></body></worldbody></mujoco>""")


@pytest.mark.parametrize("body", ["torso", 2])
def test_shifted_mass_centre_matches_native_recompilation(body: str | int) -> None:
    """Every array of the model, among them the frame flags and the collision boxes."""
    centres, offset = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]]), [0.02, 0.01, -0.03]
    original = _with_mass_centres(*centres)
    centres[original.body(body).id - 1] += offset
    native, shifted = _with_mass_centres(*centres), shift_body_com(original, body, offset)
    arrays = [name for name in dir(native) if isinstance(getattr(native, name), np.ndarray)]
    assert {"body_ipos", "body_sameframe", "bvh_aabb", "dof_M0"} <= set(arrays)
    for name in arrays:
        actual, expected = getattr(shifted, name), getattr(native, name)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, err_msg=name)
    before, after = mujoco.MjData(original), mujoco.MjData(shifted)
    mujoco.mj_kinematics(original, before)
    mujoco.mj_kinematics(shifted, after)
    np.testing.assert_allclose((after.xipos - before.xipos)[original.body(body).id], offset, atol=1e-12)
    for name in ("xpos", "geom_xpos", "site_xpos"):
        np.testing.assert_array_equal(getattr(after, name), getattr(before, name), err_msg=name)


def test_shifted_mass_centre_keeps_muscle_strength() -> None:
    original = _model()
    shifted = shift_body_com(original, "arm", [0.1, 0.0, 0.0])
    assert not np.allclose(shifted.actuator_acc0, original.actuator_acc0)
    for activation in (0.0, 0.4, 1.0):
        np.testing.assert_allclose(
            _data(shifted, activation).actuator_force, _data(original, activation).actuator_force, rtol=1e-12
        )


@pytest.mark.parametrize(
    ("body", "offset"), [(0, [0.1, 0, 0]), ("attachment", [0.1, 0, 0]), ("arm", 0.1), ("arm", [np.nan, 0, 0])]
)
def test_invalid_mass_centre_shifts_are_refused(body: str | int, offset: object) -> None:
    with pytest.raises(ValueError):
        shift_body_com(_model(), body, offset)


def test_mass_centre_of_a_simple_body_cannot_move() -> None:
    """MuJoCo takes its mass matrix as diagonal, which holds only for a mass centre at the origin."""
    xml = "<mujoco><worldbody><body name='ball' {}><freejoint/><geom size='.1'/></body></worldbody></mujoco>"
    with pytest.raises(ValueError, match="simple='false'"):
        shift_body_com(mujoco.MjModel.from_xml_string(xml.format("")), "ball", [0.1, 0, 0])
    shifted = shift_body_com(mujoco.MjModel.from_xml_string(xml.format("simple='false'")), "ball", [0.1, 0, 0])
    np.testing.assert_array_equal(shifted.body("ball").ipos, [0.1, 0, 0])


def test_bodies_can_be_selected_by_id() -> None:
    model = _model()
    by_id, by_name = (scale_body_mass(model, 6.0, bodies=b) for b in ([2], ["arm"]))
    np.testing.assert_array_equal(by_id.body_mass, by_name.body_mass)
