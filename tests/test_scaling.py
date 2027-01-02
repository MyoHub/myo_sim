# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
#
# Scaling rules and parts of this module are adapted from MyoSuite PR #525 by
# Mark Colley (M-Colley), Apache-2.0 (https://github.com/MyoHub/myosuite/pull/525).
"""``scale_spec`` on synthetic specs, MyoLeg and MyoFullBody.

A uniform factor ``s`` must be an exact similarity: in a matched pose every site, spatial tendon and
muscle length is ``s`` times longer and every muscle force is the same. Per-axis factors must move
everything a body carries with that body's frame.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, ItemsView, Iterator
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import myo_sim
from myo_sim import (
    check_scaled_model,
    fit_length_ranges,
    inherited_scales,
    model_digest,
    scale_report,
    scale_spec,
    segment_factors,
)
from myo_sim.opensim_scales import (
    _COMPOSED_SEGMENTS,
    _STANDALONE_LEG_SEGMENTS,
    _body_factors,
    _segments_for,
    read_opensim_scales,
)
from myo_sim.scaling import (
    _fit_points,
    _frame_rot,
    _geom_bottom,
    _peak_force,
    _quat,
    _rot,
    _same_paths,
    _tendon_paths,
    _tendon_states,
    assemble_qpos,
    matched_poses,
)

LEG_XML = """
<mujoco>
  <compiler eulerseq="xyz"/>
  <asset>
    <mesh name="cube" vertex="-.1 -.1 -.1 .1 -.1 -.1 .1 .1 -.1 -.1 .1 -.1 -.1 -.1 .1 .1 -.1 .1 .1 .1 .1 -.1 .1 .1"/>
  </asset>
  <worldbody>
    <body name="thigh" pos="0 0 1" euler="0 0 30">
      <joint name="hip" axis="0 1 0"/>
      <geom name="thigh_cap" type="capsule" fromto="0 0 0 0 0 -0.4" size="0.05"/>
      <geom name="thigh_mesh" type="mesh" mesh="cube" pos="0 0 -0.2"/>
      <site name="origin" pos="0.03 0.01 -0.1"/>
      <frame name="fr" pos="0.02 0 -0.15" euler="0 45 0">
        <frame name="fr2" pos="0 0.01 0" axisangle="1 0 0 30">
          <site name="side" pos="0.04 0 0"/>
          <geom name="wrap" type="cylinder" size="0.02 0.03" zaxis="1 1 0"/>
        </frame>
        <geom name="pad" type="box" size="0.01 0.02 0.03" xyaxes="0 1 0 -1 0 0"/>
      </frame>
      <body name="shank" pos="0 0 -0.4">
        <joint name="knee" axis="0 1 0" range="-120 0"/>
        <joint name="knee_tx" type="slide" axis="1 0 0" range="-0.01 0.01"/>
        <geom name="shank_cap" type="capsule" pos="0 0 -0.2" size="0.04 0.2"/>
        <site name="insert" pos="0.03 0 -0.1"/>
        <site name="marker" type="capsule" fromto="0 0 -0.05 0 0 -0.15" size="0.005"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="ten" springlength="0.3" range="0.1 0.6" limited="true">
      <site site="origin"/>
      <geom geom="wrap" sidesite="side"/>
      <site site="insert"/>
    </spatial>
  </tendon>
  <equality>
    <joint joint1="knee_tx" joint2="knee" polycoef="0 0.01 0.002 0 0"/>
  </equality>
  <actuator>
    <muscle name="vas" tendon="ten" force="-1" scale="200"/>
  </actuator>
  <keyframe>
    <key name="bent" qpos="0.1 -0.5 0.005"/>
  </keyframe>
</mujoco>
"""

# A digit with a slide node tied to a tendon, a ligament on two hinges (coefficients are moment
# arms), a spring on a joint angle, a spring tendon between two sites and a muscle that starts on the node.
DIGIT_XML = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <geom type="box" size="0.02 0.02 0.05" mass="0.1"/>
      <site name="flexor_origin" pos="0.02 0 0.2"/>
      <body name="proximal" pos="0 0 -0.05">
        <joint name="mcp" axis="0 1 0" range="-1 1"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.04" size="0.008" mass="0.02"/>
        <site name="flexor_via" pos="0.01 0 -0.02"/>
        <site name="ligament_a" pos="-0.008 0 -0.01"/>
        <body name="node" pos="0.01 0 -0.03">
          <joint name="node_slide" type="slide" axis="0 0 1" damping="5" stiffness="2"/>
          <geom type="sphere" size="0.002" mass="0.001"/>
          <site name="lumbrical_origin"/>
        </body>
        <body name="middle" pos="0 0 -0.04">
          <joint name="pip" axis="0 1 0" range="-1.5 0.2"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.03" size="0.007" mass="0.01"/>
          <site name="flexor_insert" pos="0.008 0 -0.01"/>
          <site name="ligament_b" pos="-0.007 0 -0.01"/>
        </body>
      </body>
    </body>
  </worldbody>
  <tendon>
    <fixed name="node_coord"><joint joint="node_slide" coef="1"/></fixed>
    <spatial name="flexor">
      <site site="flexor_origin"/><site site="flexor_via"/><site site="flexor_insert"/>
    </spatial>
    <spatial name="lumbrical">
      <site site="lumbrical_origin"/><site site="flexor_insert"/>
    </spatial>
    <fixed name="retinacular" stiffness="1000" damping="4" springlength="-1000 0.002">
      <joint joint="mcp" coef="0.004"/><joint joint="pip" coef="-0.004"/>
    </fixed>
    <fixed name="angle_spring" stiffness="0.5" springlength="-1000 0.3"><joint joint="pip" coef="1"/></fixed>
    <spatial name="ligament" stiffness="800" springlength="0 0.04">
      <site site="ligament_a"/><site site="ligament_b"/>
    </spatial>
  </tendon>
  <equality>
    <tendon tendon1="node_coord" tendon2="flexor" polycoef="0 1 0 0 0"/>
  </equality>
  <actuator>
    <muscle name="fds" tendon="flexor" force="100"/>
    <muscle name="lum" tendon="lumbrical" force="10"/>
  </actuator>
</mujoco>
"""

# qpos0 floats 5 cm, "stand" touches the floor, "tilted" sinks a tilted sole 8.5 cm.
GROUND_XML = """<mujoco><worldbody>
<geom name="floor" type="plane" size="2 2 .01"/>
<body name="root" pos="0 0 1.1"><freejoint name="root_free"/>
<geom type="sphere" size=".1" mass="2"/>
<body name="foot" pos="0 0 -1"><joint name="ankle" axis="0 1 0"/>
<geom name="sole" type="box" size=".1 .2 .05" mass="1"/>
</body></body></worldbody>
<keyframe>
<key name="stand" qpos="0 0 1.05 1 0 0 0 0"/>
<key name="tilted" qpos="0.3 0 1.0 1 0 0 0 0.4"/>
</keyframe></mujoco>"""


mujoco_3_wrap_rule = pytest.mark.skipif(
    int(mujoco.__version__.split(".")[0]) >= 4,
    reason="Shows a tendon taking the long way round under MuJoCo 3's side rule; MuJoCo 4 takes the short way.",
)


def _leg() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_string(LEG_XML)


def _digit() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_string(DIGIT_XML)


def _myolegs() -> mujoco.MjSpec:
    return myo_sim.load_spec("myolegs")


def _fullbody() -> mujoco.MjSpec:
    return myo_sim.load_spec("myofullbody")


MODELS: dict[str, Callable[[], mujoco.MjSpec]] = {"leg": _leg, "digit": _digit, "myolegs": _myolegs, "fullbody": _fullbody}


def _names(spec: mujoco.MjSpec) -> list[str]:
    return [b.name for b in spec.bodies[1:]]


def _model_bytes(model: mujoco.MjModel) -> bytes:
    buffer = np.zeros(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buffer)
    return buffer.tobytes()


def _scale_set(path: Path, scales: dict[str, tuple[float, float, float]]) -> Path:
    """Write an OpenSim ScaleSet with one ``<Scale>`` per segment."""
    rows = "".join(
        f"<Scale name='{name}'><scales>{' '.join(map(str, values))}</scales><segment>{name}</segment><apply>true</apply></Scale>"
        for name, values in scales.items()
    )
    path.write_text(
        f"<OpenSimDocument Version='40000'><ScaleSet name='subject'><objects>{rows}</objects></ScaleSet></OpenSimDocument>"
    )
    return path


def _angle_tendons(model: mujoco.MjModel) -> np.ndarray:
    """Fixed tendons on hinges: their lengths stay in joint coordinates."""
    return np.array(
        [
            t
            for t in range(model.ntendon)
            if model.wrap_type[model.tendon_adr[t]] == mujoco.mjtWrap.mjWRAP_JOINT
            and model.jnt_type[model.wrap_objid[model.tendon_adr[t]]] == mujoco.mjtJoint.mjJNT_HINGE
        ],
        dtype=int,
    )


@pytest.mark.parametrize("name", ["leg", "digit", "myolegs"])
def test_factors_of_one_leave_the_model_bit_identical(name: str) -> None:
    spec = MODELS[name]()
    before = _model_bytes(spec.copy().compile())
    assert _model_bytes(scale_spec(spec, {}).compile()) == before
    assert _model_bytes(scale_spec(spec, {b: 1.0 for b in _names(spec)}).compile()) == before


@pytest.mark.parametrize("name", ["leg", "digit", "myolegs"])
def test_the_callers_spec_is_not_changed(name: str) -> None:
    spec = MODELS[name]()
    before = _model_bytes(spec.copy().compile())
    xml = spec.to_xml()
    scaled = scale_spec(spec, {b: 1.1 for b in _names(spec)}, total_mass=50)
    assert scaled is not spec
    assert spec.to_xml() == xml
    assert _model_bytes(spec.copy().compile()) == before


@pytest.mark.parametrize("name", list(MODELS))
def test_resolved_orientations_match_the_compiler(name: str) -> None:
    """Euler, axis-angle, z-axis, xy-axes and nested frames resolve as MuJoCo does."""
    spec = MODELS[name]()
    model = spec.copy().compile()

    def same(q1: np.ndarray, q2: np.ndarray) -> bool:
        return abs(abs(float(np.dot(q1, q2))) - 1.0) < 1e-9

    for body in spec.bodies[1:]:
        if body.name:
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (_frame_rot(body.frame) @ _rot(_quat(body))).ravel())
            assert same(quat, model.body(body.name).quat), body.name
    for i, site in enumerate(spec.sites):
        if np.isnan(site.fromto[0]):
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (_frame_rot(site.frame) @ _rot(_quat(site))).ravel())
            assert same(quat, model.site_quat[i]), site.name


@pytest.mark.parametrize("name", list(MODELS))
@pytest.mark.parametrize("s", [1.1, 0.85])
def test_one_factor_is_an_exact_similarity(name: str, s: float) -> None:
    spec = MODELS[name]()
    ref = spec.copy().compile()
    scaled = scale_spec(spec, {b: s for b in _names(spec)}).compile()
    for attr in ("nq", "nv", "nu", "nsite", "ntendon", "nbody", "neq"):
        assert getattr(scaled, attr) == getattr(ref, attr), attr

    np.testing.assert_allclose(scaled.body_mass.sum(), s**3 * ref.body_mass.sum(), rtol=1e-12)
    massive = ref.body_mass > 0
    # flat bodies are kept _TRIANGLE_MARGIN (1e-5) inside the inertia triangle, so allow twice that here
    np.testing.assert_allclose(
        np.sort(scaled.body_inertia[massive], axis=1), s**5 * np.sort(ref.body_inertia[massive], axis=1), rtol=2e-5
    )
    muscles = ref.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE
    np.testing.assert_allclose(scaled.actuator_lengthrange[muscles], s * ref.actuator_lengthrange[muscles], rtol=1e-12)

    angles = _angle_tendons(ref)
    lengths = np.setdiff1d(np.arange(ref.ntendon), angles)
    data, scaled_data = mujoco.MjData(ref), mujoco.MjData(scaled)
    poses, scaled_poses = matched_poses(ref, scaled, 4, seed=0)
    for q, q_scaled in zip(poses, scaled_poses):
        data.qpos[:], scaled_data.qpos[:] = q, q_scaled
        data.act[:] = scaled_data.act[:] = 0.5
        mujoco.mj_forward(ref, data)
        mujoco.mj_forward(scaled, scaled_data)
        # The world is not scaled: body sites scale about the root body.
        on_body = ref.site_bodyid > 0
        np.testing.assert_allclose(
            scaled_data.site_xpos[on_body] - scaled_data.xpos[1],
            s * (data.site_xpos[on_body] - data.xpos[1]),
            rtol=1e-9,
            atol=1e-12,
        )
        np.testing.assert_allclose(scaled_data.ten_length[lengths], s * data.ten_length[lengths], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(scaled_data.ten_length[angles], data.ten_length[angles], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(scaled_data.actuator_length, s * data.actuator_length, rtol=1e-9)
        np.testing.assert_allclose(scaled_data.actuator_force[muscles], data.actuator_force[muscles], rtol=1e-9, atol=1e-9)
        equality = scaled_data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        np.testing.assert_allclose(scaled_data.efc_pos[equality], 0.0, atol=1e-9)


def test_matched_poses_sample_limited_ball_joints_inside_their_cone() -> None:
    spec = mujoco.MjSpec.from_string("""<mujoco><compiler angle="radian"/><worldbody>
      <body name="arm"><joint name="shoulder" type="ball" range="0 1.4"/><geom size=".1"/></body>
      <body name="extra"><joint type="ball" range="0 .4"/><geom size=".1"/></body>
      <body name="unlimited"><joint type="ball"/><geom size=".1"/></body>
    </worldbody></mujoco>""")
    ref = spec.copy().compile()
    q, paired = matched_poses(ref, scale_spec(spec, {"arm": 1.1}).compile(), n=64, seed=4)
    np.testing.assert_array_equal(q, paired)
    np.testing.assert_array_equal(q[:, 8:], np.tile(ref.qpos0[8:], (64, 1)))
    for start, limit in ((0, 1.4), (4, 0.4)):
        quat = q[:, start : start + 4]
        np.testing.assert_allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-14)
        angle = 2 * np.arccos(np.abs(quat[:, 0]))
        assert 0 < np.ptp(angle) <= 0.8 * limit and np.max(angle) <= 0.8 * limit + 1e-12


def test_passive_forces_of_a_similarity() -> None:
    """Spring tendons keep their force, moment-arm springs and muscles grow their torque with ``s``."""
    s = 1.2
    ref = _digit().compile()
    scaled = scale_spec(_digit(), {b: s for b in _names(_digit())}).compile()
    ligament, retinacular, angle = (ref.tendon(n).id for n in ("ligament", "retinacular", "angle_spring"))
    np.testing.assert_allclose(scaled.tendon_lengthspring[ligament], s * ref.tendon_lengthspring[ligament])
    np.testing.assert_allclose(scaled.tendon_stiffness[ligament], ref.tendon_stiffness[ligament] / s)
    # Coefficients cannot be edited in a spec: the spring carries the moment arm's factor.
    np.testing.assert_allclose(scaled.tendon_stiffness[retinacular], s * ref.tendon_stiffness[retinacular])
    np.testing.assert_allclose(scaled.tendon_damping[retinacular], s * ref.tendon_damping[retinacular])
    np.testing.assert_allclose(scaled.tendon_lengthspring[retinacular], ref.tendon_lengthspring[retinacular])
    np.testing.assert_allclose(scaled.tendon_stiffness[angle], ref.tendon_stiffness[angle])
    slide = ref.joint("node_slide")
    np.testing.assert_allclose(scaled.jnt_stiffness[slide.id], ref.jnt_stiffness[slide.id] / s)
    np.testing.assert_allclose(scaled.dof_damping[slide.dofadr[0]], ref.dof_damping[slide.dofadr[0]] / s)


def test_a_ties_slope_stays_when_only_part_of_its_path_scales() -> None:
    """A node follows its tendon's excursion, however much of the tendon was scaled."""
    ref = _digit().compile()
    scaled = scale_spec(_digit(), {"base": 1.4}).compile()
    assert scaled.tendon_length0[ref.tendon("flexor").id] > 1.2 * ref.tendon_length0[ref.tendon("flexor").id]
    np.testing.assert_allclose(scaled.eq_data[0, :5], ref.eq_data[0, :5])
    data = mujoco.MjData(scaled)
    q = scaled.qpos0.copy()
    q[scaled.joint("mcp").qposadr[0]] = 0.5
    assemble_qpos(scaled, data, q)
    mujoco.mj_forward(scaled, data)
    np.testing.assert_allclose(data.efc_pos[data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY], 0.0, atol=1e-12)


@pytest.mark.parametrize("ties", [1, 3])
def test_tendon_ties_drive_joint_followers_in_the_assembled_pose(ties: int) -> None:
    bodies = "".join(f'<body><joint name="j{i}" type="slide" ref=".01"/><geom size=".01"/></body>' for i in range(ties + 2))
    tendons = "".join(f'<fixed name="t{i}"><joint joint="j{i}" coef="2"/></fixed>' for i in range(ties + 1))
    equalities = "".join(f'<tendon tendon1="t{i}" tendon2="t{i - 1}"/>' for i in range(ties, 0, -1))
    spec = mujoco.MjSpec.from_string(f"""<mujoco><worldbody><body name="parent">{bodies}</body></worldbody>
      <tendon>{tendons}</tendon><equality>
        <joint joint1="j{ties + 1}" joint2="j{ties}" polycoef="0 0.5 0 0 0"/>
        {equalities}
      </equality></mujoco>""")
    for factor in (1.0, 1.2):
        model = scale_spec(spec, {"parent": factor}).compile()
        data = mujoco.MjData(model)
        pose = model.qpos0.copy()
        pose[0] += 0.04 * factor
        q = assemble_qpos(model, data, pose)
        np.testing.assert_allclose(q, np.array([0.05] * (ties + 1) + [0.03]) * factor, atol=1e-14)
        np.testing.assert_allclose(data.ten_length, 0.1 * factor, atol=1e-14)
        mujoco.mj_forward(model, data)
        equality = data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        assert equality.sum() == ties + 1
        np.testing.assert_allclose(data.efc_pos[equality], 0.0, atol=1e-14)


def test_inconsistent_tendon_and_joint_cycle_is_refused() -> None:
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body><joint name="a" type="slide"/><geom size=".01"/></body>
      <body><joint name="b" type="slide"/><geom size=".01"/></body>
    </worldbody><tendon>
      <fixed name="ta"><joint joint="a" coef="1"/></fixed>
      <fixed name="tb"><joint joint="b" coef="1"/></fixed>
    </tendon><equality>
      <joint joint1="a" joint2="b" polycoef=".01 1 0 0 0"/>
      <tendon tendon1="tb" tendon2="ta"/>
    </equality></mujoco>""")
    with pytest.raises(ValueError, match="Could not assemble"):
        assemble_qpos(model, mujoco.MjData(model))


def test_slide_joints_couplings_and_keyframes_scale_with_the_parent() -> None:
    ref = _leg().compile()
    scaled = scale_spec(_leg(), {"thigh": (1.2, 1.0, 1.0)}).compile()  # knee_tx slides along thigh x
    knee_tx = ref.joint("knee_tx")
    np.testing.assert_allclose(scaled.jnt_range[knee_tx.id], 1.2 * ref.jnt_range[knee_tx.id])
    np.testing.assert_allclose(scaled.eq_data[0, :5], 1.2 * ref.eq_data[0, :5])
    np.testing.assert_allclose(scaled.key_qpos[0, knee_tx.qposadr[0]], 1.2 * ref.key_qpos[0, knee_tx.qposadr[0]])
    np.testing.assert_allclose(
        scaled.tendon_lengthspring[0] / ref.tendon_lengthspring[0], scaled.tendon_range[0] / ref.tendon_range[0]
    )


def test_slide_joint_axis_resolves_nested_frames() -> None:
    xml = """<mujoco><worldbody><body name="parent"><geom type="sphere" size="0.1"/>
      <body name="child" euler="10 25 -15"><frame euler="0 0 35"><frame euler="15 -20 45">
        <joint name="slide" type="slide" axis="1 0 0" range="-0.1 0.2" ref="0.01" springref="0.02"/>
      </frame></frame><geom type="sphere" size="0.1"/></body>
    </body></worldbody></mujoco>"""
    ref = mujoco.MjSpec.from_string(xml).compile()
    factors = np.array([1.7, 1.1, 0.8])
    expected = np.linalg.norm(factors * (_rot(ref.body("child").quat) @ ref.joint("slide").axis))
    scaled = scale_spec(mujoco.MjSpec.from_string(xml), {"parent": factors}).compile()
    np.testing.assert_allclose(scaled.jnt_range, ref.jnt_range * expected)
    np.testing.assert_allclose(scaled.qpos0, ref.qpos0 * expected)
    np.testing.assert_allclose(scaled.qpos_spring, ref.qpos_spring * expected)


def test_keyframe_speeds_of_slide_joints_scale() -> None:
    xml = """<mujoco><worldbody><body name="parent"><geom size=".1"/>
      <body name="child"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><geom size=".1"/></body>
    </body></worldbody><keyframe><key qpos=".2 .3" qvel=".4 .5"/></keyframe></mujoco>"""
    scaled = scale_spec(mujoco.MjSpec.from_string(xml), {"parent": [2, 3, 1]}).compile()
    np.testing.assert_allclose(scaled.key_qpos, [[0.4, 0.9]])
    np.testing.assert_allclose(scaled.key_qvel, [[0.8, 1.5]])


def test_partial_keyframe_scales_slide_values() -> None:
    """A keyframe shorter than nq is padded with qpos0 and still scales its slides."""
    xml = """<mujoco><worldbody><body name="parent"><geom size=".1"/>
      <body name="child"><joint name="slide" type="slide" axis="1 0 0"/><joint name="hinge"/><geom size=".1"/></body>
    </body></worldbody><keyframe><key qpos=".2"/></keyframe></mujoco>"""
    np.testing.assert_allclose(scale_spec(mujoco.MjSpec.from_string(xml), {"parent": 2}).compile().key_qpos, [[0.4, 0]])


@pytest.mark.parametrize("euler", ["0 0 0", "0 0 45", "20 35 10"])
def test_sphere_radius_uses_opensim_mean_independent_of_orientation(euler: str) -> None:
    spec = mujoco.MjSpec.from_string(f"""<mujoco><worldbody><body name="body"><joint/>
      <geom name="sphere" type="sphere" size="0.1" euler="{euler}"/></body></worldbody></mujoco>""")
    factors = np.array([2.0, 1.0, 0.8])
    np.testing.assert_allclose(scale_spec(spec, {"body": factors}).compile().geom("sphere").size[0], 0.1 * factors.mean())


@pytest.mark.parametrize("kind", ["box", "ellipsoid"])
@pytest.mark.parametrize("element", ["geom", "site"])
@pytest.mark.parametrize("end", ["0 0 .6", ".1 .2 .6"])
def test_fromto_primitive_preserves_both_transverse_scales(kind: str, element: str, end: str) -> None:
    spec = mujoco.MjSpec.from_string(f"""<mujoco><worldbody><body name="segment"><joint/><geom size=".01"/>
      <frame pos=".1 -.2 .3" euler="0 0 90">
        <{element} name="shape" type="{kind}" fromto="0 0 0 {end}" size=".1"/>
      </frame>
    </body></worldbody></mujoco>""")
    ref = spec.compile()
    factors = np.array([1.2, 0.8, 1.1])
    scaled = scale_spec(spec, {"segment": factors}).compile()
    old, new = getattr(ref, element)("shape"), getattr(scaled, element)("shape")
    axes = factors[:, None] * _rot(old.quat)
    np.testing.assert_allclose(new.size, old.size * np.linalg.norm(axes, axis=0), atol=1e-12)
    np.testing.assert_allclose(new.pos, old.pos * factors, atol=1e-12)
    np.testing.assert_allclose(new.size[2] * _rot(new.quat)[:, 2], old.size[2] * axes[:, 2], atol=1e-12)


@pytest.mark.parametrize("kind", ["cylinder", "capsule"])
@pytest.mark.parametrize("placement", ['euler="20 35 10" size="0.1 0.2"', 'fromto="0 0 0 0.2 0.3 0.4" size="0.1"'])
def test_cylinder_radius_uses_opensim_transverse_mean(kind: str, placement: str) -> None:
    spec = mujoco.MjSpec.from_string(f"""<mujoco><worldbody><body name="body"><joint/>
      <frame euler="10 25 30"><geom name="geom" type="{kind}" {placement}/></frame>
    </body></worldbody></mujoco>""")
    ref = spec.copy().compile()
    factors = np.array([2.0, 1.0, 0.8])
    local = np.linalg.norm(factors[:, None] * _rot(ref.geom("geom").quat), axis=0)
    model = scale_spec(spec, {"body": factors}).compile()
    np.testing.assert_allclose(model.geom("geom").size[0], ref.geom("geom").size[0] * local[:2].mean())
    np.testing.assert_allclose(model.geom("geom").size[1], ref.geom("geom").size[1] * local[2])


@pytest.mark.parametrize("name", list(MODELS))
def test_per_axis_factors_move_everything_with_its_body(name: str) -> None:
    """Sites, anchors and geoms take their body's factors, a child body's position its parent's; axes stay."""
    spec = MODELS[name]()
    ref = spec.copy().compile()
    rng = np.random.default_rng(1)
    factors = {b: rng.uniform(0.8, 1.25, 3) for b in _names(spec)}
    scaled = scale_spec(spec, factors).compile()

    def s(body_id: int) -> np.ndarray:
        return factors.get(ref.body(body_id).name, np.ones(3))

    for i in range(ref.nsite):
        np.testing.assert_allclose(scaled.site_pos[i], s(ref.site_bodyid[i]) * ref.site_pos[i], atol=1e-12)
    for j in range(ref.njnt):
        np.testing.assert_allclose(scaled.jnt_pos[j], s(ref.jnt_bodyid[j]) * ref.jnt_pos[j], atol=1e-12)
    np.testing.assert_array_equal(scaled.jnt_axis, ref.jnt_axis)
    for b in range(1, ref.nbody):
        # A free root only moves up or down, to keep its ground clearance.
        free = ref.body_jntnum[b] > 0 and int(ref.jnt_type[ref.body_jntadr[b]]) == int(mujoco.mjtJoint.mjJNT_FREE)
        axes = slice(0, 2) if free else slice(0, 3)
        np.testing.assert_allclose(scaled.body_pos[b, axes], (s(ref.body_parentid[b]) * ref.body_pos[b])[axes], atol=1e-12)
    skipped = {int(mujoco.mjtGeom.mjGEOM_MESH), int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_HFIELD)}
    for g in range(ref.ngeom):
        if int(ref.geom_type[g]) not in skipped:
            np.testing.assert_allclose(scaled.geom_pos[g], s(ref.geom_bodyid[g]) * ref.geom_pos[g], atol=1e-12)


@pytest.mark.parametrize(
    "site,factors,expected",
    [
        ('type="box" size=".1 .01 .055"', (1.08, 0.98, 0.98), (0.108, 0.0098, 0.0539)),
        ('type="box" size=".1 .01 .055" euler="0 0 90"', (1.08, 0.98, 0.9), (0.098, 0.0108, 0.0495)),
        ('type="ellipsoid" size=".1 .2 .3"', (1.2, 1.0, 0.8), (0.12, 0.2, 0.24)),
        ('type="cylinder" size=".1 .2"', (1.2, 1.0, 0.8), (0.11, 0.16)),
        ('type="capsule" fromto="0 0 0 0 0 .4" size=".1"', (1.2, 1.0, 0.8), (0.11, 0.16)),
        ('type="sphere" size=".1"', (1.2, 1.0, 0.8), (0.1,)),
    ],
    ids=["box", "turned-box", "ellipsoid", "cylinder", "fromto", "sphere"],
)
def test_site_sizes_follow_the_axes_like_geoms(site: str, factors: tuple, expected: tuple) -> None:
    spec = mujoco.MjSpec.from_string(f"""<mujoco><worldbody><body name="b"><joint/><geom size=".1"/>
        <site name="s" {site}/></body></worldbody></mujoco>""")
    scaled = scale_spec(spec, {"b": factors}).compile()
    np.testing.assert_allclose(scaled.site("s").size[: len(expected)], expected, atol=1e-12)


def test_a_foot_touch_site_follows_its_segment() -> None:
    spec = _myolegs()
    scaled = scale_spec(spec, {"calcn_r": segment_factors("x", 1.08, 0.98)}).compile()
    np.testing.assert_allclose(scaled.site("foot_touch_r").size, [0.108, 0.0098, 0.0539], atol=1e-12)


def test_inertia_is_the_exact_affine_transform() -> None:
    """A box's inertia after stretching is that of the stretched box."""
    xml = """<mujoco><worldbody><body name="b"><freejoint/>
      <geom type="box" size="{} {} {}" density="500"/></body></worldbody></mujoco>"""
    factors = np.array([1.3, 0.8, 1.1])
    scaled = scale_spec(mujoco.MjSpec.from_string(xml.format(0.1, 0.2, 0.3)), {"b": factors}).compile()
    direct = mujoco.MjSpec.from_string(xml.format(*(np.array([0.1, 0.2, 0.3]) * factors))).compile()
    np.testing.assert_allclose(scaled.body_mass, direct.body_mass, rtol=1e-12)
    np.testing.assert_allclose(np.sort(scaled.body_inertia[1]), np.sort(direct.body_inertia[1]), rtol=1e-12)


@pytest.mark.parametrize("compiled_first", [False, True])
def test_a_primitive_fitted_to_a_mesh_follows_the_mesh(compiled_first: bool) -> None:
    spec = mujoco.MjSpec.from_string(FITTED_XML.format(other=""))
    reference = spec.copy().compile()
    if compiled_first:
        spec.compile()
    scaled = scale_spec(spec, {"b": (1.2, 1.0, 0.8)}).compile()
    np.testing.assert_allclose(reference.geom("fit").size, [0.1, 0.2, 0.3], rtol=1e-6)
    np.testing.assert_allclose(scaled.geom("fit").size, [0.12, 0.2, 0.24], rtol=1e-6)
    np.testing.assert_allclose(scaled.body("b").mass, reference.body("b").mass * 0.96, rtol=1e-9)
    similarity = scale_spec(spec, {"b": 2.0}).compile()
    np.testing.assert_allclose(similarity.geom("fit").size, 2 * reference.geom("fit").size, rtol=1e-9)
    np.testing.assert_allclose(similarity.body("b").mass, 8 * reference.body("b").mass, rtol=1e-9)


def test_rotated_mesh_scale_is_exact_for_an_axis_permutation() -> None:
    """A mesh with a reference frame and a geom turned by an axis permutation follows the body's axes."""
    vertices = "0 0 0 1 0 0 0 2 0 0 0 3"
    xml = f"""<mujoco><asset><mesh name="tetra" vertex="{vertices}" refquat="0.7071068 0.7071068 0 0"/></asset>
      <worldbody><body name="b"><joint/><geom type="mesh" mesh="tetra" euler="0 90 0"/></body></worldbody></mujoco>"""
    factors = np.array([1.5, 0.7, 1.2])

    def extent(model: mujoco.MjModel) -> np.ndarray:
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        points = model.mesh_vert @ data.geom_xmat[0].reshape(3, 3).T + data.geom_xpos[0]
        return np.ptp(points, axis=0)

    ref = mujoco.MjSpec.from_string(xml).compile()
    scaled = scale_spec(mujoco.MjSpec.from_string(xml), {"b": factors}).compile()
    np.testing.assert_allclose(extent(scaled), factors * extent(ref), rtol=1e-5)


def test_a_recreated_mesh_keeps_its_authored_fields() -> None:
    spec = _leg()
    mesh = spec.mesh("cube")
    mesh.refpos = [0.01, -0.02, 0.03]
    mesh.refquat = [0.9238795325112867, 0.0, 0.0, 0.3826834323650898]
    mesh.scale = [1.1, 0.9, 1.2]
    mesh.smoothnormal = False
    mesh.maxhullvert = 6
    mesh.info = "authored mesh provenance"
    fields = ("file", "content_type", "refpos", "refquat", "inertia", "smoothnormal", "maxhullvert", "uservert", "usernormal")
    if hasattr(mesh, "needhull"):  # MuJoCo 4.2
        mesh.needhull = True
        fields += ("needhull",)
    fields += ("userface", "usertexcoord", "userfacenormal", "userfacetexcoord", "material", "info")
    before = {name: np.array(getattr(mesh, name), copy=True) for name in fields}
    spec.compile()
    scaled = scale_spec(spec, {"thigh": (0.8, 0.9, 1.1)})
    copy = scaled.mesh("cube")
    assert copy.classname.name == mesh.classname.name
    assert scaled.geom("thigh_mesh").meshname == "cube"
    for name in fields:
        np.testing.assert_array_equal(getattr(copy, name), before[name], err_msg=name)
    np.testing.assert_allclose(copy.scale, np.array([1.1, 0.9, 1.2]) * [0.8, 0.9, 1.1])
    scaled.compile()


@pytest.mark.parametrize("name", ["leg", "myolegs", "fullbody"])
def test_a_compiled_spec_scales_as_a_fresh_one(name: str) -> None:
    """Attached components stay scaled: a compiled spec freezes frames, which scaling leaves alone."""
    fresh, compiled = MODELS[name](), MODELS[name]()
    compiled.compile()
    rng = np.random.default_rng(7)
    factors = {b: rng.uniform(0.9, 1.1, 3) for b in _names(fresh)}
    expected = scale_spec(fresh, factors).compile()
    actual = scale_spec(compiled, factors).compile()
    for attr in ("body_pos", "site_pos", "geom_size", "mesh_vert", "geom_aabb", "bvh_aabb", "actuator_lengthrange"):
        np.testing.assert_array_equal(getattr(actual, attr), getattr(expected, attr), err_msg=attr)
    assert model_digest(actual) == model_digest(expected)


def test_attached_components_move_with_their_parent() -> None:
    spec = _fullbody()
    ref = spec.copy().compile()
    scaled = scale_spec(spec, {b: 1.2 for b in _names(spec)}).compile()
    for body in ("myoarm_r_root", "myoarm_l_root", "myolegs_root", "femur_r", "humerus_l", "head"):
        np.testing.assert_allclose(scaled.body(body).pos, 1.2 * ref.body(body).pos, atol=1e-12, err_msg=body)


TETRA_OBJ = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"

# Radians, a zyx sequence and a meshdir of its own, unlike the empty MjSpec it is attached to.
ATTACHED_XML = """<mujoco><compiler angle="radian" eulerseq="zyx" meshdir="{meshdir}"/>
  <asset><mesh name="tetra" file="tetra.obj"/></asset>
  <worldbody><body name="b" euler="0.1 0.2 0.3"><joint name="j"/>
    <geom name="box" type="box" size=".1 .2 .3" euler="0.3 0 0.2"/><geom name="tetra" type="mesh" mesh="tetra"/>
    <frame euler="0 0.4 0"><site name="s" pos=".1 0 0"/></frame>
  </body></worldbody></mujoco>"""


def _in_scene(child: mujoco.MjSpec) -> mujoco.MjSpec:
    """``child`` attached to an empty MjSpec (degrees, xyz), as MyoSuite composes its scenes."""
    scene = mujoco.MjSpec()
    scene.attach(child, prefix="", suffix="", frame=scene.worldbody.add_frame())
    return scene


def test_an_attached_spec_scales_with_its_own_compiler(tmp_path: Path) -> None:
    """Angle unit, euler sequence and meshdir are those of the attached spec, as MuJoCo compiles it."""
    (tmp_path / "tetra.obj").write_text(TETRA_OBJ)
    xml = ATTACHED_XML.format(meshdir=tmp_path.as_posix())
    factors = {"b": (2.0, 1.0, 0.5)}
    scene = _in_scene(mujoco.MjSpec.from_string(xml))
    alone = scale_spec(mujoco.MjSpec.from_string(xml), factors).compile()
    scaled = scale_spec(scene, factors).compile()
    for attr in ("geom_size", "geom_pos", "geom_quat", "site_pos", "mesh_vert", "body_mass", "body_inertia"):
        np.testing.assert_allclose(getattr(scaled, attr), getattr(alone, attr), atol=1e-9, err_msg=attr)


def test_opensim_factors_land_on_the_same_axes_in_a_scene(tmp_path: Path) -> None:
    spec = _in_scene(_myolegs())
    path = _scale_set(tmp_path / "scales.xml", {"pelvis": (1.1, 1.2, 1.3), "femur_r": (1.04, 1.08, 1.02)})
    factors = scale_report(spec, path).factors
    np.testing.assert_array_equal(factors["pelvis"], [1.1, 1.2, 1.3])
    np.testing.assert_array_equal(factors["femur_r"], [1.04, 1.08, 1.02])
    assert np.isfinite(scale_spec(spec, path).compile().body_mass).all()  # the legs' meshes are found


def test_an_attached_spec_taking_inertia_from_geoms_is_refused() -> None:
    scene = _in_scene(
        mujoco.MjSpec.from_string("""<mujoco><compiler inertiafromgeom="true"/><worldbody><body name="a">
        <inertial pos="0 0 0" mass="5" diaginertia="1 1 1"/><geom size=".1" mass="1"/></body></worldbody></mujoco>""")
    )
    with pytest.raises(NotImplementedError, match="inertiafromgeom"):
        scale_spec(scene, {"a": 2})


def _coupled_leg() -> mujoco.MjSpec:
    """The leg with a knee coupling that ``qpos0`` violates, like the patella of MyoLeg."""
    spec = _leg()
    spec.equalities[0].data[0] = 0.02
    return spec


@pytest.mark.parametrize("name", [*MODELS, "coupled_leg"])
def test_muscles_keep_their_force_in_the_assembled_default_pose(name: str) -> None:
    """OpenSim rule: fibre and tendon slack length follow the muscle-tendon length in the default pose."""
    spec = _coupled_leg() if name == "coupled_leg" else MODELS[name]()
    ref = spec.copy().compile()
    rng = np.random.default_rng(2)
    factors = {b: rng.uniform(0.85, 1.2, 3) for b in _names(spec)}
    scaled = scale_spec(spec, factors).compile()
    forces = []
    for model in (ref, scaled):
        data = mujoco.MjData(model)
        assemble_qpos(model, data)
        data.act[:] = 0.5
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.efc_pos[data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY], 0, atol=1e-12)
        forces.append(data.actuator_force.copy())
    # A wrap that changes its path in this pose takes another ratio, and the report says so.
    rerouted = {item.split()[1].rstrip(":") for item in scale_report(spec, factors).skipped if "changes its path" in item}
    keep = [i for i in range(ref.nu) if ref.tendon(int(ref.actuator_trnid[i, 0])).name not in rerouted]
    assert len(rerouted) <= 0.1 * ref.ntendon
    np.testing.assert_allclose(forces[1][keep], forces[0][keep], rtol=1e-9, atol=1e-9)


@mujoco_3_wrap_rule
def test_rectus_femoris_length_ratio_is_measured_with_the_knee_assembled() -> None:
    """The patella of MyoLeg sits 5 cm off its knee coupling at qpos0, which skews the raw ratio."""
    spec = _myolegs()
    ref = spec.copy().compile()
    scaled = scale_spec(spec, {"femur_r": 1.12, "tibia_r": 0.95}).compile()
    assert abs(ref.eq("knee_angle_beta_translation1_constraint_r").data[0]) > 0.05
    muscle = ref.actuator("recfem_r").id
    np.testing.assert_allclose(scaled.actuator_lengthrange[muscle] / ref.actuator_lengthrange[muscle], 1.0949, atol=5e-5)
    data, scaled_data = mujoco.MjData(ref), mujoco.MjData(scaled)
    mujoco.mj_forward(ref, data)
    mujoco.mj_forward(scaled, scaled_data)
    np.testing.assert_allclose(scaled_data.actuator_length[muscle] / data.actuator_length[muscle], 1.0794, atol=5e-5)


def test_sampled_tendons_keep_the_selected_order() -> None:
    """The fallback must match each sampled length to its original tendon and path."""
    model = mujoco.MjSpec.from_string(DIGIT_XML).compile()
    poses, _ = matched_poses(model, model, 3, seed=0)
    ids = [model.tendon(name).id for name in ("ligament", "flexor")]
    lengths, paths = _tendon_states(model, poses, ids)
    data = mujoco.MjData(model)
    assert lengths.shape == (len(poses), len(ids))
    for pose, row, sampled in zip(poses, lengths, paths, strict=True):
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        np.testing.assert_array_equal(row, data.ten_length[ids])
        full = _tendon_paths(model, data)
        assert len(sampled) == len(ids)
        for path, tendon in zip(sampled, ids, strict=True):
            np.testing.assert_array_equal(path.objects, full[tendon].objects)
            np.testing.assert_array_equal(path.sides, full[tendon].sides)


def test_a_wrap_that_changes_its_path_does_not_set_the_length_ratio() -> None:
    """In qpos0 scaling sends one tendon the long way round its sphere: t3 under MuJoCo 3's side rule, t4 under MuJoCo 4's."""
    spec = mujoco.MjSpec.from_string("""<mujoco><compiler angle="radian"/><worldbody>
        <geom name="w3" type="sphere" size=".05"/><site name="side3" pos=".1 0 0"/><site name="a3" pos="-.15 .08 0"/>
        <geom name="w4" type="sphere" size=".05" pos=".35 .079 0"/><site name="side4" pos=".45 .079 0"/>
        <site name="a4" pos=".35 -.071 0"/>
        <body name="p" pos=".15 0 0"><geom size=".01"/>
        <body name="c" pos="0 .075 0"><joint axis="0 0 1" range="-.8 .8"/><geom size=".01"/><site name="b" pos=".05 0 0"/>
        </body></body></worldbody>
        <tendon><spatial name="t3"><site site="a3"/><geom geom="w3" sidesite="side3"/><site site="b"/></spatial>
        <spatial name="t4"><site site="a4"/><geom geom="w4" sidesite="side4"/><site site="b"/></spatial></tendon>
        <actuator><muscle tendon="t3" lengthrange="0.28 0.36"/><muscle tendon="t4" lengthrange="0.15 0.25"/></actuator></mujoco>""")
    factors = {"p": (1.0, 1.1, 1.0)}
    ref, model = spec.copy().compile(), scale_spec(spec, factors).compile()
    data, scaled_data = mujoco.MjData(ref), mujoco.MjData(model)
    assemble_qpos(ref, data)
    assemble_qpos(model, scaled_data)
    (flipped,) = np.flatnonzero(scaled_data.ten_wrapnum != data.ten_wrapnum)
    assert scaled_data.ten_length[flipped] > 1.2 * data.ten_length[flipped]
    np.testing.assert_allclose(model.actuator_lengthrange / ref.actuator_lengthrange, 1.0, atol=0.03)
    (note,) = scale_report(spec, factors).skipped
    assert note.startswith(f"tendon {ref.tendon(flipped).name}: ") and "median" in note


WRAP_XML = """<mujoco><worldbody><geom name="wrap" type="{kind}" size=".05 .2"/>
<site name="a" pos="{a}"/><site name="b" pos="{b}"/><site name="side" pos="{side}"/></worldbody>
<tendon><spatial name="t"><site site="a"/><geom geom="wrap" sidesite="side"/><site site="b"/></spatial></tendon></mujoco>"""


def _same_path(first: dict[str, str], second: dict[str, str]) -> bool:
    paths = []
    for sites in (first, second):
        model = mujoco.MjSpec.from_string(WRAP_XML.format(**sites)).compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        assert data.ten_wrapnum[0] == 4
        paths.append([_tendon_paths(model, data)])
    return bool(_same_paths(*paths)[0, 0])


@pytest.mark.parametrize("kind", ["cylinder", "sphere"])
def test_a_path_round_the_other_side_of_a_wrap_is_another_path(kind: str) -> None:
    """Both have the same number of points, so counting them cannot tell."""
    top = {"kind": kind, "a": "-.2 0 0", "b": ".2 0 0", "side": "0 .1 0"}
    assert _same_path(top, {**top, "a": "-.21 .01 0"})
    assert not _same_path(top, {**top, "side": "0 -.1 0"})


@pytest.mark.parametrize("kind", ["cylinder", "sphere"])
def test_the_long_way_round_is_another_path_in_the_same_direction(kind: str) -> None:
    """The end points of an arc over half a turn lie on the side away from its middle."""
    short = {"kind": kind, "a": "-.04 -.2 0", "b": "-.04 .2 0", "side": "-.1 0 0"}
    long = {"kind": kind, "a": "-.15 .02 0", "b": "-.15 -.02 0", "side": ".1 0 0"}
    assert not _same_path(short, long)
    assert _same_path(long, {**long, "a": "-.16 .02 0"})


def test_a_path_over_another_wrap_geom_is_another_path() -> None:
    """Each path engages one geom, passes it on the same side and has five points."""
    xml = """<mujoco><worldbody><geom name="one" type="cylinder" size=".05 .2" pos="-.2 0 0"/>
    <geom name="two" type="cylinder" size=".05 .2" pos=".2 0 0"/>
    <site name="a" pos="-.4 {a} 0"/><site name="m" pos="0 -.01 0"/><site name="c" pos=".4 {c} 0"/></worldbody>
    <tendon><spatial name="t"><site site="a"/><geom geom="one"/><site site="m"/><geom geom="two"/><site site="c"/></spatial></tendon></mujoco>"""
    paths = []
    for a, c in ((-0.01, 0.2), (0.2, -0.01)):
        model = mujoco.MjSpec.from_string(xml.format(a=a, c=c)).compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        assert data.ten_wrapnum[0] == 5
        paths.append([_tendon_paths(model, data)])
    assert not _same_paths(*paths)[0, 0]
    assert _same_paths(paths[0], paths[0])[0, 0]


def _per_body_factors(spec: mujoco.MjSpec, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {name: rng.uniform(0.9, 1.1, 3) for name in _names(spec)}


@mujoco_3_wrap_rule
def test_a_median_over_other_paths_does_not_replace_a_smooth_ratio() -> None:
    """The ratio of PECM1 changes smoothly with the factors, and its one pose with the same point count takes another way."""
    spec = _fullbody()
    factors = _per_body_factors(spec, seed=0)
    skipped = scale_report(spec, factors).skipped
    assert not any("PECM1_tendon:" in item and "changes its path" in item for item in skipped)
    assert any("PECM1_tendon:" in item and "no sampled pose" in item for item in skipped)
    # A real change of path in the default pose still gives way to the median.
    assert any("RI2_tendon_l:" in item and "changes its path" in item for item in skipped)
    reference = spec.copy().compile()
    model = scale_spec(spec, factors).compile()
    data, scaled_data = mujoco.MjData(reference), mujoco.MjData(model)
    assemble_qpos(reference, data)
    assemble_qpos(model, scaled_data)
    tendon, muscle = reference.tendon("PECM1_tendon").id, reference.actuator("PECM1").id
    np.testing.assert_allclose(
        model.actuator_lengthrange[muscle] / reference.actuator_lengthrange[muscle],
        scaled_data.ten_length[tendon] / data.ten_length[tendon],
        rtol=1e-9,
    )


def test_an_unchanged_path_keeps_its_ratio_however_far_from_other_poses() -> None:
    """Without a wrap, this ratio is 1.6 in the default pose and about 1.3 in the others, and all are right."""
    spec = mujoco.MjSpec.from_string("""<mujoco><compiler angle="radian"/><worldbody><body name="p"><geom size=".01"/><site name="a" pos=".5 0 0"/>
        <body name="c"><joint axis="0 0 1" range="1.2 2"/><geom size=".01"/><site name="b" pos=".5 .2 0"/></body>
        </body></worldbody><tendon><spatial name="t"><site site="a"/><site site="b"/></spatial></tendon></mujoco>""")
    reference = spec.copy().compile()
    data = mujoco.MjData(reference)
    scaled = scale_spec(spec, {"p": (1.5, 1.0, 1.0)}).compile()
    scaled_data = mujoco.MjData(scaled)
    ratios = []
    for q in (0.0, 1.6):
        data.qpos[0] = scaled_data.qpos[0] = q
        mujoco.mj_forward(reference, data)
        mujoco.mj_forward(scaled, scaled_data)
        ratios.append(scaled_data.ten_length[0] / data.ten_length[0])
    assert ratios[0] > 1.1 * ratios[1]
    assert not scale_report(spec, {"p": (1.5, 1.0, 1.0)}).skipped


def test_the_report_names_tendons_with_no_matching_pose() -> None:
    spec = _fullbody()
    skipped = scale_report(spec, _per_body_factors(spec, seed=2)).skipped
    named = {item.split()[1].rstrip(":") for item in skipped if "no sampled pose" in item}
    assert {f"LTpT_T{i}_{side}_tendon" for i in range(1, 6) for side in "rl"} <= named


def test_mass_scales_with_volume_and_strength_is_kept() -> None:
    ref = _leg().compile()
    model = scale_spec(_leg(), {"thigh": 1.2}).compile()
    thigh = ref.body("thigh").id
    np.testing.assert_allclose(model.body_mass[thigh], 1.2**3 * ref.body_mass[thigh])
    total = scale_spec(_leg(), {"thigh": 1.2}, total_mass=7.5).compile()
    np.testing.assert_allclose(total.body_mass.sum(), 7.5)
    # force="-1": the peak force comes from the mass, so scaling must freeze it first.
    same = scale_spec(_leg(), {"thigh": 1.2, "shank": 1.2}).compile()
    np.testing.assert_allclose(_peak_force(same), _peak_force(ref))


def test_active_and_passive_peak_forces_resolve_independently() -> None:
    spec = myo_sim.load_spec("myoelbow")
    act0, act1 = spec.actuators[0], spec.actuators[1]
    gain0, bias0 = np.array(act0.gainprm), np.array(act0.biasprm)
    gain0[2], gain0[3], bias0[2] = -1.0, 200.0, 20.0
    act0.gainprm, act0.biasprm = gain0, bias0
    gain1, bias1 = np.array(act1.gainprm), np.array(act1.biasprm)
    gain1[2], bias1[2], bias1[3] = 150.0, -1.0, 120.0
    act1.gainprm, act1.biasprm = gain1, bias1

    ref = spec.copy().compile()
    body_name = next(b.name for b in spec.bodies[1:] if b.name and ref.body(b.name).mass[0] > 0)
    scaled = scale_spec(spec, {body_name: 1.1}).compile()

    expected_active_0 = 200.0 / max(float(ref.actuator_acc0[0]), mujoco.mjMINVAL)
    expected_passive_1 = 120.0 / max(float(ref.actuator_acc0[1]), mujoco.mjMINVAL)
    np.testing.assert_allclose(scaled.actuator_gainprm[0, 2], expected_active_0)
    np.testing.assert_allclose(scaled.actuator_biasprm[0, 2], 20.0)
    np.testing.assert_allclose(scaled.actuator_gainprm[1, 2], 150.0)
    np.testing.assert_allclose(scaled.actuator_biasprm[1, 2], expected_passive_1)


@pytest.mark.parametrize("total,expected", [(None, [80, 20]), (50, [40, 10])])
def test_compiler_total_mass_is_resolved_before_scaling(total: float | None, expected: list[float]) -> None:
    spec = mujoco.MjSpec.from_string("""<mujoco><compiler settotalmass="30"/>
        <worldbody><body name="a"><geom size=".1" mass="1"/>
        <body name="b"><geom size=".1" mass="2"/></body></body></worldbody></mujoco>""")
    np.testing.assert_allclose(scale_spec(spec, {"a": 2}, total_mass=total).compile().body_mass[1:], expected)


ALIGNED_XML = """<mujoco><compiler {compiler}/><worldbody><body name="b" pos="0 0 1"><freejoint {joint}/>
<inertial mass="1" pos=".1 .2 .3" diaginertia=".1 .2 .25" {iquat}/><geom name="g" type="box" size=".1 .2 .3" pos=".1 0 0"/><site name="s" pos="0 0 .1"/>
</body></worldbody></mujoco>"""


def _world_state(model: mujoco.MjModel) -> dict[str, np.ndarray]:
    """Where the mass and the shapes of body ``b`` are, whichever frame the compiler chose for it."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rot = data.ximat[1].reshape(3, 3)
    return {
        "mass": model.body_mass[1],
        "com": data.xipos[1],
        "inertia": rot @ np.diag(model.body_inertia[1]) @ rot.T,
        "geom": data.geom_xpos[0],
        "site": data.site_xpos[0],
    }


@pytest.mark.parametrize("iquat", ["", 'euler="20 30 40"'])
@pytest.mark.parametrize(
    "aligned",
    [{"compiler": 'alignfree="true"', "joint": ""}, {"compiler": "", "joint": 'align="true"'}],
    ids=["compiler", "joint"],
)
@pytest.mark.parametrize("scales,total_mass", [({"b": (1.2, 1.0, 0.8)}, None), ({"b": 1.5}, None), ({}, 3.0)])
def test_alignfree_scales_like_the_unaligned_body(iquat: str, aligned: dict, scales: dict, total_mass: float | None) -> None:
    """An aligned body's compiled inertial frame is its own frame; scaling must use the authored one."""
    spec = mujoco.MjSpec.from_string(ALIGNED_XML.format(iquat=iquat, **aligned))
    twin = mujoco.MjSpec.from_string(ALIGNED_XML.format(iquat=iquat, compiler="", joint=""))
    assert not np.any(spec.copy().compile().body_ipos[1]) and np.any(twin.copy().compile().body_ipos[1])
    model = scale_spec(spec, scales, total_mass=total_mass).compile()
    assert not np.any(model.body_ipos[1])  # still aligned
    state, expected = _world_state(model), _world_state(scale_spec(twin, scales, total_mass=total_mass).compile())
    for key in expected:
        np.testing.assert_allclose(state[key], expected[key], atol=1e-9, err_msg=key)


BOUNDED_XML = """<mujoco><compiler boundmass=".95" boundinertia=".05"/><worldbody><body name="segment"><joint/>
    <inertial pos=".01 .02 .03" euler="20 10 30" mass="1" diaginertia=".05 .06 .07"/></body></worldbody></mujoco>"""


@pytest.mark.parametrize("attached", [False, True])
def test_report_identifies_active_compiler_floors(attached: bool) -> None:
    spec = mujoco.MjSpec.from_string(BOUNDED_XML)
    if attached:
        spec = _in_scene(spec)
    factors = {"segment": (1.1, 0.8, 0.9)}
    report = scale_report(spec, factors)
    scaled = scale_spec(spec, factors).compile()
    assert scaled.body_mass[1] == 0.95 and scaled.body_inertia[1].min() == 0.05
    assert any("segment" in item and "boundmass" in item for item in report.skipped)
    assert any("segment" in item and "boundinertia" in item for item in report.skipped)
    assert not scale_report(spec, {"segment": 1.1}).skipped


def test_total_mass_checks_the_compiled_subject_after_normalization() -> None:
    spec = _in_scene(mujoco.MjSpec.from_string(BOUNDED_XML))
    spec.worldbody.add_body(name="prop").add_geom(size=[0.1, 0, 0], mass=3)
    with pytest.raises(ValueError, match="total_mass.*boundmass"):
        scale_spec(spec, {"segment": 1}, total_mass=0.75)
    # Normalization can lift a scaled body above its floor. Scenery stays separate.
    model = scale_spec(spec, {"segment": 0.95}, total_mass=2).compile()
    np.testing.assert_allclose(model.body("segment").mass, 2)
    np.testing.assert_allclose(model.body("prop").mass, 3)


def test_inertia_from_geoms_cannot_overrule_the_scaled_inertia() -> None:
    xml = """<mujoco><compiler inertiafromgeom="true"/><worldbody><body name="a"><inertial pos="0 0 0" mass="5" diaginertia="1 1 1"/>
      <geom size=".1" mass="1"/></body></worldbody></mujoco>"""
    ref = mujoco.MjSpec.from_string(xml).compile()
    scaled = scale_spec(mujoco.MjSpec.from_string(xml), {"a": 2}).compile()
    np.testing.assert_allclose(scaled.body_mass[1], 8 * ref.body_mass[1])
    np.testing.assert_allclose(scaled.body_inertia[1], 32 * ref.body_inertia[1])


def _clearance(model: mujoco.MjModel, qpos: np.ndarray, floor: str) -> float:
    """Signed distance of the subject's collision geoms to the floor (MuJoCo's collider)."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    plane = model.geom(floor).id
    return min(
        mujoco.mj_geomDistance(model, data, g, plane, 10.0, None)
        for g in range(model.ngeom)
        if model.geom_bodyid[g] > 0 and (model.geom_contype[g] or model.geom_conaffinity[g])
    )


@pytest.mark.parametrize("scales", [{"root": 1.2, "foot": (1.1, 1.3, 1.25)}, {"foot": 0.8}])
def test_every_pose_keeps_its_ground_clearance(scales: dict) -> None:
    """qpos0 and each keyframe are aligned on their own, not by qpos0's offset."""
    spec = mujoco.MjSpec.from_string(GROUND_XML)
    ref = spec.copy().compile()
    model = scale_spec(spec, scales).compile()
    for nominal, scaled in [(ref.qpos0, model.qpos0), *zip(ref.key_qpos, model.key_qpos)]:
        assert _clearance(model, scaled, "floor") == pytest.approx(_clearance(ref, nominal, "floor"), abs=1e-9)
        np.testing.assert_array_equal(np.delete(scaled, 2), np.delete(nominal, 2))  # only the root height changes


def test_root_alignment_works_in_nested_rotated_frames() -> None:
    spec = mujoco.MjSpec.from_string("""<mujoco><worldbody>
        <geom name="floor" type="plane" size="2 2 .01"/>
        <frame pos=".1 .2 .3" euler="20 30 40"><frame pos=".1 .1 .1" euler="-10 20 30">
        <body name="root" pos="0 0 1"><freejoint/><geom name="sole" type="box" size=".1 .2 .3"/></body>
        </frame></frame></worldbody></mujoco>""")
    ref = spec.copy().compile()
    model = scale_spec(spec, {"root": (1.2, 0.9, 1.1)}).compile()
    assert _clearance(model, model.qpos0, "floor") == pytest.approx(_clearance(ref, ref.qpos0, "floor"), abs=1e-9)
    np.testing.assert_allclose(model.qpos0[:2], ref.qpos0[:2], atol=1e-12)


def test_full_body_keeps_its_clearance() -> None:
    spec = _fullbody()
    ref = spec.copy().compile()
    model = scale_spec(spec, {b: 1.1 for b in _names(spec)}).compile()
    assert _clearance(model, model.qpos0, "floor") == pytest.approx(_clearance(ref, ref.qpos0, "floor"), abs=1e-6)


@pytest.mark.parametrize(
    "kind,size,euler,extent",
    [
        ("sphere", ".1", "0 0 0", 0.1),
        ("capsule", ".1 .2", "0 0 0", 0.3),
        ("cylinder", ".1 .2", "0 0 0", 0.2),
        ("ellipsoid", ".1 .2 .3", "0 0 0", 0.3),
        ("box", ".1 .2 .3", "0 0 0", 0.3),
        ("capsule", ".1 .2", "0 45 0", 0.1 + 0.2 / np.sqrt(2)),
        ("cylinder", ".1 .2", "0 45 0", 0.3 / np.sqrt(2)),
        ("ellipsoid", ".1 .2 .3", "0 45 0", np.sqrt(0.05)),
        ("box", ".1 .2 .3", "0 45 0", 0.4 / np.sqrt(2)),
    ],
)
def test_geom_bottom_is_the_support_of_each_shape(kind: str, size: str, euler: str, extent: float) -> None:
    model = mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody><body pos="0 0 1"><freejoint/>
        <geom type="{kind}" size="{size}" euler="{euler}"/></body></worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    assert _geom_bottom(model, data, 0) == pytest.approx(1 - extent)


def test_geom_bottom_uses_the_transformed_mesh_vertices() -> None:
    model = mujoco.MjModel.from_xml_string("""<mujoco><asset><mesh name="tetra" vertex="0 0 0 1 0 0 0 2 0 0 0 3"/></asset>
        <worldbody><body pos="0 0 1"><freejoint/><geom type="mesh" mesh="tetra" pos="0 0 -.2" euler="0 45 0"/></body>
        </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    # The authored vertex (1, 0, 0) is lowest after the turn about y.
    assert _geom_bottom(model, data, 0) == pytest.approx(1 - 0.2 - 1 / np.sqrt(2), abs=2e-7)


def _leg_in_scene(with_agent: bool) -> mujoco.MjSpec:
    """The leg next to a heavy static prop and, optionally, a free-floating agent."""
    spec = _leg()
    spec.worldbody.add_body(name="prop", pos=[1, 0, 0]).add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.2, 0.2], mass=40.0
    )
    if with_agent:
        agent = spec.worldbody.add_body(name="agent", pos=[-1, 0, 1])
        agent.add_freejoint()
        agent.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.1, 0, 0], mass=60.0)
    return spec


@pytest.mark.parametrize("scales,with_agent", [({"thigh": 1.2}, True), ({"thigh": 1.0}, True), ({}, False)])
def test_total_mass_rescales_only_the_subject(scales: dict[str, float], with_agent: bool) -> None:
    """Static scenery and other agents in a composed scene keep their mass."""
    spec = _leg_in_scene(with_agent)
    ref = spec.copy().compile()
    model = scale_spec(spec, scales, total_mass=7.5).compile()
    subject = [model.body(name).id for name in ("thigh", "shank")]
    np.testing.assert_allclose(model.body_mass[subject].sum(), 7.5)
    for name in ("prop", "agent") if with_agent else ("prop",):
        np.testing.assert_allclose(model.body(name).mass, ref.body(name).mass)


def test_total_mass_without_a_named_subject_must_be_unambiguous() -> None:
    with pytest.raises(ValueError, match="ambiguous"):
        scale_spec(_leg_in_scene(with_agent=True), {}, total_mass=7.5)


def _shared_mesh_leg() -> mujoco.MjSpec:
    spec = _leg()
    spec.body("shank").add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="cube")
    return spec


def _welded_leg() -> mujoco.MjSpec:
    spec = _leg()
    spec.add_equality(type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="shank", name2="world")
    return spec


FITTED_XML = """<mujoco><asset><mesh name="cube" vertex="-.1 -.2 -.3 .1 -.2 -.3 .1 .2 -.3 -.1 .2 -.3 -.1 -.2 .3 .1 -.2 .3 .1 .2 .3 -.1 .2 .3"/></asset>
<worldbody><body name="b"><joint axis="0 1 0"/><geom name="fit" type="box" mesh="cube"/></body>{other}</worldbody></mujoco>"""
FITTED_AND_MESH = '<body name="c" pos="1 0 0"><joint axis="0 1 0"/><geom type="mesh" mesh="cube"/></body>'
TWO_FITTED = '<body name="c" pos="1 0 0"><joint axis="0 1 0"/><geom type="ellipsoid" mesh="cube"/></body>'

HFIELD_XML = """<mujoco><asset><hfield name="h" nrow="3" ncol="3" size="1 1 .1 .1"/></asset>
<worldbody><body name="a"><geom size=".1"/></body>
<body name="b" pos="0 0 1"><geom type="hfield" hfield="h"/></body></worldbody></mujoco>"""

TWO_AGENTS_XML = """<mujoco><compiler settotalmass="30"/><worldbody>
<body name="a"><freejoint/><geom size=".1" mass="1"/></body>
<body name="b" pos="1 0 0"><freejoint/><geom size=".1" mass="2"/></body>
</worldbody></mujoco>"""

FUSED_XML = """<mujoco><compiler fusestatic="true"/><worldbody>
<body name="a"><joint/><geom size=".1"/><body name="b"><geom size=".1"/></body></body></worldbody></mujoco>"""

FLEX_XML = """<mujoco><worldbody><body name="a"><geom size=".1"/></body><body name="b" pos="1 0 0"><geom size=".1"/></body>
<body name="c" pos="0 1 0"><geom size=".1"/></body></worldbody>
<deformable><flex name="f" dim="2" body="a b c" vertex="0 0 0 0 0 0 0 0 0" element="0 1 2"><edge damping="1"/></flex></deformable></mujoco>"""


@pytest.mark.parametrize(
    "make,scales,total_mass,error",
    [
        (_shared_mesh_leg, {"thigh": 1.1}, None, NotImplementedError),
        (_shared_mesh_leg, {"thigh": 1.1, "shank": 1.2}, None, NotImplementedError),
        (_welded_leg, {"shank": 1.1}, None, NotImplementedError),
        (lambda: mujoco.MjSpec.from_string(HFIELD_XML), {"a": 1.1, "b": 1.1}, None, NotImplementedError),
        (lambda: mujoco.MjSpec.from_string(FITTED_XML.format(other=FITTED_AND_MESH)), {"b": 1.1}, None, NotImplementedError),
        (lambda: mujoco.MjSpec.from_string(FITTED_XML.format(other=FITTED_AND_MESH)), {"c": 1.1}, None, NotImplementedError),
        (lambda: mujoco.MjSpec.from_string(FITTED_XML.format(other=TWO_FITTED)), {"b": 1.1}, None, NotImplementedError),
        (
            lambda: mujoco.MjSpec.from_string(FITTED_XML.format(other=TWO_FITTED)),
            {"b": 1.1, "c": 1.2},
            None,
            NotImplementedError,
        ),
        (lambda: mujoco.MjSpec.from_string(FUSED_XML), {"a": 1.1}, None, NotImplementedError),
        (lambda: mujoco.MjSpec.from_string(FUSED_XML), {}, 5.0, NotImplementedError),
        (lambda: mujoco.MjSpec.from_string(FLEX_XML), {"a": 1.1}, None, NotImplementedError),
        (lambda: mujoco.MjSpec.from_string(TWO_AGENTS_XML), {}, 50.0, ValueError),
    ],
    ids=[
        "mesh-also-unscaled",
        "mesh-scaled-twice",
        "connect",
        "height-field",
        "fitted-mesh-also-unscaled",
        "mesh-of-a-fitted-geom-also-unscaled",
        "two-fitted-one-unscaled",
        "two-fitted-scaled-differently",
        "fusestatic",
        "fusestatic-total-mass",
        "flex",
        "ambiguous-mass",
    ],
)
def test_refused_scaling_leaves_the_spec_unchanged(
    make: Callable[[], mujoco.MjSpec], scales: dict, total_mass: float | None, error: type[Exception]
) -> None:
    """Everything that can refuse a scaling is checked before the first edit."""
    spec = make()
    xml, before = spec.to_xml(), _model_bytes(spec.copy().compile())
    with pytest.raises(error):
        scale_spec(spec, scales, total_mass=total_mass)
    assert spec.to_xml() == xml
    assert _model_bytes(spec.copy().compile()) == before


WELD_XML = """<mujoco><worldbody>
<body name="arm" pos="0 0 1"><joint axis="0 1 0"/><geom size=".05"/>
  <body name="forearm" pos="0 0 -.4"><geom size=".01"/>
    <body name="hand" pos=".1 0 0"><joint axis="1 0 0"/><geom size=".01"/></body>
    <body name="thumb" pos="0 .1 0"><geom size=".01"/></body>
  </body>
  <body name="other" pos="0 .2 0"><geom size=".01"/></body>
</body>
<body name="tool" pos="0 0 .6"><freejoint/><geom size=".05"/></body>
</worldbody><equality><weld name="grip" {weld}/></equality></mujoco>"""


def _equality_residual(model: mujoco.MjModel) -> float:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return float(np.abs(data.efc_pos[data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY]).max())


@pytest.mark.parametrize(
    "bodies,scales",
    [
        ('body1="forearm" body2="tool"', {"arm": 2.0}),  # an unscaled child of a scaled body
        ('body1="hand" body2="tool"', {"arm": 2.0}),
        ('body1="hand" body2="other"', {"arm": 2.0}),
    ],
    ids=["child", "grandchild", "across-the-scaled-body"],
)
def test_a_weld_with_a_relpose_is_refused_when_the_scaling_moves_it(bodies: str, scales: dict) -> None:
    spec = mujoco.MjSpec.from_string(WELD_XML.format(weld=f'{bodies} relpose="0 0 0 1 0 0 0"'))
    with pytest.raises(NotImplementedError, match="grip.*relpose"):
        scale_spec(spec, scales)


def test_an_explicit_weld_below_the_scaled_bodies_stays() -> None:
    """Both bodies follow the unscaled forearm, so their relative pose does not change."""
    spec = mujoco.MjSpec.from_string(WELD_XML.format(weld='body1="hand" body2="thumb" relpose="-.1 .1 0 1 0 0 0"'))
    scaled = scale_spec(spec, {"arm": 2.0}).compile()
    np.testing.assert_allclose(_equality_residual(scaled), 0.0, atol=1e-12)


def test_a_weld_without_a_relpose_starts_satisfied() -> None:
    spec = mujoco.MjSpec.from_string(WELD_XML.format(weld='body1="forearm" body2="tool"'))
    scaled = scale_spec(spec, {"arm": 2.0}).compile()
    np.testing.assert_allclose(_equality_residual(scaled), 0.0, atol=1e-12)


def test_a_root_lifted_by_scaling_refuses_an_explicit_weld_to_another_tree() -> None:
    """Root alignment moves a free-floating subject, so a weld fixed to the world would start off."""
    xml = """<mujoco><worldbody><body name="root" pos="0 0 1"><freejoint/><geom size=".1"/>
    <body name="foot" pos="0 0 -.5"><joint axis="0 1 0"/><geom size=".1"/></body></body></worldbody>
    <equality><weld name="pin" body1="root" {relpose}/></equality></mujoco>"""
    with pytest.raises(NotImplementedError, match="pin.*relpose"):
        scale_spec(mujoco.MjSpec.from_string(xml.format(relpose='relpose="0 0 1 1 0 0 0"')), {"foot": 1.2})
    scaled = scale_spec(mujoco.MjSpec.from_string(xml.format(relpose="")), {"foot": 1.2}).compile()
    np.testing.assert_allclose(_equality_residual(scaled), 0.0, atol=1e-12)


def test_refusals_name_what_they_refuse() -> None:
    with pytest.raises(NotImplementedError, match="cube"):
        scale_spec(_shared_mesh_leg(), {"thigh": 1.1})
    with pytest.raises(NotImplementedError, match="connect/weld"):
        scale_spec(_welded_leg(), {"shank": 1.1})


def test_site_anchored_weld_follows_its_sites() -> None:
    xml = """<mujoco><worldbody><body name="a"><joint type="slide" axis="1 0 0"/><geom size=".1"/><site name="s" pos=".1 0 0"/></body>
      <site name="w" pos=".1 0 0"/></worldbody><equality><weld site1="s" site2="w"/></equality></mujoco>"""
    model = scale_spec(mujoco.MjSpec.from_string(xml), {"a": 2}).compile()
    np.testing.assert_allclose(model.site("s").pos, [0.2, 0, 0])


@pytest.mark.parametrize("scaled", [scale_spec, scale_report])
def test_one_number_for_scales_is_a_type_error(scaled: Callable) -> None:
    with pytest.raises(TypeError, match="not float.*inherited_scales"):
        scaled(_leg(), 0.9)


def test_scales_may_be_mapping_like() -> None:
    """An ``ml_collections.ConfigDict`` has ``items`` and iterates over its keys, but is no ``Mapping``."""

    class Config:
        def __init__(self, scales: dict) -> None:
            self.scales = scales

        def __iter__(self) -> Iterator[str]:
            return iter(self.scales)

        def items(self) -> ItemsView:
            return self.scales.items()

    scales = dict.fromkeys(filter(None, _names(_leg())), 1.1)
    models = [scale_spec(_leg(), given).compile() for given in (scales, Config(scales))]
    np.testing.assert_array_equal(models[0].body_pos, models[1].body_pos)
    assert models[0].body_mass.sum() > _leg().compile().body_mass.sum()


def test_unknown_bodies_and_bad_values_are_refused() -> None:
    with pytest.raises(KeyError, match="nope"):
        scale_spec(_leg(), {"nope": 1.1})
    with pytest.raises(KeyError, match="world"):
        scale_spec(_leg(), {"world": 1.0})


@pytest.mark.parametrize("factor", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_invalid_factors_and_masses_are_refused(factor: float) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        scale_spec(_leg(), {"thigh": [1.0, factor, 1.0]})
    with pytest.raises(ValueError, match="total_mass must be finite and positive"):
        scale_spec(_leg(), {"thigh": 1.2}, total_mass=factor)


def test_segment_factors() -> None:
    np.testing.assert_array_equal(segment_factors("y", 1.2, 0.9), [0.9, 1.2, 0.9])
    with pytest.raises(ValueError, match="long_axis"):
        segment_factors("w", 1.0, 1.0)
    ref = _myolegs().compile()
    scaled = scale_spec(_myolegs(), {"femur_r": segment_factors("y", 1.2, 1.0)}).compile()
    tibia = ref.body("tibia_r").id
    np.testing.assert_allclose(scaled.body_pos[tibia, 1], 1.2 * ref.body_pos[tibia, 1])
    femur_l = ref.body("femur_l").id
    np.testing.assert_allclose(scaled.body_pos[femur_l], ref.body_pos[femur_l])


def test_report_lists_what_is_approximated_and_skipped(tmp_path: Path) -> None:
    spec = _digit()
    report = scale_report(spec, {"middle": (1.1, 1.0, 0.9), "proximal": 1.2})
    assert report.bodies_scaled == 2
    assert any("angle_spring" in item for item in report.skipped)
    assert not any("retinacular" in item for item in report.skipped)
    uniform = scale_report(_leg(), {"thigh": 1.2, "shank": 1.2})
    assert not uniform.approximated_geoms
    rotated = scale_report(_leg(), {"thigh": (1.2, 1.0, 0.9)})
    assert "wrap" in rotated.approximated_geoms and "thigh_cap" in rotated.approximated_geoms
    aligned = mujoco.MjSpec.from_string("""<mujoco><worldbody><body name="b"><joint/><geom name="box" type="box" size=".1 .2 .3" euler="0 0 90"/>
        </body></worldbody></mujoco>""")
    assert not scale_report(aligned, {"b": (1.2, 1.0, 0.9)}).approximated_geoms
    tilted = mujoco.MjSpec.from_string("""<mujoco><worldbody><body name="b"><joint/><geom name="box" type="box" size=".1 .2 .3" euler="0 0 30"/>
        </body></worldbody></mujoco>""")
    assert scale_report(tilted, {"b": (1.2, 1.0, 0.9)}).approximated_geoms == ["box"]
    path = _scale_set(tmp_path / "scales.xml", {"femur_r": (1.1,) * 3, "unknown_segment": (1.1,) * 3})
    assert any("unknown_segment" in item for item in scale_report(_myolegs(), path).skipped)


@pytest.mark.parametrize(
    "euler,factors,approximate",
    [
        ("0 0 45", (1.2, 1.0, 0.9), True),  # both radial factors are equal, but the section is an ellipse
        ("0 0 30", (1.2, 1.0, 0.9), True),
        ("0 0 0", (1.2, 1.0, 0.9), True),
        ("0 0 45", (1.1, 1.1, 0.9), False),  # a circle stays a circle
        ("0 30 0", (1.1, 1.1, 0.9), True),
    ],
)
def test_report_lists_a_cylinder_whose_section_stops_being_a_circle(euler: str, factors: tuple, approximate: bool) -> None:
    spec = mujoco.MjSpec.from_string(f"""<mujoco><worldbody><body name="b"><joint/>
        <geom name="g" type="cylinder" size=".1 .2" euler="{euler}"/></body></worldbody></mujoco>""")
    assert scale_report(spec, {"b": factors}).approximated_geoms == (["g"] if approximate else [])


def test_rajagopal_segments_map_onto_myofullbody(tmp_path: Path) -> None:
    spec = _fullbody()
    assert _segments_for(spec).keys() == _COMPOSED_SEGMENTS.keys()
    scales = {
        "torso": np.full(3, 1.1),
        "hand_r": np.full(3, 0.9),
        "femur_r": np.array([1.0, 1.2, 1.0]),
        "humerus_l": np.full(3, 1.05),
    }
    resolved = _body_factors(spec, scales, _COMPOSED_SEGMENTS)
    resolved = {name: s for name, s in resolved.items() if not np.array_equal(s, np.ones(3))}
    np.testing.assert_array_equal(resolved["lumbar5"], [1.1] * 3)
    np.testing.assert_array_equal(resolved["humphant_r"], [1.1] * 3)  # shoulder helpers follow the torso
    np.testing.assert_array_equal(resolved["head"], [1.1] * 3)
    np.testing.assert_array_equal(resolved["femur_r"], [1.0, 1.2, 1.0])
    assert "tibia_r" not in resolved and "sacrum" not in resolved and "pelvis" not in resolved  # missing segments stay
    hand = [name for name, s in resolved.items() if np.array_equal(s, [0.9] * 3)]
    assert len(hand) == 27 and "lunate_r" in hand
    model = scale_spec(spec, _scale_set(tmp_path / "scales.xml", {"torso": (1.1,) * 3, "hand_r": (0.9,) * 3})).compile()
    data = mujoco.MjData(model)
    for _ in range(100):
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos))


def test_opensim_file_scales_the_mapped_bodies(tmp_path: Path) -> None:
    spec = _myolegs()
    segments = {"femur_r": (1.04, 1.08, 1.02), "tibia_l": (0.97,) * 3}
    by_file = scale_spec(spec, _scale_set(tmp_path / "scales.xml", segments), total_mass=70).compile()
    by_body = scale_spec(spec, {"Full Body": 1.0, "femur_r": segments["femur_r"], "tibia_l": 0.97}, total_mass=70).compile()
    np.testing.assert_allclose(by_file.body_mass, by_body.body_mass, rtol=1e-12)
    np.testing.assert_array_equal(by_file.site_pos, by_body.site_pos)
    np.testing.assert_allclose(by_file.body_mass.sum(), 70)
    with pytest.raises(ValueError, match="No OpenSim segment mapping"):
        scale_spec(_leg(), tmp_path / "scales.xml")


def test_opensim_factors_land_on_the_right_axes_of_z_up_bodies() -> None:
    """OpenSim's frames are y-up; the root of the composed models is z-up with a lateral x."""
    spec = _fullbody()
    pelvis = np.array([1.1, 1.2, 1.3])
    resolved = _body_factors(spec, {"pelvis": pelvis}, _COMPOSED_SEGMENTS)
    np.testing.assert_array_equal(resolved["Full Body"], [1.3, 1.1, 1.2])
    for body in ("sacrum", "pelvis"):
        np.testing.assert_array_equal(resolved[body], pelvis)
    np.testing.assert_array_equal(resolved["myolegs_root"], [1.3, 1.1, 1.2])


def test_segment_axis_maps_match_the_model_frames() -> None:
    """Each first body's axes lie along the OpenSim axes its map names; the femur frame is OpenSim's."""
    model = _fullbody().compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    opensim = data.xmat[model.body("femur_r").id].reshape(3, 3)
    for segment, (bodies, axes) in _COMPOSED_SEGMENTS.items():
        for body in bodies:
            rot = opensim.T @ data.xmat[model.body(body).id].reshape(3, 3)
            np.testing.assert_allclose(np.abs(rot).max(axis=0), 1.0, atol=1e-5, err_msg=segment)
            assert tuple(np.argmax(np.abs(rot), axis=0)) == axes, segment


@pytest.mark.parametrize("name", ["myolegs", "myoarm_r", "myohand_r", "myohands", "myotorso_arms"])
def test_partial_models_take_the_segments_they_have(name: str, tmp_path: Path) -> None:
    spec = myo_sim.load_spec(name)
    path = _scale_set(tmp_path / "scales.xml", {segment: (1.05, 1.1, 0.95) for segment in _COMPOSED_SEGMENTS})
    report = scale_report(spec, path)
    assert report.bodies_scaled > 0
    assert np.isfinite(scale_spec(spec, path).compile().body_mass).all()


def test_standalone_leg_model_takes_its_own_axis_map(tmp_path: Path) -> None:
    spec = myo_sim.load_spec("myolegs_osl")
    if not {"root", "torso"} <= set(_names(spec)):
        pytest.skip("this tree's stand-alone leg has other body names")
    assert _segments_for(spec).keys() <= _STANDALONE_LEG_SEGMENTS.keys()
    resolved = _body_factors(spec, {"torso": np.array([1.0, 1.2, 1.0])}, _segments_for(spec))
    np.testing.assert_array_equal(resolved["torso"], [1.0, 1.0, 1.2])


def test_read_opensim_scales(tmp_path: Path) -> None:
    scale_set = tmp_path / "scale_set.xml"
    scale_set.write_text("""<OpenSimDocument Version="40000"><ScaleSet name="subject"><objects>
      <Scale name="s1"><scales> 1.1 1.2 1.3</scales><segment>femur_r</segment><apply>true</apply></Scale>
      <Scale name="s2"><scales> 0.9 0.9 0.9</scales><segment>torso</segment><apply>false</apply></Scale>
    </objects></ScaleSet></OpenSimDocument>""")
    scales = read_opensim_scales(scale_set)
    assert set(scales) == {"femur_r"}  # apply=false is skipped
    np.testing.assert_allclose(scales["femur_r"], [1.1, 1.2, 1.3])
    scaled = tmp_path / "scaled.osim"
    scaled.write_text("""<OpenSimDocument Version="40000"><Model name="m"><BodySet><objects>
      <Body name="femur_r"><attached_geometry><Mesh name="g"><scale_factors>1.05 1.05 1.05</scale_factors></Mesh></attached_geometry></Body>
    </objects></BodySet></Model></OpenSimDocument>""")
    np.testing.assert_allclose(read_opensim_scales(scaled)["femur_r"], [1.05] * 3)


def _opensim_document(path: Path, content: str) -> Path:
    path.write_text(f"<OpenSimDocument Version='40000'>{content}</OpenSimDocument>")
    return path


@pytest.mark.parametrize(
    "content",
    [
        "<ScaleTool><ModelScaler><ScaleSet><objects/></ScaleSet></ModelScaler></ScaleTool>",  # the tool's setup file
        "<Model><BodySet><objects><Body name='femur_r'/></objects></BodySet></Model>",
    ],
)
def test_an_opensim_file_without_factors_is_refused(content: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no scale factors"):
        read_opensim_scales(_opensim_document(tmp_path / "file.xml", content))


def test_an_opensim_file_of_another_model_is_refused(tmp_path: Path) -> None:
    path = _scale_set(tmp_path / "scales.xml", {"Femur_R": (1.1, 1.1, 1.1)})
    with pytest.raises(ValueError, match="Femur_R"):
        scale_report(_myolegs(), path)


def test_a_scale_set_may_apply_nothing(tmp_path: Path) -> None:
    scale = "<Scale><scales>1.1 1.1 1.1</scales><segment>femur_r</segment><apply>false</apply></Scale>"
    path = _opensim_document(tmp_path / "file.xml", f"<ScaleSet><objects>{scale}</objects></ScaleSet>")
    assert read_opensim_scales(path) == {}


def test_a_body_cannot_start_two_segments() -> None:
    segments = {"a": (("thigh",), (0, 1, 2)), "b": (("thigh",), (0, 1, 2))}
    with pytest.raises(ValueError, match="more than one segment"):
        _body_factors(_leg(), {"a": np.full(3, 1.1), "b": np.full(3, 1.2)}, segments)


@pytest.mark.parametrize("factor", [0.0, -1.0, np.nan, np.inf])
def test_malformed_factors_are_refused_even_for_missing_segments(factor: float, tmp_path: Path) -> None:
    path = _scale_set(tmp_path / "scales.xml", {"femur_r": (1.1, 1.1, 1.1), "humerus_r": (1.0, factor, 1.0)})
    with pytest.raises(ValueError, match="finite and positive"):
        scale_spec(_myolegs(), path)


def _measured(points: np.ndarray, factors: float | np.ndarray) -> np.ndarray:
    """Points scaled along the body axes, then seen from a rotated, shifted lab."""
    rot = np.zeros(9)
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(
        quat, np.array([0.3, -0.5, 1.2]) / np.linalg.norm([0.3, -0.5, 1.2]), np.linalg.norm([0.3, -0.5, 1.2])
    )
    mujoco.mju_quat2Mat(rot, quat)
    return (np.asarray(points) * factors) @ rot.reshape(3, 3).T + [0.4, -0.2, 1.1]


def test_points_spanning_three_directions_give_three_factors() -> None:
    points = np.random.default_rng(3).uniform(-0.1, 0.1, (6, 3))
    factors = np.array([1.08, 0.95, 1.12])
    by_points = scale_spec(_leg(), {"thigh": (points, _measured(points, factors))}).compile()
    by_factors = scale_spec(_leg(), {"thigh": factors}).compile()
    np.testing.assert_allclose(by_points.site_pos, by_factors.site_pos, atol=1e-9)
    np.testing.assert_allclose(by_points.geom_size, by_factors.geom_size, atol=1e-9)
    np.testing.assert_allclose(by_points.actuator_lengthrange, by_factors.actuator_lengthrange, rtol=1e-8)


def test_a_marker_pair_or_planar_points_give_one_factor() -> None:
    points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -0.4], [0.05, 0.0, -0.2]])
    measured = _measured(points, 1.07)
    expected = scale_spec(_leg(), {"thigh": 1.07}).compile()
    for count in (2, 3):  # two points: the ratio of their distances, as OpenSim's marker pairs
        model = scale_spec(_leg(), {"thigh": (points[:count], measured[:count])}).compile()
        np.testing.assert_allclose(model.site_pos, expected.site_pos, atol=1e-12)
    np.testing.assert_allclose(_fit_points("thigh", points[:2], measured[:2] + [0.0, 0.0, 0.01]), np.full(3, 1.07))


def test_measured_points_may_be_y_up_or_z_up() -> None:
    """The fit includes a rotation, so a y-up and a z-up lab agree."""
    points = np.random.default_rng(6).uniform(-0.1, 0.1, (6, 3))
    y_up = _measured(points, [1.08, 0.95, 1.12])
    z_up = y_up @ np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]).T
    np.testing.assert_allclose(_fit_points("thigh", points, z_up), [1.08, 0.95, 1.12])
    np.testing.assert_allclose(
        _fit_points("thigh", points[:2], z_up[:2]), _fit_points("thigh", points[:2], y_up[:2]), rtol=1e-12
    )


@pytest.mark.parametrize("seed", range(5))
def test_points_recover_known_factors_with_noise_free_data(seed: int) -> None:
    rng = np.random.default_rng(seed)
    points = rng.uniform(-0.1, 0.1, (8, 3))
    factors = rng.uniform(0.7, 1.4, 3)
    np.testing.assert_allclose(_fit_points("b", points, _measured(points, factors)), factors, rtol=1e-8)


def test_noisy_points_give_the_least_squares_factors() -> None:
    """SciPy minimizes the same distances, with the best rotation of every candidate from ``align_vectors``."""
    rng = np.random.default_rng(0)
    points = rng.uniform(-0.1, 0.1, (8, 3))
    measured = _measured(points, np.array([0.8, 1.2, 1.0])) + rng.normal(scale=0.005, size=points.shape)
    local, target = points - points.mean(axis=0), measured - measured.mean(axis=0)

    def error(factors: np.ndarray) -> np.ndarray:
        rotation, _ = Rotation.align_vectors(target, local * factors)
        return (rotation.apply(local * factors) - target).ravel()

    best = least_squares(error, np.ones(3), xtol=1e-15, ftol=1e-15, gtol=1e-15).x
    np.testing.assert_allclose(_fit_points("b", points, measured), best, rtol=1e-6)


def test_point_and_factor_entries_mix() -> None:
    points = np.random.default_rng(4).uniform(-0.1, 0.1, (5, 3))
    measured = _measured(points, [1.1, 1.0, 0.9])
    fitted = _fit_points("thigh", points, measured)
    np.testing.assert_allclose(fitted, [1.1, 1.0, 0.9])
    mixed = scale_spec(_leg(), {"thigh": (points, measured), "shank": 1.05}).compile()
    direct = scale_spec(_leg(), {"thigh": fitted, "shank": 1.05}).compile()
    assert _model_bytes(mixed) == _model_bytes(direct)


def test_missing_points_are_skipped_and_unfit_points_refused() -> None:
    points = np.random.default_rng(5).uniform(-0.1, 0.1, (6, 3))
    measured = _measured(points, [1.1, 1.0, 0.9])
    missing = measured.copy()
    missing[0] = np.nan  # an occluded marker
    np.testing.assert_allclose(_fit_points("thigh", points, missing), [1.1, 1.0, 0.9])
    with pytest.raises(ValueError, match="metres"):  # measured in millimetres
        scale_spec(_leg(), {"thigh": (points, 1000 * measured)})
    with pytest.raises(ValueError, match="shape"):
        scale_spec(_leg(), {"thigh": (points, measured[:3])})
    with pytest.raises(ValueError, match="two or more"):
        scale_spec(_leg(), {"thigh": (points[:1], measured[:1])})
    with pytest.raises(ValueError, match="NaN"):
        scale_spec(_leg(), {"thigh": (points, np.where(missing > 0, np.inf, 0.0))})


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("seed", range(40))
def test_swapped_points_fit_or_raise_a_value_error(seed: int) -> None:
    """Mismatched points can send the fit to zero factors, which must not surface as ``LinAlgError``."""
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(int(rng.integers(4, 9)), 3)) * 0.1
    mismatched = points[::-1] if seed % 2 else points[rng.permutation(len(points))]
    try:
        factors = _fit_points("b", points, mismatched)
    except ValueError as error:
        assert "b:" in str(error)
    else:
        assert np.all((factors >= 0.5) & (factors <= 2.0))


def test_model_digest_tracks_the_model() -> None:
    source = mujoco.MjSpec.from_string(GROUND_XML)
    scaled = model_digest(scale_spec(source, {"root": 1.1, "foot": 1.2}).compile())
    assert scaled == model_digest(scale_spec(source, {"foot": [1.2] * 3, "root": [1.1] * 3}).compile())
    changed = mujoco.MjSpec.from_string(GROUND_XML)
    changed.geom("sole").size[0] *= 2
    assert model_digest(scale_spec(changed, {"root": 1.1, "foot": 1.2}).compile()) != scaled


def test_model_digest_does_not_depend_on_where_the_assets_are(tmp_path: Path) -> None:
    tetra = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
    models = []
    for folder in ("a", "a/much/deeper/folder"):
        root = tmp_path / folder
        root.mkdir(parents=True)
        (root / "tetra.obj").write_text(tetra)
        spec = mujoco.MjSpec.from_string(f"""<mujoco><asset><mesh name="tetra" file="{(root / "tetra").as_posix()}.obj"/></asset>
            <worldbody><body name="root" pos="0 0 1"><freejoint/><geom type="mesh" mesh="tetra"/></body></worldbody></mujoco>""")
        models.append(scale_spec(spec, {"root": 1.1}).compile())
    assert models[0].paths != models[1].paths
    assert model_digest(models[0]) == model_digest(models[1])


def test_model_digest_is_stable_across_processes() -> None:
    code = f"import mujoco; from myo_sim import model_digest; print(model_digest(mujoco.MjSpec.from_string({GROUND_XML!r}).compile()))"
    result = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True, check=True)
    assert result.stdout.splitlines()[-1] == model_digest(mujoco.MjSpec.from_string(GROUND_XML).compile())


FEMUR_TIBIA = {
    "femur_r": segment_factors("y", 1.15, 0.97),
    "tibia_r": segment_factors("y", 0.92, 1.03),
    "femur_l": segment_factors("y", 1.05, 1.01),
    "tibia_l": segment_factors("y", 1.1, 0.96),
    "pelvis": (1.04, 0.98, 1.06),
    "calcn_r": segment_factors("x", 1.08, 0.98),
}


def _mirror_vaslat_side_sites(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Put the side sites of vaslat on the other side of its wraps, so it takes the long way round."""
    for side in "rl":
        for wrap in spec.tendon(f"vaslat_{side}_tendon").path:
            if wrap.sidesite is not None:
                wrap.sidesite.pos = 2 * wrap.target.pos - wrap.sidesite.pos
    return spec


@pytest.mark.parametrize(
    ("scales", "total_mass"),
    [
        ({"femur_r": 1.12, "femur_l": 1.12, "tibia_r": 0.95, "tibia_l": 0.95}, None),
        ({"femur_r": 1.08, "tibia_r": (1.0, 0.96, 1.0)}, 72.0),  # the example of docs/wiki/model-scaling.md
    ],
)
def test_refit_improves_the_normalised_length_match(scales: dict[str, object], total_mass: float | None) -> None:
    spec = _myolegs()
    reference = spec.copy().compile()
    scaled = scale_spec(spec, scales, total_mass=total_mass)
    before = check_scaled_model(scaled.copy().compile(), reference)["operating_range"]
    refitted, r2 = fit_length_ranges(scaled, reference)
    after = check_scaled_model(refitted.compile(), reference)["operating_range"]
    assert not before.passed and after.passed
    assert after.value < 0.6 * before.value
    assert set(r2) == {reference.actuator(i).name for i in range(reference.nu)}
    assert np.median(list(r2.values())) > 0.99


def test_refit_leaves_a_changed_wrap_path_to_the_check() -> None:
    """vaslat takes the long way round here, which a range cannot repair."""
    spec = _myolegs()
    reference = spec.copy().compile()
    refitted, _ = fit_length_ranges(_mirror_vaslat_side_sites(scale_spec(spec, FEMUR_TIBIA)), reference)
    result = check_scaled_model(refitted.compile(), reference)["operating_range"]
    assert not result.passed and result.value > 0.5
    assert "vaslat_r" in result.detail and "vaslat_l" in result.detail


@pytest.mark.parametrize(
    "scales",
    [
        FEMUR_TIBIA,
        {"pelvis": (1.01, 1.0, 1.0)},
        {"pelvis": (1.2, 1.0, 1.0)},
        {"pelvis": (1.0, 1.0, 1.1)},
        {"pelvis": (1.1, 1.0, 1.1)},
        {"pelvis": (1.0, 0.9, 1.0)},
    ],
)
def test_scaled_legs_keep_their_wrap_paths(scales: dict[str, object]) -> None:
    """glmax3 and iliacus took the long way round here on MuJoCo 3, when their wraps had side sites."""
    spec = _myolegs()
    reference = spec.copy().compile()
    checks = check_scaled_model(scale_spec(spec, scales).compile(), reference)
    assert checks["moment_arm_signs"].passed, checks["moment_arm_signs"].detail
    assert checks["operating_range"].value < 0.15, checks["operating_range"].detail


def test_refit_leaves_a_similarity_alone_and_the_input_unchanged() -> None:
    spec = _myolegs()
    reference = spec.copy().compile()
    scaled = scale_spec(spec, {b: 1.1 for b in _names(spec)})
    before = scaled.to_xml()
    refitted, r2 = fit_length_ranges(scaled, reference)
    assert scaled.to_xml() == before
    np.testing.assert_allclose(refitted.compile().actuator_lengthrange, 1.1 * reference.actuator_lengthrange, rtol=1e-9)
    assert min(r2.values()) > 0.999


def test_refit_keeps_the_range_of_a_muscle_that_does_not_fit() -> None:
    spec = _digit()
    reference = spec.copy().compile()
    scaled = scale_spec(spec, {"proximal": 1.1})
    refitted, r2 = fit_length_ranges(scaled, reference, min_r2=1.1)
    assert all(value <= 1.0 for value in r2.values())
    np.testing.assert_array_equal(refitted.compile().actuator_lengthrange, scaled.compile().actuator_lengthrange)


def test_checks_pass_on_the_reference_and_on_a_scaled_model() -> None:
    reference = _myolegs().compile()
    assert check_scaled_model(reference, reference).passed
    spec = _myolegs()
    assert check_scaled_model(scale_spec(spec, {b: 1.1 for b in _names(spec)}).compile(), reference).passed


def test_checks_catch_a_bad_model() -> None:
    """Each deliberate error fails its own check and only that check."""
    spec = _myolegs()
    reference = spec.copy().compile()
    good = scale_spec(spec, {b: 1.1 for b in _names(spec)})

    stale = good.copy().compile()
    stale.actuator_lengthrange[:] = reference.actuator_lengthrange  # the range of the old size
    result = check_scaled_model(stale, reference)
    assert not result["operating_range"].passed and result["moment_arm_signs"].passed and result["stability"].passed

    flipped = good.copy()
    for site in flipped.sites:
        if site.parent.name in ("pelvis", "femur_r", "femur_l", "tibia_r", "tibia_l"):
            site.pos = -np.asarray(site.pos)  # path points on the far side of each joint
    result = check_scaled_model(flipped.compile(), reference)
    assert not result["moment_arm_signs"].passed

    unstable = good.copy().compile()
    unstable.opt.timestep = 0.5
    unstable.dof_armature[:] = 0.0
    result = check_scaled_model(unstable, reference)
    assert not result["stability"].passed

    loose = good.copy()
    loose.equalities[0].solref = [10.0, 1.0]
    for eq in loose.equalities:
        eq.solref = [2.0, 1.0]
    result = check_scaled_model(loose.compile(), reference, max_constraint=1e-4)
    assert not result["constraints"].passed


def _similarity_of_the_full_body() -> tuple[mujoco.MjModel, mujoco.MjModel]:
    spec = _fullbody()
    return scale_spec(spec, {b: 1.1 for b in _names(spec)}).compile(), spec.copy().compile()


@pytest.mark.parametrize("shift,passes", [(0.5, False), (0.06, False), (0.04, True)])
def test_one_muscle_off_fails_the_operating_range(shift: float, passes: bool) -> None:
    """IO5_l is one of 416 muscles; the bound sits at 5 % of its own range."""
    model, reference = _similarity_of_the_full_body()
    muscle = model.actuator("IO5_l").id
    model.actuator_lengthrange[muscle] += shift * np.ptp(model.actuator_lengthrange[muscle])
    result = check_scaled_model(model, reference, n=40, steps=2)["operating_range"]
    assert result.passed == passes
    np.testing.assert_allclose(result.value, shift, rtol=0.02)
    assert ("IO5_l" in result.detail) == (not passes)


def test_one_flipped_muscle_fails_the_moment_arm_signs() -> None:
    """vaslat flips on two of 944 pairs of the full body here, which a pooled fraction hides."""
    spec = _fullbody()
    reference = spec.copy().compile()
    flipped = _mirror_vaslat_side_sites(spec.copy()).compile()
    result = check_scaled_model(flipped, reference, n=2, steps=2)["moment_arm_signs"]
    assert not result.passed
    assert "vaslat_r" in result.detail and "vaslat_l" in result.detail
    assert result.value == 0.0  # the knee is the one joint that it crosses with a large arm
    good = check_scaled_model(scale_spec(spec, {b: 1.1 for b in _names(spec)}).compile(), reference, n=2, steps=2)
    assert good["moment_arm_signs"].passed and good["moment_arm_signs"].value == 1.0


def test_checks_of_a_model_without_a_limited_undriven_hinge() -> None:
    """Moment arms have no joint to be measured on, so that check holds vacuously."""
    spec = mujoco.MjSpec.from_string("""<mujoco><worldbody><site name="fixed" pos="-1 0 0"/>
        <body name="b"><joint type="slide" axis="1 0 0" range="-.1 .1"/><geom size=".1"/><site name="s"/>
        <body name="c" pos="0 0 1"><joint axis="0 1 0"/><geom size=".1"/></body></body></worldbody>
        <tendon><spatial name="t"><site site="fixed"/><site site="s"/></spatial></tendon>
        <actuator><muscle tendon="t"/></actuator></mujoco>""")
    reference = spec.copy().compile()
    result = check_scaled_model(scale_spec(spec, {"b": 1.1}).compile(), reference, steps=4)
    assert result["moment_arm_signs"].passed and result["moment_arm_signs"].value == 1.0


def test_imports_are_lazy() -> None:
    code = "import sys, myo_sim; print('myo_sim.scaling' in sys.modules, 'mujoco' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True, check=True)
    assert result.stdout.split()[0] == "False"


@pytest.mark.parametrize("factor", [0.95, 1.0189, 1.05, 1.10])
def test_scaled_model_reloads_from_xml(tmp_path: Path, factor: float) -> None:
    """A uniformly scaled myofullbody written to XML loads again: flat bodies stay inside the triangle bound."""
    from myo_sim.build.compose import write_spec_xml

    spec = myo_sim.load_spec("myofullbody")
    scaled = scale_spec(spec, {b.name: factor for b in spec.bodies[1:]})
    path = tmp_path / "scaled.xml"
    write_spec_xml(scaled, path)
    mujoco.MjModel.from_xml_path(str(path))


_OSIM4_BODY = """<OpenSimDocument Version="40000"><Model name="m"><BodySet><objects>
  <Body name="femur_r">
    <FrameGeometry name="frame_geometry"><socket_frame>..</socket_frame><scale_factors>0.2 0.2 0.2</scale_factors></FrameGeometry>
    <attached_geometry>{geometries}</attached_geometry>
    <mass>9.3</mass>
  </Body>
</objects></BodySet></Model></OpenSimDocument>"""


def _mesh(name: str, factors: str) -> str:
    return f"<Mesh name='{name}'><socket_frame>..</socket_frame><scale_factors>{factors}</scale_factors></Mesh>"


def test_read_opensim_scales_ignores_the_frame_geometry(tmp_path: Path) -> None:
    """OpenSim 4 lists the frame axes (scale 0.2) before the attached geometry; only the latter scales the body."""
    path = tmp_path / "scaled.osim"
    path.write_text(_OSIM4_BODY.format(geometries=_mesh("a", "1.05 1.1 1.02") + _mesh("b", "1.05 1.10 1.020")))
    np.testing.assert_allclose(read_opensim_scales(path)["femur_r"], [1.05, 1.1, 1.02])


def test_read_opensim_scales_rejects_geometries_that_disagree(tmp_path: Path) -> None:
    path = tmp_path / "scaled.osim"
    path.write_text(_OSIM4_BODY.format(geometries=_mesh("a", "1.05 1.1 1.02") + _mesh("b", "1 1 1")))
    with pytest.raises(ValueError, match="femur_r"):
        read_opensim_scales(path)


def test_read_opensim_scales_reads_the_opensim3_visible_object(tmp_path: Path) -> None:
    path = tmp_path / "scaled.osim"
    path.write_text(
        "<OpenSimDocument Version='30000'><Model name='m'><BodySet><objects><Body name='femur_r'><VisibleObject>"
        "<scale_factors>1.05 1.1 1.02</scale_factors></VisibleObject></Body></objects></BodySet></Model></OpenSimDocument>"
    )
    np.testing.assert_allclose(read_opensim_scales(path)["femur_r"], [1.05, 1.1, 1.02])


def test_slide_joint_muscle_scales_lengthrange_at_zero_qpos0() -> None:
    spec = mujoco.MjSpec.from_string("""<mujoco><worldbody>
        <body name="rail"><geom size=".05" mass="1"/>
          <body name="slider" pos="0 0 -.2">
            <joint name="slide_j" type="slide" axis="0 0 1" limited="true" range="-.1 .1"/>
            <geom size=".04" mass="1"/>
          </body>
        </body></worldbody>
        <actuator><muscle name="m" joint="slide_j" lengthrange="-.1 .1"/></actuator></mujoco>""")
    ref = spec.copy().compile()
    scaled = scale_spec(spec, {"rail": 1.25}).compile()
    np.testing.assert_allclose(scaled.actuator_lengthrange[0], [-0.125, 0.125])
    assert check_scaled_model(scaled, ref, n=40, steps=10)["operating_range"].passed


@pytest.mark.skipif(mujoco.mj_version() < 3017000, reason="MuJoCo 3.16 does not resolve the mesh paths of attached specs")
def test_a_mesh_found_through_a_relative_meshdir_scales(tmp_path: Path) -> None:
    """The resized mesh belongs to the scene, so it needs the path that the attached spec's meshdir resolved to."""
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes" / "tetra.obj").write_text(TETRA_OBJ)
    (tmp_path / "part.xml").write_text(ATTACHED_XML.format(meshdir="meshes"))
    scene = _in_scene(mujoco.MjSpec.from_file(str(tmp_path / "part.xml")))
    ref, scaled = scene.copy().compile(), scale_spec(scene, {"b": 2.0}).compile()
    np.testing.assert_allclose(scaled.mesh_vert, 2.0 * ref.mesh_vert, rtol=1e-5)


@pytest.mark.skipif(mujoco.mj_version() < 3017000, reason="MuJoCo 3.16 does not resolve the mesh paths of attached specs")
def test_an_attached_subspec_scales_and_keeps_posix_paths() -> None:
    parent = mujoco.MjSpec()
    child = myo_sim.load_spec("myoelbow")
    parent.attach(child, prefix="e_", suffix="", frame=parent.worldbody.add_frame())
    scales = {b.name: 1.1 for b in parent.bodies[1:] if b.name}
    scaled_spec = scale_spec(parent, scales)
    for mesh in scaled_spec.meshes:
        assert "\\" not in mesh.file
    scaled = scaled_spec.compile()
    assert scaled.nmesh == parent.copy().compile().nmesh

    unnamed = mujoco.MjSpec.from_string("""<mujoco><worldbody>
        <body name="root"><geom size=".05"/><body><geom size=".03"/><body name="leaf"><geom size=".02"/></body></body></body>
        </worldbody></mujoco>""")
    assert inherited_scales(unnamed, {"root": 1.2}) == {"root": 1.2, "leaf": 1.2}
    with pytest.raises(KeyError):
        scale_spec(unnamed, {"": 1.2})


def test_boolean_factors_and_total_mass_are_rejected() -> None:
    with pytest.raises(ValueError, match="boolean"):
        scale_spec(_leg(), {"thigh": True})
    with pytest.raises(ValueError, match="finite and positive"):
        scale_spec(_leg(), {"thigh": 1.1}, total_mass=True)
    with pytest.raises(ValueError, match="boolean"):
        segment_factors("y", True, 1.0)
    with pytest.raises(ValueError, match="boolean"):
        segment_factors("y", 1.0, False)
