"""Dependency-safe joint and tendon deletion keeps the spec compilable."""

from __future__ import annotations

import mujoco
import pytest

import myo_sim
from myo_sim.build.hand import prune_arm_spec_to_hand
from myo_sim.build.spec_edit import delete_joint, delete_tendon, immobilize_subtree

XML = """
<mujoco>
  <worldbody>
    <body name="b1">
      <geom type="sphere" size="0.05"/>
      <joint name="j1" type="hinge" range="-1 1"/>
      <body name="b2" pos="0 0 0.2">
        <geom type="sphere" size="0.05"/>
        <joint name="j2" type="hinge" range="-1 1"/>
        <body name="b3" pos="0 0 0.2">
          <geom type="sphere" size="0.05"/>
          <joint name="j3" type="hinge" range="-1 1"/>
          <joint name="j4" axis="0 1 0" type="hinge" range="-1 1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <tendon>
    <fixed name="t12"><joint joint="j1" coef="1"/><joint joint="j2" coef="1"/></fixed>
    <fixed name="t34"><joint joint="j3" coef="1"/><joint joint="j4" coef="1"/></fixed>
    <fixed name="t4"><joint joint="j4" coef="1"/></fixed>
    <fixed name="t_other"><joint joint="j2" coef="1"/><joint joint="j3" coef="1"/></fixed>
  </tendon>
  <equality>
    <joint joint1="j1" joint2="j2"/>
    <joint joint1="j3" joint2="j4"/>
    <tendon tendon1="t12" tendon2="t34"/>
    <tendon tendon1="t4" tendon2="t_other"/>
  </equality>
  <actuator>
    <motor name="a_j1" joint="j1"/>
    <motor name="a_j2" joint="j2"/>
    <motor name="a_j4" joint="j4"/>
    <motor name="a_t12" tendon="t12"/>
    <motor name="a_t34" tendon="t34"/>
    <motor name="a_t_other" tendon="t_other"/>
  </actuator>
  <sensor>
    <jointpos name="s_j1" joint="j1"/>
    <jointpos name="s_j2" joint="j2"/>
    <jointpos name="s_j4" joint="j4"/>
    <tendonpos name="s_t12" tendon="t12"/>
    <tendonpos name="s_t34" tendon="t34"/>
    <tendonpos name="s_t_other" tendon="t_other"/>
    <actuatorfrc name="s_a_j1" actuator="a_j1"/>
    <actuatorfrc name="s_a_j2" actuator="a_j2"/>
    <actuatorfrc name="s_a_t12" actuator="a_t12"/>
    <actuatorfrc name="s_a_t_other" actuator="a_t_other"/>
  </sensor>
</mujoco>
"""


def _names(spec: mujoco.MjSpec) -> dict[str, set[str]]:
    return {
        "joints": {j.name for j in spec.joints},
        "tendons": {t.name for t in spec.tendons},
        "actuators": {a.name for a in spec.actuators},
        "sensors": {s.name for s in spec.sensors},
    }


def _equality_count(spec: mujoco.MjSpec, kind: mujoco.mjtEq) -> int:
    return sum(e.type == kind for e in spec.equalities)


def test_delete_tendon_removes_only_its_dependents() -> None:
    spec = mujoco.MjSpec.from_string(XML)
    delete_tendon(spec, spec.tendon("t12"))
    spec.compile()
    n = _names(spec)
    assert n["tendons"] == {"t34", "t4", "t_other"}
    assert n["actuators"] == {"a_j1", "a_j2", "a_j4", "a_t34", "a_t_other"}
    assert {"s_t12", "s_a_t12"}.isdisjoint(n["sensors"])
    assert len(n["sensors"]) == 8
    assert _equality_count(spec, mujoco.mjtEq.mjEQ_TENDON) == 1
    assert _equality_count(spec, mujoco.mjtEq.mjEQ_JOINT) == 2
    assert n["joints"] == {"j1", "j2", "j3", "j4"}


def test_unnamed_deletions_preserve_one_sided_equalities() -> None:
    spec = mujoco.MjSpec.from_string("""
    <mujoco>
      <worldbody>
        <body><joint/><geom size=".1"/></body>
        <body><joint name="j"/><geom size=".1"/></body>
      </worldbody>
      <tendon>
        <fixed><joint joint="j" coef="2"/></fixed>
        <fixed name="t"><joint joint="j" coef="1"/></fixed>
      </tendon>
      <equality>
        <joint joint1="j"/>
        <tendon tendon1="t"/>
      </equality>
    </mujoco>
    """)
    assert spec.compile().neq == 2
    delete_joint(spec, spec.joints[0])
    delete_tendon(spec, spec.tendons[0])
    model = spec.compile()
    assert (model.njnt, model.ntendon, model.neq) == (1, 1, 2)


def test_delete_joint_removes_only_its_dependents() -> None:
    spec = mujoco.MjSpec.from_string(XML)
    delete_joint(spec, spec.joint("j4"))
    spec.compile()
    n = _names(spec)
    assert n["joints"] == {"j1", "j2", "j3"}
    assert n["tendons"] == {"t12", "t_other"}
    assert n["actuators"] == {"a_j1", "a_j2", "a_t12", "a_t_other"}
    assert n["sensors"] == {"s_j1", "s_j2", "s_t12", "s_t_other", "s_a_j1", "s_a_j2", "s_a_t12", "s_a_t_other"}
    assert _equality_count(spec, mujoco.mjtEq.mjEQ_JOINT) == 1
    assert _equality_count(spec, mujoco.mjtEq.mjEQ_TENDON) == 0


def test_delete_joint_on_copied_spec_matches_fresh_spec() -> None:
    # MuJoCo < 3.11 crashed reading wrap targets of a copied spec (google-deepmind/mujoco#3406).
    fresh = mujoco.MjSpec.from_string(XML)
    copied = fresh.copy()
    for spec in (fresh, copied):
        delete_joint(spec, spec.joint("j4"))
        spec.compile()
    assert _names(copied) == _names(fresh)
    assert len(copied.equalities) == len(fresh.equalities)


def test_delete_joint_cascades_through_tendon() -> None:
    spec = mujoco.MjSpec.from_string(XML)
    delete_joint(spec, spec.joint("j1"))
    spec.compile()
    n = _names(spec)
    assert n["tendons"] == {"t34", "t4", "t_other"}
    assert "a_t12" not in n["actuators"] and "s_a_t12" not in n["sensors"]
    assert _equality_count(spec, mujoco.mjtEq.mjEQ_TENDON) == 1


def test_immobilize_subtree_returns_traversal_order() -> None:
    spec = mujoco.MjSpec.from_string(XML)
    assert immobilize_subtree(spec, spec.body("b2")) == ["j2", "j3", "j4"]
    model = spec.compile()
    n = _names(spec)
    assert n["joints"] == {"j1"}
    assert n["tendons"] == set()
    assert n["actuators"] == {"a_j1"}
    assert n["sensors"] == {"s_j1", "s_a_j1"}
    assert len(spec.equalities) == 0
    assert model.nbody == 4 and model.ngeom == 3


def test_immobilize_hand_of_composed_arm() -> None:
    spec = myo_sim.load_spec("myoarm_r")
    removed = immobilize_subtree(spec, spec.body("lunate_r"))
    model = spec.compile()
    assert {"deviation_r", "flexion_r"} <= set(removed)
    assert len(removed) == len(set(removed))
    for joint in removed:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint) < 0


@pytest.mark.parametrize(("side", "copied"), [("r", False), ("l", True)])
def test_hand_pruning_removes_dependencies_and_preserves_unrelated_elements(side: str, copied: bool) -> None:
    proximal = f"elbow_flexion_{side}"
    unused_tendon = "wrist" if copied else "unused_tendon"
    spec = mujoco.MjSpec.from_string(f"""
    <mujoco>
      <worldbody>
        <site name="origin" pos="0 .1 0"/>
        <body name="{proximal}"><joint name="{proximal}"/><geom size=".1"/>
          <body name="wrist" pos="0 0 .2">
            <joint name="wrist"/><joint name="mate" axis="0 1 0"/>
            <geom size=".1"/><site name="endpoint" pos=".1 0 0"/><site name="mate_endpoint" pos="-.1 0 0"/>
          </body>
        </body>
      </worldbody>
      <tendon>
        <fixed name="elbow_tendon"><joint joint="{proximal}" coef="1"/></fixed>
        <fixed name="{unused_tendon}"><joint joint="wrist" coef="1"/></fixed>
        <spatial name="kept_tendon"><site site="origin"/><site site="endpoint"/></spatial>
        <spatial name="mate_tendon"><site site="origin"/><site site="mate_endpoint"/></spatial>
      </tendon>
      <actuator>
        <motor name="ECRL" tendon="elbow_tendon"/>
        <motor name="unused_actuator" tendon="{unused_tendon}"/>
        <motor name="FCR" tendon="kept_tendon"/>
        <motor name="FCU" tendon="mate_tendon"/>
        <motor name="ECRB" joint="wrist"/>
      </actuator>
      <equality>
        <weld name="keep_body_weld" body1="{proximal}"/>
        <weld name="keep_wrist_body_weld" body1="wrist"/>
        <joint name="remove_elbow_equality" joint1="{proximal}"/>
        <joint name="keep_wrist_equality" joint1="wrist" joint2="mate"/>
        <tendon name="keep_tendon_equality" tendon1="kept_tendon" tendon2="mate_tendon"/>
      </equality>
      <sensor>
        <jointpos name="elbow_position" joint="{proximal}"/>
        <tendonpos name="elbow_length" tendon="elbow_tendon"/>
        <actuatorfrc name="elbow_force" actuator="ECRL"/>
        <tendonpos name="unused_length" tendon="{unused_tendon}"/>
        <actuatorfrc name="unused_force" actuator="unused_actuator"/>
        <jointpos name="wrist_position" joint="wrist"/>
        <tendonpos name="wrist_length" tendon="kept_tendon"/>
        <actuatorfrc name="wrist_force" actuator="FCR"/>
        <framepos name="wrist_body_position" objtype="body" objname="wrist" reftype="body" refname="{proximal}"/>
      </sensor>
    </mujoco>
    """)
    assert (spec.compile().nu, len(spec.sensors)) == (5, 9)
    if copied:
        spec = spec.copy()

    prune_arm_spec_to_hand(spec, side)

    model = spec.compile()
    wrist = f"wrist_{side}"
    kept_tendon = f"kept_tendon_{side}"
    kept_actuator = f"FCR_{side}"
    assert _names(spec) == {
        "joints": {wrist, f"mate_{side}"},
        "tendons": {kept_tendon, f"mate_tendon_{side}"},
        "actuators": {kept_actuator, f"FCU_{side}", f"ECRB_{side}"},
        "sensors": {"wrist_position", "wrist_length", "wrist_force", "wrist_body_position"},
    }
    assert {sensor.name: sensor.objname for sensor in spec.sensors} == {
        "wrist_position": wrist,
        "wrist_length": kept_tendon,
        "wrist_force": kept_actuator,
        "wrist_body_position": "wrist",
    }
    assert spec.sensor("wrist_body_position").refname == proximal
    assert {e.name: e.name1 for e in spec.equalities} == {
        "keep_body_weld": proximal,
        "keep_wrist_body_weld": "wrist",
        "keep_wrist_equality": wrist,
        "keep_tendon_equality": kept_tendon,
    }
    assert spec.equality("keep_wrist_equality").name2 == f"mate_{side}"
    assert spec.equality("keep_tendon_equality").name2 == f"mate_tendon_{side}"
    assert spec.actuator(kept_actuator).target == kept_tendon
    assert spec.actuator(f"ECRB_{side}").target == wrist
    assert (model.nsensor, model.neq) == (4, 4)
