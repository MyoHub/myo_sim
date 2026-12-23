# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Refuse unsupported comparisons and detect solver resets in the scaling checks."""

import mujoco
import pytest

from myo_sim.scaling_checks import _moment_arms, check_scaled_model, fit_length_ranges


def _motors(names: tuple[str, str]) -> mujoco.MjSpec:
    return mujoco.MjSpec.from_string(f"""
      <mujoco>
        <worldbody><body><joint name="bend" type="slide"/><geom size=".1"/></body></worldbody>
        <actuator>
          <motor name="{names[0]}" joint="bend"/>
          <motor name="{names[1]}" joint="bend"/>
        </actuator>
      </mujoco>""")


@pytest.mark.parametrize("refit", [False, True])
def test_same_count_with_swapped_actuators_is_not_a_pair(refit: bool) -> None:
    reference = _motors(("A", "B")).compile()
    candidate = _motors(("B", "A"))
    with pytest.raises(ValueError, match="actuator"):
        if refit:
            fit_length_ranges(candidate, reference, n=2)
        else:
            check_scaled_model(candidate.compile(), reference, n=2, steps=2)


@pytest.mark.parametrize("invalid", ["scaled", "reference"])
def test_zero_width_range_cannot_hide_behind_a_valid_muscle(invalid: str) -> None:
    xml = """
      <mujoco>
        <compiler><lengthrange mode="none"/></compiler>
        <worldbody><body><joint name="bend" range="-60 60"/><geom size=".1"/></body></worldbody>
        <actuator>
          <muscle name="short" joint="bend" lengthrange="{span}" force="1"/>
          <muscle name="other" joint="bend" lengthrange="-1.1 1.1" force="1"/>
        </actuator>
      </mujoco>"""
    valid = mujoco.MjModel.from_xml_string(xml.format(span="-1.1 1.1"))
    empty = mujoco.MjModel.from_xml_string(xml.format(span="0 0"))
    model, ref = (empty, valid) if invalid == "scaled" else (valid, empty)
    result = check_scaled_model(model, ref, n=4, steps=2)
    check = result["operating_range"]
    assert not result.passed
    assert not check.passed
    assert invalid in check.detail and "short" in check.detail


def test_solver_reset_with_finite_state_fails_validation() -> None:
    reference = _motors(("A", "B")).compile()
    candidate = _motors(("A", "B")).compile()
    # The warning fires at an acceleration above 1e10. A short timestep
    # keeps velocity below the speed check even after an automatic reset.
    candidate.opt.timestep = 1e-11
    candidate.opt.gravity[2] = 1e11
    result = check_scaled_model(candidate, reference, n=2, steps=3)
    assert not result.passed
    assert "warning" in result["stability"].detail.lower()
    invalid_reference = check_scaled_model(reference, candidate, n=2, steps=3)
    assert not invalid_reference.passed
    assert "reference" in invalid_reference["stability"].detail


def test_nonempty_samples_are_required() -> None:
    spec = _motors(("A", "B"))
    model = spec.copy().compile()
    with pytest.raises(ValueError, match="step"):
        check_scaled_model(model, model, steps=0)
    with pytest.raises(ValueError, match="pose"):
        fit_length_ranges(spec, model, n=1)


def test_moment_arms_follow_current_joint_couplings() -> None:
    model = mujoco.MjModel.from_xml_string("""
      <mujoco>
        <worldbody><body>
          <joint name="bend" range="-60 60"/>
          <joint name="follower" axis="1 0 0"/>
          <geom size=".1"/>
        </body></worldbody>
        <equality><joint joint1="follower" joint2="bend" polycoef="0 2 0 0 0"/></equality>
        <actuator><motor joint="follower" gear=".03"/></actuator>
      </mujoco>""")
    assert _moment_arms(model).item() == pytest.approx(0.06)
    model.eq_data[0, 1] = -1
    assert _moment_arms(model).item() == pytest.approx(-0.03)
