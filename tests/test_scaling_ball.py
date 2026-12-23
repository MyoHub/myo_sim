"""Regression for ball joint moment arms in scaled models."""

import mujoco
import pytest

from myo_sim import check_scaled_model


@pytest.mark.parametrize("axis", range(3))
def test_ball_moment_arm_reversal(axis: int) -> None:
    """Reversing an insertion flips one component of the length derivative."""
    vector = ["0"] * 3
    vector[(axis + 1) % 3] = "0.1"
    origin = " ".join(vector)
    vector[(axis + 1) % 3] = "0"
    vector[(axis + 2) % 3] = "0.1"
    insertion = " ".join(vector)
    spec = mujoco.MjSpec.from_string(f"""
    <mujoco>
      <worldbody>
        <site name="origin" pos="{origin}"/>
        <body name="arm">
          <joint type="ball" range="0 120"/>
          <geom size="0.1"/>
          <site name="insertion" pos="{insertion}"/>
        </body>
      </worldbody>
      <tendon><spatial name="path"><site site="origin"/><site site="insertion"/></spatial></tendon>
      <actuator><muscle name="rotator" tendon="path" lengthrange="0.05 0.25"/></actuator>
    </mujoco>""")
    reference = spec.copy().compile()
    good = check_scaled_model(reference, reference, n=2, steps=2)["moment_arm_signs"]
    assert good.passed
    spec.site("insertion").pos *= -1
    changed = spec.compile()
    bad = check_scaled_model(changed, reference, n=2, steps=2)["moment_arm_signs"]
    assert not bad.passed
    assert "rotator" in bad.detail
