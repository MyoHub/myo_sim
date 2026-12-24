# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Preserve muscle forces and scale the leverage of fixed moment arms."""

import mujoco
import numpy as np
import pytest

import myo_sim


def _trial(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = mujoco.MjData(model)
    data.qpos[0] = 0.25
    data.qvel[0] = 0.12
    data.act[:] = 0.5
    mujoco.mj_forward(model, data)
    return data.actuator_length.copy(), data.actuator_force.copy(), data.qfrc_actuator.copy()


@pytest.mark.parametrize(("coefficient", "expected"), [(-0.055, 1.1), (1.0, 1.0)])
def test_fixed_muscle_leverage(coefficient: float, expected: float) -> None:
    spec = mujoco.MjSpec.from_string(f"""
    <mujoco>
      <worldbody><body name="bone"><joint name="angle"/><geom size=".1"/></body></worldbody>
      <tendon><fixed name="path"><joint joint="angle" coef="{coefficient}"/></fixed></tendon>
      <actuator><muscle name="driver" tendon="path" gear="1.3" lengthrange="-.5 .5" force="280"/></actuator>
    </mujoco>""")
    nominal = spec.copy().compile()
    scaled = myo_sim.scale_spec(spec, {"bone": 1.1}).compile()
    x, force, torque = _trial(nominal)
    y, f, t = _trial(scaled)
    assert abs(torque[0]) > 0.1
    np.testing.assert_allclose(y, expected * x)
    np.testing.assert_allclose(f, force)
    np.testing.assert_allclose(t, expected * torque)
