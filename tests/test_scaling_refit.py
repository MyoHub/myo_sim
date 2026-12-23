# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The refit compares wrap paths only where a scaled wrap can change them."""

import mujoco
import numpy as np
import pytest

import myo_sim
from myo_sim import fit_length_ranges, scaling_checks


def _slider(start: float) -> mujoco.MjSpec:
    return mujoco.MjSpec.from_string(f"""
    <mujoco>
      <worldbody>
        <site name="origin"/>
        <body name="bone" pos="0 0 {start}">
          <joint name="slide" type="slide" range="0 .2" limited="true"/>
          <geom size=".01"/>
          <site name="end"/>
        </body>
      </worldbody>
      <tendon><spatial name="path"><site site="origin"/><site site="end"/></spatial></tendon>
      <actuator>
        <muscle name="flexor" tendon="path" force="50" lengthrange=".1 .3"/>
      </actuator>
    </mujoco>""")


def test_selected_paths_match_complete_refit(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = myo_sim.load_spec("myolegs")
    reference = spec.copy().compile()
    scaled = myo_sim.scale_spec(spec, {"femur_r": 1.08, "tibia_r": 0.96})
    selected = scaling_checks._refit_tendons(reference, scaled.copy().compile())
    assert 0 < len(selected) < reference.ntendon
    fitted, scores = fit_length_ranges(scaled, reference, n=24)
    monkeypatch.setattr(scaling_checks, "_refit_tendons", lambda ref, model: list(range(ref.ntendon)))
    complete, expected = fit_length_ranges(scaled, reference, n=24)
    assert scores == expected
    actual_model, expected_model = fitted.compile(), complete.compile()
    np.testing.assert_array_equal(actual_model.actuator_lengthrange, expected_model.actuator_lengthrange)


def test_rerouted_tendon_keeps_complete_path_comparison() -> None:
    reference = _slider(0.13).compile()
    scaled = _slider(0.1).compile()
    assert scaling_checks._refit_tendons(reference, scaled) == []
    scaled.wrap_objid[:] = scaled.wrap_objid[::-1].copy()
    assert scaling_checks._refit_tendons(reference, scaled) == [0]
