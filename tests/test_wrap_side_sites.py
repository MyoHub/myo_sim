"""The TMAJ, LAT2 and SUP wrap sites give one tendon path on MuJoCo 3 and 4.

MuJoCo 4 chooses the side of a wrap by a new rule. The reference lengths are those of myo_sim 0.2.5 on MuJoCo 3.11.
"""

import mujoco
import pytest

import myo_sim
from myo_sim.physics.joint_coupling import JointCouplings, project_joint_couplings

JOINTS = ("elv_angle_r", "shoulder_elv_r", "shoulder_rot_r", "elbow_flexion_r", "pro_sup_r")
TENDONS = ("TMAJ_tendon", "LAT2_tendon", "SUP_tendon")
# Joint angles (rad): tendon lengths (m)
REFERENCE = {
    (0.0, 0.0, 0.0, 0.0, 0.0): (0.1564957, 0.3184905, 0.0639261),
    (0.5, 0.6, 0.2, 1.0, -1.2): (0.1692569, 0.3255479, 0.0548812),
    (1.0, 1.0, -0.4, 1.5, 1.2): (0.1917138, 0.3513092, 0.0725029),
    (-0.5, 0.8, 0.5, 0.6, 0.6): (0.1593675, 0.3107074, 0.0684822),
    (1.4, 1.5, 0.0, 2.0, -0.6): (0.2057322, 0.3704324, 0.0592325),
    (0.0, 0.3, -0.8, 1.2, 1.5): (0.1676270, 0.3272678, 0.0743122),
}


@pytest.fixture(scope="module")
def arm() -> mujoco.MjModel:
    return myo_sim.load_model("myoarm_r")


@pytest.mark.parametrize("posture", REFERENCE)
def test_lengths_match_mujoco_3(arm: mujoco.MjModel, posture: tuple[float, ...]) -> None:
    data = mujoco.MjData(arm)
    for name, value in zip(JOINTS, posture, strict=True):
        data.joint(name).qpos[0] = value
    project_joint_couplings(JointCouplings.from_model(arm), data.qpos)
    mujoco.mj_forward(arm, data)
    lengths = [data.tendon(name).length[0] for name in TENDONS]
    assert lengths == pytest.approx(REFERENCE[posture], abs=1e-6)
