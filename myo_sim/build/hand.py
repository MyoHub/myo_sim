"""Helpers for deriving hand-only specs from full arm specs."""

from __future__ import annotations

import mujoco
import numpy as np

if __package__:
    from .spec_edit import delete_actuator, delete_joint, delete_tendon
else:
    from spec_edit import delete_actuator, delete_joint, delete_tendon

HAND_PREVIEW_JOINT_POSE = {
    "elv_angle_r": 1.57,
    "shoulder_elv_r": 1.57,
    "shoulder_rot_r": -1.57,
}


RIGHT_HAND_ACTUATORS = frozenset(
    {
        "ECRL",
        "ECRB",
        "ECU",
        "FCR",
        "FCU",
        "PL",
        "PT",
        "PQ",
        "FDS5",
        "FDS4",
        "FDS3",
        "FDS2",
        "FDP5",
        "FDP4",
        "FDP3",
        "FDP2",
        "EDC5",
        "EDC4",
        "EDC3",
        "EDC2",
        "EDM",
        "EIP",
        "EPL",
        "EPB",
        "FPL",
        "APL",
        "OP",
        "RI2",
        "LU_RB2",
        "UI_UB2",
        "RI3",
        "LU_RB3",
        "UI_UB3",
        "RI4",
        "LU_RB4",
        "UI_UB4",
        "RI5",
        "LU_RB5",
        "UI_UB5",
    }
)

RIGHT_HAND_REMOVED_JOINTS = frozenset(
    {
        "sternoclavicular_r2_r",
        "sternoclavicular_r3_r",
        "unrotscap_r3_r",
        "unrotscap_r2_r",
        "acromioclavicular_r2_r",
        "acromioclavicular_r3_r",
        "acromioclavicular_r1_r",
        "unrothum_r1_r",
        "unrothum_r3_r",
        "unrothum_r2_r",
        "elv_angle_r",
        "shoulder_elv_r",
        "shoulder1_r2_r",
        "shoulder_rot_r",
        "elbow_flexion_r",
    }
)

# Phantom/scaffold bodies that use the "tiny mass (1g) + huge [1,1,1] kg*m^2
# inertia" idiom -- a deliberate MuJoCo trick that makes a body's absurd
# rotational inertia harmless as long as the body's own joints fully
# constrain its configuration (it never actually rotates freely under real
# dynamics). Each of these bodies' only joints are in
# RIGHT_HAND_REMOVED_JOINTS, so prune_arm_spec_to_hand() leaves them
# jointless -- welded fixed to their parent. Once jointless, MuJoCo fuses a
# fixed body's inertia into its parent's composite inertia at compile time,
# turning the idiom's [1,1,1] into a real (and wildly wrong) contribution to
# the mass matrix instead of a harmless joint-local value. See
# https://github.com/MyoHub/myo_sim/issues/128.
PHANTOM_SCAFFOLD_BODIES = frozenset({"clavphant", "scapphant", "humphant", "humphant1"})

# Physically sane inertia floor substituted for PHANTOM_SCAFFOLD_BODIES once
# jointless, matching the legacy static-XML numerical-conditioning
# convention (see myo_sim.build.compose.build_spec(inertia_floor=...)).
PHANTOM_SCAFFOLD_INERTIA_FLOOR = 0.0001


def add_side_suffix(name: str, side: str) -> str:
    suffix = f"_{side}"
    return name if name.endswith(suffix) else f"{name}{suffix}"


def side_name(name: str, side: str) -> str:
    if side == "r":
        return name
    if name.endswith("_r"):
        return f"{name[:-2]}_l"
    return name


def base_actuator_name(name: str, side: str) -> str:
    suffix = f"_{side}"
    return name[: -len(suffix)] if name.endswith(suffix) else name


def tendon_wrap_geom_names(spec: object) -> set[str]:
    geom_names = set()
    for tendon in spec.tendons:
        for index in range(len(tendon.path)):
            target = tendon.path[index].target
            if target is not None and target.__class__.__name__ == "MjsGeom":
                geom_names.add(target.name)
    return geom_names


def quaternion_inverse(quaternion: np.ndarray) -> np.ndarray:
    return np.array([quaternion[0], -quaternion[1], -quaternion[2], -quaternion[3]])


def quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    result = np.zeros(4)
    mujoco.mju_mulQuat(result, left, right)
    return result


def rotate_by_inverse_quaternion(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    matrix, result = np.zeros(9), np.zeros(3)
    mujoco.mju_quat2Mat(matrix, quaternion)
    mujoco.mju_mulMatTVec3(result, matrix, vector)  # numpy's product rounds differently with AVX-512
    return result + 0.0  # turns -0.0 into 0.0, which model_digest tells apart


def named_body_names(spec: object) -> list[str]:
    return [body.name for body in spec.bodies if body.name]


def apply_joint_pose(data: mujoco.MjData, model: mujoco.MjModel, joint_pose: dict[str, float], side: str) -> None:
    for joint_name, value in joint_pose.items():
        sided_joint_name = side_name(joint_name, side)
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, sided_joint_name)
        if joint_id < 0:
            continue
        data.qpos[model.jnt_qposadr[joint_id]] = value


def bake_current_body_poses(spec: object, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    for body_name in named_body_names(spec):
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id <= 0:
            continue
        body = spec.body(body_name)
        if body is None:
            continue

        parent_id = model.body_parentid[body_id]
        body.pos = rotate_by_inverse_quaternion(data.xquat[parent_id], data.xpos[body_id] - data.xpos[parent_id])
        body.quat = quaternion_multiply(quaternion_inverse(data.xquat[parent_id]), data.xquat[body_id])


def bake_hand_preview_pose(spec: object, side: str) -> None:
    model = spec.compile()
    data = mujoco.MjData(model)
    apply_joint_pose(data, model, HAND_PREVIEW_JOINT_POSE, side)
    mujoco.mj_forward(model, data)
    bake_current_body_poses(spec, model, data)


def fix_up_welded_phantom_inertia(spec: object, side: str) -> None:
    """Replace idiom-style inertia on phantom bodies left jointless by pruning.

    PHANTOM_SCAFFOLD_BODIES rely on their own joints to make a nonphysical
    [1,1,1] kg*m^2 inertia harmless. If pruning removed every joint on one
    of these bodies (see RIGHT_HAND_REMOVED_JOINTS), it is now welded fixed
    to its parent and that inertia would otherwise be fused directly into
    the parent's composite inertia at compile time. Replace it with
    PHANTOM_SCAFFOLD_INERTIA_FLOOR (matching the legacy numerical-
    conditioning convention) on any such now-jointless body. Bodies that
    still have a joint of their own (e.g. an unpruned full-arm spec) are
    left untouched, since the idiom is safe there.

    Args:
        spec: A composed MjSpec being pruned, mutated in place.
        side: "r" or "l" -- resolves each base name to its sided body name.
    """
    for base_name in PHANTOM_SCAFFOLD_BODIES:
        body = spec.body(add_side_suffix(base_name, side))
        if body is not None and len(body.joints) == 0:
            body.inertia = [PHANTOM_SCAFFOLD_INERTIA_FLOOR] * 3


def _suffix_hand_names(spec: mujoco.MjSpec, side: str) -> None:
    joint_names = {j.name: add_side_suffix(j.name, side) for j in spec.joints if j.name}
    tendon_names = {t.name: add_side_suffix(t.name, side) for t in spec.tendons if t.name}
    actuator_names = {a.name: add_side_suffix(a.name, side) for a in spec.actuators if a.name}
    sensor_names = {
        mujoco.mjtObj.mjOBJ_JOINT: joint_names,
        mujoco.mjtObj.mjOBJ_TENDON: tendon_names,
        mujoco.mjtObj.mjOBJ_ACTUATOR: actuator_names,
    }
    equality_names = {mujoco.mjtEq.mjEQ_JOINT: joint_names, mujoco.mjtEq.mjEQ_TENDON: tendon_names}
    transmission_names = {
        mujoco.mjtTrn.mjTRN_JOINT: joint_names,
        mujoco.mjtTrn.mjTRN_JOINTINPARENT: joint_names,
        mujoco.mjtTrn.mjTRN_TENDON: tendon_names,
    }

    for sensor in spec.sensors:
        if names := sensor_names.get(sensor.objtype):
            sensor.objname = names.get(sensor.objname, sensor.objname)
        if names := sensor_names.get(sensor.reftype):
            sensor.refname = names.get(sensor.refname, sensor.refname)
    for equality in spec.equalities:
        if names := equality_names.get(equality.type):
            equality.name1 = names.get(equality.name1, equality.name1)
            equality.name2 = names.get(equality.name2, equality.name2)
    for actuator in spec.actuators:
        if names := transmission_names.get(actuator.trntype):
            actuator.target = names.get(actuator.target, actuator.target)
        actuator.name = add_side_suffix(actuator.name, side)
    for tendon in spec.tendons:
        tendon.name = add_side_suffix(tendon.name, side)
    for joint in spec.joints:
        joint.name = add_side_suffix(joint.name, side)


def prune_arm_spec_to_hand(spec: object, side: str) -> None:
    """Remove proximal arm dynamics from an arm spec, leaving wrist/hand controls."""
    removed_joints = {side_name(name, side) for name in RIGHT_HAND_REMOVED_JOINTS}

    for actuator in list(spec.actuators):
        if base_actuator_name(actuator.name, side) not in RIGHT_HAND_ACTUATORS:
            delete_actuator(spec, actuator)

    retained_tendons = {actuator.target for actuator in spec.actuators if actuator.trntype == mujoco.mjtTrn.mjTRN_TENDON}
    for tendon in list(spec.tendons):
        if tendon.name not in retained_tendons:
            delete_tendon(spec, tendon)

    wrapped_geom_names = tendon_wrap_geom_names(spec)
    for geom in list(spec.geoms):
        if geom.group == 3 and geom.name not in wrapped_geom_names:
            spec.delete(geom)

    # Bake the arm pose while the original names and proximal joints are still present.
    bake_hand_preview_pose(spec, side)

    for joint in list(spec.joints):
        if joint.name in removed_joints:
            delete_joint(spec, joint)

    fix_up_welded_phantom_inertia(spec, side)

    _suffix_hand_names(spec, side)
