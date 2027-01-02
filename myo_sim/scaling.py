# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
#
# Scaling rules and parts of this module are adapted from MyoSuite PR #525 by
# Mark Colley (M-Colley), Apache-2.0 (https://github.com/MyoHub/myosuite/pull/525).
"""Scale a musculoskeletal model to known factors, with the rules of OpenSim's Scale Tool.

:func:`scale_spec` returns a scaled copy of an ``MjSpec`` and leaves the original untouched.
Its ``scales`` argument maps a body name to one factor, to ``(sx, sy, sz)`` along the body's own
axes or to ``(model_points, measured_points)``; or it is the path of an OpenSim ScaleSet or scaled
``.osim`` model. See ``docs/wiki/model-scaling.md`` for the rules, their limits and the comparison
with OpenSim.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeGuard

import mujoco
import numpy as np
from mujoco import minimize
from numpy.typing import ArrayLike

from myo_sim.physics.joint_coupling import JointCouplings, project_joint_couplings

Scales = Mapping[str, Any] | str | os.PathLike[str]

_AXES = {"x": 0, "y": 1, "z": 2}
_ORIENT = mujoco.mjtOrientation
_UNIT = np.ones(3)
# Anatomical segments of the composed models, as one group each (left and right together).
_SEGMENT_GROUPS = (
    ("pelvis",),
    ("sacrum",),
    ("torso",),
    ("clavicle_l", "clavicle_r"),
    ("femur_l", "femur_r"),
    ("tibia_l", "tibia_r"),
    ("talus_l", "talus_r"),
    ("humerus_l", "humerus_r"),
    ("ulna_l", "ulna_r"),
    ("lunate_l", "lunate_r"),
)
# Fitted factors outside this range usually mean wrong units or correspondences.
_FIT_BOUNDS = (0.5, 2.0)
# Bound of the point fit's log factors: mismatched points can otherwise shrink or grow a factor without end.
_FIT_LOG_LIMIT = float(np.log(100.0))
# A hinge coefficient of a fixed tendon at or above this size is a plain angle, not a moment arm (in m).
_ANGLE_COEF = 0.2
# Poses and relative deviation that tell a wrap's change of path from a muscle's length change.
_BRANCH_POSES = 32
_BRANCH_TOL = 0.1
# Mesh fields that belong to the spec and are not arguments of ``add_mesh``; plugin meshes are refused.
_MESH_SPEC_FIELDS = {"classname", "compiler", "id", "plugin", "signature"}
# Geom types whose lowest point root alignment can find.
_SUPPORTED = {
    int(t)
    for t in (
        mujoco.mjtGeom.mjGEOM_SPHERE,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        mujoco.mjtGeom.mjGEOM_BOX,
        mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        mujoco.mjtGeom.mjGEOM_MESH,
    )
}


@dataclass
class ScaleReport:
    """What a scaling does beyond the exact rules.

    Attributes:
        factors: Body name -> factors other than one, in that body's frame.
        approximated_geoms: Geoms whose shape cannot follow the factors exactly, because the
            scaled shape would be sheared or is not of the geom's type.
        skipped: Items left unchanged or limited by compiler floors, each with the reason.
    """

    factors: dict[str, np.ndarray] = field(default_factory=dict)
    approximated_geoms: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    @property
    def bodies_scaled(self) -> int:
        """Number of bodies with a factor other than one."""
        return len(self.factors)


@dataclass
class _TendonPath:
    """What a tendon's path runs over in one pose: its wrap objects, and the side of each wrap geom."""

    objects: np.ndarray
    sides: np.ndarray


@dataclass
class _Plan:
    """A checked scaling: everything known before the first edit."""

    factors: dict[str, np.ndarray]
    subject: set[str]
    mesh_scales: dict[str, np.ndarray]
    report: ScaleReport
    ref: mujoco.MjModel | None = None


def segment_factors(long_axis: str, long: float, trans: float) -> np.ndarray:
    """Per-axis factors of a segment: ``long`` along its long axis, ``trans`` across it.

    Args:
        long_axis: The body axis along the segment: ``"x"``, ``"y"`` or ``"z"``.
        long: Factor along that axis.
        trans: Factor along the two other axes.

    Returns:
        The factors ``(sx, sy, sz)``, for use as a value of ``scales`` in :func:`scale_spec`.

    Raises:
        ValueError: If ``long_axis`` is not an axis name, or a factor is a boolean.
    """
    if long_axis not in _AXES:
        raise ValueError(f"long_axis must be one of x, y, z, got {long_axis!r}.")
    if isinstance(long, (bool, np.bool_)) or isinstance(trans, (bool, np.bool_)):
        raise ValueError("Scale factors must be numeric, not boolean.")
    factors = np.full(3, float(trans))
    factors[_AXES[long_axis]] = float(long)
    return factors


def default_scale_groups(spec: mujoco.MjSpec, *, bilateral_symmetry: bool = True) -> tuple[tuple[str, ...], ...]:
    """Group the bodies of ``spec`` that share one scale factor.

    Uses the anatomical segments present in the spec (pelvis, torso, femur, tibia, ...). A spec
    without any of them gets one group per body, with ``_l``/``_r`` bodies paired when symmetric.

    Args:
        spec: Model to group.
        bilateral_symmetry: Put left and right bodies of a segment in one group; otherwise each
            body is its own group.

    Returns:
        Groups of body names, for fitting one factor per group.
    """
    body_names = [b.name for b in spec.bodies if b.name and b.name != "world"]
    name_set = set(body_names)
    groups: list[tuple[str, ...]] = []
    for known in _SEGMENT_GROUPS:
        present = tuple(b for b in known if b in name_set)
        if bilateral_symmetry or len(present) == 1:
            groups.append(present)
        else:
            groups.extend((b,) for b in present)
    groups = [g for g in groups if g]
    if groups:
        return tuple(groups)

    covered: set[str] = set()
    for name in body_names:
        if name in covered:
            continue
        pair = (name,)
        match = re.match(r"^(.*)_(l|r)$", name)
        if bilateral_symmetry and match:
            pair = tuple(b for b in (f"{match.group(1)}_l", f"{match.group(1)}_r") if b in name_set)
        groups.append(pair)
        covered.update(pair)
    return tuple(groups)


def inherited_scales(spec: mujoco.MjSpec, scales: Mapping[str, ArrayLike]) -> dict[str, float | np.ndarray]:
    """Give every body the factor of its nearest ancestor in ``scales``, or its own.

    Args:
        spec: Model whose body tree is walked from the free-joint roots, or from all children of
            the worldbody when there is no free joint.
        scales: Body name -> scalar or three factors in that body's axes. Roots not listed get 1.0.
            Inherited vectors follow the nearest named ancestor's frame. A rotated body takes
            the scale along each of its own axes, as in the OpenSim segment mapping.

    Returns:
        Body name -> factor for the bodies under those roots, and for a listed body elsewhere with all bodies below it.

    Raises:
        KeyError: If a body in ``scales`` is not in the model.
    """
    from .opensim_scales import _turned_factors

    _check_names(spec, scales)
    out: dict[str, float | np.ndarray] = {}
    roots = [b for b in spec.worldbody.bodies if any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in b.joints)]
    roots = roots or list(spec.worldbody.bodies)

    def walk(body: mujoco.MjsBody, factor: float | np.ndarray, rot: np.ndarray) -> None:
        if body.name and body.name in scales:
            value = scales[body.name]
            axes = _factors(value)
            factor = float(axes[0]) if np.ndim(value) == 0 else axes
            rot = np.eye(3)
        elif isinstance(factor, np.ndarray):
            # Compose first. Projecting at each intermediate body would accumulate shear loss.
            rot = rot @ _frame_rot(body.frame) @ _rot(_quat(body))
        if body.name:
            out[body.name] = _turned_factors(factor, rot) if isinstance(factor, np.ndarray) else factor
        for child in body.bodies:
            walk(child, factor, rot)

    for root in roots:
        walk(root, 1.0, np.eye(3))
    for name in [n for n in scales if n not in out]:
        walk(spec.body(name), 1.0, np.eye(3))
    return out


def scale_spec(spec: mujoco.MjSpec, scales: Scales, *, total_mass: float | None = None) -> mujoco.MjSpec:
    """Return a scaled copy of ``spec``; ``spec`` itself is not changed.

    Args:
        spec: Nominal model. It may have been compiled before.
        scales: Body name -> one factor or ``(sx, sy, sz)`` along that body's axes, or ->
            ``(model_points, measured_points)``, two ``(n, 3)`` arrays: points on the body in its
            frame and the same points measured in metres in any right-handed frame, with NaN rows
            ignored. Points spanning all three directions (at least four) give three factors; two
            points or points on a plane give one, the ratio of their spreads. Or the path of an
            OpenSim ScaleSet or scaled ``.osim`` model, whose Rajagopal segments are mapped onto
            the bodies.
        total_mass: Rescale the subject's body masses to this total (kg). The subject is every
            kinematic tree holding a body named in ``scales`` (a factor of one counts), or else
            the model's one articulated tree; scenery and other agents keep their mass.

    Returns:
        The scaled spec, uncompiled. With no factor other than one and no ``total_mass``, it
        compiles to the same model as ``spec``.

    Raises:
        TypeError: If ``scales`` is no path and has no ``items``.
        KeyError: If a body is not in the model.
        ValueError: For factors or a ``total_mass`` that are not finite and positive, points that
            cannot be fitted or fit outside 0.5 to 2, an OpenSim file for a model without a
            segment mapping, or a ``total_mass`` whose subject is ambiguous or whose compiled mass misses the target.
        NotImplementedError: For a case the rules do not cover (see :func:`scale_report`). It is
            raised before any edit.
    """
    if total_mass is not None and (isinstance(total_mass, (bool, np.bool_)) or not np.isfinite(total_mass) or total_mass <= 0):
        raise ValueError(f"total_mass must be finite and positive, got {total_mass}.")
    plan = _plan(spec, scales, total_mass)
    scaled = spec.copy()
    _apply(scaled, plan, total_mass)
    return scaled


def scale_report(spec: mujoco.MjSpec, scales: Scales) -> ScaleReport:
    """List what :func:`scale_spec` would approximate or skip; ``spec`` is not changed.

    Args:
        spec: Nominal model.
        scales: As in :func:`scale_spec`.

    Returns:
        The report of the planned scaling.

    Raises:
        TypeError: If ``scales`` is no path and has no ``items``.
        KeyError: If a body is not in the model.
        ValueError: For factors or points that :func:`scale_spec` refuses.
        NotImplementedError: For meshes shared by geoms needing different scales, connect or weld
            equalities anchored on scaled bodies, welds with an explicit ``relpose`` whose bodies
            the scaling moves relative to each other, flexes, height fields, SDF and plugin meshes
            on scaled bodies, specs with ``fusestatic``, and attached specs that take a scaled
            body's inertia from geoms or whose orientations do not resolve as compiled.
    """
    plan = _plan(spec, scales)
    _apply(spec.copy(), plan, None)
    return plan.report


def model_digest(model: mujoco.MjModel) -> str:
    """Hex SHA-256 of a compiled model's contents, independent of where its assets are.

    Every array, size, name and option counts, except the asset file paths and the sizes that
    depend on them. Floats are hashed exactly. Compare digests only between machines with the
    same MuJoCo version and operating system. Another version compiles a different digest, and
    the Windows and Linux builds of one version compile most models slightly differently. A
    scaled model can also have another digest on another CPU, because :func:`scale_spec` uses
    numpy products, whose last digits depend on the CPU.

    Args:
        model: The compiled model.

    Returns:
        The digest as a hexadecimal string.
    """
    digest = hashlib.sha256()
    for name, value in _model_fields(model):
        digest.update(name.encode())
        digest.update(value)
    return digest.hexdigest()


def _model_fields(obj: Any, prefix: str = "") -> Iterator[tuple[str, bytes]]:
    """Name and bytes of every path-free field of a model or one of its structs."""
    for name in sorted(dir(obj)):
        if name.startswith("_") or name in ("paths", "npaths", "nbuffer") or name.endswith("_pathadr"):
            continue
        value = getattr(obj, name)
        if callable(value):
            continue
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            yield prefix + name, f"{array.dtype}{array.shape}".encode() + array.tobytes()
        elif isinstance(value, bytes):
            yield prefix + name, value
        elif isinstance(value, (bool, int, float)):
            yield prefix + name, repr(value).encode()
        elif type(value).__module__.startswith("mujoco"):  # opt, vis, stat
            yield from _model_fields(value, f"{prefix}{name}.")


def _plan(spec: mujoco.MjSpec, scales: Scales, total_mass: float | None = None) -> _Plan:
    """Resolve the factors and refuse what cannot be scaled. Edits nothing."""
    report = ScaleReport()
    if isinstance(scales, (str, os.PathLike)):
        from .opensim_scales import opensim_body_factors

        factors, subject, ignored = opensim_body_factors(spec, scales)
        report.skipped += [f"segment {name}: not in this model" for name in ignored]
    elif not hasattr(scales, "items"):  # also accepts mappings that are no Mapping, such as a ConfigDict
        raise TypeError(
            f"scales must map body names to factors or be the path of an OpenSim file, not {type(scales).__name__}. "
            "For one factor over the whole body pass inherited_scales(spec, {root: factor}). The roots are the bodies "
            "with a free joint or, without one, the children of the worldbody."
        )
    else:
        factors = {body: _fit_points(body, *value) if _is_point_pair(value) else value for body, value in scales.items()}
        subject = set(scales)
    _check_names(spec, factors)
    resolved = {name: _factors(value) for name, value in factors.items()}
    report.factors = {name: s for name, s in resolved.items() if not np.array_equal(s, _UNIT)}
    if (report.factors or total_mass is not None) and spec.compiler.fusestatic:
        raise NotImplementedError("Cannot scale a spec with fusestatic: it removes bodies when compiled.")
    compiled_ref: mujoco.MjModel | None = None

    def get_ref() -> mujoco.MjModel:
        nonlocal compiled_ref
        if compiled_ref is None:
            compiled_ref = spec.copy().compile()
        return compiled_ref

    _check_equalities(spec, report.factors, get_ref)
    _check_flexes(spec, report.factors)
    _check_inertia_from_geoms(spec, report.factors)
    mesh_scales = _mesh_scales(spec, report.factors)
    _list_approximations(spec, report, get_ref)
    return _Plan(report.factors, subject, mesh_scales, report, ref=compiled_ref)


def _check_names(spec: mujoco.MjSpec, scales: Mapping[str, Any]) -> None:
    unknown = set(scales) - {b.name for b in spec.bodies[1:] if b.name}
    if unknown:
        raise KeyError(f"Bodies not in the model: {sorted(unknown)}")


def _is_point_pair(value: object) -> TypeGuard[tuple[ArrayLike, ArrayLike]]:
    """Whether a ``scales`` value is ``(model_points, measured_points)``."""
    return isinstance(value, (tuple, list)) and len(value) == 2 and np.ndim(value[0]) == 2


def _factors(scale: float | ArrayLike) -> np.ndarray:
    raw = np.asarray(scale)
    if raw.dtype == bool:
        raise ValueError(f"Scale factors must be numeric, not boolean, got {scale!r}.")
    factors = np.broadcast_to(np.asarray(raw, dtype=float), (3,)).copy()
    if not np.all(np.isfinite(factors)) or np.any(factors <= 0):
        raise ValueError(f"Scale factors must be finite and positive, got {factors}.")
    return factors


def _fit_points(body: str, model_points: ArrayLike, measured_points: ArrayLike) -> np.ndarray:
    """Scale factors of ``body`` that carry its points onto the measured ones.

    The measured points are matched by ``R (s * p) + t``, with a nuisance rotation ``R`` and
    translation ``t``. Points spanning three dimensions give three factors by least squares;
    otherwise one factor, the ratio of the RMS spreads about the centroids, which for two points
    is OpenSim's marker-pair ratio of distances.
    """
    model = np.asarray(model_points, dtype=float)
    measured = np.asarray(measured_points, dtype=float)
    if model.ndim != 2 or model.shape[1] != 3 or measured.shape != model.shape:
        raise ValueError(f"{body}: model and measured points must have shape (n, 3).")
    if np.any(np.isinf(model)) or np.any(np.isinf(measured)):
        raise ValueError(f"{body}: use NaN for missing points, not infinity.")
    valid = ~np.any(np.isnan(model) | np.isnan(measured), axis=1)
    local = model[valid] - model[valid].mean(axis=0)
    target = measured[valid] - measured[valid].mean(axis=0)
    spread = np.linalg.svd(local, compute_uv=False) if len(local) else np.zeros(1)
    if len(local) < 2 or spread[0] == 0 or not np.any(target):
        raise ValueError(f"{body}: needs two or more distinct points.")
    if np.sum(spread > spread[0] * 1e-6) < 3:
        factors = np.full(3, np.sqrt(np.sum(target**2) / np.sum(local**2)))
    else:
        factors = _fit_axes(local, target)
    low, high = _FIT_BOUNDS
    if np.any(factors < low) or np.any(factors > high):
        raise ValueError(
            f"{body}: fitted factors {factors} are outside {low} to {high}; check that the points are in metres and correspond."
        )
    return factors


def _fit_axes(local: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Three factors that fit centred points spanning three directions, up to a rotation, by nonlinear least squares."""
    # Start from the column scales of the best linear map.
    linear = np.linalg.lstsq(local, target, rcond=None)[0]
    start = np.log(np.clip(np.linalg.norm(linear, axis=1), 0.1, 10.0))

    def residual(candidates: np.ndarray) -> np.ndarray:
        """One column per column of log factors, each with its best rotation."""
        scaled = [local * np.exp(log_s) for log_s in candidates.T]
        return np.stack([(points @ _best_rotation(points, target).T - target).ravel() for points in scaled], axis=1)

    limit = np.full(3, _FIT_LOG_LIMIT)
    log_s, _ = minimize.least_squares(
        start, residual, [-limit, limit], xtol=1e-12, gtol=1e-14, max_iter=1000, verbose=minimize.Verbosity.SILENT
    )
    return np.exp(log_s)


def _best_rotation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Proper rotation ``R`` minimizing ``|R source - target|`` over row vectors."""
    u, _, vt = np.linalg.svd(source.T @ target)
    return vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T


def _quat(element: Any) -> np.ndarray:
    """Orientation of ``element`` in its parent frame, resolving euler, axis-angle and the rest."""
    alt, quat = element.alt, np.zeros(4)
    kind = int(alt.type)
    compiler = element.compiler
    to_rad = np.pi / 180.0 if compiler.degree else 1.0
    if kind == int(_ORIENT.mjORIENTATION_QUAT):
        quat[:] = element.quat
        quat /= np.linalg.norm(quat)
    elif kind == int(_ORIENT.mjORIENTATION_EULER):
        mujoco.mju_euler2Quat(quat, np.asarray(alt.euler, dtype=float) * to_rad, "".join(compiler.eulerseq))
    elif kind == int(_ORIENT.mjORIENTATION_AXISANGLE):
        axis = np.asarray(alt.axisangle[:3], dtype=float)
        mujoco.mju_axisAngle2Quat(quat, axis / np.linalg.norm(axis), alt.axisangle[3] * to_rad)
    elif kind == int(_ORIENT.mjORIENTATION_ZAXIS):
        mujoco.mju_quatZ2Vec(quat, np.asarray(alt.zaxis, dtype=float))
    else:  # xyaxes: x, then y made orthogonal to it, as MuJoCo does
        x = np.asarray(alt.xyaxes[:3], dtype=float)
        x /= np.linalg.norm(x)
        y = np.asarray(alt.xyaxes[3:], dtype=float)
        y -= x * (x @ y)
        y /= np.linalg.norm(y)
        mujoco.mju_mat2Quat(quat, np.column_stack([x, y, np.cross(x, y)]).ravel())
    return quat


def _rot(quat: np.ndarray) -> np.ndarray:
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def _frame_pose(frame: Any) -> tuple[np.ndarray, np.ndarray]:
    """Origin and rotation of a (possibly nested) frame in its body's coordinates."""
    if frame is None:
        return np.zeros(3), np.eye(3)
    origin, rot = _frame_pose(frame.frame)
    return origin + rot @ np.asarray(frame.pos, dtype=float), rot @ _rot(_quat(frame))


def _frame_rot(frame: Any) -> np.ndarray:
    """Rotation of a (possibly nested) frame in its body's coordinates."""
    return _frame_pose(frame)[1]


def _scaled_point(frame: Any, s: np.ndarray, point: ArrayLike) -> np.ndarray:
    """A point given in ``frame`` coordinates, moved as its body scales by ``diag(s)``.

    Frames themselves are left alone: MuJoCo ignores edits of a frame once a spec has been
    compiled, and a copy keeps that state, so the scaling goes into the point instead.
    """
    origin, rot = _frame_pose(frame)
    return rot.T @ (s * (origin + rot @ np.asarray(point, dtype=float)) - origin)


def _axis_factors(s: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """Scale along each axis of a frame rotated by ``rot`` in body coordinates."""
    return np.linalg.norm(np.diag(s) @ rot, axis=0)


def _geom_rot(geom: Any) -> np.ndarray:
    """Rotation of a geom's own axes in its body's coordinates."""
    frame_rot = _frame_rot(geom.frame)
    if np.isnan(geom.fromto[0]):
        return frame_rot @ _rot(_quat(geom))
    ends = np.asarray(geom.fromto, dtype=float).reshape(2, 3)
    quat = np.zeros(4)
    mujoco.mju_quatZ2Vec(quat, ends[0] - ends[1])
    return frame_rot @ _rot(quat)


def _check_equalities(
    spec: mujoco.MjSpec,
    factors: Mapping[str, np.ndarray],
    get_ref: Callable[[], mujoco.MjModel] | None = None,
) -> None:
    """Body anchors of connect and weld equalities are not scaled; site anchors follow their sites."""
    for eq in spec.equalities:
        if (
            eq.type in (mujoco.mjtEq.mjEQ_CONNECT, mujoco.mjtEq.mjEQ_WELD)
            and eq.objtype == mujoco.mjtObj.mjOBJ_BODY
            and {eq.name1, eq.name2} & set(factors)
        ):
            raise NotImplementedError(
                f"Scaling a body of the connect/weld equality {eq.name!r} is not supported; anchor it on sites."
            )
    explicit = [
        eq
        for eq in spec.equalities
        if eq.type == mujoco.mjtEq.mjEQ_WELD and eq.objtype == mujoco.mjtObj.mjOBJ_BODY and np.any(np.asarray(eq.data)[6:10])
    ]
    if factors and explicit:
        ref = get_ref() if get_ref is not None else spec.copy().compile()
        for eq in explicit:
            if _relative_pose_changes(ref, ref.body(eq.name1).id, ref.body(eq.name2).id if eq.name2 else 0, factors):
                raise NotImplementedError(
                    f"Scaling moves the bodies of the weld {eq.name!r} relative to each other, but its relpose is fixed; "
                    "anchor it on sites, or leave relpose out so that it comes from the default pose."
                )


def _relative_pose_changes(ref: mujoco.MjModel, first: int, second: int, factors: Mapping[str, np.ndarray]) -> bool:
    """Whether scaling changes the default-pose offset between two bodies neither of which is scaled."""

    def chain(body: int) -> set[int]:
        bodies = set()
        while body:
            bodies.add(body)
            body = int(ref.body_parentid[body])
        return bodies

    scaled = {ref.body(name).id for name in factors}
    # A body's position takes its parent's factors, so the path between the two must avoid scaled parents.
    if any(ref.body_parentid[body] in scaled for body in chain(first) ^ chain(second)):
        return True
    # Root alignment moves a free-floating tree that holds a scaled body, relative to everything else.
    roots = {int(ref.body_rootid[first]), int(ref.body_rootid[second])}
    free = {int(ref.jnt_bodyid[j]) for j in range(ref.njnt) if int(ref.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)}
    moved = {int(ref.body_rootid[body]) for body in scaled} & free
    return len(roots) > 1 and bool(roots & moved)


def _check_flexes(spec: mujoco.MjSpec, factors: Mapping[str, np.ndarray]) -> None:
    for flex in spec.flexes:
        if set(flex.vertbody) & set(factors):
            raise NotImplementedError(f"Cannot scale a body of flex {flex.name!r}.")


def _check_inertia_from_geoms(spec: mujoco.MjSpec, factors: Mapping[str, np.ndarray]) -> None:
    """An attached spec's ``inertiafromgeom="true"`` would overrule the scaled inertia, and its compiler is shared."""
    true = int(mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_TRUE)
    if int(spec.compiler.inertiafromgeom) == true:
        return
    for body in spec.bodies[1:]:
        if body.name in factors and int(body.compiler.inertiafromgeom) == true:
            raise NotImplementedError(
                f"Body {body.name!r} comes from an attached spec with inertiafromgeom='true', which would overrule its scaled inertia."
            )


def _mesh_scales(spec: mujoco.MjSpec, factors: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Mesh -> scale along its own axes; refuses geometry that cannot be scaled."""
    mesh_scales: dict[str, np.ndarray] = {}
    for geom in spec.geoms:
        s = factors.get(geom.parent.name)
        if s is None:
            continue
        if geom.type in (mujoco.mjtGeom.mjGEOM_HFIELD, mujoco.mjtGeom.mjGEOM_SDF):
            raise NotImplementedError(f"Cannot scale geom {geom.name!r} of type {geom.type}.")
        if geom.meshname:  # a primitive with a mesh is fitted to it when compiled
            scale = _axis_factors(s, _geom_rot(geom))
            if not np.allclose(mesh_scales.setdefault(geom.meshname, scale), scale):
                raise NotImplementedError(
                    f"Mesh {geom.meshname!r} is shared by geoms needing different scales; give each its own mesh asset."
                )
    shared = {g.meshname for g in spec.geoms if g.meshname and g.parent.name not in factors} & set(mesh_scales)
    if shared:
        raise NotImplementedError(f"Meshes {sorted(shared)} are also used by unscaled bodies; give each its own mesh asset.")
    for name in mesh_scales:
        if spec.mesh(name).plugin.active:
            raise NotImplementedError(f"Cannot scale plugin-generated mesh {name!r}.")
    return mesh_scales


def _list_approximations(
    spec: mujoco.MjSpec,
    report: ScaleReport,
    get_ref: Callable[[], mujoco.MjModel] | None = None,
) -> None:
    """Fill the report with the geoms and items the rules cannot follow exactly."""
    for index, geom in enumerate(spec.geoms):
        s = report.factors.get(geom.parent.name)
        if s is not None and np.ptp(s) > 0 and _shape_is_approximate(geom, s, _geom_rot(geom)):
            report.approximated_geoms.append(geom.name or f"{geom.parent.name}/geom{index}")
    for skin in spec.skins:
        report.skipped.append(f"skin {skin.name}: its bind pose is not scaled")
    scaled_bodies = {
        b.name
        for b in spec.bodies[1:]
        if b.name in report.factors or (b.parent is not None and b.parent.name in report.factors)
    }
    has_angle_wrap = any(
        wrap.type == mujoco.mjtWrap.mjWRAP_JOINT and abs(wrap.coef) >= _ANGLE_COEF
        for tendon in spec.tendons
        for wrap in tendon.path
    )
    if has_angle_wrap and scaled_bodies:
        ref = get_ref() if get_ref is not None else spec.copy().compile()
        for t_id in range(ref.ntendon):
            adr, num = int(ref.tendon_adr[t_id]), int(ref.tendon_num[t_id])
            for w in range(adr, adr + num):
                if int(ref.wrap_type[w]) != int(mujoco.mjtWrap.mjWRAP_JOINT) or abs(float(ref.wrap_prm[w])) < _ANGLE_COEF:
                    continue
                j_id = int(ref.wrap_objid[w])
                if int(ref.jnt_type[j_id]) == int(mujoco.mjtJoint.mjJNT_HINGE):
                    b_name = ref.body(int(ref.jnt_bodyid[j_id])).name
                    if b_name in scaled_bodies:
                        report.skipped.append(f"tendon {ref.tendon(t_id).name}: a spring on a joint angle keeps its torque")
                        break
    slide_joints = {j.name for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_SLIDE}
    for actuator in spec.actuators:
        moves_slide = actuator.trntype == mujoco.mjtTrn.mjTRN_JOINT and actuator.target in slide_joints
        is_muscle = actuator.gaintype == mujoco.mjtGain.mjGAIN_MUSCLE
        if report.factors and not is_muscle and (moves_slide or actuator.trntype == mujoco.mjtTrn.mjTRN_TENDON):
            report.skipped.append(f"actuator {actuator.name}: gains and control range in metres are not scaled")
        if report.factors and actuator.trntype in (mujoco.mjtTrn.mjTRN_SLIDERCRANK, mujoco.mjtTrn.mjTRN_SITE):
            report.skipped.append(f"actuator {actuator.name}: gear and crank length are not scaled")


def _shape_is_approximate(geom: Any, s: np.ndarray, rot: np.ndarray) -> bool:
    """Whether a geom cannot take the exact shape under anisotropic factors ``s``."""
    if geom.type in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE):
        return True
    scaled = np.diag(s) @ rot
    metric = scaled.T @ scaled
    if geom.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
        # Turned about its own axis, its section can stretch equally along both axes and still be an ellipse.
        circular = np.isclose(metric[0, 0], metric[1, 1]) and np.isclose(metric[0, 1], 0.0, atol=1e-12)
        return not (circular and np.allclose(metric[:2, 2], 0.0, atol=1e-12))
    if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
        return False
    return not np.allclose(metric - np.diag(np.diag(metric)), 0.0, atol=1e-12)


def _apply(spec: mujoco.MjSpec, plan: _Plan, total_mass: float | None) -> None:
    """Scale ``spec`` in place by a checked plan."""
    factors = plan.factors
    if not factors and total_mass is None:
        return
    # Compile copies only: compiling ``spec`` itself would freeze its frames.
    ref = plan.ref if plan.ref is not None else spec.copy().compile()
    ids = [ref.body(b.name).id if b.name else i for i, b in enumerate(spec.bodies)]
    authored = _without_free_alignment(spec, ref)
    rescaled = None
    if total_mass is not None:
        rescaled = _subject_bodies(spec, ref, ids, plan.subject)
        if not any(ref.body_mass[i] > 0 for _, i in rescaled):
            raise ValueError("total_mass needs a subject body with mass.")
    ref_data = mujoco.MjData(ref)
    assemble_qpos(ref, ref_data)
    mujoco.mj_forward(ref, ref_data)
    peak_force = _peak_force(ref)

    slide, hinge = _scale_geometry(spec, ref, factors, plan.mesh_scales)
    _scale_inertia(spec, authored, ids, factors, total_mass, rescaled)
    _scale_joint_couplings(spec, ref, slide)

    scaled = spec.copy().compile()
    if total_mass is not None and rescaled is not None:
        actual = sum(scaled.body_mass[i] for _, i in rescaled)
        if not np.isclose(actual, total_mass, rtol=1e-12, atol=0):
            raise ValueError(
                f"Requested total_mass={total_mass:g} kg, but the subject compiles to {actual:g} kg. "
                "Check the compiler boundmass on the subject and its attached components."
            )
    else:
        _report_compiler_floors(spec, scaled, plan.report)
    data = mujoco.MjData(scaled)
    assemble_qpos(scaled, data)
    mujoco.mj_forward(scaled, data)
    ratio = _tendon_ratios(ref, scaled, ref_data, data, slide, plan.report)
    moment_arm = _moment_arm_factors(ref, hinge)
    _scale_tendons(spec, ref, ratio, moment_arm)
    _scale_muscles(spec, ref, ref_data, data, ratio, slide, peak_force, moment_arm)
    _align_roots(spec, ref, scaled, factors)


def _without_free_alignment(spec: mujoco.MjSpec, ref: mujoco.MjModel) -> mujoco.MjModel:
    """``ref``, or a compiled copy whose frames are the authored ones if ``ref`` aligned a free body.

    Aligned, a free body's frame is its inertial frame: ``body_ipos`` is zero and ``body_iquat``
    the identity, and neither says where the mass lies in the frame the spec's elements are given in.
    """
    free = (int(ref.jnt_bodyid[j]) for j in range(ref.njnt) if int(ref.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE))
    if not any(not np.any(ref.body_ipos[b]) and ref.body_iquat[b, 0] == 1.0 for b in free):
        return ref
    copy = spec.copy()
    for joint in copy.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_FREE:
            joint.align = mujoco.mjtAlignFree.mjALIGNFREE_FALSE
    return copy.compile()


def _polyval5(x: float, coef: np.ndarray) -> float:
    return float(coef[0] + x * (coef[1] + x * (coef[2] + x * (coef[3] + x * coef[4]))))


def _coupling_indices(model: mujoco.MjModel) -> tuple[JointCouplings, list[int]]:
    joints = JointCouplings.from_model(model)
    ties = [i for i in range(model.neq) if _is_slide_tie(model, i)]
    return joints, ties


def assemble_qpos(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qpos: np.ndarray | None = None,
    *,
    _indices: tuple[JointCouplings, list[int]] | None = None,
) -> np.ndarray:
    """Set ``data.qpos`` to a pose with its active joint and slide-tendon couplings satisfied.

    MuJoCo couples ``q1 - q1_0 = sum_k c_k (q2 - q2_0)^k``, which ``qpos0`` can violate when
    ``c_0 != 0`` (the patella of the leg model sits 5 cm off its knee coupling). OpenSim measures
    muscles in the default pose with its coupled coordinates on their functions. A slide joint
    that a tendon equality ties to a tendon follows that tendon the same way.

    Args:
        model: The compiled model.
        data: Receives the pose, with its tendon lengths up to date.
        qpos: The pose whose free coordinates are kept; ``qpos0`` by default.

    Returns:
        A copy of the assembled pose.

    Raises:
        ValueError: If joint equalities conflict or form a cycle, or the slide ties fail to settle.
    """
    data.qpos[:] = model.qpos0 if qpos is None else qpos
    joints, ties = _indices if _indices is not None else _coupling_indices(model)
    # Each pass resolves every joint chain and one more level of tendon ties.
    for _ in range(len(ties) + 1):
        project_joint_couplings(joints, data.qpos)
        _forward_tendons(model, data)
        changed = False
        for i in ties:
            first, second = int(model.eq_obj1id[i]), int(model.eq_obj2id[i])
            offset = float(data.ten_length[second] - model.tendon_length0[second]) if second >= 0 else 0.0
            wrap = model.tendon_adr[first]
            jadr = model.jnt_qposadr[model.wrap_objid[wrap]]
            value = model.qpos0[jadr] + _polyval5(offset, model.eq_data[i]) / model.wrap_prm[wrap]
            if data.qpos[jadr] != value:
                data.qpos[jadr] = value
                changed = True
        if not changed:
            return data.qpos.copy()
    raise ValueError("Could not assemble the joint and slide-tendon couplings.")


def free_joints(model: mujoco.MjModel) -> list[int]:
    """Limited hinge and slide joints that no joint equality drives."""
    driven = {
        int(model.eq_obj1id[e]) for e in range(model.neq) if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and model.eq_active0[e]
    }
    return [
        j
        for j in range(model.njnt)
        # Plain ints: `numpy int in (enum, ...)` is False with some MuJoCo builds.
        if int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        and j not in driven
        and model.jnt_limited[j]
    ]


def matched_poses(
    reference: mujoco.MjModel,
    model: mujoco.MjModel,
    n: int,
    seed: int,
    fraction: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Random poses of a model and its scaled copy, inside ``fraction`` of the joint ranges.

    Both take the same angles and each slide joint its own translation, with their couplings
    assembled. Limited ball joints share the same rotation within the requested fraction of their cone.

    Args:
        reference: The compiled unscaled model.
        model: The compiled scaled model.
        n: Number of poses.
        seed: Seed of the sampler.
        fraction: Fraction of each joint range that is sampled.

    Returns:
        The poses of ``reference`` and of ``model``, each ``(n, nq)``.
    """
    rng = np.random.default_rng(seed)
    q_ref = np.tile(reference.qpos0, (n, 1))
    q_model = np.tile(model.qpos0, (n, 1))
    for j in free_joints(reference):
        adr = reference.jnt_qposadr[j]
        low, high = reference.jnt_range[j]
        mid, half = 0.5 * (low + high), 0.5 * (high - low) * fraction
        q_ref[:, adr] = mid + rng.uniform(-half, half, n)
        q_model[:, adr] = q_ref[:, adr]
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE and high > low:
            q_model[:, adr] *= float(np.ptp(model.jnt_range[j])) / (high - low)
    for j in np.flatnonzero((reference.jnt_type == int(mujoco.mjtJoint.mjJNT_BALL)) & (reference.jnt_limited != 0)):
        name = reference.joint(int(j)).name
        k = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) if name else int(j)
        if not 0 <= k < model.njnt or int(model.jnt_type[k]) != int(mujoco.mjtJoint.mjJNT_BALL):
            continue
        axes = rng.normal(size=(n, 3))
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        half = 0.5 * rng.uniform(0, min(np.pi, float(reference.jnt_range[j, 1]) * fraction), n)
        quats = np.column_stack([np.cos(half), np.sin(half)[:, None] * axes])
        for poses, adr in ((q_ref, int(reference.jnt_qposadr[j])), (q_model, int(model.jnt_qposadr[k]))):
            poses[:, adr : adr + 4] = quats
    for m, poses in ((reference, q_ref), (model, q_model)):
        data = mujoco.MjData(m)
        indices = _coupling_indices(m)
        for k in range(n):
            poses[k] = assemble_qpos(m, data, poses[k], _indices=indices)
    return q_ref, q_model


def _is_slide_tie(model: mujoco.MjModel, eq: int) -> bool:
    """Whether a tendon equality's first tendon is one slide joint, which it then drives."""
    if model.eq_type[eq] != mujoco.mjtEq.mjEQ_TENDON or not model.eq_active0[eq]:
        return False
    tendon = model.eq_obj1id[eq]
    adr = model.tendon_adr[tendon]
    return (
        model.tendon_num[tendon] == 1
        and model.wrap_type[adr] == mujoco.mjtWrap.mjWRAP_JOINT
        and model.jnt_type[model.wrap_objid[adr]] == mujoco.mjtJoint.mjJNT_SLIDE
    )


def _forward_tendons(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_tendon(model, data)


def _peak_force(model: mujoco.MjModel) -> np.ndarray:
    """Per-actuator peak force ``gainprm[:, 2]`` as MuJoCo applies it.

    A negative muscle peak force (``force="-1"``) means automatic: MuJoCo uses
    ``gainprm[3] / acc0``, which changes with the mass.
    """
    force = np.array(model.actuator_gainprm[:, 2], dtype=float)
    auto = (force < 0) & (model.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE)
    force[auto] = model.actuator_gainprm[auto, 3] / np.maximum(model.actuator_acc0[auto], mujoco.mjMINVAL)
    return force


def _scale_geometry(
    spec: mujoco.MjSpec,
    ref: mujoco.MjModel,
    factors: Mapping[str, np.ndarray],
    mesh_scales: Mapping[str, np.ndarray],
) -> tuple[dict[int, float], dict[int, float]]:
    """Scale positions and sizes; return joint id -> slide factor and -> hinge moment-arm factor."""
    slide: dict[int, float] = {}
    hinge: dict[int, float] = {}
    for body_index, body in enumerate(spec.bodies[1:], start=1):
        parent_s = factors.get(body.parent.name, _UNIT) if body.parent else _UNIT
        s = factors.get(body.name)
        body_rot = _frame_rot(body.frame) @ _rot(_quat(body))
        body_id = ref.body(body.name).id if body.name else body_index
        joint_ids = np.flatnonzero(ref.jnt_bodyid == body_id)
        for joint, joint_id in zip(body.joints, joint_ids, strict=True):
            axis = _frame_rot(joint.frame) @ np.asarray(joint.axis, dtype=float)
            if joint.type == mujoco.mjtJoint.mjJNT_SLIDE:
                # A slide joint's translation lies in the parent's frame.
                along = body_rot @ axis
                factor = float(np.linalg.norm(parent_s * along) / np.linalg.norm(along))
                if factor != 1.0:
                    slide[int(joint_id)] = factor
                    _scale_slide_joint(joint, factor)
            elif joint.type == mujoco.mjtJoint.mjJNT_HINGE and s is not None:
                hinge[int(joint_id)] = _radial_factor(s, axis, np.eye(3))
        if not np.array_equal(parent_s, _UNIT):
            body.pos = _scaled_point(body.frame, parent_s, body.pos)
        if s is None:
            continue
        for element in (*body.joints, *body.cameras, *body.lights):
            element.pos = _scaled_point(element.frame, s, element.pos)
        for shape in (*body.sites, *body.geoms):
            _scale_geom(shape, s)
    for name, scale in mesh_scales.items():
        _rescale_mesh(spec, ref, name, scale)
    _scale_keyframes(spec, ref, slide)
    return slide, hinge


def _scale_slide_joint(joint: Any, factor: float) -> None:
    """Translations scale; stiffness and damping scale so that forces stay the same."""
    joint.range = np.asarray(joint.range) * factor
    joint.ref *= factor
    joint.springref *= factor
    joint.margin *= factor
    joint.stiffness = _soften(joint.stiffness, factor)
    joint.damping = _soften(joint.damping, factor)


def _soften(coefficients: ArrayLike, ratio: float) -> np.ndarray:
    """Coefficients of a spring or damper whose length or speed grows by ``ratio``.

    The force is ``sum_n k_n x**n``, so ``k_n`` takes ``ratio**-n``.
    """
    values = np.asarray(coefficients, dtype=float)
    return values / ratio ** np.arange(1, len(values) + 1)


def _rescale_mesh(spec: mujoco.MjSpec, ref: mujoco.MjModel, name: str, scale: np.ndarray) -> None:
    """Recreate an edited mesh so that precompiled bounds cannot survive its new scale."""
    mesh = spec.mesh(name)
    # MuJoCo keeps internal mesh bounds across recompilation of a spec that compiled before.
    # Copy every authored field, not XML or compiled vertices and principal-axis frames.
    attributes: dict[str, Any] = {}
    for key in dir(mesh):
        value = getattr(mesh, key)
        if not key.startswith("_") and key not in _MESH_SPEC_FIELDS and not callable(value):
            attributes[key] = np.array(value) if np.ndim(value) else value
    attributes["scale"] *= scale
    # The mesh found its file through its own spec's meshdir; the replacement lives in the root spec.
    mesh_compiler = mesh.compiler
    meshdir = getattr(mesh_compiler, "meshdir", "")
    mesh_file = attributes.get("file")
    if mesh_file and not os.path.isabs(mesh_file):
        if meshdir and os.path.isabs(meshdir):
            attributes["file"] = Path(meshdir, mesh_file).as_posix()
        elif mesh_compiler is not spec.compiler:
            mesh_id = mujoco.mj_name2id(ref, mujoco.mjtObj.mjOBJ_MESH, name)
            adr = int(ref.mesh_pathadr[mesh_id]) if mesh_id >= 0 else -1
            if adr >= 0:
                resolved = ref.paths[adr : ref.paths.index(b"\x00", adr)].decode()
                if resolved and os.path.isabs(resolved):
                    attributes["file"] = Path(resolved).as_posix()
    classname = mesh.classname
    spec.delete(mesh)
    replacement = spec.add_mesh(**attributes)
    replacement.classname = classname


def _scale_placement(element: Any, s: np.ndarray) -> None:
    """Scale the position, or the ``fromto`` end points, of a geom or site."""
    if np.isnan(element.fromto[0]):
        element.pos = _scaled_point(element.frame, s, element.pos)
    else:
        ends = np.asarray(element.fromto, dtype=float).reshape(2, 3)
        element.fromto = np.concatenate([_scaled_point(element.frame, s, end) for end in ends])


def _scale_geom(shape: Any, s: np.ndarray) -> None:
    """Scale the size and place of a geom or site; meshes are rescaled by :func:`_rescale_mesh`."""
    kind = shape.type
    if not np.isnan(shape.fromto[0]):
        scale = _axis_factors(s, _geom_rot(shape))
        _scale_placement(shape, s)
        if kind in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID) and np.ptp(s) > 0:
            # MuJoCo's fromto uses size[0] for both transverse axes. Resolve the
            # scaled endpoints in their own frame so the two widths can differ.
            ends = np.asarray(shape.fromto, dtype=float).reshape(2, 3)
            axis = ends[0] - ends[1]
            shape.pos = ends.mean(axis=0)
            shape.alt.type = _ORIENT.mjORIENTATION_QUAT
            mujoco.mju_quatZ2Vec(shape.quat, axis)
            shape.size[:2] = shape.size[0] * scale[:2]
            shape.size[2] = np.linalg.norm(axis) / 2
            shape.fromto = np.full(6, np.nan)
        else:
            shape.size[0] *= float(np.mean(scale[:2]))
        return
    _scale_placement(shape, s)
    if getattr(shape, "meshname", ""):  # a primitive fitted to a mesh takes its size from the scaled mesh
        return
    scale = _axis_factors(s, _geom_rot(shape))
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        shape.size = np.asarray(shape.size) * float(np.mean(s))
    elif kind in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        shape.size[0] *= float(np.mean(scale[:2]))
        shape.size[1] *= float(scale[2])
    elif kind in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        shape.size = np.asarray(shape.size) * scale
    elif kind == mujoco.mjtGeom.mjGEOM_PLANE:
        shape.size[:2] = np.asarray(shape.size[:2]) * scale[:2]


def _radial_factor(s: np.ndarray, axis: np.ndarray, frame_rot: np.ndarray) -> float:
    """Mean scale across ``axis``, with the transverse axes MuJoCo would choose for it."""
    quat = np.zeros(4)
    mujoco.mju_quatZ2Vec(quat, np.asarray(axis, dtype=float))
    return float(np.mean(_axis_factors(s, frame_rot @ _rot(quat))[:2]))


def _scale_keyframes(spec: mujoco.MjSpec, ref: mujoco.MjModel, slide: Mapping[int, float]) -> None:
    """Slide coordinates and speeds of every keyframe follow their joints."""
    if not slide:
        return
    for index, key in enumerate(spec.keys):
        qpos, qvel = ref.key_qpos[index].copy(), ref.key_qvel[index].copy()
        for joint, factor in slide.items():
            qpos[ref.jnt_qposadr[joint]] *= factor
            qvel[ref.jnt_dofadr[joint]] *= factor
        key.qpos = qpos
        key.qvel = qvel


def _scale_inertia(
    spec: mujoco.MjSpec,
    ref: mujoco.MjModel,
    ids: Sequence[int],
    factors: Mapping[str, np.ndarray],
    total_mass: float | None,
    subject_bodies: Sequence[tuple[mujoco.MjsBody, int]] | None,
) -> None:
    """Scale mass (by volume) and inertia of scaled bodies; rescale the subject to ``total_mass``."""
    if spec.compiler.settotalmass > 0 or spec.compiler.inertiafromgeom == mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_TRUE:
        # These settings would overrule the inertials below: freeze the compiled distribution.
        for body, i in zip(spec.bodies[1:], ids[1:]):
            _set_inertial(body, ref.body_mass[i], ref.body_ipos[i], ref.body_inertia[i], ref.body_iquat[i])
        spec.compiler.settotalmass = -1
        spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_AUTO
    new_mass = ref.body_mass.copy()
    for body, i in zip(spec.bodies[1:], ids[1:]):
        s = factors.get(body.name)
        m = ref.body_mass[i]
        if s is None or m <= 0:
            continue
        new_mass[i] = m * np.prod(s)
        inertia, iquat = _scaled_inertia(ref, i, s, new_mass[i] / m)
        _set_inertial(body, new_mass[i], s * ref.body_ipos[i], inertia, iquat)
    if total_mass is None or subject_bodies is None:
        return
    k = total_mass / sum(new_mass[i] for _, i in subject_bodies)
    for body, i in subject_bodies:
        if new_mass[i] > 0:
            if body.name not in factors:
                _set_inertial(body, ref.body_mass[i], ref.body_ipos[i], ref.body_inertia[i], ref.body_iquat[i])
            body.mass *= k
            body.inertia = _on_triangle(np.asarray(body.inertia) * k)


def _report_compiler_floors(spec: mujoco.MjSpec, scaled: mujoco.MjModel, report: ScaleReport) -> None:
    """Report compiler floors that raised a scaled mass or principal moment."""
    for name in report.factors:
        body = spec.body(name)
        if not body.explicitinertial:
            continue
        compiler = body.compiler
        i = scaled.body(name).id
        if body.mass < compiler.boundmass == scaled.body_mass[i]:
            report.skipped.append(f"body {name}: boundmass raised mass from {body.mass:g} to {compiler.boundmass:g} kg")
        minimum = min(body.inertia)
        if minimum < compiler.boundinertia == min(scaled.body_inertia[i]):
            report.skipped.append(
                f"body {name}: boundinertia raised the smallest principal moment from {minimum:g} to {compiler.boundinertia:g} kg m^2"
            )


def _subject_bodies(
    spec: mujoco.MjSpec,
    ref: mujoco.MjModel,
    ids: Sequence[int],
    subject: set[str],
) -> list[tuple[mujoco.MjsBody, int]]:
    """Bodies whose mass ``total_mass`` sets: the trees of the named bodies, or the one articulated tree."""
    roots = ref.body_rootid
    pairs = list(zip(spec.bodies[1:], ids[1:]))
    trees = {roots[i] for body, i in pairs if body.name in subject}
    if not trees:
        trees = {roots[i] for i in range(1, ref.nbody) if ref.body_dofnum[i] > 0}
        if len(trees) > 1:
            names = sorted(ref.body(int(r)).name for r in trees)
            raise ValueError(
                f"total_mass is ambiguous: several articulated trees {names}; name a body of the subject in scales (a factor of 1 is fine)."
            )
    return [(body, i) for body, i in pairs if roots[i] in trees]


def _scaled_inertia(ref: mujoco.MjModel, i: int, s: np.ndarray, mass_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """Principal inertia and frame of body ``i`` after stretching its mass distribution by ``s``."""
    if np.ptp(s) == 0:  # isotropic: same principal frame
        return ref.body_inertia[i] * mass_ratio * s[0] ** 2, ref.body_iquat[i].copy()
    rot = _rot(ref.body_iquat[i])
    moments = ref.body_inertia[i]
    second = rot @ np.diag(0.5 * moments.sum() - moments) @ rot.T  # sum m x x^T
    second = mass_ratio * np.diag(s) @ second @ np.diag(s)
    inertia, axes = np.linalg.eigh(np.trace(second) * np.eye(3) - second)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    iquat = np.zeros(4)
    mujoco.mju_mat2Quat(iquat, axes.ravel())
    return inertia, iquat


_TRIANGLE_MARGIN = 1e-5  # relative; well above the 5e-7 rounding of a six-digit XML print


def _on_triangle(moments: ArrayLike) -> np.ndarray:
    """Keep a flat body's moments just inside the triangle inequality ``I_i <= I_j + I_k``.

    A flat body sits on it, and rounding (in arithmetic or in a six-digit XML print) can push it
    over; MuJoCo then refuses the model, or ``balanceinertia`` replaces all three moments by
    their mean. Moments on or just past the bound are therefore placed ``_TRIANGLE_MARGIN``
    inside it, so scaled specs reload from any writer.
    """
    moments = np.array(moments, dtype=float)
    for i in range(3):
        bound = moments[(i + 1) % 3] + moments[(i + 2) % 3]
        if bound * (1 - _TRIANGLE_MARGIN) < moments[i] <= bound * (1 + 1e-9):
            moments[i] = bound * (1 - _TRIANGLE_MARGIN)
    return moments


def _set_inertial(body: mujoco.MjsBody, mass: float, ipos: ArrayLike, inertia: ArrayLike, iquat: ArrayLike) -> None:
    body.explicitinertial = True
    body.mass = float(mass)
    body.ipos = np.asarray(ipos, dtype=float)
    body.inertia = _on_triangle(inertia)
    body.iquat = np.asarray(iquat, dtype=float)
    body.ialt.type = _ORIENT.mjORIENTATION_QUAT
    body.fullinertia = np.full(6, np.nan)


def _scale_joint_couplings(spec: mujoco.MjSpec, ref: mujoco.MjModel, slide: Mapping[int, float]) -> None:
    """``y1 = sum c_k y2^k``: with ``y1 -> a y1`` and ``y2 -> b y2``, ``c_k -> a c_k / b^k``."""
    if not slide:
        return
    for eq in spec.equalities:
        if eq.type == mujoco.mjtEq.mjEQ_JOINT:
            a = slide.get(ref.joint(eq.name1).id, 1.0)
            b = slide.get(ref.joint(eq.name2).id, 1.0) if eq.name2 else 1.0
            if a != 1.0 or b != 1.0:
                eq.data[:5] = [a * c / b**k for k, c in enumerate(eq.data[:5])]


def _tendon_ratios(
    ref: mujoco.MjModel,
    scaled: mujoco.MjModel,
    ref_data: mujoco.MjData,
    data: mujoco.MjData,
    slide: Mapping[int, float],
    report: ScaleReport,
) -> np.ndarray:
    """Per tendon, the ratio its lengths scale by.

    A spatial tendon takes its length change in the assembled pose. A fixed tendon is a sum of
    coordinates: it takes the mean factor of its slide joints, and hinge angles do not scale.

    A small change of a wrapped path can send it the long way around a wrap geom. A length change
    in that pose says nothing about the muscle. So if the two paths differ in the default pose and
    the ratio is far from the median over other poses where they do not differ, that median
    replaces it. If they differ in every pose, the ratio stays and the report names the tendon.
    """
    ratio = np.ones(ref.ntendon)
    spatial = np.array(
        [ref.wrap_type[ref.tendon_adr[t]] != mujoco.mjtWrap.mjWRAP_JOINT for t in range(ref.ntendon)], dtype=bool
    )
    moved = spatial & (np.abs(ref_data.ten_length) > mujoco.mjMINVAL)
    ratio[moved] = data.ten_length[moved] / ref_data.ten_length[moved]
    for tendon in np.flatnonzero(~spatial):
        adr, num = ref.tendon_adr[tendon], ref.tendon_num[tendon]
        wraps = [w for w in range(adr, adr + num) if ref.jnt_type[ref.wrap_objid[w]] == mujoco.mjtJoint.mjJNT_SLIDE]
        weights = [abs(float(ref.wrap_prm[w])) for w in wraps]
        if sum(weights) > 0:
            ratio[tendon] = sum(c * slide.get(int(ref.wrap_objid[w]), 1.0) for c, w in zip(weights, wraps)) / sum(weights)
    if not moved.any():
        return ratio
    default_paths = _same_paths([_tendon_paths(ref, ref_data)], [_tendon_paths(scaled, data)])[0]
    changed = np.flatnonzero(moved & ~default_paths).tolist()
    if not changed:
        return ratio
    ref_poses, poses = matched_poses(ref, scaled, _BRANCH_POSES, seed=0)
    # Only tendons that changed path at rest can use the sampled median.
    lengths_ref, paths_ref = _tendon_states(ref, ref_poses, changed)
    lengths, paths = _tendon_states(scaled, poses, changed)
    same = _same_paths(paths_ref, paths)
    for column, tendon in enumerate(changed):
        usable = same[:, column] & (np.abs(lengths_ref[:, column]) > mujoco.mjMINVAL)
        name = ref.tendon(tendon).name
        if not usable.any():
            report.skipped.append(
                f"tendon {name}: no sampled pose has its unscaled wrap path, so the default pose sets its length ratio"
            )
            continue
        median = float(np.median(lengths[usable, column] / lengths_ref[usable, column]))
        if abs(ratio[tendon] / median - 1.0) > _BRANCH_TOL:
            report.skipped.append(
                f"tendon {name}: a wrap changes its path in the default pose; the length ratio is the median over {int(usable.sum())} poses"
            )
            ratio[tendon] = median
    return ratio


def _tendon_states(model: mujoco.MjModel, poses: np.ndarray, tendons: list[int]) -> tuple[np.ndarray, list[list[_TendonPath]]]:
    """Sample lengths and paths in the order of the selected tendon IDs."""
    data = mujoco.MjData(model)
    lengths = np.empty((len(poses), len(tendons)))
    paths = []
    for k, q in enumerate(poses):
        data.qpos[:] = q
        _forward_tendons(model, data)
        lengths[k] = data.ten_length[tendons]
        paths.append(_tendon_paths(model, data, tendons))
    return lengths, paths


def _tendon_paths(model: mujoco.MjModel, data: mujoco.MjData, tendons: Sequence[int] | None = None) -> list[_TendonPath]:
    """The objects and wrap sides for each selected tendon, or all tendons by default.

    Needs up-to-date tendons. A side is the direction from the wrap geom's centre to the middle of
    the arc, in the geom's frame (and in its plane for a cylinder). Between the arc's end points
    that is their mean direction, unless the arc spans more than half a turn, which the path's
    direction of arrival tells.
    """
    objects = data.wrap_obj.ravel()
    points = data.wrap_xpos.reshape(-1, 3)
    geom_xpos = data.geom_xpos
    geom_xmat = data.geom_xmat.reshape(-1, 3, 3)
    geom_type = model.geom_type
    ten_wrapadr = data.ten_wrapadr
    ten_wrapnum = data.ten_wrapnum
    cylinder = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
    empty_sides = np.empty((0, 3))
    paths = []
    if tendons is None:
        tendons = range(model.ntendon)
    for tendon in tendons:
        num = int(ten_wrapnum[tendon])
        start = int(ten_wrapadr[tendon])
        path = objects[start : start + num].copy()
        if num <= 2:
            paths.append(_TendonPath(path, empty_sides))
            continue
        # A geom's two points are consecutive and follow a site, so the previous point always exists.
        arcs = [k for k in range(num) if path[k] >= 0][::2]
        if not arcs:
            paths.append(_TendonPath(path, empty_sides))
            continue
        sides = np.empty((len(arcs), 3))
        for row, k in enumerate(arcs):
            geom = int(path[k])
            frame = geom_xmat[geom]
            gpos = geom_xpos[geom]
            p_k = points[start + k]
            first = (p_k - gpos) @ frame
            second = (points[start + k + 1] - gpos) @ frame
            arrival = (p_k - points[start + k - 1]) @ frame
            if int(geom_type[geom]) == cylinder:
                f0, f1, f2 = float(first[0]), float(first[1]), 0.0
                s0, s1, s2 = float(second[0]), float(second[1]), 0.0
                a0, a1, a2 = float(arrival[0]), float(arrival[1]), 0.0
            else:
                f0, f1, f2 = float(first[0]), float(first[1]), float(first[2])
                s0, s1, s2 = float(second[0]), float(second[1]), float(second[2])
                a0, a1, a2 = float(arrival[0]), float(arrival[1]), float(arrival[2])
            ca0 = f1 * a2 - f2 * a1
            ca1 = f2 * a0 - f0 * a2
            ca2 = f0 * a1 - f1 * a0
            cs0 = f1 * s2 - f2 * s1
            cs1 = f2 * s0 - f0 * s2
            cs2 = f0 * s1 - f1 * s0
            sign = -1.0 if (ca0 * cs0 + ca1 * cs1 + ca2 * cs2) < 0.0 else 1.0
            sides[row, 0] = sign * (f0 + s0)
            sides[row, 1] = sign * (f1 + s1)
            sides[row, 2] = sign * (f2 + s2)
        paths.append(_TendonPath(path, sides))
    return paths


def _same_paths(paths_ref: Sequence[Sequence[_TendonPath]], paths: Sequence[Sequence[_TendonPath]]) -> np.ndarray:
    """Per pose and tendon, whether two models' paths have the same objects, each passed on the same side."""
    same = np.empty((len(paths), len(paths[0])), dtype=bool)
    for k, (pose_ref, pose) in enumerate(zip(paths_ref, paths)):
        row = same[k]
        for tendon, (a, b) in enumerate(zip(pose_ref, pose)):
            ao, bo = a.objects, b.objects
            if ao.shape != bo.shape or ao.tobytes() != bo.tobytes():
                row[tendon] = False
            elif len(a.sides) == 0:
                row[tendon] = True
            else:
                row[tendon] = bool(np.all(np.sum(a.sides * b.sides, axis=1) > 0))
    return same


def _moment_arm_factors(ref: mujoco.MjModel, hinge: Mapping[int, float]) -> np.ndarray:
    """Per tendon, the factor of a moment-arm coefficient on hinges, or one for a plain angle."""
    factors = np.ones(ref.ntendon)
    for tendon in range(ref.ntendon):
        adr, num = ref.tendon_adr[tendon], ref.tendon_num[tendon]
        if ref.wrap_type[adr] != mujoco.mjtWrap.mjWRAP_JOINT:
            continue
        wraps = [w for w in range(adr, adr + num) if ref.jnt_type[ref.wrap_objid[w]] == mujoco.mjtJoint.mjJNT_HINGE]
        weights = [abs(float(ref.wrap_prm[w])) for w in wraps]
        if wraps and 0 < max(weights) < _ANGLE_COEF:
            factors[tendon] = sum(c * hinge.get(int(ref.wrap_objid[w]), 1.0) for c, w in zip(weights, wraps)) / sum(weights)
    return factors


def _scale_tendons(spec: mujoco.MjSpec, ref: mujoco.MjModel, ratio: np.ndarray, moment_arm: np.ndarray) -> None:
    """Lengths, limits and ties scale with each tendon's ratio; spring and damper forces are kept.

    The coefficients of a fixed tendon cannot be edited in a spec. On hinges whose coefficients
    are moment arms, the spring's coefficients carry the factor instead: its length stays an
    angle times the old moment arm, and its joint torque grows with the moment arm.
    """
    index = {t.name: ref.tendon(t.name).id if t.name else i for i, t in enumerate(spec.tendons)}
    for position, tendon in enumerate(spec.tendons):
        i = index[tendon.name] if tendon.name else position
        r = ratio[i]
        if moment_arm[i] != 1.0:
            tendon.stiffness = np.asarray(tendon.stiffness) * moment_arm[i]
            tendon.damping = np.asarray(tendon.damping) * moment_arm[i]
        if r == 1.0:
            continue
        tendon.range = np.asarray(tendon.range) * r
        tendon.margin *= r
        springlength = np.asarray(tendon.springlength, dtype=float)
        if not np.all(springlength == -1):
            tendon.springlength = springlength * r
        tendon.stiffness = _soften(tendon.stiffness, r)
        tendon.damping = _soften(tendon.damping, r)
    for eq in spec.equalities:
        if eq.type == mujoco.mjtEq.mjEQ_TENDON:
            # L1 = sum c_k L2^k. The slope c_1 is a kinematic ratio and stays: a tendon's
            # excursion need not change as its length does.
            a = ratio[index[eq.name1]]
            b = ratio[index[eq.name2]] if eq.name2 else 1.0
            eq.data[:5] = [c if k == 1 else a * c / b**k for k, c in enumerate(eq.data[:5])]


def _scale_muscles(
    spec: mujoco.MjSpec,
    ref: mujoco.MjModel,
    ref_data: mujoco.MjData,
    data: mujoco.MjData,
    ratio: np.ndarray,
    slide: Mapping[int, float],
    peak_force: np.ndarray,
    moment_arm: np.ndarray,
) -> None:
    """Optimal fibre and tendon slack lengths follow the muscle-tendon length; peak force is kept."""
    for position, actuator in enumerate(spec.actuators):
        i = ref.actuator(actuator.name).id if actuator.name else position
        is_muscle_gain = int(ref.actuator_gaintype[i]) == int(mujoco.mjtGain.mjGAIN_MUSCLE)
        is_muscle_bias = int(ref.actuator_biastype[i]) == int(mujoco.mjtBias.mjBIAS_MUSCLE)
        if not (is_muscle_gain or is_muscle_bias):
            continue
        if int(ref.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_TENDON):
            t = ref.actuator_trnid[i, 0]
            r = ratio[t]
            if moment_arm[t] != 1.0:
                # Fixed wrap coefficients are read-only. Gear scales muscle excursion and
                # torque together without changing the shared tendon or its passive spring.
                # Mixed slide and hinge paths cannot use one gear for both contributions.
                start = ref.tendon_adr[t]
                joints = ref.wrap_objid[start : start + ref.tendon_num[t]]
                if np.all(ref.jnt_type[joints] == mujoco.mjtJoint.mjJNT_HINGE):
                    r = moment_arm[t]
                    actuator.gear[0] *= r
        elif int(ref.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT):
            r = slide.get(int(ref.actuator_trnid[i, 0]), 1.0)
        elif abs(ref_data.actuator_length[i]) > mujoco.mjMINVAL:
            r = data.actuator_length[i] / ref_data.actuator_length[i]
        else:
            r = 1.0
        actuator.lengthrange = ref.actuator_lengthrange[i] * r
        # MuJoCo derives automatic active and passive peak forces independently from the (now scaled) mass.
        if is_muscle_gain and ref.actuator_gainprm[i, 2] < 0:
            gain = np.array(actuator.gainprm)
            gain[2] = peak_force[i]
            actuator.gainprm = gain
        if is_muscle_bias and ref.actuator_biasprm[i, 2] < 0:
            bias = np.array(actuator.biasprm)
            bias[2] = float(ref.actuator_biasprm[i, 3] / max(float(ref.actuator_acc0[i]), mujoco.mjMINVAL))
            actuator.biasprm = bias


def _align_roots(spec: mujoco.MjSpec, ref: mujoco.MjModel, scaled: mujoco.MjModel, factors: Mapping[str, np.ndarray]) -> None:
    """Keep each pose's lowest contact point at its unscaled height.

    For every free-floating tree with a scaled body, the root height of ``qpos0`` (through the
    root body's position) and of each keyframe changes on its own, so that the tree's lowest
    collision geom is as high as in the unscaled model in that pose. Keyframes may differ from
    ``qpos0``, so one offset for all of them would sink some into the floor.
    """
    keys, aligned = scaled.key_qpos.copy(), False
    ref_data: mujoco.MjData | None = None
    scaled_data: mujoco.MjData | None = None
    for joint in range(scaled.njnt):
        if int(scaled.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        root = int(scaled.jnt_bodyid[joint])
        tree = np.flatnonzero(scaled.body_rootid == root)
        if not any(scaled.body(int(b)).name in factors for b in tree):
            continue
        geoms = [
            g
            for g in range(scaled.ngeom)
            if scaled.body_rootid[scaled.geom_bodyid[g]] == root
            and (scaled.geom_contype[g] or scaled.geom_conaffinity[g])
            and int(scaled.geom_type[g]) in _SUPPORTED
        ]
        if not geoms:
            continue
        if ref_data is None:
            ref_data = mujoco.MjData(ref)
            scaled_data = mujoco.MjData(scaled)
        lift = _lowest(ref, ref.qpos0, geoms, ref_data) - _lowest(scaled, scaled.qpos0, geoms, scaled_data)
        name = scaled.body(root).name
        body = spec.body(name) if name else spec.bodies[root]
        # qpos0 of a free joint is its body's pose, given in the parent frame.
        offset = _frame_rot(body.frame).T @ np.array([0.0, 0.0, lift])
        body.pos = np.asarray(body.pos) + offset
        height = int(scaled.jnt_qposadr[joint]) + 2
        for k in range(scaled.nkey):
            keys[k, height] += _lowest(ref, ref.key_qpos[k], geoms, ref_data) - _lowest(
                scaled, scaled.key_qpos[k], geoms, scaled_data
            )
        aligned = True
    if aligned:
        for key, qpos in zip(spec.keys, keys):
            key.qpos = qpos


def _lowest(model: mujoco.MjModel, qpos: np.ndarray, geoms: Sequence[int], data: mujoco.MjData | None = None) -> float:
    """World height of the lowest point of ``geoms`` in the pose ``qpos``."""
    data = mujoco.MjData(model) if data is None else data
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)  # geom poses are all this needs
    return min(_geom_bottom(model, data, g) for g in geoms)


def _geom_bottom(model: mujoco.MjModel, data: mujoco.MjData, index: int) -> float:
    """World height of the lowest point of geom ``index``, after kinematics."""
    kind = int(model.geom_type[index])
    size = model.geom_size[index]
    up = data.geom_xmat[index].reshape(3, 3)[2]  # world z in the geom's frame
    if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
        mesh = int(model.geom_dataid[index])
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[start : start + count]
        return float(data.geom_xpos[index, 2] + np.min(vertices @ up))
    if kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        extent = size[0]
    elif kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        extent = size[0] + size[1] * abs(up[2])
    elif kind == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        extent = size[1] * abs(up[2]) + size[0] * np.hypot(up[0], up[1])
    elif kind == int(mujoco.mjtGeom.mjGEOM_BOX):
        extent = np.abs(up) @ size
    else:  # ellipsoid
        extent = np.linalg.norm(up * size)
    return float(data.geom_xpos[index, 2] - extent)
