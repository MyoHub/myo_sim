"""Check a scaled model against its reference, and refit its muscles' operating curves.

Run :func:`fit_length_ranges` after :func:`myo_sim.scaling.scale_spec` whenever segments have different
factors; a uniform factor does not need it. It adapts the idea of Modenese et al. (2016,
doi:10.1016/j.jbiomech.2015.11.006), which preserves each muscle's normalised operating curve over the
joints' ranges, to MuJoCo's ``lengthrange``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from .scaling import (
    _coupling_indices,
    _forward_tendons,
    _same_paths,
    _tendon_paths,
    _TendonPath,
    assemble_qpos,
    free_joints,
    matched_poses,
)

# Muscles named in a check's detail.
_MAX_NAMED = 10


@dataclass
class CheckResult:
    """One check of a scaled model.

    Attributes:
        name: Name of the check.
        passed: Whether ``value`` is within ``threshold``.
        value: The measured quantity.
        threshold: Its limit.
        detail: What was measured, and the worst element.
    """

    name: str
    passed: bool
    value: float
    threshold: float
    detail: str = ""


@dataclass
class ScaledModelChecks:
    """The checks of a scaled model against its reference."""

    results: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Whether every check passed."""
        return all(r.passed for r in self.results)

    def __getitem__(self, name: str) -> CheckResult:
        return next(r for r in self.results if r.name == name)

    def to_dict(self) -> dict:
        """The results as plain data."""
        return {"passed": self.passed, "checks": [asdict(r) for r in self.results]}


def _check_pair(model: mujoco.MjModel, reference: mujoco.MjModel) -> None:
    """Check the index correspondence used for paired poses, paths and muscle lengths."""
    for kind, count, expected in (
        ("joint", model.njnt, reference.njnt),
        ("tendon", model.ntendon, reference.ntendon),
        ("actuator", model.nu, reference.nu),
    ):
        if count != expected:
            raise ValueError(f"Expected {expected} {kind}s, got {count}.")
        for index in range(count):
            name = getattr(model, kind)(index).name
            original = getattr(reference, kind)(index).name
            if name != original:
                raise ValueError(f"Expected {kind} {original!r} at index {index}, got {name!r}.")
    for key in ("jnt_type", "actuator_trntype", "actuator_trnid", "actuator_gaintype"):
        if not np.array_equal(getattr(model, key), getattr(reference, key)):
            raise ValueError(f"Mismatched {key} in scaled and reference models.")


def fit_length_ranges(
    spec: mujoco.MjSpec,
    reference: mujoco.MjModel,
    *,
    n: int = 300,
    seed: int = 0,
    min_r2: float = 0.9,
) -> tuple[mujoco.MjSpec, dict[str, float]]:
    """Return a copy of a scaled spec whose muscles keep the reference's normalised lengths.

    Over shared random poses where both paths run the same way, each muscle's reference
    length is regressed on its scaled length, ``L_ref = a + b L_scaled``, and its range becomes
    ``(range_ref - a) / b``. That is exact whenever the path scaled affinely. MuJoCo derives
    optimal fibre and tendon slack length from ``lengthrange``, so this refits both. A muscle
    whose fit is worse than ``min_r2``, or whose length does not vary, keeps the range it has.

    Args:
        spec: The scaled spec; it is not changed.
        reference: The compiled unscaled model, with the same actuators.
        n: Number of sampled poses.
        seed: Seed of the pose sampler.
        min_r2: Smallest R² at which a fit is used.

    Returns:
        The refitted spec, and muscle name -> R² of its fit.

    Raises:
        ValueError: If joint, tendon or actuator correspondence is lost, or fewer than two poses are requested.
    """
    fitted = spec.copy()
    scaled = fitted.copy().compile()
    _check_pair(scaled, reference)
    if n < 2:
        raise ValueError("A refit requires at least two poses.")
    muscles = _muscles(reference)
    ref_poses, poses = matched_poses(reference, scaled, n, seed)
    tendons = _refit_tendons(reference, scaled)
    lengths_ref, paths_ref = _lengths_and_paths(reference, ref_poses, tendons)
    lengths, paths = _lengths_and_paths(scaled, poses, tendons)
    same = np.ones((n, reference.ntendon), dtype=bool)
    same[:, tendons] = _same_paths(paths_ref, paths)
    same_path = _same_tendon_actuators(reference, same)
    r2: dict[str, float] = {}
    for position, actuator in enumerate(fitted.actuators):
        i = reference.actuator(actuator.name).id if actuator.name else position
        if i not in muscles:
            continue
        x, y = lengths[same_path[:, i], i], lengths_ref[same_path[:, i], i]
        if len(x) < 2:
            r2[reference.actuator(i).name] = 0.0
            continue
        if np.ptp(x) < 1e-9 or np.ptp(y) < 1e-9:
            r2[reference.actuator(i).name] = 1.0
            continue
        b, a = np.polyfit(x, y, 1)
        total = float(np.sum((y - y.mean()) ** 2))
        fit_r2 = 1.0 - float(np.sum((y - (a + b * x)) ** 2)) / total
        r2[reference.actuator(i).name] = fit_r2
        if fit_r2 >= min_r2 and b > 0:
            actuator.lengthrange = (reference.actuator_lengthrange[i] - a) / b
    return fitted, r2


def check_scaled_model(
    model: mujoco.MjModel,
    reference: mujoco.MjModel,
    *,
    n: int = 200,
    seed: int = 0,
    steps: int = 300,
    operating_tol: float = 0.05,
    min_sign_agreement: float = 0.99,
    max_speed: float = 100.0,
    max_constraint: float = 0.01,
) -> ScaledModelChecks:
    """Check a scaled model against its unscaled reference.

    The checks are ``operating_range`` (the normalised length of every muscle over shared random
    poses matches the reference), ``moment_arm_signs`` (where the reference's moment arm exceeds
    5 mm in the default pose, the scaled model's has the same sign), ``stability`` (a passive and lightly activated
    rollout stays finite and slow) and ``constraints`` (the equality residuals in that rollout,
    joint couplings and tendon ties, stay small). The first two hold for each muscle, and each
    ``value`` is that of the worst muscle, so a single wrong muscle fails them.

    Args:
        model: The compiled scaled model.
        reference: The compiled unscaled model.
        n: Number of sampled poses.
        seed: Seed of the pose sampler and the rollout.
        steps: Number of steps of the rollout.
        operating_tol: Limit on each muscle's 99th percentile, over the poses, of the normalised
            length difference. That is a fraction of the muscle's own range: 0.05 moves its active
            force by at most 6 % of its peak in the median muscle of ``myofullbody``, and 18 % in the worst.
        min_sign_agreement: Smallest fraction of each muscle's moment arms with the reference's
            sign. A muscle crosses far fewer than 100 joints, so the default allows no flip.
        max_speed: Limit on the largest joint speed in the rollout (rad/s or m/s).
        max_constraint: Limit on the largest equality residual in the rollout's second half,
            beyond the reference's (m or rad).

    Returns:
        The results of the four checks.

    Raises:
        ValueError: If joint, tendon or actuator correspondence is lost or either sample is empty.
    """
    _check_pair(model, reference)
    if n < 1 or steps < 1:
        raise ValueError("Validation requires positive pose and step counts.")
    stability, constraints = _check_rollouts(model, reference, seed, steps, max_speed, max_constraint)
    return ScaledModelChecks(
        [
            _check_operating_range(model, reference, n, seed, operating_tol),
            _check_moment_arm_signs(model, reference, 0.005, min_sign_agreement),
            stability,
            constraints,
        ]
    )


def _muscles(model: mujoco.MjModel) -> set[int]:
    return {i for i in range(model.nu) if model.actuator_gaintype[i] == mujoco.mjtGain.mjGAIN_MUSCLE}


def _refit_tendons(reference: mujoco.MjModel, scaled: mujoco.MjModel) -> list[int]:
    """Only a wrapping surface can change the route of a structurally identical tendon."""
    for key in ("tendon_num", "wrap_type", "wrap_objid"):
        if not np.array_equal(getattr(reference, key), getattr(scaled, key)):
            return list(range(reference.ntendon))
    wrap = mujoco.mjtWrap
    fixed = [int(wrap.mjWRAP_JOINT), int(wrap.mjWRAP_SITE), int(wrap.mjWRAP_PULLEY)]
    dynamic = ~np.isin(reference.wrap_type, fixed)
    return np.flatnonzero(np.logical_or.reduceat(dynamic, reference.tendon_adr)).tolist()


def _lengths_and_paths(
    model: mujoco.MjModel, poses: np.ndarray, tendons: list[int] | None = None
) -> tuple[np.ndarray, list[list[_TendonPath]]]:
    """Actuator lengths and tendon wrap paths evaluated in a single kinematics pass per pose."""
    data = mujoco.MjData(model)
    out = np.empty((len(poses), model.nu))
    paths: list[list[_TendonPath]] = []
    for k, q in enumerate(poses):
        data.qpos[:] = q
        _forward_tendons(model, data)
        mujoco.mj_transmission(model, data)
        out[k] = data.actuator_length
        paths.append(_tendon_paths(model, data, tendons))
    return out, paths


def _same_tendon_actuators(reference: mujoco.MjModel, tendon_same: np.ndarray) -> np.ndarray:
    """Per pose and actuator, whether a muscle's path runs the same way in both models."""
    same = np.ones((len(tendon_same), reference.nu), dtype=bool)
    on_tendon = np.flatnonzero(reference.actuator_trntype == mujoco.mjtTrn.mjTRN_TENDON)
    same[:, on_tendon] = tendon_same[:, reference.actuator_trnid[on_tendon, 0]]
    return same


def _actuator_lengths(model: mujoco.MjModel, poses: np.ndarray, data: mujoco.MjData) -> np.ndarray:
    """Actuator lengths at each pose, evaluated in the caller's ``data`` so that it is allocated once."""
    out = np.empty((len(poses), model.nu))
    for k, q in enumerate(poses):
        data.qpos[:] = q
        _forward_tendons(model, data)
        mujoco.mj_transmission(model, data)
        out[k] = data.actuator_length
    return out


def _normalised(model: mujoco.MjModel, lengths: np.ndarray, ids: list[int]) -> np.ndarray:
    ranges = model.actuator_lengthrange[ids]
    return (lengths[:, ids] - ranges[:, 0]) / (ranges[:, 1] - ranges[:, 0])


def _check_operating_range(model: mujoco.MjModel, reference: mujoco.MjModel, n: int, seed: int, tol: float) -> CheckResult:
    ids = sorted(_muscles(reference))
    if not ids:
        return CheckResult("operating_range", True, 0.0, tol, "no muscles")
    for label, source in (("scaled", model), ("reference", reference)):
        ranges = source.actuator_lengthrange[ids]
        invalid = ~np.isfinite(ranges).all(axis=1) | (ranges[:, 1] <= ranges[:, 0])
        if invalid.any():
            index = ids[int(np.argmax(invalid))]
            name = source.actuator(index).name or str(index)
            return CheckResult("operating_range", False, float("inf"), tol, f"invalid {label} length range for {name}")
    q_ref, q_model = matched_poses(reference, model, n, seed)
    difference = np.abs(
        _normalised(model, _actuator_lengths(model, q_model, mujoco.MjData(model)), ids)
        - _normalised(reference, _actuator_lengths(reference, q_ref, mujoco.MjData(reference)), ids)
    )
    per_muscle = np.quantile(difference, 0.99, axis=0)
    order = np.argsort(-per_muscle)
    above = [f"{reference.actuator(ids[i]).name} ({per_muscle[i]:.3f})" for i in order if per_muscle[i] > tol]
    shown = ", ".join(above[:_MAX_NAMED]) + (f" and {len(above) - _MAX_NAMED} more" if len(above) > _MAX_NAMED else "")
    detail = f"each muscle's 99th percentile of |normalised length difference|; {len(above)} of {len(ids)} muscles above {tol}"
    value = float(per_muscle[order[0]])
    return CheckResult("operating_range", value <= tol, value, tol, f"{detail}: {shown}" if above else detail)


def _moment_arms(model: mujoco.MjModel, eps: float = 1e-6) -> np.ndarray:
    """Coupled length derivatives for free hinges and the three local axes of each ball joint."""
    data = mujoco.MjData(model)
    indices = _coupling_indices(model)
    base = assemble_qpos(model, data, _indices=indices)
    dofs = [int(model.jnt_dofadr[j]) for j in free_joints(model) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    for j in np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_BALL):
        start = int(model.jnt_dofadr[j])
        dofs.extend(range(start, start + 3))

    columns = []
    direction = np.zeros(model.nv)
    for dof in dofs:
        direction.fill(0)
        direction[dof] = 1
        lengths = []
        for sign in (1, -1):
            q = base.copy()
            mujoco.mj_integratePos(model, q, direction, sign * eps)
            assemble_qpos(model, data, q, _indices=indices)
            mujoco.mj_transmission(model, data)
            lengths.append(data.actuator_length.copy())
        columns.append((lengths[0] - lengths[1]) / (2 * eps))
    return np.stack(columns, axis=1) if columns else np.empty((model.nu, 0))


def _check_moment_arm_signs(
    model: mujoco.MjModel, reference: mujoco.MjModel, min_arm: float, min_fraction: float
) -> CheckResult:
    ids = sorted(_muscles(reference))
    arms, arms_ref = _moment_arms(model)[ids], _moment_arms(reference)[ids]
    large = np.abs(arms_ref) > min_arm
    agree = np.sign(arms) == np.sign(arms_ref)
    counted = np.flatnonzero(large.any(axis=1))
    per_muscle = (large & agree)[counted].sum(axis=1) / large[counted].sum(axis=1)
    fraction = float(per_muscle.min()) if counted.size else 1.0
    flipped = sorted({reference.actuator(ids[i]).name for i in np.flatnonzero(np.any(large & ~agree, axis=1))})
    detail = f"worst muscle of {int(large.sum())} muscle-axis pairs above {min_arm * 1000:.0f} mm; flipped: {flipped or 'none'}"
    return CheckResult("moment_arm_signs", fraction >= min_fraction, fraction, min_fraction, detail)


def _rollout(model: mujoco.MjModel, seed: int, steps: int) -> tuple[float, float, str]:
    """Largest joint speed and late equality residual of a rollout; a note on failure."""
    rng = np.random.default_rng(seed)
    data = mujoco.MjData(model)
    assemble_qpos(model, data)
    speed, residual = 0.0, 0.0
    for k in range(steps):
        data.ctrl[:] = 0.0 if k < steps // 2 else rng.uniform(0, 0.2, model.nu)
        mujoco.mj_step(model, data)
        # MuJoCo can reset an unstable simulation to a finite state.
        warnings = np.flatnonzero(data.warning.number)
        if len(warnings):
            return float("inf"), float("inf"), f"MuJoCo warning {int(warnings[0])} at step {k}"
        if not np.isclose(data.time, (k + 1) * model.opt.timestep, rtol=1e-9, atol=0):
            return float("inf"), float("inf"), f"simulation time reset at step {k}"
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            return float("inf"), float("inf"), f"non-finite state at step {k}"
        speed = max(speed, float(np.abs(data.qvel).max()) if model.nv else 0.0)
        if k >= steps // 2:
            equality = data.efc_pos[data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY]
            residual = max(residual, float(np.abs(equality).max()) if equality.size else 0.0)
    return speed, residual, ""


def _check_rollouts(
    model: mujoco.MjModel,
    reference: mujoco.MjModel,
    seed: int,
    steps: int,
    max_speed: float,
    max_constraint: float,
) -> tuple[CheckResult, CheckResult]:
    speed, residual, note = _rollout(model, seed, steps)
    _, residual_ref, note_ref = _rollout(reference, seed, steps)
    if note_ref:
        note = f"invalid reference rollout: {note_ref}"
        speed = residual = float("inf")
    baseline = residual_ref if not note_ref else 0.0
    limit = baseline + max_constraint
    return (
        CheckResult("stability", speed < max_speed, speed, max_speed, note or "largest joint speed (rad/s or m/s)"),
        CheckResult(
            "constraints", residual <= limit, residual, limit, note or f"largest equality residual; reference {baseline:.2e}"
        ),
    )
