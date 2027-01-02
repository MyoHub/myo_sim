"""Warn when an installed mujoco-warp gets tendons that wrap a geom wrong."""

from __future__ import annotations

import warnings
from importlib.metadata import PackageNotFoundError, version

import mujoco

from .hand import tendon_wrap_geom_names

# google-deepmind/mujoco_warp#1713 and #1714, fixed in 3.16. See models/arm/README.md.
MIN_MUJOCO_WARP = (3, 16)
_warned = False


def _installed_version() -> tuple[int, int] | None:
    """Return mujoco-warp's (major, minor), or None if it is absent or not numeric."""
    try:
        major, minor = version("mujoco-warp").split(".")[:2]
        return int(major), int(minor)
    except (PackageNotFoundError, ValueError):
        return None


def warn_if_old_mujoco_warp(spec: mujoco.MjSpec) -> None:
    """Warn once per process if a tendon of *spec* wraps a geom and mujoco-warp < 3.16 is installed.

    Args:
        spec: The model being loaded.
    """
    global _warned
    if _warned:
        return
    installed = _installed_version()
    if installed is None or installed >= MIN_MUJOCO_WARP or not tendon_wrap_geom_names(spec):
        return
    _warned = True
    warnings.warn(
        f"mujoco-warp {installed[0]}.{installed[1]} is installed. Before "
        f"{MIN_MUJOCO_WARP[0]}.{MIN_MUJOCO_WARP[1]}, tendons can be longer than in CPU "
        "MuJoCo: arm and hand tendons often by up to about 3 mm "
        "(google-deepmind/mujoco_warp#1713), and in rare postures every tendon that wraps "
        "a geom by up to about 230 mm (google-deepmind/mujoco_warp#1714). "
        f"Train with mujoco-warp {MIN_MUJOCO_WARP[0]}.{MIN_MUJOCO_WARP[1]} or newer.",
        stacklevel=3,
    )
