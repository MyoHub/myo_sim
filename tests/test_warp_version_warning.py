"""The mujoco-warp version warning: when it fires, and how often."""

import warnings
from importlib.metadata import PackageNotFoundError

import pytest

import myo_sim
from myo_sim.build import warp_version


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(warp_version, "_warned", False)


def _install(monkeypatch: pytest.MonkeyPatch, installed: str | None) -> None:
    def fake_version(_: str) -> str:
        if installed is None:
            raise PackageNotFoundError
        return installed

    monkeypatch.setattr(warp_version, "version", fake_version)


@pytest.mark.parametrize("name", ["myoarm_r", "myohands", "myofullbody", "myolegs", "myotorso", "myoelbow"])
def test_warns_on_old_version_for_models_with_wrap_geoms(monkeypatch, name):
    _install(monkeypatch, "3.15.0")
    with pytest.warns(UserWarning, match="mujoco_warp#1713.*mujoco_warp#1714"):
        myo_sim.load_spec(name)


def test_warns_once_per_process(monkeypatch):
    _install(monkeypatch, "3.15.0")
    with pytest.warns(UserWarning):
        myo_sim.load_spec("myoelbow")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        myo_sim.load_spec("myoelbow")


@pytest.mark.parametrize(
    ("installed", "name"),
    [
        ("3.16.0", "myoelbow"),
        ("3.17.1", "myofullbody"),
        ("4.0.0", "myoelbow"),
        (None, "myoelbow"),
        ("dev", "myoelbow"),
        ("3.15.0", "myolegs26"),  # no wrap geoms
    ],
)
def test_silent_when_not_affected(monkeypatch, installed, name):
    _install(monkeypatch, installed)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        myo_sim.load_spec(name)
