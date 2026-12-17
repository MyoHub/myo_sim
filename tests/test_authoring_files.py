# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Public authoring operations preserve input files and competing output writers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from myo_sim import authoring
from myo_sim.authoring import archive as archive_module


@pytest.fixture
def inputs(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source.xml"
    source.write_text(
        '<mujoco><worldbody><body name="body"><joint/><geom size=".1"/>'
        '<site name="s" pos=".1 0 0"/></body></worldbody></mujoco>'
    )
    model = mujoco.MjSpec.from_file(str(source)).compile()
    patch = tmp_path / "patch.json"
    patch.write_text(
        json.dumps(
            dict(
                schema=1,
                fingerprint=authoring.model_fingerprint(model),
                mujoco_version=mujoco.__version__,
                sites=[dict(name="s", pos=[0.2, 0, 0])],
                inertias=[],
            )
        )
    )
    return source, patch


def _archive(source: Path, output: Path, *, overwrite: bool = False) -> Path:
    return authoring.save_model_archive(mujoco.MjSpec.from_file(str(source)), output, overwrite=overwrite)


def test_no_overwrite_preserves_a_writer_that_finishes_at_publication(
    inputs: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, patch = inputs
    output = tmp_path / "competing-output"
    written = b"another writer completed"
    calls = []
    publish = Path.rename if os.name == "nt" else os.link

    def competing_writer(staged: Path, destination: Path) -> Any:
        if Path(destination).resolve() == output:
            assert Path(staged).stat().st_size > 0
            calls.append(staged)
            output.write_bytes(written)
        return publish(staged, destination)

    if os.name == "nt":
        monkeypatch.setattr(Path, "rename", competing_writer)
    else:
        monkeypatch.setattr(os, "link", competing_writer)
    with pytest.raises(FileExistsError):
        _archive(source, output)

    assert len(calls) == 1
    assert output.read_bytes() == written
    assert set(tmp_path.iterdir()) == {source, patch, output}


def test_existing_output_is_refused_before_any_native_compilation(
    inputs: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _ = inputs
    output = tmp_path / "existing-output"
    output.write_bytes(b"keep this output")

    def forbidden_compile(spec: mujoco.MjSpec) -> mujoco.MjModel:
        raise AssertionError("Existing outputs must be refused before compilation")

    monkeypatch.setattr(mujoco.MjSpec, "compile", forbidden_compile)
    with pytest.raises(FileExistsError):
        _archive(source, output)
    assert output.read_bytes() == b"keep this output"


def test_in_place_archive_update_requires_overwrite(inputs: tuple[Path, Path], tmp_path: Path) -> None:
    source, patch = inputs
    archive = tmp_path / "instance.model"
    _archive(source, archive)
    spec = mujoco.MjSpec.from_zip(archive)
    document = json.loads(patch.read_text())
    document["fingerprint"] = authoring.model_fingerprint(spec.copy().compile())
    edited = authoring.apply_model_patch(spec, document)
    before = archive.read_bytes()

    with pytest.raises(FileExistsError):
        authoring.save_model_archive(edited, archive)
    assert archive.read_bytes() == before

    authoring.save_model_archive(edited, archive, overwrite=True)
    np.testing.assert_allclose(mujoco.MjSpec.from_zip(archive).compile().site("s").pos, [0.2, 0, 0])


def test_failed_archive_removes_partial_output_and_preserves_destination(
    inputs: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, patch = inputs
    output = tmp_path / "previous.zip"
    output.write_bytes(b"previous completed output")

    def failed_check(*args: Any, **kwargs: Any) -> None:
        raise ValueError("equivalence check failed")

    monkeypatch.setattr(archive_module, "_validate_equivalence", failed_check)
    with pytest.raises(ValueError, match="equivalence check failed"):
        _archive(source, output, overwrite=True)
    assert output.read_bytes() == b"previous completed output"
    assert set(tmp_path.iterdir()) == {source, patch, output}
