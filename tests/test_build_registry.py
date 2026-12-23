import xml.etree.ElementTree as ET
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

import myo_sim
from myo_sim import load_model
from myo_sim.build import compose
from myo_sim.build.compose import ALIASES, MODEL_REGISTRY, BuildStrategy, ModelRegistration


def test_aliases_resolve_to_registered_models():
    unknown = {target for target in ALIASES.values() if target not in MODEL_REGISTRY}

    assert not unknown, f"ALIASES point at names missing from MODEL_REGISTRY: {sorted(unknown)}"


def test_model_registration_uses_explicit_build_strategy():
    field_names = {field.name for field in fields(ModelRegistration)}

    assert "build_strategy" in field_names
    assert "arms_body_only" not in field_names
    assert "right_hand_from_arm" not in field_names
    assert "both_hands_from_arm" not in field_names


def test_every_registered_model_has_build_strategy():
    expected = {
        "myotorso_arms": BuildStrategy.TORSO_ARMS,
        "myotorso": BuildStrategy.TORSO_BODY,
        "myoarms": BuildStrategy.ARMS_BODY,
        "myoarm_r": BuildStrategy.RIGHT_ARM_BODY,
        "myotorso_arm_r": BuildStrategy.TORSO_ARMS,
        "myohand_r": BuildStrategy.RIGHT_HAND,
        "myohands": BuildStrategy.BOTH_HANDS,
        "myofullbody": BuildStrategy.FULLBODY,
        "myolegs": BuildStrategy.LEGS_BODY,
        "myolegs26": BuildStrategy.LEGS26_BODY,
        "myotorso_abdomen": BuildStrategy.TORSO_ABDOMEN,
        "myolegs_abdomen": BuildStrategy.LEGS_ABDOMEN,
    }

    assert {name: registration.build_strategy for name, registration in MODEL_REGISTRY.items()} == expected


def test_every_registered_model_includes_scene_floor():
    for name in MODEL_REGISTRY:
        model = load_model(name)

        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor") >= 0, name


def test_compose_does_not_depend_on_static_myotorso_xml():
    source = (Path(__file__).resolve().parents[1] / "myo_sim" / "build" / "compose.py").read_text()

    assert 'Path("torso/myotorso.xml")' in source
    assert "myotorso.xml" not in source.replace('Path("torso/myotorso.xml")', "")


def test_generate_xml_files_writes_base_model_outputs(tmp_path, monkeypatch):
    expected_targets = {
        "myoarms": Path("arm/myoarms.xml"),
        "myotorso": Path("torso/myotorso.xml"),
        "myolegs": Path("leg/myolegs.xml"),
        "myolegs26": Path("leg/myolegs26.xml"),
        "myofullbody": Path("myofullbody.xml"),
    }
    spec_calls = []
    compile_calls = []

    class FakeSpec:
        def __init__(self, model_name):
            self.model_name = model_name
            self.compiler = type("Compiler", (), {"meshdir": "", "texturedir": ""})()
            self.bodies = []
            self.geoms = []
            self.sites = []
            self.ngeom = 0
            self.nsite = 0
            self.geom_contype = []
            self.geom_conaffinity = []

        def copy(self):
            return FakeSpec(self.model_name)

        def compile(self):
            compile_calls.append(self.model_name)
            return self

        def to_xml(self):
            assert self.compiler.meshdir == ""
            assert self.compiler.texturedir == ""
            return f'<mujoco model="{self.model_name}"/>\n'

    def fake_build_generated_model_spec(model_name):
        spec_calls.append(model_name)
        return FakeSpec(model_name)

    def fail_load_model(model_name):
        raise AssertionError(f"generate_xml_files should build specs directly, not compiled models: {model_name}")

    def fail_save_last_xml(path, model):
        raise AssertionError("generate_xml_files should use MjSpec.to_xml(), not mj_saveLastXML()")

    monkeypatch.setattr(compose, "build_spec", fake_build_generated_model_spec, raising=False)
    monkeypatch.setattr(myo_sim, "load_model", fail_load_model)
    monkeypatch.setattr(compose.mujoco, "mj_saveLastXML", fail_save_last_xml)

    output_paths = compose.generate_xml_files(tmp_path)

    assert compose.GENERATE_XML_TARGETS == expected_targets
    assert spec_calls == list(expected_targets)
    assert compile_calls == list(expected_targets)
    assert output_paths == [tmp_path / rel_path for rel_path in expected_targets.values()]
    for path, model_name in zip(output_paths, expected_targets):
        source = path.read_text()
        assert source.startswith(f'<mujoco model="{model_name}">')
        assert '<compiler meshdir="' in source
        assert 'texturedir="' in source


def test_generated_xml_uses_portable_relative_asset_paths(tmp_path: Path) -> None:
    assets = tmp_path / "model files" / "assets"
    output = tmp_path / "export" / "model.xml"
    with patch.object(compose, "ROOT", assets):
        compose.write_spec_xml(mujoco.MjSpec(), output)

    compiler = ET.parse(output).getroot().find("compiler")
    assert compiler.get("meshdir") == compiler.get("texturedir") == "../model files/assets"


def test_generated_xml_supports_assets_on_another_drive(tmp_path: Path) -> None:
    spec = compose.build_spec("myoarm_r")
    output = tmp_path / "arm.xml"
    with patch("os.path.relpath", side_effect=ValueError("paths on different drives")):
        compose.write_spec_xml(spec, output)

    compiler = ET.parse(output).getroot().find("compiler")
    assert compiler.get("meshdir") == compiler.get("texturedir") == compose.ROOT.as_posix()
    assert mujoco.MjModel.from_xml_path(str(output)).nmesh > 0


def test_sanitize_spec_xml_unwraps_nested_classless_defaults():
    xml = """<mujoco>
  <default>
    <geom contype="0"/>
    <default>
      <geom contype="0"/>
      <tendon width="0.001"/>
      <default class="arm">
        <joint limited="true"/>
      </default>
      <default class="arm">
        <joint limited="true"/>
      </default>
    </default>
  </default>
</mujoco>
"""

    sanitized = compose.sanitize_spec_xml(xml)

    assert "<default>\n    <geom" in sanitized
    assert sanitized.count("<geom") == 1
    assert sanitized.count("<tendon") == 1
    assert '<default class="arm">' in sanitized
    assert sanitized.count('class="arm"') == 1
    assert sanitized.count("<default>") == 1


def test_generated_xml_keeps_floor_collision_enabled(tmp_path):
    output_paths = compose.generate_xml_files(tmp_path)

    for output_path in output_paths:
        model = mujoco.MjModel.from_xml_path(str(output_path))
        floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

        assert floor_id >= 0, output_path
        assert model.geom_contype[floor_id] == 1, output_path
        assert model.geom_conaffinity[floor_id] == 1, output_path


def test_myolegs26_knee_reset_uses_baked_tibia_offsets():
    model = load_model("myolegs26")
    knee_translation_joints = (
        "knee_r_translation1",
        "knee_r_translation2",
        "knee_l_translation1",
        "knee_l_translation2",
    )

    for joint_name in knee_translation_joints:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        qpos_adr = model.jnt_qposadr[joint_id]

        assert abs(model.qpos0[qpos_adr]) < 1e-12, joint_name
        assert model.jnt_range[joint_id][0] <= 0 <= model.jnt_range[joint_id][1], joint_name

    equality_root = ET.parse(compose.LEGS26_ASSETS_XML).getroot().find("equality")
    knee_polycoef_offsets = {
        joint.get("joint1"): float(joint.get("polycoef", "").split()[0])
        for joint in equality_root.iter("joint")
        if joint.get("joint1") in knee_translation_joints
    }

    assert knee_polycoef_offsets == {joint_name: 0.0 for joint_name in knee_translation_joints}


def test_myolegs26_loads_assembled_at_qpos0():
    model = load_model("myolegs26")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    eq_residual = max(
        (abs(data.efc_pos[i]) for i in range(data.nefc) if data.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_EQUALITY),
        default=0.0,
    )

    assert eq_residual < 1e-6


def test_generated_myofullbody_uses_musclemimic_scene(tmp_path):
    output_paths = compose.generate_xml_files(tmp_path)
    myofullbody_xml = output_paths[list(compose.GENERATE_XML_TARGETS).index("myofullbody")]
    source = myofullbody_xml.read_text()

    assert 'material name="MatPlane"' in source
    assert 'mesh name="meshscene"' not in source


def collision_flags_by_name(model: mujoco.MjModel) -> dict[str | tuple[str, int], tuple[int, int]]:
    """Collision flags keyed by geom name, or by body name and order among the body's unnamed geoms."""
    flags: dict[str | tuple[str, int], tuple[int, int]] = {}
    unnamed_count: dict[int, int] = {}
    for geom_id in range(model.ngeom):
        key: str | tuple[str, int] = model.geom(geom_id).name
        if not key:
            body_id = int(model.geom_bodyid[geom_id])
            key = (model.body(body_id).name, unnamed_count.get(body_id, 0))
            unnamed_count[body_id] = key[1] + 1
        flags[key] = (int(model.geom_contype[geom_id]), int(model.geom_conaffinity[geom_id]))
    return flags


def test_generated_xml_preserves_geom_collision_flags(tmp_path):
    output_paths = compose.generate_xml_files(tmp_path)

    for model_name, output_path in zip(compose.GENERATE_XML_TARGETS, output_paths):
        built_model = load_model(model_name)
        generated_model = mujoco.MjModel.from_xml_path(str(output_path))

        assert collision_flags_by_name(generated_model) == collision_flags_by_name(built_model), output_path


def test_generated_xml_preserves_collision_flags_of_geoms_in_frames(tmp_path):
    # MjSpec.to_xml() writes geoms created in a frame after the body's other geoms, and a frame's bodies first.
    size = [0.05, 0, 0]
    spec = mujoco.MjSpec()
    spec.worldbody.add_frame(pos=[1, 0, 0]).add_geom(name="world_frame", size=size, contype=0, conaffinity=4)
    body = spec.worldbody.add_body(name="body", pos=[0, 0, 1])
    body.add_freejoint()
    body.add_geom(name="plain_first", size=size, contype=1, conaffinity=1)
    frame = body.add_frame(name="named_frame", pos=[0.2, 0, 0])
    frame.add_geom(name="in_named_frame", size=size, contype=0, conaffinity=0)
    child_in_frame = frame.add_body(name="child_in_frame")
    child_in_frame.add_geom(size=size, contype=2, conaffinity=0)
    child_in_frame.add_geom(size=size, contype=0, conaffinity=2)
    body.add_frame(pos=[0, 0.2, 0]).add_geom(name="in_unnamed_frame", size=size, contype=4, conaffinity=0)
    body.add_geom(name="plain_last", size=size, contype=1, conaffinity=2)
    body.add_body(name="child_plain").add_geom(size=size, contype=8, conaffinity=1)
    body.add_geom(size=size, contype=2, conaffinity=2)
    reference = spec.compile()
    output_path = tmp_path / "frames.xml"

    compose.write_spec_xml(spec, output_path)
    generated = mujoco.MjModel.from_xml_path(str(output_path))

    assert collision_flags_by_name(generated) == collision_flags_by_name(reference)


def test_build_kwargs_do_not_leak_into_later_builds():
    registered = dict(MODEL_REGISTRY["myofullbody"].build_kwargs)
    default = load_model("myofullbody").body("Full Body").pos.copy()
    myo_sim.load_spec("myofullbody", build_kwargs={"root_pos": (5.0, 5.0, 5.0)})
    assert MODEL_REGISTRY["myofullbody"].build_kwargs == registered
    np.testing.assert_allclose(load_model("myofullbody").body("Full Body").pos, default)


def test_generated_xml_preserves_unnamed_elements_in_frames(tmp_path: Path) -> None:
    spec = mujoco.MjSpec.from_string("""<mujoco>
      <asset><material name="red" rgba="1 0 0 1"/><material name="blue" rgba="0 0 1 1"/></asset>
      <worldbody><body>
        <geom name="_myo_sim_export_geom_1" size=".05" pos=".5 0 0" contype="8"/>
        <geom size=".05" pos="1 0 0" contype="1" material="red"/>
        <frame><geom size=".05" pos="1.5 0 0" contype="2" material="blue"/>
          <site pos="1.5 0 0" group="3"/></frame>
        <geom size=".05" pos="2 0 0" contype="4"/>
        <site pos="1 0 0" group="2"/>
      </body></worldbody></mujoco>""")
    before = spec.to_xml()
    original = spec.compile()
    output = tmp_path / "unnamed.xml"
    compose.write_spec_xml(spec, output)
    generated = mujoco.MjModel.from_xml_path(str(output))
    for tag, attributes in (("geom", ("contype", "conaffinity", "matid")), ("site", ("group",))):

        def values(model: mujoco.MjModel) -> dict[tuple[float, ...], tuple[int, ...]]:
            positions = getattr(model, f"{tag}_pos")
            return {
                tuple(pos): tuple(int(getattr(model, f"{tag}_{field}")[i]) for field in attributes)
                for i, pos in enumerate(positions)
            }

        assert values(generated) == values(original)
    assert spec.to_xml() == before
    root = ET.fromstring(output.read_text())
    assert [g.get("name") for g in root.iter("geom") if g.get("name")] == ["_myo_sim_export_geom_1"]
    assert not any(s.get("name") for s in root.iter("site"))
    assert not any(b.get("name") for b in root.iter("body"))


def test_mirrored_arm_specs_define_unique_default_classes() -> None:
    for model_name in ("myoarms", "myohands", "myotorso_arms", "myofullbody"):
        spec = myo_sim.load_spec(model_name)
        model = spec.compile()
        xml = spec.to_xml()
        root = ET.fromstring(xml)
        named_classes = [element.get("class") for element in root.iter("default") if element.get("class") is not None]
        assert len(named_classes) == len(set(named_classes)), model_name
        assert "myoarm_l" in named_classes, model_name
        reloaded = mujoco.MjSpec.from_string(compose.sanitize_spec_xml(xml, model=model))
        assert reloaded.compile().nu == model.nu
