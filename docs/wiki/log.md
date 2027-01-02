# Wiki Log

Append-only maintenance log, most recent first.

## 2027-01-02 Left hip axes of myolegs26
Changed: myo_sim/models/leg/assets/myolegs26_chain.xml, tests/test_leg_muscle_symmetry.py (#243), docs/wiki/testing-guide.md, CHANGELOG.md
Why: positive hip_adduction_l abducted the left leg and positive hip_rotation_l rotated it outwards, opposite to the right leg, to myolegs and to OpenSim's gait2392.

## 2027-01-02 Mass centre, scale factors and side sites in the documentation
Changed: CHANGELOG.md, docs/wiki/model-parameters.md, docs/wiki/model-authoring.md, docs/wiki/repository-map.md, docs/wiki/testing-guide.md
Why: `shift_body_com` (#241) and the error for scale factors without body names (#240) had no entry. The authoring guide said that a wrap without a side site, or with one on another body, does not load. MuJoCo compiles both.

## 2026-12-23 Optional motion-capture marker sets
Changed: myo_sim/markersets/__init__.py, myo_sim/models/markersets/, tests/test_markersets.py, tests/test_markerset_ik.py, docs/wiki/repository-map.md, docs/wiki/testing-guide.md, CHANGELOG.md
Why: fitting motion capture needs the common marker sets as model sites. Fitting markers to recorded data belongs in MyoSuite, so only the resulting positions are kept here.

## 2026-12-23 PyTorch and JAX tests in CI
Changed: .github/workflows/ci.yml, docs/wiki/testing-guide.md
Why: no CI job installed PyTorch or JAX, so every test of those backends was skipped.

## 2026-12-23 Release preparation for 0.3.0
Changed: CHANGELOG.md, README.md, AGENTS.md, CONTRIBUTING.md, .gitignore, docs/wiki/build-and-composition.md, docs/wiki/repository-map.md, docs/wiki/testing-guide.md
Why: the changelog missed merged changes, some links were dead or did not work on PyPI, and three statements no longer matched the code.

## 2026-12-23 Head and trunk mass held for 1.0.0
Changed: myo_sim/models/head/assets/myohead_rigid_chain.xml, myo_sim/models/torso/assets/myotorso_chain.xml, myo_sim/build/mass.py, tests/test_mass_convention.py, tests/data/opensim_scaling/pose_reference.json, docs/wiki/testing-guide.md, CHANGELOG.md
Why: 0.3.0 keeps the head and torso masses of 0.2.5. Reverts b027257; revert this commit to bring the change back for 1.0.0.

## 2026-12-22 Scaling fixes and the supported use
Changed: myo_sim/scaling.py, myo_sim/scaling_checks.py, myo_sim/opensim_scales.py, tests/test_scaling*.py, tests/test_scale_groups.py, tests/test_opensim_pose_comparison.py, docs/wiki/model-scaling.md, docs/wiki/testing-guide.md, README.md, CHANGELOG.md
Why: slide-joint muscles, box and ellipsoid `fromto` shapes, inherited vectors, muscles on fixed hinge tendons, chained tendon ties, relative mesh paths and OpenSim 4 files scaled wrongly or failed, and unknown names or empty files passed without an error. Uniform scaling is documented as the supported use.

## 2026-12-21 Share dependency cleanup when pruning hands

Changed: myo_sim/build/hand.py, myo_sim/build/spec_edit.py, tests/test_spec_edit.py, docs/wiki/build-and-composition.md
Why: Pruning could leave sensors and equalities pointing to removed elements or names that changed when adding side suffixes.

## 2026-12-21 Portable relative asset paths in XML exports

Changed: myo_sim/build/compose.py, tests/test_build_registry.py, docs/wiki/build-and-composition.md
Why: Windows relative asset paths used backslashes, which are not path separators on POSIX.

## 2026-12-18 Mirrored arm and hand default classes
Changed: myo_sim/build/utils.py, tests/test_build_utils.py, tests/test_build_registry.py, CHANGELOG.md, docs/wiki/build-and-composition.md
Why: Bilateral models emitted duplicate default classes when both sides used the same local names.

## 2026-12-15 Retain independent equalities during unnamed deletions

Changed: myo_sim/build/spec_edit.py, tests/test_spec_edit.py, docs/wiki/build-and-composition.md
Why: An unnamed joint or tendon shared the empty string with the omitted second target of an unrelated equality.

## 2026-11-23 — Require MuJoCo 3.11 for wrap targets on copied specs
Changed: pyproject.toml, uv.lock, .github/workflows/ci.yml, tests/test_spec_edit.py, docs/wiki/testing-guide.md, CHANGELOG.md, docs/wiki/log.md
Why: before MuJoCo 3.11, reading `MjsWrap.target` on a copied spec dereferenced a null model pointer and crashed (google-deepmind/mujoco#3406); `delete_joint` reads wrap targets and MyoSuite calls it on copied specs.

## 2026-11-23 — Add dependency-safe joint and tendon deletion for MjSpec
Changed: myo_sim/build/spec_edit.py, tests/test_spec_edit.py, docs/wiki/build-and-composition.md, docs/wiki/repository-map.md, docs/wiki/testing-guide.md, CHANGELOG.md, docs/wiki/log.md
Why: downstream environments (MyoSuite arm-reach, table-tennis, MuscleMimic finger removal) each carried their own copy of this deletion code; one tested implementation avoids dangling tendons, equalities, actuators and sensors after `spec.delete(joint)`.
## 2026-12-15 XML export across Windows drives
Changed: myo_sim/build/compose.py, tests/test_build_registry.py
Why: MuJoCo needs absolute mesh and texture directories when the output and model assets are on different drives.

## 2026-11-23 - OpenSim comparison: mass, inertia and axis-mapping tests from MyoSuite #564
Changed: tests/test_opensim_pose_comparison.py, docs/wiki/testing-guide.md, docs/wiki/log.md
Why: MyoSuite #564 checked per-body mass and inertia ratios against OpenSim (including the preserved-mass cases), the affine inertia rule (probe and MyoLeg bodies) and the root and torso axis mapping; the comparison tests here did not.

## 2026-11-23 Select muscles when scaling strength
Changed: myo_sim/physics/muscle_strength.py, tests/test_physics_muscle_strength.py, docs/wiki/model-parameters.md, docs/wiki/testing-guide.md, CHANGELOG.md, docs/wiki/log.md
Why: Scaling a muscle group should preserve automatic force settings on unselected actuators.

## 2026-11-23 — Scale groups and scale inheritance
Changed: myo_sim/scaling.py, myo_sim/__init__.py, tests/test_scale_groups.py, docs/wiki/model-scaling.md, docs/wiki/testing-guide.md, docs/wiki/log.md, CHANGELOG.md
Why: MyoSuite's subject scaling kept `default_scale_groups` and `_body_scale_map`, model-level code that belongs next to `scale_spec`; moved here as `default_scale_groups` and `inherited_scales` with unchanged behaviour.

## 2026-11-15 — Resolve passive muscle peak force independently during scaling
Changed: myo_sim/scaling.py, tests/test_scaling.py, docs/wiki/log.md
Why: automatic active force (`gainprm[2] < 0`) previously overwrote explicit passive `biasprm[2]` and skipped automatic passive `biasprm[2] < 0` when active force was explicit (ported from MyoHub/myosuite#525 `5b855de2`).

## 2026-11-14 — Reject nonfinite scaling validation records
Changed: tests/test_opensim_pose_comparison.py, docs/wiki/log.md
Why: NaN records could disappear in the maximum self-regression score; check finite values and exact shapes before reducing both comparison gates.

## 2026-11-03 — Scaling review: per-muscle checks, wrap paths, smaller rules
Changed: myo_sim/scaling.py, myo_sim/scaling_checks.py, tests/test_scaling.py, docs/wiki/model-scaling.md, docs/wiki/log.md, CHANGELOG.md
Why: review of #149. The checks pooled all muscles, the wrap fallback compared only point counts, and sites, fitted primitives, aligned bodies and explicit welds did not follow the rules. Comparison with OpenSim unchanged.

## 2026-11-03 — Scaling attached specs, review tests
Changed: myo_sim/scaling.py, tests/test_scaling.py, docs/wiki/model-scaling.md, docs/wiki/log.md
Why: an attached spec's angle unit, euler sequence and meshdir were read from the root spec, so scaling a MyoSuite-style scene put factors on the wrong axes or lost its meshes; also carry over MyoSuite #525's remaining scaling tests and test the digit at real flexion.

## 2026-11-03 — OpenSim pose comparison
Changed: scripts/validate_opensim_scaling.py, tests/test_opensim_pose_comparison.py, tests/data/opensim_scaling/pose_fixture.json, tests/data/opensim_scaling/pose_reference.json, tests/data/opensim_scaling/pose_tolerances.json, docs/wiki/model-scaling.md, docs/wiki/testing-guide.md, docs/wiki/repository-map.md, docs/wiki/log.md
Why: compare moment arms, fibre lengths, tendon forces and torques of six leg muscles with OpenSim over a pose grid, as MyoSuite PR #564 did, with its bounds re-derived for myolegs and scale_spec.

## 2026-11-03 — Model scaling
Changed: myo_sim/scaling.py, myo_sim/opensim_scales.py, myo_sim/scaling_checks.py, myo_sim/__init__.py, tests/test_scaling.py, tests/test_opensim_comparison.py, tests/data/opensim_scaling/, scripts/validate_opensim_scaling.py, docs/wiki/model-scaling.md, docs/wiki/index.md, docs/wiki/repository-map.md, docs/wiki/testing-guide.md, README.md, CHANGELOG.md
Why: scale a model to known factors in myo_sim itself, compared with OpenSim's ModelScaler on Rajagopal2016. No model changes.
## 2026-11-16 — Add portable Hill-type muscle curves and joint-torque MjSpec compiler
Changed: myo_sim/physics/hill_muscle.py, myo_sim/physics/__init__.py, tests/test_physics_hill_muscle.py, docs/wiki/repository-map.md, docs/wiki/log.md
Why: external rigid-body and multi-physics engines (such as Genesis/Eden) reject spatial tendons and native muscle actuators; providing MuJoCo-exact NumPy/PyTorch Millard activation and FLV curves alongside a joint-torque spec stripper lets any downstream simulator drive `myo_sim` skeletons from a single source of truth.

## 2026-11-18 — Include non-muscle bias forces in strength calibration
Changed: myo_sim/physics/muscle_strength.py, tests/test_physics_muscle_strength.py, docs/wiki/model-parameters.md
Why: zero-control non-muscle actuators can exert force, so dropping their bias made fitted MVC torque disagree with native MuJoCo in mixed muscle/servo models.

## 2026-11-18 — Preserve unrelated settings in physics copy transforms
Changed: myo_sim/physics/body_mass.py, myo_sim/physics/joint_mechanics.py, tests/test_physics_body_mass.py, tests/test_physics_joint_mechanics.py, docs/wiki/model-parameters.md
Why: refreshing native constants overwrote custom visualization statistics and runtime-edited connect anchors; retain these settings while mass-dependent default statistics still follow body-mass changes.

## 2026-11-18 — Match posture coordinates to edited joint layouts
Changed: myo_sim/build/keyframes.py, tests/test_postures.py, docs/wiki/postures.md
Why: assigning a free-root height or a scalar angle after a joint replacement could overwrite an unrelated coordinate in the standing keyframe.

## 2026-11-18 — AGENTS.md is the instruction file; CLAUDE.md imports it
Changed: AGENTS.md, CLAUDE.md, docs/wiki/agent-workflow.md, docs/wiki/index.md, docs/wiki/log.md
Why: AGENTS.md was a symlink to CLAUDE.md, which checkouts without symlink support (Windows by default) write as a one-line text file, so agents that read AGENTS.md saw no instructions. AGENTS.md now holds the text; CLAUDE.md links it for readers and imports it for Claude Code with `@AGENTS.md`.

## 2026-11-15 — Preserve unnamed frame elements during XML export
Changed: myo_sim/build/compose.py, tests/test_build_registry.py, docs/wiki/build-and-composition.md
Why: exported frame elements change document order, so a copy receives temporary names for reliable compiled-attribute mapping before those names are removed.

## 2026-11-14 — Match generated XML materials and site groups by name
Changed: myo_sim/build/compose.py, tests/test_xml_visual_fidelity.py, docs/wiki/build-and-composition.md, CHANGELOG.md
Why: `MjSpec.to_xml()` writes frame-held geoms and sites after a body's other ones, so writing compiled materials and site groups in document order swapped them between elements of edited specs.

## 2026-11-14 — Match exported collision flags by geom name
Changed: myo_sim/build/compose.py, tests/test_build_registry.py, CHANGELOG.md
Why: `MjSpec.to_xml()` writes frame-held geoms after a body's other geoms, so writing compiled collision flags in document order swapped them between geoms of edited specs.

## 2026-11-11 — Preserve generated XML appearance
Changed: myo_sim/build/compose.py, tests/test_xml_visual_fidelity.py, tests/test_build_registry.py, docs/wiki/build-and-composition.md, docs/wiki/log.md
Why: merging exported attachment defaults replaced left-arm materials and changed attachment site groups when generated XML was reloaded.

## 2026-11-15 — Add passive joint mechanics transforms
Changed: myo_sim/physics/joint_mechanics.py, myo_sim/physics/__init__.py, tests/test_physics_joint_mechanics.py, docs/wiki/index.md, docs/wiki/model-parameters.md, docs/wiki/repository-map.md, docs/wiki/testing-guide.md, CHANGELOG.md
Why: passive joint damping, stiffness and `qpos0`-anchored range of motion can be scaled on independent 1-DOF joints without fighting `mjEQ_JOINT` couplings or changing automatic muscle peak forces.

## 2026-11-15 — Add muscle activation time-constant transforms
Changed: myo_sim/physics/activation_dynamics.py, myo_sim/physics/__init__.py, tests/test_physics_activation_dynamics.py, docs/wiki/index.md, docs/wiki/model-parameters.md, docs/wiki/repository-map.md, docs/wiki/testing-guide.md, CHANGELOG.md
Why: `mjDYN_MUSCLE` excitation-contraction rise and relaxation time constants (`dynprm[:, :2]`) can be scaled orthogonally on compiled models or editable specs without changing steady-state peak force, stateless muscles or geometry.

## 2026-11-15 — Muscle operating-range and moment-arm CI gates
Changed: tests/test_muscle_operating_range.py, docs/wiki/testing-guide.md, docs/wiki/log.md
Why: tendon, wrap or `lmax` edits can move muscles outside `[lmin, lmax]` with zero active contractile force while still compiling cleanly; fast dataset-free checks now gate active force capacity and moment-arm coupling across all composed models.

## 2026-11-15 — Add isometric MVC torque probing and muscle strength calibration
Changed: myo_sim/physics/muscle_strength.py, myo_sim/physics/__init__.py, tests/test_physics_muscle_strength.py, docs/wiki/index.md, docs/wiki/model-parameters.md, docs/wiki/repository-map.md, docs/wiki/testing-guide.md, CHANGELOG.md
Why: move isometric MVC torque probing (`max_torque_terms`) and per-muscle bounded least-squares strength calibration (`calibrate_muscle_strength`, pure NumPy BVLS) from MyoHub/myosuite#649 into `myo_sim` so models can be personalized to measured joint torques without MyoSuite or SciPy.

## 2026-11-12 — Add selected-body mass transforms
Changed: myo_sim/physics/body_mass.py, tests/test_physics_body_mass.py, docs/wiki/model-parameters.md, docs/wiki/index.md, docs/wiki/repository-map.md, docs/wiki/testing-guide.md, CHANGELOG.md
Why: represented model mass and an explicit participant/reference ratio are different inputs; model-only copy transforms preserve geometry and force capacity while refreshing native constants.
## 2026-11-12 — Add model-only muscle strength transforms
Changed: myo_sim/physics/muscle_strength.py, tests/test_physics_muscle_strength.py, docs/wiki/model-parameters.md, docs/wiki/index.md
Why: native active/passive force scaling and automatic-force resolution can be reused without importing subject fitting, environments or MyoSuite.
## 2026-11-11 — Linear XML composition copies
Changed: myo_sim/build/utils.py, tests/test_build_utils.py, docs/wiki/build-and-composition.md, docs/wiki/log.md
Why: recursive subtree copies and child-list searches repeated work during model loading; copy each node once while preserving include expansion and mirror output.
## 2026-11-11 — Preserve native sensor and contact settings
Changed: myo_sim/build/utils.py, tests/test_native_includes.py, docs/wiki/build-and-composition.md, docs/wiki/log.md
Why: include imports discarded sensor reference frames and common options, lost pair class defaults and rejected unnamed sensors on MuJoCo 3.4.

## 2026-11-12 — Skip compilation for empty posture selections
Changed: myo_sim/build/keyframes.py, tests/test_postures.py, docs/wiki/postures.md
Why: requesting no keyframes still compiled the spec, adding model-build overhead and rejecting unfinished assemblies despite making no edits.

## 2026-11-12 — Copy uncoupled functional projections
Changed: myo_sim/physics/joint_coupling.py, tests/test_physics_joint_coupling.py
Why: the functional projection returned its inputs when no joint equalities were active, so editing an output could mutate the original state; empty projections now return independent arrays while preserving Torch gradients.

## 2026-11-14 — Reject unsupported sensor tags in add_sensors
Changed: myo_sim/build/utils.py, tests/test_sensor_includes.py, docs/wiki/build-and-composition.md, docs/wiki/testing-guide.md, CHANGELOG.md
Why: `add_sensors` skipped every sensor tag outside its table, so a `<gyro>` or `<framepos>` in an include vanished from the model without a message.

## 2026-11-11 — Keep interpreter caches out of distributions
Changed: pyproject.toml, MANIFEST.in
Why: recursive build-package data globs bundled local Python bytecode; explicitly include build documentation and posture tables, and exclude cached bytecode from both distribution formats while retaining Python sources and model assets.

## 2026-11-11 — Preserve the MuJoCo CI matrix overrides
Changed: .github/workflows/ci.yml, docs/wiki/testing-guide.md
Why: ordinary uv run restored locked MuJoCo 3.9 after the matrix installed its requested version; reporting and tests now keep the override, and latest stays below MuJoCo 4.

## 2026-11-11 — Preserve empty torch fatigue selections
Changed: myo_sim/physics/fatigue.py, tests/test_physics_fatigue.py, CHANGELOG.md, docs/wiki/testing-guide.md
Why: the torch model factory used every actuator as a fallback for an empty muscle selection, so motor-only models and explicit empty selections disagreed with the CPU factory and could not reset with an empty fatigue vector.

## 2026-11-11 — Preserve complete imported keyframe state
Changed: myo_sim/build/utils.py, tests/test_keyframe_import.py, CHANGELOG.md, docs/wiki/build-and-composition.md, docs/wiki/testing-guide.md
Why: spec-level keyframe import discarded activation, control and mocap state and rejected unnamed keys even though native MJCF keyframes support them.

## 2026-11-12 — Own Torch fatigue reset values before state writes
Changed: myo_sim/physics/fatigue.py, tests/test_torch_fatigue_reset_ownership.py, tests/test_physics_fatigue.py, CHANGELOG.md, docs/wiki/testing-guide.md
Why: a reset vector viewing live MA was overwritten before MF received it, selected-row resets could reject a valid MF view due to overlapping storage, and float32 reversed NumPy vectors retained unsupported negative strides during conversion.

## 2026-11-11 — Reset Torch fatigue directly from tensors
Changed: myo_sim/physics/fatigue.py, tests/test_physics_fatigue.py
Why: converting reset vectors through NumPy rejected device tensors and tensors requiring gradients; direct Torch conversion preserves the state device, float32 dtype and vector shape checks.

## 2026-11-11 — Snapshot differentiable Torch fatigue state
Changed: myo_sim/physics/fatigue.py, tests/test_physics_fatigue.py
Why: serializing a state after a gradient-tracked step raised instead of producing a checkpoint; snapshots now detach only the exported values and preserve live gradients.

## 2026-11-11 — Validate NumPy fatigue state dimensions before updates
Changed: myo_sim/physics/fatigue.py, tests/test_physics_fatigue.py
Why: multidimensional reset vectors and incompatible checkpoints could replace fixed-size muscle compartments or partially overwrite state before failing; validate all inputs before mutation.

## 2026-11-11 — Bound compiled fatigue timestep caching
Changed: myo_sim/physics/fatigue.py, tests/test_physics_fatigue_cache.py
Why: varying timesteps retained a scalar Torch tensor for every distinct value for the process lifetime; a bounded LRU keeps recent immutable scalars while preserving graph reuse.

## 2026-11-11 — Keep zero-rate fatigue gradients finite
Changed: myo_sim/physics/fatigue.py, tests/test_physics_fatigue_gradients.py
Why: unused slow-mode switching calculations overflowed float32 backward passes when fatigue and recovery were disabled, even for a zero-length step; inactive divisions now use benign operands.

## 2026-11-12 — Validate Torch fatigue restores before mutation
Changed: myo_sim/physics/fatigue.py, tests/test_torch_fatigue_restore.py, docs/wiki/testing-guide.md, CHANGELOG.md
Why: a missing, nonnumeric or incompatible later compartment in a checkpoint previously left earlier live compartments overwritten after the restore failed.

## 2026-11-12 — Preserve inertia precision in generated XML
Changed: myo_sim/build/compose.py, tests/test_xml_inertia_precision.py, docs/wiki/build-and-composition.md
Why: six-digit native formatting can move an edited planar body's principal moments past the inertia triangle; generated XML now preserves the compiled moments without balancing or changing them.

## 2026-11-05 — Stay below MuJoCo 4
Changed: pyproject.toml, uv.lock, CHANGELOG.md
Why: MuJoCo 4 changes side-site semantics and moves some muscle paths, and the upcoming release would otherwise install it. The cap goes once the models are checked against the final 4.0.

## 2026-11-05 — Tag and GitHub release after PyPI publication
Changed: .github/workflows/publish.yml, docs/wiki/repository-map.md, docs/wiki/log.md
Why: one manual main-branch run now publishes the package and releases the same commit and artifacts on GitHub; failed release jobs can resume without another PyPI upload.

## 2026-11-04 — mujoco-warp version warning
Changed: myo_sim/build/warp_version.py, myo_sim/__init__.py, myo_sim/models/arm/README.md, tests/test_warp_version_warning.py, CHANGELOG.md, docs/wiki/testing-guide.md
Why: the arm README lists a mujoco-warp limitation that only a parity test on a GPU would reveal; loading a model now says so when the installed version is affected.

## 2026-11-04 — Posture API in place of the standing keyframe helpers
Changed: myo_sim/build/keyframes.py, myo_sim/__init__.py, myo_sim/build/compose.py, scripts/generate_postures.py, myo_sim/build/data/postures.json, tests/test_postures.py, docs/wiki/postures.md, CHANGELOG.md
Why: review of the release asked for keyframes to cover postures in general, so 0.2.4 ships the general API from the start, with `standing` as its only posture. No release ever had the old names, so nothing needs to keep working.

## 2026-11-03 — Standing keyframe, 0.2.4
Changed: scripts/generate_standing_keyframes.py, myo_sim/build/keyframes.py, myo_sim/build/data/standing_keyframes.json, myo_sim/build/compose.py, myo_sim/__init__.py, tests/test_standing_keyframe.py, docs/wiki/standing-keyframe.md, docs/wiki/index.md, docs/wiki/repository-map.md, docs/wiki/testing-guide.md, docs/wiki/build-and-composition.md, CHANGELOG.md, pyproject.toml, uv.lock
Why: qpos0 of the free-standing models violates the knee couplings and overlaps the arms with the thorax, so they had no clean start pose; the keyframe adds one without changing any model parameter.

## 2026-11-03 — Composition fixes from #150
Changed: myo_sim/build/compose.py, myo_sim/build/utils.py, tests/test_build_registry.py, tests/test_contact_paths.py, tests/test_legs_abdomen_build.py, tests/test_mirror_symmetry.py, tests/test_equivalence.py, scripts/render_composed_models.py, README.md, CHANGELOG.md, docs/wiki/build-and-composition.md, docs/wiki/engineering-standards.md, docs/wiki/repository-map.md, docs/wiki/testing-guide.md
Why: the build_kwargs leak, the pairs kept by disable_finger_collisions, the abdomen variants' contacts and heading, the mirrored cameras, and docs and a test that still used the removed build_model().

## 2026-10-28 — BIClong no longer wraps its elbow sphere
Changed: myo_sim/models/arm/assets/myoarm_r_tendon.xml, tests/test_model_stability.py, tests/test_tendon_path_continuity.py, tests/data/myofullbody_biclong_elbow_graze.json, docs/wiki/testing-guide.md, myo_sim/models/arm/README.md, CHANGELOG.md
Why: The wrap only acted past the elbow extension limit, where it gave NaN BIClong lengths (MuJoCo < 3.16) and 15-20 mm length jumps in random-activation rollouts of myofullbody.

## 2026-10-28 — CPU vs mujoco-warp tendon length parity test
Changed: tests/test_warp_parity.py, docs/wiki/testing-guide.md, myo_sim/models/arm/README.md
Why: EDC2 and the other tendons with a sidesite inside their wrap geom differed between CPU MuJoCo and mujoco-warp < 3.16 by up to about 3 mm (float32 inside-wrap fallback, google-deepmind/mujoco_warp#1713), so every hand and arm tendon is now checked on both backends.

## 2026-10-27 — Head and trunk mass convention
Changed: myo_sim/models/head/assets/myohead_rigid_chain.xml, myo_sim/models/torso/assets/myotorso_chain.xml, myo_sim/build/mass.py, tests/test_mass_convention.py, CHANGELOG.md
Why: the OpenSim torso mass already contained the head, leaving the head at about 2.5 % of body mass; head set to 6.94 % (de Leva) at unchanged total mass.
