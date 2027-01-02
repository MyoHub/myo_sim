# MyoArm

MyoArm is a MuJoCo musculoskeletal model of the right upper extremity — shoulder girdle through hand — derived from the MoBL upper-extremity OpenSim model and the MyoHand model.

## Anatomical scope

| Property | Value |
|---|---|
| Degrees of freedom | 38 |
| Actuators (muscles) | 63 |
| Body segments | clavicle, scapula, humerus, radius, ulna, carpals (scaphoid, lunate, triquetrum, pisiform, trapezium, trapezoid, capitate, hamate), metacarpals (1–5), proximal/middle/distal phalanges (digits 2–5), thumb phalanges |
| Primary joints | shoulder (sternoclavicular, acromioclavicular, glenohumeral, scapulothoracic constraints), elbow flexion, forearm pronation/supination, wrist flexion/deviation, finger MCP/PIP/DIP (digits 2–5), thumb CMC/MCP/IP |

## Reference model

- **Source:** [MoBL Upper Extremity Dynamic Model](https://simtk.org/projects/upexdyn/)
- **Paper:** Holzbaur et al., 2005 ([DOI](https://doi.org/10.1007/s10439-005-3320-7))

## Fidelity

![DELT1 left/right shoulder elevation relationship](../../../docs/images/DELT1_DELT1_l_shoulder_elv_r.png)

Example fidelity check (DELT1 left/right moment-arm and force-length plot) for symmetry and muscle jumping for upper limb. The full bimanual arm muscle check can be run with `tests/debug_muscle_bimanual.py`.


## Known limitations

- [ ] With mujoco-warp older than 3.16, float32 errors in the wrap solver make tendons longer than in CPU MuJoCo. Two cases occur: (1) Tendons with a sidesite inside their wrap geom (DELT2, DELT3, PECM1, ECRL, ECRB, ECU, FCR, PQ, FDP4, EDC2, EDC4, EDC5, EDM, FPL) are often up to about 3 mm longer, because the inside-wrap solve falls back to an approximate contact point ([mujoco_warp#1713](https://github.com/google-deepmind/mujoco_warp/issues/1713)); `tests/test_warp_parity.py` checks this case. (2) Close to the posture where a tendon starts to touch a wrap geom, it can take the wrong side of this geom ([mujoco_warp#1714](https://github.com/google-deepmind/mujoco_warp/issues/1714)). This concerns every model with wrap geoms, so all except `myolegs26`. With 3.11, a tendon is more than 5 mm too long in 0.42 % of 20,000 random postures of `myofullbody`, 0.23 % of `myoarm_r`, 0.10 % of `myohand_r` and 0.06 % of `myolegs`. The largest errors are 233 mm (`rect_abd_r`), 229 mm (`iliacus_r`) and 69 mm (`coracohum_ligament`) ([#246](https://github.com/MyoHub/myo_sim/issues/246)). Use mujoco-warp 3.16 or newer; `myo_sim.load_spec()` warns if an older one is installed. A third error remains up to 3.17: within about 1e-6 rad of such a posture, the length can be one circumference of the wrap geom too long ([mujoco_warp#1772](https://github.com/google-deepmind/mujoco_warp/issues/1772)).
- [ ] See [all open issues](https://github.com/MyoHub/myo_sim/issues)

## Manual adjustments

- Post-conversion adjustments to kinematic and dynamic behaviors to correct abnormal results from the automatic pipeline.
- Contact geometries manually designed with anatomical references; contact properties optimized for contact-rich behaviors.
- Muscle parameters updated during the 2026-05 refactor to improve force-length accuracy.

## Changelog

**2026-10-28** — Took `Elbow_BIC_BRD_ellipsoid_BIClong` out of the `BIClong_tendon` path. Within the elbow range it touched the path in 0.05 % of postures (below 0.4 µm in length and 0.04 mm in moment arm). Past the extension limit its onset gave NaN lengths in MuJoCo < 3.16, and its sidesite flipping sides made BIClong 15-20 mm longer at once. The geom and its sidesite stay in the chain so that model sizes and indices do not change.

**2026-06-29** — Compared MyoArm-derived full-body geoms against the previous MuscleMimic full-body model. The old reference contained non-collision wrap geoms `APL_torus_wrap_left` on `hamate_l`, `FCU_wrap_left` on `pisiform_l`, and `Trpzm_wrap_left` on `trapezium_l`; these are intentionally absent from the current MyoArm XML as they were never used. Removed `distph2_r_coll_2` from the required parity list because it duplicated the unnamed ellipsoid already present on `distph2_r`.

**2026-06-05** — Moved chest ownership to myotorso; added unit tests.

**2026-06-03** — Refactored model structure and enhanced asset management.

**2026-05-27** — Added contact XML; refactored arm model structure and updated muscle parameters.

**2026-05-25** — Removed redundant left arm; left arm now mirrored via mjspec. Hands extracted from arms via mjspec.

**2023-12-26** — Initial XML release of myoarm models.

## Citation

See repository README.
