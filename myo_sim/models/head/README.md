# MyoHead

A simplified rigid kinematic head-and-neck model (no muscle actuators) derived from the HAT (Head-Arms-Trunk) body segment geometry used in OpenSim full-body models.

## Anatomical scope

| Property | Value |
|---|---|
| Degrees of freedom | 0 |
| Actuators (muscles) | 0 — rigid kinematic scaffold only |
| Body segments | neck, head |
| Primary joints | none (neck_rotation and neck_flexion are commented out) |

## Known limitations

- [ ] No muscle actuators — the model provides geometry and kinematics only; neck muscle forces are not represented.

## Manual adjustments

- Joint `neck_rotation` and `neck_flexion` are commented out in `myohead_rigid_chain.xml`, producing a fully locked (zero-DOF) rigid head used when the torso chain is composed. Uncomment both joints there to restore the standard two-DOF neck configuration.

## Changelog

**2026-06-03** — Refactor model structure and enhance asset management.
**2026-05-26** — Documentation pass; deprecated arm/elbow files removed from sibling directories.
**2025-05-27** — Initial addition of head model alongside body and arm models.

## Citation

See repository README.
