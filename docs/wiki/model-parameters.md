# Model parameters

`myo_sim.physics.muscle_strength` provides model-only strength transforms and isometric maximal voluntary torque (MVC) calibration:

```python
from myo_sim.physics.muscle_strength import (
    MaxTorqueMeasurement,
    calibrate_muscle_strength,
    max_torque_terms,
    peak_force,
    scale_muscle_strength,
    scale_muscle_strength_spec,
    strength_factor_from_body_mass,
)

force = peak_force(model)                         # active peak force per actuator
passive = peak_force(model, model.actuator_biasprm)
scale_muscle_strength(model, 0.8)                   # compiled model, in place
scale_muscle_strength_spec(spec, per_actuator)      # spec, in place; returns spec
scale_muscle_strength(model, 1.3, muscles=["BIClong", "BRA"])   # selected muscles only

trials = [MaxTorqueMeasurement("r_elbow_flex", qpos_90deg, torque=62.0)]
cal = calibrate_muscle_strength(model, trials, prior=strength_factor_from_body_mass(68.0, 75.2))
scale_muscle_strength(model, cal.factors)
```

Factors are positive finite scalars or `(nu,)` arrays. Entries for non-muscle
actuators are ignored. Active and native muscle-bias force capacities scale
together; other gain/bias laws, geometry, activation dynamics and clamps stay
unchanged. Automatic forces are resolved using MuJoCo's `scale/acc0` rule before
explicit values are written. The spec variant compiles a copy to preserve the
caller's editable frames, and validates the selected factors before changing parameters.

The keyword-only `muscles` argument accepts a sequence of distinct muscle
actuator names. Both transforms leave other actuators unchanged, including
automatic force settings. Unknown, duplicate or non-muscle names raise
`ValueError` before any parameters change. Omit `muscles` to scale every muscle.

`max_torque_terms` evaluates each actuator's active and passive torque plus the
joint springs along the joint's coupled motion (via `myo_sim.physics.joint_coupling`)
at steady activation, without gravity, rejecting force clamps, multi-state
actuators, gravity compensation and stateless muscle control clamps that exclude
`[0, 1]`. `calibrate_muscle_strength` fits bounded linear least-squares strength
factors (pure NumPy active-set BVLS, no `scipy` runtime dependency) regularized
weakly toward `prior`. Non-muscle actuators remain at zero control/activation;
their zero-input forces (such as a position servo's bias) and the joints' passive
torque are included as fixed contributions rather than fitted strength. Net
joint torques do not identify individual synergists, so the fitted factors
represent effective strength. Task/checkpoint provenance
and the legacy gain-only sarcopenia convention remain in downstream applications.

## Selected-body mass and mass centre

```python
from myo_sim.physics.body_mass import scale_body_mass, shift_body_com

heavier_arm = scale_body_mass(model, represented_mass=4.5, bodies=["arm"])
subject = scale_body_mass(model, participant_mass=90, reference_mass=60, bodies=["arm"])
leaning = shift_body_com(model, "torso", [0.02, 0.0, 0.0])
```

The two modes of `scale_body_mass` are distinct. `represented_mass` sets the selected bodies' total
model mass in kg; the participant/reference mode multiplies their original
masses by an explicit ratio. A partial limb's mass is not its participant's
whole-body mass. Supply exactly one mode with positive finite masses.

Only the named bodies are selected, without implicit descendants. `None` selects
every non-world body, including fixed scenery and held objects. Select anatomy
explicitly when those must remain unchanged. Selected inertias scale by the same
factor as mass; geometry, COM, inertial frames and strength are preserved. The
result is an independent compiled-model copy with MuJoCo constants refreshed.
Automatic muscle forces are frozen before mass changes alter their `acc0`.
Equality settings, including runtime-edited connect anchors, and geometric
statistics (`center`, `extent`, `meansize`) stay unchanged. Default `meanmass`
and `meaninertia` follow the scaled model; custom values are preserved.
This does not infer density distributions, resize anatomy or choose a strength
factor from body mass.

`shift_body_com` moves the mass centre of one body along the axes of the body's
frame. The mass and the inertia about the mass centre stay fixed. Constants,
muscle strength, equality settings and statistics are treated as above. The body
must have mass and must not be compiled as `simple`. To move the mass centre of
such a body, set `simple='false'` on its `<body>` element and compile the model
again.

## Muscle activation time constants

```python
from myo_sim.physics.activation_dynamics import (
    activation_time_constants,
    scale_activation_time_constants,
    scale_activation_time_constants_spec,
)

tau_act, tau_deact = activation_time_constants(model)
scale_activation_time_constants(model, act_factors=1.5, deact_factors=2.0)
scale_activation_time_constants_spec(spec, 1.25)
```

Factors are positive finite scalars or `(nu,)` arrays; `deact_factors` defaults
to `act_factors` when omitted. Only `mjDYN_MUSCLE` actuators are updated
(`actuator_dynprm[:, 0]` and `actuator_dynprm[:, 1]`); motors, stateless muscles,
peak active/passive force capacities, geometry and clamps remain unchanged.

## Passive joint mechanics

```python
from myo_sim.physics.joint_mechanics import scale_joint_mechanics

stiffer = scale_joint_mechanics(model, damping=2.0, stiffness=1.5)
reduced_rom = scale_joint_mechanics(model, range_scale=0.75, joints=["elbow_flexion_r"])
```

`joints=None` selects all independent 1-DOF (`hinge` and `slide`) joints,
skipping `free`/`ball` joints and dependent joints driven by active `mjEQ_JOINT`
equalities. `damping` and `stiffness` accept non-negative finite scalars or
`(n_selected,)` arrays; `range_scale` accepts positive finite values and scales
limited joint intervals `[lo, hi]` around `clip(qpos0, lo, hi)` so reference
postures remain limit-free. Automatic muscle peak forces are frozen before
`mj_setConst` refreshes derived model constants on the returned copy.
Equality settings, including runtime-edited connect anchors, and all model
statistics are preserved because these transforms change neither geometry nor
mass.
