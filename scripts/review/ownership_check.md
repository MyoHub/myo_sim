Judge one question about this myo_sim pull request: does the code it adds belong in the myo_sim library, and does the
description (commit message bodies, or the PR description) give the ownership and reuse evidence that REVIEW.md asks for? Go by what the diff and the code on the branch and on the
base branch do, not by what the title or description claims.

Ownership, as REVIEW.md states it:
- myo_sim owns reusable model construction and anatomical/physical transforms: MJCF/XML model definitions and composition,
  geometry and segment scaling, mass and inertia, muscle and tendon parameters, model-only calibration, and physics/plugin
  primitives acting on the model.
- MyoSuite owns measurement and source adapters, scientific analysis, experiment and subject-fitting workflows, task
  configuration, rewards, observations, training and CPU/mjlab wiring, except the benchmark-specific evaluation below. None of
  that belongs here.
- mm-evalkit owns benchmark-specific evaluation. It states how well a controller, policy or model reproduces the human
  recordings of a named dataset, and includes the dataset reader, cohort selection, alignment, EMG/GRF comparisons,
  statistics and exclusion audits. None of that belongs here.
- Model-only calibration from measured values stays in myo_sim (`calibrate_muscle_strength`). Estimation from measurements,
  such as subject or marker fitting, stays in MyoSuite (`myosuite.biomechanics`).
- No module of the library imports MyoSuite or `mm_evalkit`.

pass: the diff adds only library-owned code or models, duplicates no primitive on the base branch, and the description names why it
belongs in myo_sim, the existing symbols considered or reused, and the code removed or why none could be. Docs, tests and
asset-only changes pass when they duplicate nothing.
fail: anything else, or you cannot tell.

Report each problem with file:line. Title it by kind and file: "wrong owner: <file>",
"duplicate of <existing symbol>: <file>", or, with no file, "missing ownership evidence". One finding per file and kind; name
the other lines in its text, and say where the code should live instead.
Severity: high for task, reward, training or experiment logic in the library, or a duplicated algorithm; medium for missing
ownership/reuse evidence; low for a helper that should be thinner.
