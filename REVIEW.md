# Review rules

These rules apply to every reviewer of a `myo_sim` pull request: people, Claude Code Review, Codex, Antigravity/Gemini and the local
`scripts/review/local_review.sh`. `AGENTS.md` / `CLAUDE.md` point here. MyoSuite's `REVIEW.md` states the same split from the
consumer side; keep the two in step.

## Scope

- Automated review covers defects in the proposed source, tests and documentation. **Do not emit findings about commit Author,
  Committer, AI attribution or CLA identity.** The CLA rule in `AGENTS.md` (no AI co-author trailers) applies when creating
  commits.

## Ownership: what belongs in myo_sim

- `myo_sim` owns reusable model construction and anatomical/physical transforms: MJCF/XML model definitions and their
  composition, geometry and segment scaling, mass and inertia, muscle and tendon parameters and model-only calibration, and
  the physics/plugin primitives that act on the model.
- MyoSuite owns measurement and source adapters, scientific analysis, experiment and subject-fitting workflows, task
  configuration, rewards, observations, training and CPU/mjlab wiring, except the benchmark-specific evaluation below. A pull
  request here must not bring that logic into the library, even as a convenience helper. Method-specific trainers and networks
  stay in MyoSuite's top-level `training/<method>/`, outside its installable package.
- [mm-evalkit](https://github.com/amathislab/mm-evalkit) owns benchmark-specific evaluation. It states how well a controller,
  policy or model reproduces the human recordings of a named dataset, and includes the dataset reader, cohort selection,
  alignment, EMG/GRF comparisons, statistics and exclusion audits. MyoSuite keeps the checks that state whether one of its
  functions or tasks works, on any dataset and with the loader that the check needs, and the parsers of a file format or
  capture source.
- Model-only calibration from measured values stays here (`calibrate_muscle_strength`). Estimation from measurements, such as
  subject or marker fitting, stays in `myosuite.biomechanics`.
- Export reusable public APIs. No module of the library imports MyoSuite, its environments, its trainers or `mm_evalkit`.
- Before adding a helper, class or solver, search this repository and MyoSuite for an existing one. When MyoSuite already
  carries a model transform that belongs here, move it (with a MyoSuite PR that switches to the new API behind a version gate)
  instead of writing a second implementation.
- A MyoSuite consumer links the prerequisite `myo_sim` PR and requires a released version that provides the API. It does not
  copy the algorithm or hide a duplicate behind a fallback.
- Prefer the smallest compatible change: reuse composition and physics primitives and public APIs, remove superseded code,
  and keep public names, XML file names and serialized assets compatible or document the migration.

## Checks, approval and authorship

- Tests, lint and this review run locally through pre-commit (`pre-commit install` installs the pre-push review). State
  in the PR what ran and what did not.
- The agent review is optional and advisory. It is skipped when no agent CLI is installed or with `MYO_REVIEW=0`, and it
  never blocks a push unless the author sets `MYO_REVIEW=strict`. A pull request without it is reviewed by people as usual.
- Documentation (`docs/**`, `*.md`) may auto-merge, except `REVIEW.md`, `AGENTS.md`, `CLAUDE.md` and files under `.claude/`, `.agents/`,
  `.github/` and `scripts/review/`, which take an approval like code. Everything else needs one approval from a person other than the one
  who opened the pull request.

- A pull request is opened by a person, under their own GitHub account, who owns its design. Agents may write code locally for
  that person, and `scripts/review/local_review.sh --fix` may prepare follow-up fixes
  for the author to commit, but an agent or bot account must not open the pull request.
- A bot's clean review is not a human approval of design or implementation.

## What a review summary states

- Why the change belongs in `myo_sim`, the existing primitives reused (with paths, in both repositories), the new logic that
  was necessary, the code removed or simplified, compatibility consequences, and the checks run versus not run.
