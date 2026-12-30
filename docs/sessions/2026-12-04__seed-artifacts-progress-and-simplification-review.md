# Seed artifacts, progress output, and compatibility review

Date: 2026-12-04

## Scope

This session followed the 2026-12-03 reporting/session summary and addressed
per-seed training artifacts, end-of-seed progress output, GitHub branch
synchronization, and removal of unnecessary experimental compatibility
machinery.

## Per-seed withholding and checkpoints

- Confirmed that the earlier training implementation selected withheld stocks
  once using `training.seed`, before the seed loop.
- Moved withheld-stock selection, training-decision construction, and
  normalizer fitting inside the seed loop.
- Each seed now trains with the independent withheld-symbol set derived from
  that seed.
- Recorded `withheld_symbols` in:
  - `metrics.seed_metrics["<seed>"]`, including skipped seeds;
  - each checkpoint manifest record; and
  - each serialized checkpoint payload.
- Removed run-level `split.withheld_symbols`; it was misleading when multiple
  seeds use different sets.
- Added resume checks for per-seed withheld-symbol compatibility.
- Updated focused training/resume tests to use nonzero withholding and verify
  distinct per-seed metadata.

## Full-history progress output

- Added a textual stdout progress bar for the end-of-seed full-history
  backtests and comparison plot.
- Progress includes one task per saved epoch plus one final plot task.
- Output identifies the seed and phase, for example:

  ```text
  full-history: seed=97 [####--------------------] 1/7 backtested epoch 1
  full-history: seed=97 [########################] 7/7 complete
  ```

- The final progress increment occurs after comparison plot creation.

## Seed configuration analysis

- Traced `training.seed` and `training.seeds` across train, evaluate, report,
  recommend, baseline, and sample-config paths.
- Confirmed that each value in `training.seeds` is an independent training
  repetition with no model-state sharing.
- Identified the scalar `seed` as an implicit primary-model selector plus a
  reused source of run-level randomness.
- Recommended removing scalar `training.seed`, rather than silently using
  `seeds[0]`.
- The intended future model identity is the explicit tuple
  `(run_id, seed, epoch)`.
- `evaluate` and `report` may compare all checkpoints, while any operation that
  produces a recommendation must resolve exactly one checkpoint and record
  the resolved run, seed, and epoch.
- Updated the experimental compatibility simplification plan with this
  recommendation for future detailed design.

## Compatibility review

- Reviewed active RL code, tests, recent commits, local run artifact modes, and
  prior session summaries.
- Identified removable compatibility clusters:
  - default merging and missing-key acceptance for resolved manifests;
  - automatic/legacy split reconstruction;
  - old checkpoint config-hash projections;
  - checkpoint policy/scoring migration markers;
  - missing per-seed metadata and old checkpoint filename fallbacks;
  - recommendation-date fallback;
  - pre-change binary checkpoint fixtures;
  - transitional stateful-callback plumbing; and
  - the scalar primary-seed concept.
- Distinguished those from active experimental fallbacks and policies that
  should remain, including observed-price handling, device normalization,
  integrity checks, disjoint validation lookback, model/convolution choices,
  and active risk metrics.

## Git and GitHub

- Created three logical commits for prior work:
  - `1d8a296` clipped-score selection and report exposure;
  - `045c607` per-seed withheld-symbol training and artifacts;
  - `484cc58` experiment plans and compatibility review.
- Pushed with SSH alias `github-donaldpg-donpg1`, authenticated as `DonaldPG`.
- Fast-forwarded `experiment/rl-mode` to the same `484cc58` branch tip as
  `experiment/reward-shaping`.
- Verified both remote branches pointed to the same commit with zero
  divergence.
- The progress-output work and this summary are being recorded after that
  synchronization.

## Validation

Commands run before the final documentation/progress commit:

```text
python -m py_compile pytaaadl_rl/experiments.py tests/test_operations.py
pytest -q tests/test_operations.py::test_training_saves_every_epoch_and_selects_calibration_and_development_highs
pytest -q tests/test_operations.py
pytest -q
git diff --check
```

Results:

- Progress/training-resume matrix: `18 passed`
- Operations suite: `52 passed`
- Full RL suite after the clipped-ranking regression fix: `192 passed`
- Python compilation passed
- `git diff --check` passed before committing the progress/docs update

## Repository state

- No generated HDF5 data, trained model files, quote data, or plots were added.
- The local `configs/rl-experiment-Pp75.toml` override remains uncommitted.
- Detailed implementation of scalar-seed removal is intentionally deferred to
  the simplification plan and should begin with a schema cutoff plus
  characterization tests rather than an ad hoc search-and-replace.
