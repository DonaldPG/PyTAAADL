# Backtest probability plot and artifact-path session summary

Date: 2026-12-03

## Scope

This session changed full-history backtest plots and the training CLI's
artifact-directory behavior.

## Full-history probability plot

- Added an information-only probability histogram beneath the account-value
  plot.
- The subplot uses a shared date axis with the account-value plot. Date
  labels appear only on the lower plot.
- The probability subplot was reduced to half its original height; the saved
  space increased the main account-value subplot.
- Histogram y-axis labels are the individual bin-boundary values rather than
  bin ranges.
- Probability values use 0.05 bins from 0.00 through 1.00. The final bins are
  0.90-0.95 and 0.95-1.00.
- The two-dimensional histogram uses discrete count bands from Matplotlib's
  perceptually uniform Viridis colormap and a labeled colorbar.
- Full eligible-symbol probability maps are retained in each monthly report
  entry so combined plots can recreate the histogram. This metadata includes
  probabilities that were not selected for the portfolio.
- Inference scores now use raw logits clipped directly to `[0, 1]`; no sigmoid
  transform is applied. Raw unclipped logits are retained alongside the
  clipped selection values for diagnostics. Tests verify that each plotted
  value equals `clip(logit, 0, 1)`.
- Selection ranking uses those same clipped values, so the histogram and
  portfolio-selection pipeline no longer diverge through an additional
  nonlinear transform.
- Each report records the target horizon and the active checkpoint threshold.
  Training labels are `gain >= threshold_percent` from the fill date to
  `horizon_sessions` sessions later. Adaptive-threshold runs use the threshold
  stored on that checkpoint rather than always using the base TOML threshold.
- The histogram includes 0 and 1 endpoint bins because clipped logits can land
  exactly on either boundary. Its colormap is restricted to
  `3 * number_stocks`; larger per-bin counts saturate at that upper bound.
- The histogram label identifies the values as clipped raw-logit scores and
  states the checkpoint's gain threshold and horizon.
- Replaced the serialized JSON configuration footer with the absolute path to
  the report JSON.
- Changed the creation timestamp label from UTC to local time, including the
  local UTC offset.
- Older report JSON without probability history remains plottable without
  requiring schema backfilling.

## Selection-score conversion

- The original 0.55 selection threshold was a cutoff on sigmoid outputs.
  Once portfolio selection was changed to clipped raw logits, the equivalent
  configured cutoff became:

  ```text
  logit(0.55) = log(0.55 / 0.45) = 0.2006706954621514
  ```

- Updated `configs/rl-experiment-Pp75.toml` to use that converted value for
  `minimum_selection_probability`.
- Kept BCE loss and calibration BCE metrics on sigmoid probabilities.
- Calibration, development inference, full-history inference, and the
  histogram now select/display `clip(raw_logit, 0, 1)` consistently.
- `threshold_percent`, `horizon_sessions`, and `adaptive_threshold_*` were not
  converted; they describe gain-label behavior rather than model scores.
- The selected checkpoint sampled from the Pp55 run had raw logits ranging
  from approximately -0.020 through 1.638, with a median of 0.015.
  Clipping therefore creates many scores at 0 while preserving the requested
  [0, 1] histogram scale.
- A temporary name mismatch (`sigmoid_probabilities`) caused one new run to
  fail before its first epoch completed. It was corrected, and the full
  training/calibration startup path is covered by tests.

## Full-history accounting tolerance

- Reproduced `cash/share accounting did not conserve value` on the earlier
  run.
- The reported pre-trade value was approximately $70,748,642, and the
  computed conservation difference was `-1.4901161193847656e-08`.
- The fixed `$1e-8` tolerance was slightly too strict for ordinary binary
  floating-point rounding at that account scale.
- Replaced it with a scale-aware tolerance while retaining a `$1e-8` floor.
- Added a regression test matching the large-value rebalance arithmetic.
- The accounting suite passes all 9 tests.

## Training artifact paths

- Kept the existing no-argument behavior: training writes beneath
  the configured artifact root, currently
  `/Volumes/CrucialX9/pyTAAA_runs/rl-mode`.
- Changed `--artifact-root NAME` for the `train` command to interpret `NAME`
  as a relative child of the configured artifact root's parent. For example:

  ```text
  --artifact-root prove_above_p55
  ```

  now targets:

  ```text
  /Volumes/CrucialX9/pyTAAA_runs/prove_above_p55/<run-id>/
  ```

- Absolute paths, the base directory itself, and paths that escape the base
  are rejected.
- Training now prints the resolved run directory to stdout immediately after
  the run is created:

  ```text
  artifact_dir: /Volumes/CrucialX9/pyTAAA_runs/prove_above_p55/<run-id>
  ```

- Updated CLI help and README usage examples.

Footer text groups below the backtest chart were moved closer together, and
the bottom margin was reduced to devote more of the figure to the main plot.

## Files changed

- `pytaaadl_rl/full_history.py`
- `pytaaadl_rl/selection.py`
- `pytaaadl_rl/training.py`
- `pytaaadl_rl/evaluation.py`
- `pytaaadl_rl/environment.py`
- `pytaaadl_rl/cli.py`
- `pytaaadl_rl/experiments.py`
- `configs/rl-experiment-Pp75.toml`
- `tests/test_full_history.py`
- `tests/test_operations.py`
- `tests/test_policy_training.py`
- `tests/test_selection.py`
- `tests/test_environment.py`
- `README.md`

## Validation

Commands run:

```text
.venv/bin/pytest -q tests/test_full_history.py tests/test_selection.py
.venv/bin/pytest -q tests/test_operations.py
.venv/bin/pytest -q tests/test_operations.py::test_training_emits_epoch_inference_comparison
.venv/bin/pytest -q tests/test_full_history.py tests/test_selection.py tests/test_operations.py
.venv/bin/pytest -q tests/test_environment.py
.venv/bin/python -m py_compile pytaaadl_rl/full_history.py pytaaadl_rl/selection.py pytaaadl_rl/cli.py pytaaadl_rl/experiments.py pytaaadl_rl/training.py pytaaadl_rl/evaluation.py pytaaadl_rl/environment.py tests/test_full_history.py tests/test_operations.py tests/test_policy_training.py tests/test_selection.py tests/test_environment.py
uv run pytaaadl-rl train --help
git diff --check
```

Results:

- Full-history and selection tests: `69 passed`
- Combined full-history, selection, and operations regression suites:
  `121 passed`
- Revised plot-layout focused tests: `3 passed`
- Focused clipped-score selection and training checks: `16 passed`
- Complete epoch/calibration startup checks: `3 passed`
- Accounting tests: `9 passed`
- Operations tests: `52 passed`
- Focused training stdout test: `1 passed`
- Python compilation: passed
- Diff whitespace check: passed
- CLI help displays `--artifact-root NAME` and the new relative-folder meaning

## Repository state and limitations

- One user-initiated run exposed the large-value accounting tolerance issue.
  No complete replacement multi-seed training run was used for final
  validation; focused synthetic tests cover the corrected paths.
- No generated plots, trained models, HDF5 data, or quote data were added.
- Existing untracked files unrelated to this work remain untouched:
  `docs/plans/2026-12-02__cross-sectional-relative-reward.md`,
  `docs/plans/2026-12-03__bear-market-training-strategies.md`.
  `configs/rl-experiment-Pp75.toml` is now part of this work because its inference
  cutoff was converted to raw-logit scale.
- The changes remain uncommitted.
