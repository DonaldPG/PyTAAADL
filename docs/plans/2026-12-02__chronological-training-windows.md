# Chronological training and validation windows

- Date: 2026-12-02
- Status: implemented
- Scope: split configuration, chronological validation, manifests, reports,
  tests, and split visualization documentation

## 1. Objective

Make walk-forward development evaluation the default and add explicit
calendar-year boundaries for training and validation while preserving safe
historical lookback overlap.

The current `lookback_sessions` history and the validation target window are
different concepts:

- Validation features may read historical prices from dates also used by
  training. This is valid because those prices were known at validation time.
- Validation labels, endpoint outcomes, model updates, checkpoint selection,
  and fitted feature statistics must not use validation or future data.

The implementation must make that distinction explicit in configuration,
validation, manifests, and user-facing output.

## 2. Approved recommendations

1. Keep the current split visualization behavior and images unchanged.
2. Make `split_mode="walk-forward"` the default.
3. Retain `split_mode="leave-year-out"`, but label it as a
   **non-temporal robustness diagnostic**.
4. Add explicit `train_start_year`, `train_end_year`, `val_start_year`, and
   `val_end_year` configuration.
5. Preserve overlapping historical lookback as the default, while making the
   validation lookback policy user-selectable. The supported alternatives are
   `overlap` and `disjoint`; no default run should discard available past
   context.
6. Continue to lock the final two complete panel years as the untouched
   holdout.
7. Use 2004 through 2020 as the explicit training range. The proposed
   2021-2024 validation range was narrowed to 2021-2023 after the loaded panel
   showed 2024-2025 are the final two complete locked-holdout years.
8. The plan was reviewed and approved before implementation; the validation
   window adjustment preserves the locked holdout.

## 3. Baseline behavior addressed by the implementation

### Preserve

- Feature normalization is fitted from the strict training slice only.
- Validation features are inference-only.
- Training pseudo-prices are reset at permitted-segment boundaries.
- The `horizon_sessions` purge prevents training labels from extending into
  validation or locked holdout.
- Historical validation features can use earlier observed prices.
- The locked holdout remains the final two complete years.

### Correct

- Before this change, `leave-year-out` was a peer of walk-forward in
  configuration and output, despite being able to train on dates after the
  evaluation year.
- The prior built-in runtime default was `leave-year-out`; the project TOML
  already overrode it with `walk-forward`.
- The prior configuration supported only one explicit `validation_year`.
- Early incomplete data was not represented in a resolved training-window
  manifest contract.

## 4. Proposed configuration schema

Extend `TrainingRuntimeConfig` with:

```toml
[training]
train_start_year = 0
train_end_year = 0
val_start_year = 0
val_end_year = 0
split_mode = "walk-forward"
validation_lookback_policy = "overlap"
```

Keep the existing fields for compatibility:

```toml
validation_year = 0
```

For the repository `configs/rl-experiment.toml`, the explicit values are:

```toml
train_start_year = 2004
train_end_year = 2020
val_start_year = 2021
val_end_year = 2023
```

### Validation lookback policy

- `validation_lookback_policy="overlap"` is the default. Validation feature
  history may use earlier observed sessions even when those sessions belong to
  the training date region, because the model receives only history known at
  decision time. Validation labels and updates remain disjoint.
- `validation_lookback_policy="disjoint"` permits feature history only within
  the validation session range. Early validation decisions that cannot meet
  the full required feature history are skipped with an explicit reason rather
  than shortened or forward-filled. This stricter mode may substantially
  reduce validation coverage.
- Old configurations and manifests infer `overlap`.

### Meaning of zero

- `0` means compatibility/automatic resolution.
- Automatic values are resolved from the panel and written into run metadata.
- The resolved values, not the raw zero values, are used for split integrity
  and checkpoint/run compatibility.

### Selection precedence

1. If any explicit training/validation year bound is nonzero, all four bounds
   must be supplied.
2. Explicit bounds must take precedence over `validation_year`.
3. A nonzero `validation_year` with explicit bounds is rejected rather than
   silently ignored.
4. If no bounds are supplied, preserve the legacy single-year behavior:
   `validation_year=0` chooses one eligible development year using the seed;
   a concrete `validation_year` selects that year explicitly.
5. The repository TOML uses 2004-2020 for training and 2021-2023 for
   validation. The loaded panel's final two complete years are 2024-2025.
   Explicit boundaries that violate panel invariants fail during split
   resolution rather than silently moving the ranges.

### Automatic training start

For explicit bounds, the minimum training start is:

```text
first_observed_panel_year + 3
```

The rejected default is "first complete year". The panel may contain an
initial partial or sparse history, so the requirement is based on the first
observed panel year and is deliberately conservative.

Earlier dates remain available as historical feature context, but no training
decision or target may begin before `train_start_year`.

For a valid 252-session lookback and 252-session model input window, the
implementation should also verify that eligible training decisions have the
required contiguous history. It must not weaken this existing feature-history
validation merely because the calendar-year constraint passes.

## 5. Invariants

Let:

```text
data_start_year       = minimum year present in panel.dates
locked_start_year     = first of the final two complete locked years
```

Required explicit-bound constraints:

```text
train_start_year >= data_start_year + 3
train_start_year <= train_end_year
val_start_year >= train_end_year + 1
val_end_year >= val_start_year
val_end_year < locked_start_year
```

Additional constraints:

- Every configured boundary year must exist in the panel.
- `val_start_year`, `val_end_year`, and training target endpoints cannot enter
  the locked holdout.
- For walk-forward, there are no training sessions or training-target
  endpoints at or after `val_start_year`.
- A training sample is invalid if its lookback/feature interval or endpoint
  crosses a prohibited validation or holdout boundary.
- The `horizon_sessions` purge remains in session units, not calendar days.
- Historical lookback may overlap the training date region and is not itself a
  leak. Validation target outcomes and model updates remain disjoint from
  validation history.

## 6. Split behavior

### Walk-forward

This is the default and the only mode presented as chronologically unbiased
development evaluation.

For explicit ranges:

```text
historical feature context
  -> train decisions/targets through train_end_year
  -> horizon purge
  -> validation decisions/targets val_start_year..val_end_year
  -> locked final-two-year holdout
```

The training mask must stop before validation. Normalization must continue to
fit only on the strict training slice.

### Leave-year-out diagnostic

This remains available for robustness/model-selection experiments only.

When selected:

- resolved config records
  `split_kind = "non_temporal_diagnostic"`;
- manifests record `chronologically_unbiased = false`;
- console output labels the run `NON-TEMPORAL DIAGNOSTIC`;
- evaluation/report output contains the same warning;
- the mode may retain training dates after validation;
- validation lookback behavior remains unchanged;
- reports must not describe this result as walk-forward or deployment-like.

No additional opt-in field is required. The requested implementation uses
labeling, not a hard gate.

## 7. Implementation changes

### 7.1 Configuration

Files:

- `pytaaadl_rl/config.py`
- `configs/rl-experiment.toml`

Tasks:

1. Add the four integer fields to `TrainingRuntimeConfig`.
2. Change the built-in `split_mode` default to `walk-forward`.
3. Validate integer/calendar values strictly.
4. Reject partial explicit-bound sets.
5. Reject conflict between explicit bounds and concrete `validation_year`.
6. Resolve and expose `SplitWindow` metadata without changing inference model
   inputs.
7. Serialize all supplied and resolved split values in manifests.

Add `validation_lookback_policy` as an enum with values `overlap` and
`disjoint`; default to `overlap` for compatibility and normal use.

### 7.2 Split resolution

Files:

- `pytaaadl_rl/experiments.py`
- possibly a small split helper in `pytaaadl_rl/splits.py`

Add a resolved split definition containing at least:

```text
split_mode
split_kind
data_start_year
train_start_year
train_end_year
val_start_year
val_end_year
locked_start_year
locked_end_year
chronologically_unbiased
validation_year  # compatibility field for legacy one-year manifests
validation_lookback_policy
```

`resolve_year_split` should resolve the legacy interface into this structure
so all downstream callers consume one set of boundaries.

### 7.3 Masks and leakage checks

Update `_split_masks` and all callers:

1. Generate training, validation, and holdout masks from resolved year ranges.
2. Apply the current horizon purge around validation and holdout.
3. For walk-forward, remove all train sessions from `val_start_year` onward.
4. Add assertions/errors proving masks do not overlap.
5. Add a target-endpoint check in decision construction, not only a raw
   session-mask check.
6. Keep validation feature construction allowed to use historical sessions
   outside the validation mask.

### 7.4 Operational output

Mark every run as:

```text
walk_forward
legacy_single_year_walk_forward
non_temporal_diagnostic
```

Include:

- split kind in manifest `split`;
- resolved year bounds;
- explicit chronological-unbiased boolean;
- warning in console table/header for diagnostic mode;
- warning in completed evaluation/report JSON;
- no wording that implies leave-year-out is deployment-equivalent.

### 7.5 Visualization

Keep the existing generated plots and `studies/visualize_split_modes.py`
unchanged because they already reflect current split semantics.

Documentation may explain:

- blue lookback can overlap prior training dates without leaking labels;
- darker blue represents validation context;
- yellow/darker yellow represent training intervals/context;
- leave-year-out is diagnostic;
- walk-forward is chronological;
- the new explicit bounds are the intended values for a future A/B run.

Only update the study script after the runtime implementation if output
labels must add `train_start/train_end/val_start/val_end`. Any such update is
separate from the behavior change and must preserve the existing visual model.

## 8. Tests

Add focused tests covering:

1. Built-in and TOML defaults resolve to `walk-forward`.
2. 2021-2023 explicit validation range resolves against the current panel.
3. `train_start_year < data_start_year + 3` is rejected.
4. `train_start_year > train_end_year` is rejected.
5. `val_start_year <= train_end_year` is rejected.
6. `val_end_year >= locked_start_year` is rejected.
7. Partial four-field configuration is rejected.
8. Explicit bounds plus concrete `validation_year` are rejected.
9. Legacy `validation_year=0` and concrete one-year manifests remain loadable.
10. Walk-forward has no training date or target endpoint after validation start.
11. Leave-year-out is labeled `non_temporal_diagnostic` and
    `chronologically_unbiased=false`.
12. Validation lookback still overlaps historical training dates and validation
    inference remains read-only.
13. Validation and strict-training normalization windows remain disjoint in
    sample roles even when their feature history overlaps.
14. Run identity differs for changed explicit bounds and split mode.
15. Existing locked-holdout and horizon-purge tests continue to pass.
16. Old manifests without the new fields infer safe compatible metadata.
17. Old checkpoints load for inference; training resumes reject incompatible
    split semantics where training data changed.
18. TOML write/load round-trip preserves all four fields and resolved split
    metadata.
19. Old configurations resolve to `validation_lookback_policy="overlap"`.
20. `disjoint` validation skips early decisions lacking in-window feature
    history and reports the skipped count/reasons.

## 9. Suggested implementation order

1. Introduce resolved split-window type and invariants in isolation.
2. Add configuration fields, precedence rules, and legacy reconstruction.
3. Switch built-in default to walk-forward.
4. Wire resolved bounds into `_split_masks` and decision construction.
5. Add diagnostic labeling and manifest/report metadata.
6. Add compatibility and leakage tests.
7. Run focused policy, operations, review-blocker, and evaluation tests.
8. Run a small synthetic walk-forward end-to-end command.
9. Set the repository TOML windows to training 2004-2020 and validation
   2021-2023 after confirming the actual panel and locked years satisfy all
   constraints.

## 10. Validation and migration

Use:

```text
python -m py_compile on changed Python files
pytest -q tests/test_review_blockers.py
pytest -q tests/test_operations.py
pytest -q tests/test_policy_training.py
pytest -q
```

For legacy manifests:

- missing fields resolve through compatibility defaults;
- existing inference checkpoints remain usable when model/config semantics
  permit it;
- a resume whose configured training window differs is rejected explicitly;
- run IDs are allowed to change because resolved configuration changes.

## 11. Deferred work

- Additional lookback policies beyond `overlap` and `disjoint`.
- Configurable locked-holdout years.
- Multiple explicit validation folds in one run.
- A benchmark-relative reward or new inference feature.
- Any claim that leave-year-out is a deployment-equivalent estimate.
- Any profitability/adoption conclusion before the separate preregistered
  five-year walk-forward A/B is complete.

## 12. Educational framing

The split controls and generated recommendations remain educational and
experimental. Chronological correctness improves methodology but does not
guarantee investment performance.
