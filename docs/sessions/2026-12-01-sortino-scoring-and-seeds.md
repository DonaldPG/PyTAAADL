# Session Summary: Sortino scoring and training seeds

- Date: 2026-12-01
- Branch: `experiment/rl-mode`
- Since: [RL training and logit ranking](2026-12-01-rl-training-and-logit-ranking.md).
- Scope: seed documentation, cash and risk research, and checkpoint scoring.

## Changes and findings

- Commit `b6db1f1` reduced the configured adaptive-threshold increase to
  `0.01` and decrease to `0.005`.
- Expanded the [README](../../README.md) to explain run-level and training
  seeds, their shared data split, per-seed checkpoints, and a hypothetical
  table of account values, Sortino ratios, and combined scores.
- Changed the development-year checkpoint-saving gate and calibration ranking
  to use `policy_value * sqrt(policy_sortino)` for nonnegative Sortino. For a
  negative ratio the factor is `-sqrt(abs(policy_sortino))`. Sharpe scoring
  remains value times Sharpe. The README example reflects the new formula.
- New Sortino checkpoints record the scoring method. Older raw-product Sortino
  checkpoints cannot be resumed under this method; start a new run. Resume
  otherwise continues from the latest saved high.
- Square-root compression reduces the influence of extreme ratios but is not
  a cap. A negative ratio still makes a larger account value produce a more
  negative score. The episode-level training bonus and adaptive-threshold
  comparisons continue to use the raw risk ratio.
- Investigated gross invested-stock Sharpe and Sortino alongside whole-account
  metrics, then removed those diagnostics and their exposure counts at the
  user's request. Current reports retain whole-account metrics.
- The [risk plan](../plans/rl-bounded-sortino-objective.md) records references
  on benchmark-relative returns and performance attribution. With zero-interest
  cash and a zero target, uniformly scaling a fixed return series scales both
  return and downside, leaving Sortino unchanged. Excluding cash cannot resolve
  a near-zero downside denominator.

## Verification

- After removing the invested-stock diagnostics:
  `.venv/bin/python -m pytest -q tests/test_operations.py tests/test_environment.py tests/test_repeated_prices.py tests/test_policy_training.py`
  passed **56 tests**, with **1 skipped**.
- Changed Python modules and tests passed `py_compile`; `git diff --check`
  passed. Pylance reported pre-existing diagnostics in unrelated portions of
  the experiment and evaluation modules.
- No full model-training run or external-data pipeline was performed.

## Remaining work

- The proposed capped additive Sortino objective, cash penalty, and temperature
  calibration remain unimplemented. Compare alternatives on permitted
  chronological development and calibration data before using the locked
  holdout. This project remains experimental, not financial advice.

## Follow-up: all-epoch reporting and unscored seeds (2026-12-02)

- Checkpoints now retain weights and resume state for every epoch. The
  calibration and development highs remain separately identified; older
  checkpoint policies cannot resume because missing epochs cannot be rebuilt.
- Full-history reporting evaluates each epoch, plots other histories as thin
  unlabeled lines behind the calibration, development, and buy-and-hold
  histories, and writes per-epoch metrics for seven periods to a CSV.
  One combined PNG includes both selected-model summaries.
- A seed with no finite calibration score is reported as skipped, and training
  continues with later seeds. Its checkpoints are not selected for inference;
  aggregates exclude skipped seeds. Evaluation cannot use a skipped primary
  seed. A run already marked failed cannot be resumed under this change.
- Validation: `tests/test_operations.py` passed **44 tests** and
  `tests/test_full_history.py` passed **54 tests**. Changed Python files passed
  `py_compile` and `git diff --check` passed. No full training run was made.
- Full-history reports are exploratory and include holdout dates, so they are
  not an independent final evaluation. Saving and evaluating every epoch
  increases storage and reporting time.
