# Session Summary: RL training and logit ranking

- Date: 2026-12-01
- Branch: `experiment/rl-mode`
- Since: [2026-11-30 RL-mode summary](2026-11-30-rl-mode-planning.md).
- Scope: training diagnostics and checkpoint selection, longer-run planning,
  risk-metric research, and deterministic logit ranking.

## Training findings and changes

- A reviewed 100-epoch run completed, but BCE was close to a constant-predictor
  baseline, probabilities clustered below the strict inference threshold, and
  one seed remained all cash. Earlier epochs sometimes outperformed the final
  epoch. These observations concern that run, not all future runs.
- Each seed is an independent model initialization and stochastic trajectory;
  results are reported per seed rather than averaging model weights.
- Training action exploration uses a zero probability threshold, while
  deterministic inference retains the configured strict selection threshold.
- Added chronological calibration metrics, development-year policy-versus-basket
  backtests, per-seed progress tables and JSONL events, and MPS/CUDA/CPU
  automatic device selection. Repeated-price handling and its tests were updated.
- Added configurable Sortino or Sharpe risk metrics, an episode-level
  signed-log-compressed value-times-risk bonus, and adaptive training labels.
  Sortino is the configured default. Signed-log compression is not a hard bound.
- Adaptive labels start at the configured minimum when enabled. A new
  policy-risk high that beats the basket raises the threshold; any new
  policy-risk high resets patience, and patience exhaustion lowers the threshold.
  Threshold changes relabel existing decisions instead of rebuilding features.
- Checkpoints are saved on strict per-seed development-year
  `policy_value * selected_risk_ratio` highs; calibration ranks the saved
  candidates. Resume restarts from the latest saved high. The repeatedly
  monitored development year influences checkpoint eligibility and is not an
  independent final test.
- The current [experiment configuration](../../configs/rl-experiment.toml) sets
  adaptive increases to `0.01` and decreases to `0.005`.

The training/monitoring changes were committed as `36fec33`. The earlier
risk and logit proposal was committed as `9d5ded2`.

## Logit ranking implemented

- The model now exposes pre-sigmoid logits while preserving the existing
  probability-returning forward interface and checkpoint weights.
- Deterministic calibration, development backtests, evaluation, and
  recommendations filter by the existing strict probability threshold, then
  rank qualifying stocks by logits. Equal logits use alphabetical symbol
  order; probability-only baseline callers retain their original ranking.
- This avoids alphabetical selection when distinct large float32 logits produce
  probabilities rounded to `1.0`. Empty permitted-symbol sets remain all cash.
  Existing checkpoints load, but their selections can differ in saturated ties.
- Stochastic training sampling, loss, adaptive rules, risk formulas, and
  probability thresholds were not intentionally changed by this update.

## Research and deferred work

- The [risk and logit plan](../plans/rl-bounded-sortino-objective.md) records
  the extreme reported Sortino values, relevant references, and a proposed
  additive growth/risk score. Capping the risk contribution at `3.0` is an
  experimental saturation choice, not a financial upper bound; it is **not
  implemented**. Raw Sortino should remain available for diagnosis.
- Investigate actual cash exposure and downside-return counts before attributing
  extreme ratios to cash. A cash penalty is a separate experiment, and the
  current fixed-length training sampler does not directly learn a cash action.
- Temperature scaling and exploration temperature are distinct ideas.
  Neither was implemented in the logit-ranking update. Calibration temperature
  should be assessed independently on chronological calibration data.
- The [long-running training plan](../plans/long-running-rl-training-plan.md)
  proposes controlled exploration, finite-data accounting, early stopping,
  resumability, bounded checkpoint retention, and rolling-origin evaluation.
  Its proposed checkpoint-ranking baseline predates the later value-times-risk
  gate and should be reconciled before implementation.
- Keep the locked holdout untouched until the approach and candidates are
  frozen. Point-in-time membership and real-money suitability remain unverified.

## Verification

- After logit ranking:
  `.venv/bin/python -m pytest -q tests/test_selection.py tests/test_policy_training.py tests/test_operations.py tests/test_review_blockers.py tests/test_environment.py`
  passed **71 tests**.
- Changed Python modules and tests passed `py_compile`; `git diff --check`
  passed. Pylance reported pre-existing diagnostics in other parts of the
  affected modules; the selection module had no diagnostics.
- A constructed float32 PyTorch check confirmed that logits `20`, `24`, and
  `28` can all yield probability `1.0`, while temperature `4` distinguishes
  them. No full model-training run was performed for the logit change.
- No push was confirmed after the interrupted HTTPS authentication prompt.

## Recommended next session

1. Reconcile the long-running plan's checkpoint discussion with current code.
2. Evaluate the proposed capped-risk objective separately from logit ranking;
   preserve raw diagnostics and compare fixed seeds on permitted development
   and calibration data.
3. If warranted, separately investigate calibration temperature or a learnable
   cash action, with ablations and without tuning on the locked holdout.
