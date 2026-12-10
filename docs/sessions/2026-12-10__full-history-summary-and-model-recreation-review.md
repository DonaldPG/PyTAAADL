# Full-history summaries, model recreation, and fixed withholding review

Date: 2026-12-10

## Scope

This session reviewed the material work completed since the 2026-12-04 seed
artifact and compatibility summary. The intervening work covered full-history
reporting, experiment artifact controls, the maintained RL architecture
description, best-model recreation records, fixed-symbol withholding, and a
future attention-encoder research plan.

## Full-history reporting and artifact controls

- Added local minute-precision timestamps to serialized artifacts and
  full-history plot footers.
- Made per-epoch backtest and per-seed full-history plots independently
  configurable in the experiment schema.
- Expanded full-history reporting to retain comparable development,
  calibration, and best-`beat_BH2` histories in combined JSON/CSV output and
  plots.
- Improved report and plot handling for benchmark overlays, monthly point
  series, probability history, unavailable metrics, and inconsistent input
  series.
- Added aligned text tables for the three full-history checkpoint summaries.
  The same monospace table is now printed during training and embedded in the
  combined plot footer.
- Updated focused operation and full-history tests to verify table alignment,
  large values, unavailable Sharpe or `beat_BH` values, footer placement, and
  fixed PNG dimensions.

## RL architecture documentation

- Added the maintained `docs/rl-architecture.md` reference and its chronological
  training-data diagram.
- Documented strict point-in-time feature construction, training-only
  normalization, target-overlap purging, validation selection, locked-holdout
  policy, integer-share simulation, transaction costs, raw versus repaired
  marks, and the exploratory status of full-history reports.
- Added repository Copilot guidance that requires architecture review before
  changing planning, rewards, splits, evaluation, or checkpoint behavior.

## Best trained model recreation records

- Added a reproducible best-model report with per-run configs, recreation
  scripts, selected full-history plots, withheld-company inventories, and an
  HTML/Markdown summary.
- Recorded fixed withheld symbols for reproducing the selected historical
  training runs without relying on current seed-derived membership.
- The report remains an educational backtest record and is not a prediction or
  investment recommendation.

## Fixed-symbol withholding mode

- Added optional `fixed_withheld_symbols` configuration alongside the existing
  random withheld fraction.
- Fixed-symbol mode stores and validates the same withheld set for every seed,
  exposes the source mode in full-history data, and rejects missing symbols or
  conflicting normalizer/checkpoint metadata.
- Preserved the existing random-withholding path when a fixed list is absent.
- Added focused tests for fixed-symbol training, checkpoint metadata, reporting,
  and validation of invalid configurations.

## Research planning

- Added a detailed bear-market downside-learning plan and an
  attention-assisted temporal-encoder research plan.
- The attention plan recommends a learnable cash/partial-exposure action and
  point-in-time market context before testing attention.
- A compact causal PatchTST-style market encoder is proposed as a supporting
  experiment; cross-stock attention is deferred because of leakage, universe,
  parameter-count, and overfitting risks.
- These plans specify causal canaries, training-only normalization, paired
  chronological experiments, simple controls, and promotion criteria based on
  bear-period portfolio behavior rather than forecasting loss alone. They do
  not approve an implementation.

## Current configuration work

- The remaining local experiment variants and the absolute-path workbook
  cleanup script remain uncommitted because they are local run/maintenance
  overrides rather than reusable project changes.

## Repository state

- No generated quote stores, HDF5 data, trained checkpoints, or model artifacts
  were added in the current worktree update.
- The active holdout policy remains unchanged: holdout evaluation requires an
  approved, frozen, clean-source run.
