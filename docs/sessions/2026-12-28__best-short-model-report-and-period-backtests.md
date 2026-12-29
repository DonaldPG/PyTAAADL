# Best short-only model report and period backtests

Date: 2026-12-28

## Scope

This session compiled the best short-only training results, recreated the top
ten parameter combinations, verified the recreated outputs, and added
calendar-period Sharpe and Sortino comparisons to the report.

## Workbook selection and reproduction

- Used `../pyTAAA_runs/rl-mode-short-only/full-history-epochs.xlsx` because the
  requested `logs/short-only_runs.xlsx` was not present in the workspace.
- Preserved the workbook's ranking order and deduplicated rows by parameter
  fields E-U, retaining the first and therefore best-ranked epoch for each
  distinct seed/configuration tuple.
- Added a recreation script that builds one-seed configurations, trains through
  each selected epoch, handles the CLI's mixed progress/JSON stdout, and copies
  the selected full-history PNG into the report assets.
- Added Markdown and HTML compilation pages with original and recreated run
  IDs, artifact locations, match status, and paired plots.
- The full recreation completed in
  `../pyTAAA_runs/best-short-models-recreated-20261228-183530`.
- All ten recreated runs matched their original displayed metrics. Benchmark
  histories were exact; the largest full-precision traded-history difference
  was `7.45e-9`. Recreated PNG hashes differ because plots embed new run IDs
  and timestamps.

## Three-period backtest analysis

- Computed Sharpe and Sortino from the saved daily full-history series for
  2007-2008, 2015, and 2021-2022.
- Sharpe uses the sample standard deviation of daily returns. Sortino uses the
  root-mean-square downside deviation. Both are annualized with `sqrt(252)`,
  matching the project's full-history metric definition.
- Added one three-period comparison plot per model and a full-precision JSON
  metrics file.
- Added a regeneration script at
  `docs/best-short-models/generate_period_backtests.py`.
- Rank 4, recreated run `39c84772e1d26a80`, seed 81, epoch 91, was the strongest
  overall under an equal-weight mean of all six ratios: average Sharpe
  `1.550`, average Sortino `1.640`, and six-ratio mean `1.595`.
- Rank 4 had the highest average Sharpe. Rank 6, run `0c576d81909780ec`, had
  the highest average Sortino at `1.649`.

## Model artifact and parameter records

- The training artifacts are PyTorch checkpoints with a `.pt` extension; no
  TorchScript `.ts` files are produced or present.
- Documented the selected target-epoch `.pt` path for every recreated run.
- Documented all shared effective data, strategy, cost, training, adaptive
  threshold, and artifact parameters, with the varying lookback, train and
  validation windows, seed, and epoch shown per row.

## Validation

- Verified all ten workbook selections and recreated run mappings.
- Validated shell syntax, generated TOML loading, and temporary-file cleanup.
- Compared original and recreated full-history sequences and report metrics.
- Regenerated all ten three-period plots and verified their PNG dimensions.
- Verified all Markdown and HTML references, ten original/recreated plot
  pairs, ten period plots, and the full-precision metric JSON.
- Ran Python compilation and diff whitespace checks for the added generator
  and reports.

## Repository state

- The report's local plots, JSON summary, regeneration script, and
  documentation are repository artifacts.
- The large recreated checkpoint directories and source workbook remain outside
  the repository under `../pyTAAA_runs`; the report records their relative
  locations without committing trained checkpoints.
- Existing local cleanup and experiment configuration files remain
  uncommitted.
- These full-history and calendar-period results remain exploratory, can
  include locked-holdout dates, and are not independent holdout tests or
  financial advice.
