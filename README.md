# PyTAAADL

**Tactical Asset Allocation with Deep Learning**

PyTAAADL is an educational research project for studying monthly stock selection with deep learning and reinforcement learning. This branch adds an isolated PyTorch reinforcement-learning pipeline for S&P 500 data while preserving the repository's legacy numbered PyTAAADL scripts.

> **Research use only.** This project is not financial advice. Its predictions and backtests are experimental, can be wrong, and do not imply suitability or profitability for real-money investing.

## Branch goals

The `experiment/rl-mode` implementation:

- trains a shared neural network to estimate, for each eligible stock, the probability that its return will exceed a configured threshold;
- optionally adds a cross-sectional RankNet objective so higher realized-return stocks learn higher relative logits;
- selects up to `K` strictly qualifying stocks by model logit;
- permits cash to replace any unfilled stock slots;
- optionally learns a categorical 0-through-`K` exposure action in addition to
  stock ranking;
- uses whole shares and retains rounding remainder as cash;
- optimizes a cost-aware monthly portfolio policy with PyTorch REINFORCE;
- validates on chronological development windows and randomly withheld stocks,
  with leave-year-out available as a non-temporal diagnostic;
- reserves the final two complete years as a locked holdout;
- saves every epoch checkpoint and selects reproducible calibration and
  development high points independently;
- records deterministic configurations, checkpoints, metrics, and reports; and
- supports reproducible model-portfolio forward testing without placing real orders.

The explicit locked-holdout evaluation requires frozen candidates and
`holdout_approved = true`. The automatic full-history training report described
below also includes those dates without that approval; viewing or using it for
tuning compromises their independence. Treat it as exploratory, not a locked
holdout test.

The `experiment/learnable-exposure` scenario adds an optional policy head that
selects `0` through `K` active conceptual stock slots. This permits the model to
learn all-cash and partial-cash actions during training rather than relying
only on the fixed stock-score threshold at inference. The default
`training.exposure_mode = "fixed"` remains backward compatible.

## How the RL method works

### Monthly decision

After the close on the first HDF5 trading session in a month:

1. Build per-stock features using only information available by that date.
2. Reject stocks without sufficient contiguous history.
3. Reject a stock when its configured monthly limit for flat or repeated price-change sessions is exceeded by the decision date; completed historical months that exceed the limit are also removed from labels, rewards, and executable account exposure.
4. Predict each remaining stock's probability of exceeding `threshold_percent` over `horizon_sessions`.
5. Keep only probabilities strictly greater than `minimum_selection_probability`.
6. Rank qualifying stocks by their pre-sigmoid model logits and select the top
   `min(K, candidates)`. Equal logits are ordered by symbol. Ranking logits
   preserves distinctions when sigmoid probabilities round to the same value.
7. Leave unfilled stock slots in cash.
8. Execute whole-share targets at the next recorded adjusted close in the backtest.

If no stock qualifies, the result is a successful all-cash portfolio.

### Model

The initial network is a shared PyTorch temporal CNN:

- nine per-stock feature channels;
- two one-dimensional convolution layers;
- global account context for cash fraction, eligible-universe fraction, and prior turnover; and
- one raw sigmoid probability per eligible stock.

Temporal convolution padding is a training configuration:

- `convolution_mode = "causal"` uses left-only padding, so an output at session `t` depends only on current and earlier sessions; this is the default.
- `convolution_mode = "same"` uses symmetric zero padding at both temporal edges, retaining the conventional same-length CNN behavior.

Sampled experiment configurations choose between both modes. The selected mode is written into the resolved config and checkpoint, allowing held-out results to reproduce the exact model.

Training uses:

- masked binary cross-entropy on threshold labels;
- optional RankNet pairwise loss on raw logits, controlled by
  `relative_score_weight`, using same-date realized horizon gains to teach
  cross-sectional ordering;
- Plackett-Luce sampling without replacement during training exploration;
- REINFORCE with discounted return-to-go;
- an exponential moving-average reward baseline;
- deterministic multi-seed execution; and
- a net log-account-return reward after whole-share allocation and modeled transaction costs.

When `training.exposure_mode = "learned"`, training instead samples a joint
action:

```text
1. sample an active slot count from 0 through K;
2. conditionally sample that many stocks without replacement; and
3. apply REINFORCE to the sum of the exposure and stock-selection log
   probabilities.
```

Deterministic evaluation decodes the highest-probability supported exposure
level and then ranks stocks by raw logit. Fixed mode retains the existing strict
`minimum_selection_probability` behavior.

During evaluation and recommendation, selection is deterministic rather than sampled.
Previously saved checkpoints are compatible, but their selections can change
when distinct logits previously produced equal rounded probabilities.

### Input normalization and regularization

Raw share prices are not passed to the neural network. A `$5` stock and a `$500` stock are compared using scale-independent, dimensionless features:

```text
r_t = P_t / P_(t-1) - 1
    = (P_t - P_(t-1)) / P_(t-1)
```

Note that `- 1.0` is already included by the ratio definition. The equivalent difference formula is `(P_t - P_(t-1)) / P_(t-1)` without another `- 1.0`.

The nine channels are:

- one-, five-, 21-, 63-, and 252-session compounded returns;
- current price relative to the 21-, 63-, and 252-session moving averages; and
- annualized 21-session volatility.

Each channel is standardized as `(x - mean) / standard_deviation`, where the mean and scale are fitted only on training-fold feature values and reused unchanged for validation, holdout, and recommendation. Constant channels receive scale `1.0`. Thus the model never learns normalization statistics from future evaluation data.

Training also applies:

- L2 weight decay, configured by `l2_weight`;
- global gradient-norm clipping, configured by `gradient_clip_norm`;
- masked BCE so ineligible stock-month labels do not contribute; and
- deterministic multi-seed aggregation to expose model-run variance.

Raw prices remain in the simulator because they are required for whole-share counts, fills, costs, and account values; only return-like features enter the neural network.

### Training and validation windows

`split_mode = "walk-forward"` is the default research split. The project
configuration uses explicit `train_start_year`, `train_end_year`,
`val_start_year`, and `val_end_year` bounds. Training is purged from validation
and holdout labels by the configured horizon, and the final two complete panel
years remain locked.

`validation_lookback_policy` controls whether validation features may use known
historical sessions that overlap the training period:

- `"overlap"` is the default and permits point-in-time historical context;
- `"disjoint"` restricts validation feature history to the validation window,
  explicitly skipping early decisions that cannot form the complete lookback.

The fit-time normalizer, optimizer updates, and labels remain restricted to the
strict training portion. Validation features are inference-only. If explicit
bounds are omitted, `validation_year = 0` selects an eligible development year
from the development set using the run seed; a nonzero year selects that year.

`split_mode = "leave-year-out"` remains available for robustness experiments,
but it may train on dates after the validation year and is identified in
manifests and CLI output as a non-temporal diagnostic rather than a
walk-forward or deployment-like estimate.

### Pseudo-price protection

Leave-year-out validation and other purged runs must not splice raw prices across omitted years. Development backtests convert each permitted contiguous segment into a pseudo-price path by chaining its daily returns from a base value of 100. Features and labels still depend on original, contiguous history. No fill, reward, feature window, label interval, or account transition crosses an omitted segment.

## Portfolio accounting

For `K` conceptual slots:

- each selected stock receives a target budget of `pre-trade account value / K`;
- an empty slot remains cash;
- target quantities are floored to whole shares;
- commission, slippage, and configured impact are charged on both buys and sells;
- unaffordable share quantities are reduced deterministically; and
- all remaining value stays in cash.

Fractional shares are rejected by configuration.

## Repository layout

```text
pytaaadl_rl/
  artifacts.py   run IDs, manifests, locking, checkpoints, and reports
  baselines.py   deterministic comparison strategies
  cli.py         JSON-first pytaaadl-rl command-line interface
  config.py      strict TOML parsing and validation
  data.py        read-only HDF5 and symbol-list adapter
  environment.py whole-share, cash, and transaction-cost simulation
  evaluation.py  evaluation, baselines, reports, and recommendations
  experiments.py split construction and multi-seed training
  features.py    point-in-time features, labels, and eligibility
  full_history.py exploratory full-history backtests, plots, and CSVs
  policy.py      PyTorch encoder, stock sampler, and optional exposure sampler
  scenario_reporting.py fixed-regime CSVs, plots, and paired-run comparison
  selection.py   fixed-score and learned-exposure decoders
  splits.py      purged segments and pseudo-price construction
  training.py    REINFORCE and checkpoint support

tests/           focused synthetic and regression tests
docs/plans/      design, review, and session documentation
logs/            local ignored logs; only .gitkeep is tracked
purgatory/       archived pre-RL deep-learning pipeline and related inputs
rl-experiment.toml
configs/learnable-exposure/
pyproject.toml
uv.lock
```

The pre-RL deep-learning pipeline, helper package, legacy dependencies, sample
inputs, and generated plots are archived under `purgatory/`. They are retained
for historical reference but are not part of the active reinforcement-learning
runtime or test suite. See `purgatory/README.md` for the prior paths and archive
criteria.

## Requirements

- Python 3.11 or 3.12
- [`uv`](https://docs.astral.sh/uv/)
- a read-only S&P 500 adjusted-close HDF5 file
- a corresponding one-symbol-per-line text file

The default local paths are:

```text
../pyTAAA_data/SP500/symbols/SP500_Symbols_.hdf5
../pyTAAA_data/SP500/symbols/SP500_Symbols.txt
```

The HDF5 is expected to contain a pandas DataFrame under `SP500_Symbols`, with ISO date strings on the index and tickers in the columns. Large data files, model checkpoints, logs, and experiment artifacts remain outside the repository.

## Quick start

From the repository root:

```bash
uv sync --locked
uv run pytaaadl-rl --help
uv run pytest -q
```

The locked project dependencies include PyTorch, pandas, PyTables, h5py, scikit-learn, market calendars, and pytest.

### 1. Audit the input data

```bash
uv run pytaaadl-rl audit --config rl-experiment.toml
```

The audit reports:

- schema and date coverage;
- symbol coverage and list/HDF5 differences;
- missing and invalid values;
- calendar gaps;
- repeated-price stock-month exclusions;
- input hashes; and
- known survivorship/current-universe limitations.

### 2. Run deterministic baselines

```bash
uv run pytaaadl-rl backtest-baseline \
  --config rl-experiment.toml \
  --baseline no_trade
```

Supported baseline names:

```text
lexicographic_top_k
random_top_k
momentum_12_1
logistic_top_k
eligible_universe
no_trade
```

All baselines use the same whole-share, cash, cost, omitted-segment, and eligibility contracts.

### 3. Train

Run a one-epoch integration smoke first:

```bash
uv run pytaaadl-rl train \
  --config rl-experiment.toml \
  --set training.epochs=1 \
  --set 'training.seeds=[0]'
```

Run the configured multi-seed experiment:

```bash
uv run pytaaadl-rl train --config rl-experiment.toml
```

#### Learnable all-cash and partial-cash scenario

The checked-in scenario files are:

- `configs/learnable-exposure/control.toml`: fixed legacy action;
- `configs/learnable-exposure/candidate.toml`: learned 0-through-`K` action;
- `configs/learnable-exposure/regimes.json`: preregistered fixed periods; and
- `configs/learnable-exposure/splits.json`: five paired split definitions.

From the repository root on Linux or macOS, first audit and run a one-epoch
candidate smoke test. Use `training.device=cpu` when GPU backends are not
available:

```bash
uv run pytaaadl-rl audit \
  --config configs/learnable-exposure/candidate.toml

uv run pytaaadl-rl train \
  --config configs/learnable-exposure/candidate.toml \
  --set training.epochs=1 \
  --set 'training.seeds=[0]'
```

Run the preregistered control and learned candidate for one split:

```bash
uv run pytaaadl-rl train \
  --config configs/learnable-exposure/control.toml

uv run pytaaadl-rl train \
  --config configs/learnable-exposure/candidate.toml
```

The TOMLs use external artifact roots:

```text
../pyTAAA_runs/learnable-exposure-control/
../pyTAAA_runs/learnable-exposure-candidate/
```

To execute the five registered paired development splits, override all four
year bounds together for each row in `splits.json`. For example, split `02`:

```bash
COMMON_OVERRIDES=(
  --set training.train_start_year=2004
  --set training.train_end_year=2008
  --set training.val_start_year=2009
  --set training.val_end_year=2023
)

uv run pytaaadl-rl train \
  --config configs/learnable-exposure/control.toml \
  "${COMMON_OVERRIDES[@]}"

uv run pytaaadl-rl train \
  --config configs/learnable-exposure/candidate.toml \
  "${COMMON_OVERRIDES[@]}"
```

Use the same pattern for all rows `01` through `05`; do not alter dates after
inspecting a result. Each run emits:

- `epoch-metrics.csv`;
- `decision-metrics.csv`;
- full-history JSON and PNG evidence;
- fixed bull, neutral, and bear regime metrics;
- exposure/cash overlays; and
- traded/BH Sharpe and Sortino columns for 2007-2008, 2015, and 2021-2022.

Run all five paired development splits sequentially from the repository root:

```bash
./scripts/run-learnable-exposure-splits.sh
```

To rerun selected split IDs only, pass them explicitly:

```bash
./scripts/run-learnable-exposure-splits.sh 02 03 04 05
```

The script streams the normal training progress, saves logs under `logs/`,
captures each control/candidate run ID, and writes a comparison under
`../pyTAAA_runs/learnable-exposure-comparison/split-<id>/`.

After paired control and candidate runs complete, compare their external run
directories:

```bash
uv run pytaaadl-rl compare-exposure \
  --control-run-dir ../pyTAAA_runs/learnable-exposure-control/<control-run-id> \
  --candidate-run-dir ../pyTAAA_runs/learnable-exposure-candidate/<candidate-run-id> \
  --output ../pyTAAA_runs/learnable-exposure-comparison
```

The comparison writes `paired-comparison.csv` and
`paired-comparison.json`. It is not a locked-holdout result unless the paired
run was separately approved, frozen, and clean-source evaluated with
`holdout_approved = true`.

To discover completed control/candidate runs, compare every uniquely paired
split, and avoid reusing a comparison CSV with a different regime schema:

```bash
./scripts/compare-learnable-exposure-splits.sh
```

Each split writes beneath its own
`../pyTAAA_runs/learnable-exposure-comparison/split-<id>/` directory. A split
without exactly one completed matching control/candidate pair is reported and
skipped.

Create three-way plots and statistics for the selected checkpoint in each
available split:

```bash
uv run python scripts/plot-learnable-exposure-impact.py
```

Each plot overlays the eligible-basket buy-and-hold baseline, fixed-exposure
control, and learned partial-cash candidate. It also shows drawdown and
candidate stock exposure. The script writes per-split full-history statistics
and `candidate-vs-control-impact.csv` under
`../pyTAAA_runs/learnable-exposure-comparison/impact-analysis/`.

Training supports deterministic continuation and interrupted-run recovery:

```bash
uv run pytaaadl-rl train \
  --config rl-experiment.toml \
  --resume <run-id>

uv run pytaaadl-rl train \
  --config rl-experiment.toml \
  --resume <run-id> \
  --recover-lock
```

Resume is accepted only when the resolved configuration, run identity,
checkpoint policy, random states, withheld symbols, and completed epoch
sequence are compatible. `--recover-lock` removes a stale lock only for a
running manifest; pair it with `--resume <run-id>` when continuing an
interrupted run. `--recover-failed` recreates a failed run only when no
checkpoints exist. Recovery does not silently reinterpret incompatible
checkpoints.

#### Recreating the ranked workbook models

[recreate_best_runs.sh](recreate_best_runs.sh) runs the 17 numbered recreation
TOMLs into `../pyTAAA_runs/train_best`. Their numbering retains the existing
workbook rank order, excluding duplicate results as shown in
[the current model table](docs/besttrainedmodels/besttrainedmodels.md).

The comparison against `best_trained_models_score.xlsx` found that
[configuration 08](rl-experiment-best_08.toml) and
[configuration 11](rl-experiment-best_11.toml) stopped at epoch 2 without a
finite calibration checkpoint. This skips CSV/report generation for the seed.
Both configurations now train through epoch 26, the selected calibration
epoch in their original runs (their first finite score was at epoch 25).
Their current workbook comparison targets are **epoch 2** for rank 08 and
**epoch 22** for rank 11, not necessarily the later automatically selected checkpoint. Numerical reproduction is
not guaranteed even with matching settings.

To run only these two configurations, from the repository root:

```bash
for config in rl-experiment-best_08.toml rl-experiment-best_11.toml; do
  uv run pytaaadl-rl train --config "$config" --set training.device=auto
done
```

The existing 26-epoch recreations already contain both target CSV rows; rerunning
them is not required merely because the ranking changed. If another run is
desired, these are new runs, not continuations: do not use `--resume` with the old
two-epoch run IDs. Existing runs are retained in their original directories,
and new rows are appended to `train_best/full-history-epochs.csv`. Compare the
new run IDs at seed 46 and the target epochs above. Later epochs generate additional rows.
Rank 02 uses fixed withholding with
`fixed_withheld_symbols_path = "docs/besttrainedmodels/fixed_withheld_symbols.txt"`
and `withheld_stock_fraction = 0.5`.
Rank 02's original manifest is unavailable, so its unlisted settings cannot
be verified against the original run.

The branch can also create deterministic sampled TOML variants from a base
configuration:

```bash
uv run pytaaadl-rl sample-configs \
  --base rl-experiment.toml \
  --count 10 \
  --output ../pyTAAA_configs
```

Sampling covers lookback and horizon lengths, return threshold, stock count,
eligible development year, withheld-stock fraction, and causal versus same
convolution. It excludes the locked holdout from selectable development years.

#### Exploratory full-history report

After each seed finishes training, its checkpoints are used for read-only
backtests across all stocks and dates in the loaded price panel,
including the training, validation, withheld-stock, and locked-holdout data.
It does not change training or checkpoint selection. The result is exploratory
and is neither an out-of-sample backtest nor an independent holdout evaluation.

The report starts at the first monthly decision with at least 15 candidates.
For each decision it requires valid prices throughout the model's full feature
history (`lookback_sessions + 252 - 1` prior sessions). Like training and
evaluation, it excludes stocks whose prior month or observed decision-month
history exceeds `maximum_repeated_sessions_per_month` flat or repeated absolute
price changes. This is a heuristic for possible carried-forward or linearly
interpolated prices in the loaded HDF5 data; it does not prove a quote was
repaired. Decisions use the first
trading session's close and fill on the next session. When fewer than 15 stocks
qualify, both portfolios move to cash until enough stocks qualify again.
Missing prices after a fill do not retroactively alter the stock selection.

The traded portfolio uses the selected model and configured selection threshold.
The red `BH` curve is an equal-weight portfolio rebalanced monthly across all
eligible candidates, not a static buy-and-hold portfolio. Both use the
configured costs. Traded uses whole shares; BH uses fractional shares to keep
every candidate equally weighted. If no month qualifies, the report is unavailable.

`[data].preprocess_backtest_prices = true` (the default, including when omitted)
temporarily despikes, linearly interpolates interior gaps, and fills leading
gaps in **in-memory copies only** for this report's daily plot valuations.
Set it to `false` or use `--set data.preprocess_backtest_prices=false` to
disable those three steps. Repaired stock histories are never written to HDF5
or another quote store. This does not change training, ordinary evaluation,
forward testing, raw eligibility, model feature tensors, SMA measures, or
extrapolation algorithms.

The algorithm follows PyTAAA's `cleanspikes -> interpolate -> cleantobeginning`,
with finite-ratio medians so a separate NaN does not disable spike detection.
It keeps the spike threshold of 5 and stabilizer of `1e-5`. Spikes next to gaps
may remain undetected; unusual genuine moves may be flagged. Trailing gaps
and entirely missing histories remain missing. Global spike statistics,
interior interpolation, and leading fills use later observations: these are
**retrospective exploratory marks**, not causal or investable results.
Trades still execute at actual raw same-session quotes, even if despiking
flagged them. Plot marks and execution prices can therefore differ.

In either flag mode, an existing holding with a missing usable mark or raw
sale quote uses the last observed valid price on or before that date in the
same calendar month. At month-end (including the final partial month), a
missing raw quote uses that month's last observed price rather than an
interpolation with a later month. When an older quote is needed, the last
valid observed price since the holding was purchased may be used for
**complete liquidation only**; fallback events are recorded. Newly purchased or
increased holdings require an actual raw fill quote; neither interpolation
nor a stale fallback permits a buy. Impermissible retention, missing execution
data, or a holding without an allowed observed quote makes the report
explicitly unavailable. This fallback does not apply outside this report.

`[artifacts].seed_backtest_plot` defaults to `true`, and
`[artifacts].epoch_backtest_plots` defaults to `"score"`. The epoch setting can
also be `true` (plot every epoch) or `false` (no epoch plots):

- The seed plot compares the calibration-selected epoch, the best
  development-score checkpoint, the highest `beat_BH2` epoch (green dotted
  line), the highest `train_score` epoch (thick red dash-dot line), and BH,
  with other epochs as thin gray lines. Labels identify the highlighted epochs;
  if they are the same, their curves overlap.
- Each epoch plot shows that epoch's traded portfolio and BH, with a lower
  histogram based on that epoch's eligible probabilities. In `"score"` mode, an
  epoch plot is created only when `train_score` is above
  `score_min_train_score` (default 0.5).
- In `"score"` mode, after the CSV rows and combined plot are written, epochs
  with `train_score` below `score_min_train_score` have their checkpoint,
  full-history JSON, and any epoch PNG deleted. The calibration-selected,
  best-development, best `beat_BH2`, best `train_score`, and latest epochs are
  always kept. Pruned manifest records remain with `"pruned": true` and keep
  their CSV rows; resumed runs skip them in later full-history reports.
- When both are enabled, each epoch is backtested only once and its results
  are shared. When both are disabled, the exploratory full-history backtests
  and their JSON, CSV rows, and plots are skipped; ordinary training and
  validation backtests still run. The report status is `skipped`.

The run directory uses `full-history-seed-<seed>-epoch-<epoch>.png` for each
epoch plot, with a zero-padded epoch number, and matching per-epoch JSON
reports with daily values and monthly comparisons. The summary plot is
`full-history-seed-<seed>-all-epochs.png` and references the calibration JSON,
which also contains the development, best `beat_BH2`, and best `train_score`
comparisons. Ties for `train_score` select the largest final traded value, then
the earliest epoch. More plots increase reporting
time and disk usage. Both settings can also be supplied via
`--set artifacts.<setting>=true` or `false`; epoch plots also accept
`--set artifacts.epoch_backtest_plots=score`.

Yellow and blue bars show the resolved training and validation session masks,
including the training horizon purge. Darker bars mark up to one configured
lookback of permitted history preceding each interval; validation history may
overlap training when the overlap policy is enabled. Bars are clipped to the
displayed dates. Existing PNGs are not updated automatically.
Below the table, the combined plot repeats the aligned full-history summary
printed for the selected checkpoints, the best `beat_BH2` epoch, and the best
`train_score` epoch. All four rows include `beat_BH2` and `train_score` columns
and use actual account values. Per-epoch and per-seed PNGs
have the same dimensions and plot layout. For display
only, plots scale histories to start at $10,000; the title's final traded value
is also normalized. The simulation, JSON, CSV, and stdout retain the configured
starting value and actual whole-share results.
The full-history benchmark excludes any candidate without a valid raw fill
quote on that month's fill date. If fewer than 15 candidates remain executable,
the benchmark goes all cash for that month instead of inventing a quote.
Date grids use labeled, heavier lines every four calendar years and lighter
lines for intervening years on both the main plot and histogram.
The plot uses fixed logarithmic limits of 7,000 to 10 billion, so normalized
values outside that range are clipped. It shows trailing 1, 2, 3, 5, 10, 15, and
20-year metrics for the calibration, development, and best `beat_BH2` epochs
and BH: annualized profit,
Sharpe, and average drawdown, plus run, seed, epoch, JSON configuration, and
creation time. A year is 252 sessions; annualized profit for both models and BH is
`(ending value / starting value) ** (1 / years) - 1`. Periods without enough daily
observations show `-`.
After each epoch, `full-history-epochs.csv` in the parent of the run directory
receives one row with local report time, run ID, report JSON filename, absolute
backtest PNG path, the configured strategy, `withheld_stock_fraction`,
`fixed_withheld_symbols_path`, training and validation years, and
adaptive-threshold parameters,
seed, epoch, best-model flags, final model and BH values, and overall
`beat_bh_percent`.
It also contains model and BH Sharpe, annualized gain, and average drawdown
for each of the seven table periods, plus `beat_BH_pct`, the percentage of the
21 table metrics where the model exceeds BH. For this comparison, a less
negative average drawdown is better. Gains and drawdowns are decimal fractions;
unavailable period metrics are empty and do not count as beating BH.
`train_score`, after `beat_BH_pct`, is the fraction of the 21 model metrics
strictly above `[artifacts].score_threshold_sharpe_gain_dd` (default
`[1.65, 0.5, -0.0725]` for Sharpe, annualized gain, and average drawdown).
Unavailable metrics score zero. Re-running
an epoch replaces only that run and seed's matching row rather than duplicating
it; other runs can share the CSV. When an epoch plot is not created, the path is
filled with the shared seed plot after it is created; until then it is empty.
Existing rows from previous CSV schemas are retained; their `train_score` is
recomputed from stored model metrics, and other new fields are empty.
The plot identifies retrospective repaired marks when enabled. JSON records
the preprocessing policy, per-symbol repair counts, and individual observed
fallback events (portfolio, purpose, valuation/source dates, symbol, price,
and reason), but never a repaired stock-history matrix.

Post-seed reports construct monthly raw-price features with vectorized NumPy
windows. Calibration and development model backtests share eligibility,
valuation-price preparation, calendar indexes, and a date/symbol feature cache;
model inference and portfolio accounting remain separate and chronological.
The nine-channel float64 cache uses about 324 MiB for a 6,776-session,
697-stock panel and is released after the seed's reports. This acceleration
does not change training, calibration scoring, ordinary evaluation, or
recommendation feature construction. It does not add parallel CPU workers.

The stdout summary shows separate best-development and best-calibration lines
with their epochs, whole-number final traded and BH values, daily-return Sharpe
ratios, and `beat_BH`. For each completed or partially observed holding
period with at least two daily values, it awards one point each when traded
percentage profit, daily-return Sortino, or average drawdown is higher than BH.
Drawdowns are negative, so a less negative drawdown is higher. Sortino with no
negative daily returns is treated as zero for this comparison. The percentage
is points divided by three times the number of compared periods, not by the
number of BH stocks; monthly candidate and actual holding counts are in JSON.
After all epoch reports complete for a seed, stdout also prints the epoch with
the highest `beat_BH2` and its percentage (`beat_BH_pct` in report JSON).
Ties select the largest final traded value; a further tie selects the earliest
epoch. This is a post-training exploratory summary,
not a live validation metric, and does not change checkpoint selection.
The final partial period is included if it has enough observations. Sharpe and
Sortino use `sqrt(252)` annualization and zero risk-free return. Sharpe is unavailable when daily
returns have no variation.

#### What happens during each epoch

One **epoch** is one pass over the training decisions for one seed. The
trainer groups contiguous episodes into batches and updates the model after
each batch, so an epoch can contain several optimizer steps. Episodes are
never split to satisfy a batch size.

An **episode** is a consecutive set of monthly training decisions within one
unbroken permitted price segment. The episode restarts at the configured
initial value, all cash, and zero prior turnover. A boundary created by purged
or omitted dates starts a new episode so that its reward path cannot bridge a
missing interval.

For each month inside an episode:

1. The policy scores the eligible stocks and samples an action without
   replacement for training. Sampling uses a zero probability threshold so
   the model receives exploratory portfolio actions.
2. The simulator executes that action with whole shares, cash, commissions,
   slippage, and impact.
3. It holds the resulting portfolio until the next monthly fill date. The
   monthly reward is the natural-log account growth from the value after the
   rebalance to the value immediately before the next rebalance:

```text
monthly reward = log(next pre-trade account value / post-trade account value)
```

4. The discounted monthly rewards are converted to return-to-go, so an
   action is judged by the monthly rewards that follow it as well as the
   immediate result. Return-to-go is centered for the batch and compared with
   an exponential-moving-average reward baseline to form an advantage.
5. The policy-gradient reward also receives one episode-level risk bonus. The
   episode's monthly log rewards imply its terminal growth multiple; that
   multiple is combined with annualized Sharpe or Sortino, compressed with a
   signed `log1p`, scaled by `risk_adjusted_objective_weight`, and added to every
   decision's return-to-go in that episode. Thus the reward is not based only
   on the final portfolio value: it also favors a stronger risk-adjusted path.
6. REINFORCE updates the policy from those advantages. Masked probability BCE
   and optional RankNet ranking loss are trained in the same update, but they
   are auxiliary learning objectives, not portfolio rewards.

After those training updates, the epoch is evaluated without changing model
weights:

- a deterministic chronological calibration slice is scored to determine
  whether this epoch becomes the best calibration checkpoint;
- an inference-only development-window backtest is compared with the
  equal-weight basket;
- a checkpoint and its optimizer/resume state are saved; and
- when enabled, validation results can change the adaptive label threshold for
  the next epoch.

This is broadly aligned with, but not identical to, the research goal of
maximizing final value while reducing drawdowns and preferring consistent
returns:

- terminal growth and cost-aware monthly account growth reward higher final
  value;
- Sharpe discourages overall return volatility, while Sortino focuses on
  downside returns;
- neither metric directly penalizes maximum drawdown, path length of a
  drawdown, or occasional concentrated gains; and
- with the default `exposure_mode = "fixed"`, training still learns stock
  selection while normally filling `K` sampled positions. Learned all-cash and
  partial-cash support is available in `exposure_mode = "learned"`;
- learned exposure adds a policy-gradient path for cash decisions but does not
  itself add market-regime features or a drawdown-specific reward.

Consequently, the implemented reward can support the desired tradeoff but is
not a complete bear-market exposure objective. Point-in-time market state,
stock-versus-cash targets, and an explicit bounded drawdown penalty remain
research proposals. See
[Bear-market training strategies](docs/plans/2026-12-03__bear-market-training-strategies.md)
and
[Plan: improve bear-market performance](docs/plans/2026-12-04__bear-market-downside-learning-plan.md).

#### Understanding training seeds

A seed is the starting number for a repeatable sequence of random choices. Think
of each seed as an analyst given the same historical data and assignment, but
starting with different initial assumptions and trying different stock choices
while learning. The analysts work independently: one does not pass its model
or optimizer state to the next.

The configured example uses:

```toml
seed = 0
seeds = [0, 1, 2, 3, 4]
epochs = 100
```

| Setting | What it controls |
| --- | --- |
| `seed = 0` | Run-level random choices, including the withheld stocks and, when `validation_year = 0`, the development year. It also identifies the primary seed for default recommendations. |
| `seeds = [0, 1, 2, 3, 4]` | Five independent model initializations and sequences of training stock choices, trained on the same run-level split. |
| `epochs = 100` | Up to 100 training passes per seed. Five seeds therefore mean up to 500 seed-epochs, not 500 independent datasets. |

Each seed starts a fresh model, trains independently, maintains its own adaptive
threshold history, and contributes a selected checkpoint. The seeds share the
same underlying market data, development-year split, withheld-stock set, and
training/calibration periods. The program does not combine their model weights.
Evaluation reports seeds separately; default recommendations use the primary
seed's selected checkpoint.

For example, the following **hypothetical** development-year results start from
the same `$100,000` account value and use Sortino:

| Seed | Ending policy value | Policy Sortino | Combined score: value × √Sortino |
| ---: | ---: | ---: | ---: |
| 0 | $125,000 | 1.20 | 136,931 |
| 1 | $119,000 | 1.35 | 138,266 |
| 2 | $128,000 | 0.90 | 121,431 |
| 3 | $121,000 | 1.10 | 126,906 |
| 4 | $102,000 | 0.50 | 72,125 |

With Sortino selected, the combined score is terminal account value multiplied
by the signed square root of the annualized Sortino: `√Sortino` when nonnegative,
and `−√|Sortino|` when negative. For seed 1, `119,000 × √1.35 ≈ 138,266`.
If Sharpe is selected instead, the score remains value multiplied by Sharpe.
The score is a ranking measure, **not dollars earned**.
The example shows that a higher account value need not yield the highest
combined score. It does not claim these values are actual results or that the
highest-scoring seed will perform best in another period.

The development-year combined score and calibration score independently
identify the two best per-seed checkpoints. Calibration ranks every epoch
using the same formula calculated on the calibration slice, followed by
portfolio return, risk ratio, lower probability error, and selection coverage
as tie-breakers. The best calibration checkpoint is the default for evaluation
and recommendations; the best development checkpoint is also retained for
comparison. This is not an automatic contest between seeds.
The development-year and calibration scores can differ because they use
different periods.

Compare the distribution across seeds rather than relying on one result: do most
perform reasonably, how variable are the outcomes, and do they select similar
stocks? Agreement across seeds measures sensitivity to random starting conditions
on this shared split; it does not replace evaluation across different market
periods. The development year affects checkpoint ranking and is not an
independent final test.

The square root reduces the influence of a high Sortino but does **not** cap it.
An undefined or non-finite development score cannot establish a checkpoint high;
a tiny measured downside can still produce an unusually large Sortino. When the
ratio is negative, multiplying by a larger account value makes the score more
negative, so this score does not always reward higher value.

Training defaults to `device = "auto"`: PyTorch uses an available Apple
Metal (MPS) GPU, then CUDA, otherwise CPU. The resolved device is recorded
in the run configuration. Set `training.device` to `"cpu"` to force CPU,
or to `"mps"` or `"cuda"` to require that GPU. GPU results may differ from
CPU results; deterministic fixture tests use CPU.

Training action sampling uses an exploration threshold of zero so REINFORCE can
update even when the initial probabilities are below the production threshold.
Inference and development backtests continue to use the configured
`strategy.minimum_selection_probability`.

The last 20% of development training decisions form a chronological calibration
slice. After every epoch, it records deterministic portfolio return, Sharpe,
probability BCE, and selection coverage. The best calibration checkpoint is
selected across all epochs for each seed and is used by evaluation and
recommendation commands; the selected epoch can be earlier than the final
epoch. A checkpoint with weights and resume state is saved after every epoch.
An undefined or
non-finite score cannot establish a high for its own metric. The development
validation year still influences adaptive training thresholds and checkpoint
comparison; it is not an independent evaluation.

After each epoch, training reports an inference-only backtest on the development
validation year to stdout and writes an `epoch_backtest` record to the run's
`events.jsonl`. Each record includes the seed, epoch, fill dates, terminal
portfolio values, monthly net returns, and annualized Sharpe ratios for the
policy and an equal-weight basket of the available index universe. Sharpe uses
a zero risk-free rate and is `null` when the return standard deviation is zero
or fewer than two monthly returns are available. The CLI also prints the final
result as JSON on stdout.

Run JSON artifacts, including the manifest and reports, use two-space
indentation. The append-only `events.jsonl` remains one compact JSON object per
line.

`training.risk_metric` selects `sortino` (default) or `sharpe` for checkpoint
selection, adaptive-threshold decisions, and the stdout table. Both ratios are
still retained in JSONL records.

Epoch progress is also emitted as an aligned `training:` table on stdout,
with compact multi-line column headers and an underline separator.
The headers are reprinted before each seed's first epoch row, including when
resuming training; seeds with no remaining epochs produce no training table.
The fixed validation window is printed before training, not repeated in each
epoch row; validation metadata remains in JSONL records.
Unavailable-fill counts remain in JSONL records, not table columns. A warning
on stderr identifies the seed, epoch, and policy/basket counts when either
count is nonzero.
Account values and calibration scores in human-readable output are truncated
to whole numbers with thousands separators, and risk ratios use three decimal places. The JSONL
record retains the full-precision numeric fields and adds the human-readable
values in a `display` object. `beat_basket` is marked when the selected policy
risk metric is strictly above the basket, and `new_high_risk` is marked when
the seed reaches a new development-year maximum. `new_best_value_risk` marks
the epochs whose full-precision combined score is a strict new high.
The table also shows `calibration_score` and marks
`new_best_calibration`. If a seed has no finite calibration score, it is
reported as skipped and training continues with the remaining seeds. Its
checkpoints remain available for inspection but are not selected for inference.
Aggregate training metrics exclude skipped seeds and are null if all seeds are
skipped. Evaluation skips unscored non-primary seeds; if the primary seed is
skipped, evaluation and recommendations cannot use that primary checkpoint.
Resume restarts from the latest saved epoch. Older checkpoint policies cannot
be resumed with all-epoch reporting: start a new run because missing epoch
weights cannot be reconstructed. Missing or duplicate epoch records also
prevent resuming. Saving every checkpoint and evaluating every epoch after
each seed increases storage, report generation time, and the number of JSON
files; full-history reports remain exploratory, including holdout dates.

The episode-level risk bonus described above is distinct from checkpoint
scoring. The configured `risk_adjusted_objective_weight` scales the training
bonus; set it to zero for return-to-go-only policy-gradient behavior. The bonus
uses signed-log compression, while development and calibration checkpoint
scoring use the value-times-risk formulas described below. Changing the
checkpoint scoring formula does not change this training bonus.

For a proposed alternative that caps Sortino's optimization contribution at 3
while retaining raw diagnostics, see
[Bounded Sortino and Optional Excess-Cash Penalty](docs/plans/rl-bounded-sortino-objective.md).
The proposal includes an additive growth/risk objective, an optional cash
penalty, validation criteria, and online references. The bounded objective is
not implemented; 3 is an experimental saturation setting, not a universal
upper bound on Sortino. Learned cash-slot actions are implemented separately
and do not activate this proposed cash penalty.

Adaptive training labels are optional. With
`training.adaptive_threshold_enabled=true`, a new selected-risk-metric high
that also beats the basket's selected risk metric raises the active threshold
by the configured amount. The
adaptive schedule starts at `adaptive_threshold_minimum` rather than
`strategy.threshold_percent`. Every new policy risk-metric high resets the
patience counter; after the configured number of epochs without a new high, the threshold
is lowered by the configured amount whether or not those epochs beat the
basket. Changes are clamped to the configured bounds, tracked independently per
seed, emitted as `threshold_changed` JSONL events and `threshold:` stdout lines,
and applied to subsequent training/calibration labels. The active value is also
printed before each seed begins. Threshold changes only relabel the existing
decision tensors; feature eligibility and temporal windows are not recomputed.

Both backtests start with the configured initial cash, select after the first
trading-day close, fill at the next adjusted close, and use the configured
whole-share and transaction-cost rules. The basket includes symbols with a
valid decision price, excluding those with more than the configured maximum
number of flat or repeated price-change sessions in the preceding month. The policy additionally
requires its feature history. Unavailable fills are counted in the event.
These comparisons use actual adjusted closes, not segment-normalized pseudo
prices, and do not update model parameters. Repeatedly monitoring the
development year can influence human decisions; it is not an independent final
test. The locked holdout remains untouched, and the current symbol list is not
verified point-in-time index membership.

Training outputs remain under the configured external artifact root, defaulting to:

```text
../pyTAAA_runs/rl-mode/<run-id>/
```

To use a differently named folder beneath `../pyTAAA_runs`, pass its relative
name during training:

```bash
uv run pytaaadl-rl train \
  --config rl-experiment-Pp75.toml \
  --artifact-root prove_above_p55
```

This writes to `../pyTAAA_runs/prove_above_p55/<run-id>/`; without
`--artifact-root`, training uses the configured `../pyTAAA_runs/rl-mode`.
The training override is a relative folder name, not a replacement absolute
path.

Each run records:

- resolved configuration and input hashes;
- git source identity;
- validation year, withheld symbols, and locked holdout;
- per-seed metrics and checkpoints;
- events and training reports; and
- software and economic-assessment status.

Override TOML values explicitly with repeatable `--set section.key=value` arguments.

### 4. Evaluate development validation

```bash
uv run pytaaadl-rl evaluate \
  --artifact-root ../pyTAAA_runs/rl-mode \
  --run <run-id>
```

This evaluates development validation only. It does not access the locked final holdout.

### 5. Generate a report

```bash
uv run pytaaadl-rl report \
  --artifact-root ../pyTAAA_runs/rl-mode \
  --run <run-id>
```

Reports distinguish software completion from economic assessment:

- `software_status`: `created`, `running`, `completed`, or `failed`
- `economic_assessment`: `not_assessed`, `inconclusive`, or `human_review_required`

### 6. Evaluate the locked holdout

Use this only after all model, split, feature, and hyperparameter decisions are frozen:

1. set `holdout_approved = true` in a frozen configuration;
2. train or reproduce a clean-source run from that configuration; and
3. run:

```bash
uv run pytaaadl-rl evaluate \
  --artifact-root ../pyTAAA_runs/rl-mode \
  --run <run-id> \
  --include-holdout
```

Dirty-source runs are not accepted for locked-holdout evaluation.

## Forward testing with a model portfolio

Forward testing should be paper-only until data quality, survivorship handling, costs, and out-of-sample behavior have been independently reviewed.

### Monthly paper-trading procedure

1. Freeze the trained `run-id`, configuration, checkpoint, and input-data hash.
2. After the close of the first trading day of a month, update or replace the external HDF5 data through a controlled data process.
3. Re-run the audit and inspect failures or repeated-price exclusions.
4. Create a live portfolio context file:

```json
{
  "cash": 100000.0,
  "shares": {
    "AAPL": 20,
    "MSFT": 10
  },
  "prior_turnover": 0.35
}
```

`prior_turnover` is the preceding rebalance's gross traded notional divided by pre-trade account value. Use `0.0` for the initial all-cash portfolio.

5. Request the as-of recommendation:

```bash
uv run pytaaadl-rl recommend \
  --artifact-root ../pyTAAA_runs/rl-mode \
  --run <run-id> \
  --as-of YYYY-MM-DD \
  --portfolio portfolio.json
```

6. The command reports selected symbols, probabilities, target fill date, cash slots, and input account context.
7. For each selected stock, use the model-portfolio slot budget:

```text
target shares = floor(pre-trade account value / K / fill price)
```

Reduce whole-share targets if modeled transaction costs make the portfolio unaffordable. Sell all holdings not selected and leave all unfilled or rounded value as cash.

8. Apply the paper fill at the recorded next adjusted close, not the first signal close.
9. Store the actual paper values, cash, integer shares, costs, prices, and resulting turnover outside git or in `logs/`.
10. Before the next monthly decision, construct a new `portfolio.json` from the paper ledger.
11. Compare the paper portfolio with `no_trade`, an investable broad-market benchmark, and the stored baseline/validation results. Track slippage, missed fills, tax effects, and timing separately from model performance.

Do not shorten the required feature warmup after an omitted or missing interval. Do not silently reuse stale HDF5 rows.

## Configuration

The root [rl-experiment.toml](rl-experiment.toml) contains the initial research defaults. Important controls include:

| Setting | Purpose |
| --- | --- |
| `lookback_sessions` | number of model lookback sessions |
| `horizon_sessions` | threshold-label and prediction horizon |
| `threshold_percent` | return threshold in percentage points |
| `minimum_selection_probability` | strict probability cutoff; default `0.5` |
| `number_stocks` | maximum holdings and conceptual cash/stock slots |
| `initial_account_value` | initial model-portfolio value |
| `commission_bps`, `slippage_bps`, `impact_bps` | modeled transaction costs |
| `maximum_repeated_sessions_per_month` | monthly flat or repeated price-change exclusion limit |
| `seeds` | configured deterministic training seeds |
| `convolution_mode` | `causal` for no-future-context convolution or `same` for symmetric padding |
| `relative_score_weight` | optional cross-sectional RankNet loss weight |
| `train_start_year`, `train_end_year`, `val_start_year`, `val_end_year` | explicit chronological training and validation bounds |
| `validation_lookback_policy` | `overlap` for causal historical context or `disjoint` for validation-window-only features |
| `split_mode` | `walk-forward` by default; `leave-year-out` is a non-temporal diagnostic |
| `risk_metric` | `sortino` or `sharpe` for checkpoint selection and adaptive decisions |
| `risk_adjusted_objective_weight` | weight of the episode-level risk-adjusted growth bonus |
| `exposure_mode` | `fixed` legacy action or `learned` 0-through-`K` cash/stock exposure |
| `exposure_policy_weight`, `exposure_entropy_weight` | learned exposure policy gradient and exploration weights |
| `adaptive_threshold_*` | optional per-seed threshold schedule, increments, patience, and bounds |
| `preprocess_backtest_prices` | retrospectively repair full-history report marks in memory; never rewrite quote data |
| `holdout_approved` | required locked-holdout permission |
| `regime_windows_path` | preregistered fixed-regime scenario reporting definition |
| `seed_backtest_plot` | create the combined exploratory full-history PNG per seed (default `true`) |
| `epoch_backtest_plots` | per-epoch exploratory full-history PNGs: `true`, `false`, or `"score"` to plot epochs above `score_min_train_score` and prune unprotected epochs below it (default `"score"`) |
| `score_threshold_sharpe_gain_dd` | `train_score` thresholds for Sharpe, annualized gain, and average drawdown (default `[1.65, 0.5, -0.0725]`) |
| `score_min_train_score` | `"score"` mode plot and prune cutoff, from 0 to 1 (default `0.5`) |

Unknown TOML keys are rejected. Relative paths resolve from the TOML file directory.

## Testing

```bash
uv lock --check
uv run pytest -q
uv run pytaaadl-rl --help
git diff --check
```

The test suite uses synthetic fixtures and does not require the external 348 MB data file. It covers:

- HDF5 loading and symbol normalization;
- exact monthly session timing;
- omitted-year segmentation and pseudo prices;
- repeated-price exclusions and liquidation;
- threshold selection, ties, and all-cash portfolios;
- whole-share and transaction-cost conservation;
- leakage-safe splits and label intervals;
- explicit walk-forward windows and validation-lookback policies;
- deterministic PyTorch behavior;
- cross-sectional RankNet ordering and checkpoint compatibility;
- Plackett-Luce sampling and action-dependent REINFORCE rewards;
- all-epoch checkpoint selection, manifests, resume behavior, CLI validation,
  and multi-seed evaluation; and
- full-history reports, plots, CSV summaries, preprocessing, and bounded
  quote fallback.

## Data and research limitations

- The supplied symbol list is a current-universe list, not a point-in-time S&P 500 membership history.
- Missing dated membership, delistings, and delisting returns can introduce survivorship bias.
- Repeated adjusted-close values are treated as potentially unavailable data, not genuine zero volatility.
- The available data begins with adjusted closes; the first fill model uses the next recorded adjusted close.
- Monthly decisions provide relatively few independent observations, and market regimes are nonstationary.
- Pseudo-price reconstruction removes omitted-boundary jumps but does not create missing market history.
- Backtest overfitting remains possible after extensive random search.
- Transaction and impact models are approximations.
- A successful software test does not demonstrate trading profitability, statistical significance, or robustness.

## Troubleshooting

### Missing data file

Confirm that `data.hdf5_path` and `data.symbols_path` resolve relative to the TOML file. The program reads these files but never writes to them.

### No eligible training decisions

Check:

- date coverage and completed years;
- lookback plus 252-session warmup;
- repeated-price exclusions;
- omitted-year/holdout purges; and
- withheld-stock fraction.

### Recommendation rejected

The `--as-of` value must exactly match an HDF5 trading session, occur strictly after the model's latest training-information date, and include a valid `--portfolio` JSON file.

### Dependency or interpreter mismatch

Use `uv` for this branch:

```bash
uv sync --locked
uv run python -c "import torch; print(torch.__version__)"
```

Do not combine the RL environment with the legacy dependency assumptions without a separate compatibility review.

## Documentation

- [RL implementation plan](docs/plans/rl-stock-selection-plan.md)
- [Agent review and implementation-readiness log](docs/plans/rl-plan-agent-review.md)
- [Current RL architecture and implementation terminology](docs/rl-architecture.md)
- [Chronological training-window implementation](docs/plans/2026-12-02__chronological-training-windows.md)
- [Cross-sectional relative-reward implementation](docs/plans/2026-12-02__cross-sectional-relative-reward.md)
- [Full-history preprocessing plan](docs/plans/2026-12-01__temporary-plot-price-preprocessing.md)
- [Long-running RL research plan](docs/plans/long-running-rl-training-plan.md)
- [Additional implemented plans and research proposals](docs/plans)
- [Session summaries](docs/sessions)
- [Configuration](rl-experiment.toml)

## Contributing

Use focused changes and preserve the legacy scripts unless a change explicitly targets them. New behavior should include synthetic tests, avoid network-dependent tests, avoid committing external HDF5 data or model checkpoints, and preserve no-look-ahead and whole-share accounting contracts.

Before submitting changes:

```bash
uv lock --check
uv run pytest -q
git diff --check
```

## Legacy workflow

The original numbered scripts and TensorFlow/Keras research remain in the repository for historical compatibility and are not the entry point for `experiment/rl-mode`. Do not assume that the new `uv` environment is backward-compatible with those scripts.

## Disclaimer

PyTAAADL is provided for education and experimentation only. It is not investment, legal, tax, or financial advice. Backtests are hypothetical and may be materially affected by data quality, survivorship bias, transaction costs, slippage, market impact, and regime changes. The authors accept no responsibility for losses or decisions based on this project.
