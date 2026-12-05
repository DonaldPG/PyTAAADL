# PyTAAADL

**Tactical Asset Allocation with Deep Learning**

PyTAAADL is an educational research project for studying monthly stock selection with deep learning and reinforcement learning. This branch adds an isolated PyTorch reinforcement-learning pipeline for S&P 500 data while preserving the repository's legacy numbered PyTAAADL scripts.

> **Research use only.** This project is not financial advice. Its predictions and backtests are experimental, can be wrong, and do not imply suitability or profitability for real-money investing.

## Branch goals

The `experiment/rl-mode` implementation:

- trains a shared neural network to estimate, for each eligible stock, the probability that its return will exceed a configured threshold;
- selects up to `K` stocks with the highest probabilities strictly above the configured minimum probability;
- permits cash to replace any unfilled stock slots;
- uses whole shares and retains rounding remainder as cash;
- optimizes a cost-aware monthly portfolio policy with PyTorch REINFORCE;
- validates on omitted years and randomly withheld stocks;
- reserves the final two complete years as a locked holdout;
- records deterministic configurations, checkpoints, metrics, and reports; and
- supports reproducible model-portfolio forward testing without placing real orders.

The explicit locked-holdout evaluation requires frozen candidates and
`holdout_approved = true`. The automatic full-history training report described
below also includes those dates without that approval; viewing or using it for
tuning compromises their independence. Treat it as exploratory, not a locked
holdout test.

## How the RL method works

### Monthly decision

After the close on the first HDF5 trading session in a month:

1. Build per-stock features using only information available by that date.
2. Reject stocks without sufficient contiguous history.
3. Reject a stock when more than five repeated-price, near-zero daily sessions are known by the decision date; completed historical months that exceed the limit are also removed from labels, rewards, and executable account exposure.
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
- Plackett-Luce sampling without replacement during training exploration;
- REINFORCE with discounted return-to-go;
- an exponential moving-average reward baseline;
- deterministic multi-seed execution; and
- a net log-account-return reward after whole-share allocation and modeled transaction costs.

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
  policy.py      PyTorch encoder and Plackett-Luce sampling
  selection.py   strict probability filtering and top-K selection
  splits.py      purged segments and pseudo-price construction
  training.py    REINFORCE and checkpoint support

tests/           focused synthetic and regression tests
docs/plans/      design, review, and session documentation
logs/            local ignored logs; only .gitkeep is tracked
purgatory/       archived pre-RL deep-learning pipeline and related inputs
rl-experiment.toml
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

#### Exploratory full-history report

After each seed finishes training, its checkpoints are used for read-only
backtests across all stocks and dates in the loaded price panel,
including the training, validation, withheld-stock, and locked-holdout data.
It does not change training or checkpoint selection. The result is exploratory
and is neither an out-of-sample backtest nor an independent holdout evaluation.

The report starts at the first monthly decision with at least 15 candidates.
For each decision it requires valid prices throughout the model's full feature
history (`lookback_sessions + 252 - 1` prior sessions), and excludes any stock
with five consecutive unchanged daily returns in that history, using the
configured return tolerance. This report-only filter does not change the
existing training and evaluation repeated-price rules. Decisions use the first
trading session's close and fill on the next session. When fewer than 15 stocks
qualify, both portfolios move to cash until enough stocks qualify again.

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
interpolation with a later month. A preceding-month price may bridge the
first-session decision and its next-session fill **only for complete
liquidation**. There is no unlimited carry-forward. Newly purchased or
increased holdings require an actual raw fill quote; neither interpolation
nor a stale fallback permits a buy. Impermissible retention, missing execution
data, or a holding without an allowed observed quote makes the report
explicitly unavailable. This fallback does not apply outside this report.

`[artifacts].seed_backtest_plot` defaults to `true`, and
`[artifacts].epoch_backtest_plots` defaults to `false`. They can be enabled
independently:

- The seed plot compares the calibration-selected epoch, the best
  development-score checkpoint, and BH, with other epochs as thin gray lines.
  Labels identify the two selected epochs; if they are the same, their curves
  overlap.
- Each epoch plot shows that epoch's traded portfolio and BH, with a lower
  histogram based on that epoch's eligible probabilities.
- When both are enabled, each epoch is backtested only once and its results
  are shared. When both are disabled, the exploratory full-history backtests
  and their JSON, CSV rows, and plots are skipped; ordinary training and
  validation backtests still run. The report status is `skipped`.

The run directory uses `full-history-seed-<seed>-epoch-<epoch>.png` for each
epoch plot, with a zero-padded epoch number, and matching per-epoch JSON
reports with daily values and monthly comparisons. The summary plot is
`full-history-seed-<seed>-all-epochs.png` and references the calibration JSON,
which also contains the development comparison. More plots increase reporting
time and disk usage. Both settings can also be supplied via
`--set artifacts.<setting>=true` or `false`.

Yellow and blue bars show the resolved training and validation session masks,
including the training horizon purge. Darker bars mark up to one configured
lookback of permitted history preceding each interval; validation history may
overlap training when the overlap policy is enabled. Bars are clipped to the
displayed dates. Existing PNGs are not updated automatically.
Below the table, the combined plot repeats the full-history summary printed for
the selected checkpoints, using actual account values. For display
only, plots scale histories to start at $10,000; the simulation, JSON,
and stdout retain the configured starting value and actual whole-share results.
The plot uses fixed logarithmic limits of 7,000 to 10 billion, so normalized
values outside that range are clipped. It shows trailing 1, 2, 3, 5, 10, 15, and
20-year metrics for each model and BH: annualized profit,
Sharpe, and average drawdown, plus run, seed, epoch, JSON configuration, and
creation time. A year is 252 sessions; annualized profit for both models and BH is
`(ending value / starting value) ** (1 / years) - 1`. Periods without enough daily
observations show `-`.
After each epoch, `full-history-epochs.csv` in the parent of the run directory
receives one row with local report time, run ID, report JSON filename, seed,
epoch, best-model flags, final model and BH values, and overall
`beat_bh_percent`.
It also contains model and BH Sharpe, annualized gain, and average drawdown
for each of the seven table periods, plus `beat_BH_pct`, the percentage of the
21 table metrics where the model exceeds BH. For this comparison, a less
negative average drawdown is better. Gains and drawdowns are decimal fractions;
unavailable period metrics are empty and do not count as beating BH. Re-running
an epoch replaces only that run and seed's matching row rather than duplicating
it; other runs can share the CSV.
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
The final partial period is included if it has enough observations. Sharpe and
Sortino use `sqrt(252)` annualization and zero risk-free return. Sharpe is unavailable when daily
returns have no variation.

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

Epoch progress is also emitted as an aligned `training:` table on stdout.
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

The REINFORCE loss also receives a log-compressed episode-level advantage bonus based on
terminal account growth multiplied by the selected annualized risk metric.
The configured `risk_adjusted_objective_weight` scales this bonus; set it to
zero for the original return-to-go-only policy-gradient behavior. The bonus is
transformed with a signed logarithm to prevent a raw account-value times ratio
term from dominating the optimizer. This training bonus is unchanged by the
square-root checkpoint and calibration scoring change.

For a proposed alternative that caps Sortino's optimization contribution at 3
while retaining raw diagnostics, see
[Bounded Sortino and Optional Excess-Cash Penalty](docs/plans/rl-bounded-sortino-objective.md).
The proposal includes an additive growth/risk objective, cash-action limitations,
validation criteria, and online references. It is not implemented; 3 is an
experimental saturation setting, not a universal upper bound on Sortino.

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
number of repeated daily prices in the preceding month. The policy additionally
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
| `maximum_repeated_sessions_per_month` | repeated-price exclusion limit |
| `seeds` | configured deterministic training seeds |
| `convolution_mode` | `causal` for no-future-context convolution or `same` for symmetric padding |
| `split_mode` | `leave-year-out` or `walk-forward` |
| `holdout_approved` | required locked-holdout permission |
| `seed_backtest_plot` | create the combined exploratory full-history PNG per seed (default `true`) |
| `epoch_backtest_plots` | create separate exploratory full-history PNGs per epoch (default `false`) |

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
- deterministic PyTorch behavior;
- Plackett-Luce sampling and action-dependent REINFORCE rewards;
- manifests, resume behavior, CLI validation, and multi-seed evaluation.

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
