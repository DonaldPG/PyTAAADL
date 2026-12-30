# Reinforcement Learning Stock Selection Plan

## Status

Planning document for `experiment/rl-mode`.

This plan is a proposal, not evidence that the strategy will be profitable. PyTAAADL remains an educational system, and generated selections or backtests must not be treated as investment advice.

## Objective

Build a separate reinforcement-learning (RL) pipeline that:

1. makes a portfolio decision after the market close on the first trading day of each month;
2. predicts the probability that each eligible stock's value will gain at least `x%` over a configured monthly horizon;
3. selects and weights a configurable number of eligible S&P 500 stocks;
4. learns a policy intended to maximize net account value in a historical backtest; and
5. evaluates many reproducible training configurations across years, randomly withheld stocks, and multiple random seeds.

The legacy numbered scripts must continue to run unchanged during the experimental phase.

## Data contract

Initial local inputs:

- HDF5: `../pyTAAA_data/SP500/symbols/SP500_Symbols_.hdf5`
- symbol list: `../pyTAAA_data/SP500/symbols/SP500_Symbols.txt`

The HDF5 is approximately 348 MB and must remain outside the repository. Existing code reads it as a pandas DataFrame with dates on the index and symbols in columns, from the `SP500_Symbols` key. The RL implementation must create an explicit read-only data adapter rather than depend on the legacy loader's broad exception handling or working-directory side effects.

Before training, a data-audit command must report:

- date coverage and calendar gaps;
- symbol count and missing symbols;
- HDF5 key, shape, dtypes, and NaN/zero/negative values;
- coverage per symbol;
- duplicate dates and symbols;
- symbols present in the text file but absent from the HDF5 and vice versa;
- whether prices are adjusted for dividends and splits; and
- a deterministic hash of the input files.

The initial data appears to contain adjusted closing prices only. The first backtester will therefore fill at the next available adjusted close after a decision. Open/high/low/volume and point-in-time index-membership data should not be assumed until separately audited. If open prices become available, next-trading-day open will be the preferred fill.

The current symbol list alone cannot reconstruct historical S&P 500 membership. That creates survivorship bias. The first experiment may use it only as a clearly labeled limitation. A later data task should add dated membership and delisting records before results are considered deployment-grade.

## Decision timeline

For month `m`:

1. Take the first trading day `D` in `m`.
2. After `D` closes, build features using only information available through the close of `D`.
3. Restrict the action universe to symbols available and valid on `D`.
4. Generate one threshold-exceedance probability for every eligible symbol.
5. Filter by strict `p > minimum_selection_probability`, select at most `K` symbols by descending probability, and assign one `V_pre/K` conceptual slot to each.
6. Apply the target at the next available fill under the configured fill model.
7. Mark the account to market through the next monthly decision.

Feature construction, target labels, and backtest execution will be tested for off-by-one errors. The implementation will include a leaked-future-feature canary that is expected to fail the data-integrity test.

## Model formulation

### Normative selection invariant

At every evaluation, recommendation, and training prediction step, the policy must predict one finite raw sigmoid probability for each eligible stock:

`p_m[s] = P(return from fill F_m through H trading sessions >= x%)`

The candidate and selected portfolios are determined only by those probabilities:

```text
candidates_m = [s for s in eligible_m
                if p_m[s] > minimum_selection_probability]
selected_m = stable_sort(
    candidates_m,
    key=(-p_m[s], canonical_symbol(s))
)[:min(K, len(candidates_m))]
```

For evaluation, backtesting, and recommendations, `minimum_selection_probability` defaults to `0.5`, using strict `>`. Select no more than `K` qualifying stocks. Every unfilled allocation slot remains cash. If none qualifies, liquidate all holdings at the next executable fill and hold the portfolio entirely in cash with status `ALL_CASH`. No separate score may change membership. Ties use ascending symbol order; invalid probabilities are run errors.

The sole training exception is an ordered action sampled without replacement from qualifying candidates, with length `min(K, len(candidates_m))`. Unfilled slots are cash. The sampled action is not used for evaluation or recommendation. An empty candidate set creates an all-cash action with log action probability zero and no policy-gradient contribution; BCE can still update the probability head.

There are `K` conceptual allocation slots, each targeted at `1/K` of pre-trade account value. A selected stock occupies one slot; every unfilled slot remains cash. Whole-share rounding further increases cash. A current holding not selected is sold at the next executable fill.

The raw sigmoid output is the normative ranking probability. A calibrator may be reported for diagnostics, but it is not used for selection, training loss, or recommendations initially.

### State

The policy state at each monthly decision will contain:

- per-stock daily features over `lookback_sessions`;
- cross-sectional features normalized using training-fold information;
- an internal eligibility mask that excludes invalid symbols before model scoring; and
- a global context vector of `[cash_fraction, eligible_fraction, prior_month_turnover]`.

A shared stock encoder will score each stock independently, making the policy permutation-aware and avoiding a fixed 500-output network tied to symbol order.

Initial daily feature channels, in fixed order, are: one-, five-, 21-, 63-, and 252-session simple returns; distances from the 21-, 63-, and 252-session moving averages; and 21-session annualized realized volatility. The maximum feature window `W=252` also fixes the minimum warmup. For `S` eligible symbols and `L=lookback_sessions`, the tensor shape is `(S, L, 9)`. Each decision therefore requires `(L - 1) + W` prior valid sessions. If the required history is unavailable, the symbol is not eligible. Each channel is z-normalized independently using only training-fold observations. No missing-value padding reaches the encoder.

The shared encoder is a PyTorch temporal CNN with kernel sizes 5 and 3, ReLU after each convolution, adaptive mean pooling, `Linear(16,16,ReLU)`, and one sigmoid output. A global branch maps cash fraction, eligible fraction, and prior-month turnover through a 4-unit ReLU layer before concatenation. `convolution_mode` is a sampled training hyperparameter: `causal` applies left-only padding so output `t` cannot observe future positions and is the default; `same` applies symmetric zero padding. The mode is persisted in config, manifests, and checkpoints.

### Probability head

The supervised auxiliary target is:

`P(next-horizon return >= x%)`

where `x` and the horizon are stored in every experiment manifest. The default comparison horizon will be the next 21 trading days, with the first experiment searching neighboring monthly horizons.

The network's raw sigmoid output `p_m[s]` is the probability used by the normative rule. During training, a Plackett-Luce distribution proportional to floored probability estimates is sampled without replacement from qualifying candidates. During validation, the locked holdout, backtests, and recommendations, selection filters strict `p > minimum_selection_probability` and then deterministically takes the stable top `min(K, qualifying_count)`.

The probability output must be calibrated on a separate calibration slice and evaluated with:

- Brier score;
- expected calibration error;
- reliability plots;
- precision at the selected threshold; and
- cross-sectional ranking metrics.

### Portfolio action

After the qualifying top-probability set has been determined, target positions are formed. No constrained projection may replace a selected name. The first implementation supports:

- long-only;
- zero to `K` held stocks;
- one `1/K` conceptual slot per selected stock;
- whole shares only; and
- unfilled slots and all rounding remainder held as cash.

Turnover, concentration, cost, and cash are reported. Position caps and turnover caps remain out of scope. Probability calibration is diagnostic only; raw `p_m[s]` determines membership and the RL objective trains the model parameters producing it.

### Reward

The primary per-step reward will be net log portfolio return:

`log(account_value_after / account_value_before)`

after commissions, modeled slippage, and impact. Summed log returns preserve the objective of terminal account value while reducing the credit-assignment difficulty of a single terminal reward.

Training samples an ordered action `a=(a1,...,aN)`, where `N=min(K,len(candidates_m))`. With `q(s)=max(p_m[s],1e-6)`, its probability is:

```text
P(a) = product_j q(a_j) / sum(q(s) for s remaining before step j)
```

Execution treats the action as an unordered portfolio, while `log P(a)` uses the sampled order. One episode is one maximal contiguous permitted segment within a split, ordered by month; its account starts at `initial_account_value`. Neither an episode, feature, label, fill interval, reward, nor return-to-go crosses an omitted/purge boundary. At a segment boundary, the account terminates and the next segment starts a new account; episode statistics are never chained into a false cross-gap gain. Return-to-go uses discount factor `0.99`. The baseline is an exponential moving average initialized to zero and updated with rate `0.01`.

The initial objective is:

```text
L_pg = -mean((G - stop_gradient(baseline)) * log P(action))
loss = L_pg + probability_loss_weight * BCE + l2_weight * sum(weights^2)
```

Defaults are Adam, learning rate `3e-4`, `probability_loss_weight=1.0`, `l2_weight=1e-5`, gradient-norm clip `5.0`, and batch size 16 actions. BCE is masked to valid non-withheld stock-month samples and reduced by their mean. Reward-to-go is centered per batch but not divided by standard deviation. These values are configured and logged. The policy-gradient reward is monthly net log return. A no-reward-shaping baseline must be run first. Only after the baseline is stable may the experiment add:

- differential Sharpe ratio;
- downside or drawdown penalty; or
- turnover regularization.

Any reward-shaping term must be documented in the manifest and tested for policy distortion. Terminal value, return, drawdown, and risk-adjusted metrics will still be reported separately.

## Exact market and label timeline

Let:

- `D_m` be the first trading session in calendar month `m` with a row in the HDF5 index.
- `F_m` be the next trading session after `D_m`.
- `C(s,t)` be the original adjusted close for symbol `s` at session `t`.
- `P_dev(s,t)` be the development pseudo price for symbol `s` at a permitted session `t`.
- `A(s,t)` be the active price: `P_dev(s,t)` for development and `C(s,t)` for a complete original-path evaluation.
- `H` be the configured prediction horizon. Configuration names ending in `_days` are explicitly counts of sorted HDF5 sessions, not calendar days.

Let `sessions` be the sorted unique HDF5 index. If `D_m=sessions[i]`, then:

```text
F_m = sessions[i + 1]
label_endpoint_m = sessions[i + 1 + H]
```

`F_(m+1)` is derived independently from the next calendar month's first session. Date/session lookups must not use business-day arithmetic. An unavailable fill, endpoint, or next fill excludes that month with `INCOMPLETE_HORIZON`.

The signal is created after `C(s,D_m)` is available because pseudo prices preserve returns but not absolute source-price chronology. Features are derived from original adjusted closes and eligibility uses only information through `D_m`; the selector must not inspect `A(s,F_m)`. Every development fill, valuation, and reward uses `P_dev(s,t)`. Complete holdout evaluation uses `C(s,t)`. If a selected stock lacks a valid future active price, all orders that month are cancelled, existing holdings are retained, and no cost is charged, with status `EXECUTION_DATA_UNAVAILABLE`.

The threshold label for training is:

```text
y_m[s] = 1 if (A(s,sessions[i + 1 + H]) / A(s,F_m) - 1) >= x else 0
```

where `x=threshold_percent/100.0`; internal calculations use decimal `x`. Samples are excluded if the indexed endpoint is unavailable.

The realized monthly portfolio return is calculated from the initial fill `F_m` to the next monthly fill `F_(m+1)`, not from `D_m`. It includes:

- incoming holdings valued at `F_m`;
- liquidation and purchase costs at `F_m`;
- dividends and splits only to the extent represented by adjusted-close values; and
- unrealized holdings revalued at `F_(m+1)` before that month's rebalance.

The probability horizon `H` defaults to 21 trading sessions. Phase 0 must report whether this alignment with monthly fills is adequate; until opening prices, historical membership, and corporate-action semantics are upgraded, results are exploratory only.

## Initial environment, framework, and dependency contract

The experimental implementation is a new Python package and does not alter the legacy scripts or their requirements.

- Python: `>=3.11,<3.13`.
- PyTorch: `>=2.4,<2.7`.
- NumPy: `>=1.26,<2`.
- pandas: `>=2.1,<3`.
- PyTables and h5py are development dependencies required to read the existing HDF5.
- pandas-market-calendars: `>=4.4,<6`.
- pytest is the test runner.
- A project-local `pyproject.toml` will declare these dependencies and the `pytaaadl-rl` console script.
- The RL algorithm is custom REINFORCE because the action is a variable-length portfolio sampled from qualifying raw probabilities, with unfilled slots represented by cash. PyTorch is selected over TensorFlow/Keras because the plan uses explicit custom autograd and action-sampling logic, PyTorch is widely used for comparable custom RL implementations, and the Stable-Baselines3 family offers a natural future adapter. A general-purpose RL framework is not required initially.
- `uv` is the required Python environment/package manager. Root `pyproject.toml` is authoritative; implementation commits `uv.lock`; commands use `uv run`. Do not install RL dependencies into or infer them from the legacy environment.
- The default device is automatic: available MPS, then CUDA, otherwise CPU. The resolved device is recorded in the manifest; CPU can be explicitly selected. `deterministic=true` calls `torch.use_deterministic_algorithms(True)` and seeds Python, NumPy, and PyTorch. GPU runs are not used as deterministic fixture requirements.
- MLflow is not required for the first implementation. `manifest.json` is authoritative and `events.jsonl` is only an append-only event log; MLflow may be added later behind an adapter.

The implementation must not import, parse, or execute `PyTAAADL.params`, because that legacy file contains email, FTP, network, and credential-shaped settings unrelated to the RL workflow. Configuration for the experiment will be separate TOML plus command-line overrides.

## Training and evaluation splits

### Locked final holdout

The most recent two complete years are always excluded from training, parameter search, calibration, and model selection. The locked holdout may be evaluated only after the experiment configuration is frozen.

Let `Y2` be the latest year with at least one observation in every calendar month and an observation within five calendar days of both January 1 and December 31 when exchange closures are accounted for by a pinned `pandas_market_calendars` NYSE calendar. Let `Y1=Y2-1`; the locked holdout is exactly `[Y1-01-01, Y2-12-31]`. Both years must satisfy the completeness test or the audit fails. The development range ends before the earliest sample whose feature or label interval overlaps the holdout.

### Development-year leave-out

Each development run samples one additional eligible calendar year as a validation year. Training excludes:

- the sampled development year;
- an `H`-session embargo around its month-horizon labels;
- the locked final two years; and
- every sample with a label interval overlapping the held-out year or embargo.

For diagnostic comparison, a walk-forward expanding-window split will be added after the first leave-year-out baseline. A random-year split alone is not equivalent to deployment because it can train on future market regimes.

Represent every sample by:

```text
feature_interval = [sessions[decision_index - ((lookback_sessions - 1) + 252)], D_m]
label_interval = [F_m, sessions[fill_index + H]]
```

For held-out year `V`, purge a training sample if either interval intersects `[V-01-01, V-12-31]` plus `H` sessions before and after. The initial `leave-year-out` mode explicitly permits training samples after `V`; this is a model-selection experiment, not a deployment simulation. The same manifest must mark `split_mode=leave-year-out`. A separate strict `walk-forward` mode permits only training samples whose feature and label intervals end before the validation interval. A sample cannot appear in train, calibration, and validation simultaneously.

The calibration slice is the final 20% of decisions remaining in the strict chronological training partition. It is used only for diagnostic calibration; the raw sigmoid remains the selection probability. If the selected split cannot produce a nonempty calibration slice, run creation fails. The validation year is never used for calibration.

### Stock withholding

Each run randomly withholds a configurable fraction of symbols from training. The same symbols remain withheld throughout the run so rows from one stock do not leak through another split. Withheld and included symbols may all be used during the locked evaluation phase.

This tests cross-stock generalization. It does not replace time-based holdout and must not be used to leak index membership or future symbol knowledge. For a fold's training view, a withheld stock's feature, label, and reward contribution is fully absent. It may still participate in the validation or final evaluation universe.

### Many-run strategy

The historical market is a fixed exogenous path, so this is repeated policy search rather than AlphaGo-style self-play. Each run will record an immutable manifest and can vary:

- random seed;
- development validation year;
- withheld-stock fraction and identities;
- lookback window;
- prediction horizon;
- return threshold `x`;
- number of holdings `K`;
- architecture depth and width;
- learning rate, batch size, REINFORCE baseline, and probability-loss weight;
- transaction-cost and impact assumptions;
- calibration method; and
- number of random seeds.

The first search ranges will be centralized in configuration and intentionally conservative:

- lookback: 20, 40, 60, 120, 252 trading days;
- prediction horizon: 5, 21, 42 trading days;
- threshold `x`: -2, 0, 1, 2, 3, 5 percent;
- holdings `K`: 3, 5, 7, 10, 15, 20;
- withheld stocks: 10%, 20%, 30%; and
- seed count: at least 5 per retained configuration.

Random search will save every sampled configuration, not only successful runs. Performance comparisons must account for the number of trials.

## Data eligibility and missing-data behavior

For each symbol and decision date, eligibility requires:

1. the canonical symbol is present in the configured symbol list;
2. the symbol has a finite, positive adjusted close at the decision date;
3. the symbol has at least `(lookback_sessions - 1) + 252` prior valid sessions, with no unfilled boundary, because the fixed feature set has a 252-session window;
4. all configured model features are finite; and
5. no more than five trading sessions in the decision's calendar month exhibit a repeated-price daily return within `np.isclose(return, 0.0, atol=1e-12, rtol=0)`;
6. the symbol was not removed by the current run's training-withholding rule.

The local HDF5 can repeat an unchanged adjusted price for a stock outside the index, no longer traded, or missing data. A month with more than five repeated-price sessions is treated as unavailable, not a genuine zero-performance signal. Action eligibility is causal and uses only information available by the decision date. For historical training/evaluation, the completed month exclusion is then applied to labels and executable account state: repeat-excluded symbols are removed from the month's portfolio/reward, existing holdings are liquidated at an executable fill, and no false zero-return holding carries into the next decision. Any sampled training action containing a symbol that is retrospectively invalid does not contribute a policy-gradient update for that step. If no valid liquidation price exists, execution is `EXECUTION_DATA_UNAVAILABLE`; no false holding is counted.

Do not carry forward or backward an invalid quote in the RL pipeline. Interior missing observations cause the symbol to be ineligible for affected windows. A missing target endpoint excludes that sample. Zero, negative, or implausible infinite values are audit errors.

Raw adjusted closes must never be spliced across an omitted year or purge boundary. For a development run, construct a separate pseudo-price panel from permitted daily simple returns:

```text
single_return[t] = C_original[t] / C_original[t-1] - 1
pseudo[first permitted session] = 100.0
pseudo[t] = pseudo[t-1] * (1 + single_return[t])
```

`single_return[t]` is permitted only when `t-1` and `t` are consecutive sessions in the original HDF5 calendar and neither is in an omitted/purged interval. Partition permitted sessions into maximal contiguous segments. Initialize each symbol to `100.0` at each segment's first session, independently by segment. A return spanning a segment boundary is not computed. A development episode, account, fill, monthly interval, feature window, label interval, and reward terminates at the boundary; the next segment starts a fresh account. This prevents a price or account-value jump while retaining return information inside each segment. Development fills, mark-to-market, costs, portfolio returns, and account values use `P_dev`; the locked holdout uses complete `C`.

Pseudo prices do not manufacture feature history. Eligibility remains based on the original calendar and requires a contiguous actual-history window of `(lookback_sessions - 1) + 252` sessions outside omitted/purged intervals. A sample is invalid if either its feature interval or label interval intersects an omitted interval. After an omission, predictions resume only once that original-history warmup is complete. The pseudo panel records explicit session eligibility and does not infer it from its position in the compressed series.

Canonical symbols are uppercase ASCII with surrounding whitespace removed. Duplicate symbols after normalization are a configuration error. The symbol list defines the exploratory universe for the initial version. Because it is not point-in-time membership, the audit and every result manifest must label the run `CURRENT_SYMBOL_LIST_UNIVERSE` and state the survivorship limitation.

The external HDF5 and symbol list are inputs supplied by the user or operator, not repository artifacts. A config or CLI path may be relative or absolute. The program resolves paths once, verifies readability, computes SHA-256 hashes, and fails before training if either file is unavailable.

## Baselines

The RL policy must be compared with these baselines under identical universes, fills, costs, and split rules:

1. `lexicographic_top_k`: ascending canonical symbols;
2. `random_top_k`: seeded random candidates from all eligible symbols without a probability threshold;
3. `momentum_12_1`: up-to-`K` by positive 12-month return excluding the most recent month, otherwise cash;
4. `logistic_top_k`: same strict probability threshold, then top `min(K,qualifying_count)` from a fitted logistic regression;
5. an equal-weight eligible-universe portfolio marked `PROXY_ONLY_CURRENT_SYMBOL_UNIVERSE`; and
6. `no_trade`: all cash.

Baseline execution and reporting are software requirements. Outperformance is an economic observation, not a pass/fail condition. The environment must reject runs that cannot reproduce each applicable baseline account curve deterministically.

## Configuration and command contract

The implementation will ship an example `configs/rl-experiment.toml` and a parser that rejects unknown keys. The minimum schema is:

```toml
[data]
hdf5_path = "../pyTAAA_data/SP500/symbols/SP500_Symbols_.hdf5"
symbols_path = "../pyTAAA_data/SP500/symbols/SP500_Symbols.txt"
hdf5_key = "SP500_Symbols"

[strategy]
lookback_sessions = 252
horizon_sessions = 21
threshold_percent = 2.0
minimum_selection_probability = 0.5
number_stocks = 7
weighting = "equal"

[costs]
initial_account_value = 100000.0
commission_bps = 10.0
slippage_bps = 5.0
impact_bps = 0.0
fractional_shares = false

[training]
seed = 0
seeds = [0, 1, 2, 3, 4]
device = "cpu"
validation_year = 0
withheld_stock_fraction = 0.20
epochs = 100
batch_size = 16
learning_rate = 0.0003
probability_loss_weight = 1.0
l2_weight = 0.00001
discount_factor = 0.99
baseline_update_rate = 0.01
gradient_clip_norm = 5.0
deterministic = true
split_mode = "leave-year-out"

[artifacts]
root = "../pyTAAA_runs/rl-mode"
holdout_approved = false
```

Relative paths resolve from the TOML file's directory. Unknown keys are invalid. `validation_year=0` samples one deterministically from eligible development years using `seed`; a concrete year selects it explicitly. Random-search-created configs contain concrete sampled values. CLI override precedence is: built-in defaults, TOML, explicit `--set key=value`. The final resolved config is written to the run manifest.

Required commands:

```text
pytaaadl-rl audit --config configs/rl-experiment.toml
pytaaadl-rl backtest-baseline --config configs/rl-experiment.toml --baseline lexicographic_top_k|random_top_k|momentum_12_1|logistic_top_k|eligible_universe|no_trade
pytaaadl-rl train --config configs/rl-experiment.toml [--artifact-root <path>] [--resume <run-id>]
pytaaadl-rl evaluate --artifact-root <path> --run <run-id>
pytaaadl-rl recommend --artifact-root <path> --run <run-id> --as-of YYYY-MM-DD --portfolio <portfolio.json>
pytaaadl-rl sample-configs --base configs/rl-experiment.toml --count N --output <directory>
pytaaadl-rl report --artifact-root <path> --run <run-id>
```

`evaluate` defaults to the run's saved development validation and requires `--include-holdout` plus `holdout_approved=true` to access the locked holdout. `recommend --as-of` must exactly equal an HDF5 trading-session date and the current model must have been trained before that date. Commands emit JSON of `{status, command, run_id|null, data, error|null}` to stdout and a concise human summary to stderr. Exit codes are: `0` success, `2` invalid input/config, `3` missing or invalid data, `4` model/training failure, and `5` invalid/unexecutable portfolio accounting. Fewer than `K` candidates and `ALL_CASH` are successful outcomes. A failed run directory retains a manifest with `software_status=failed` and an error string.

Recommendation output depends on live account state, so the model is not called with a synthetic cash-only context. `portfolio.json` has the schema `{"cash": <number>, "shares": {"SYMBOL": <nonnegative integer>}, "prior_turnover": <nonnegative number>}`; unknown symbols and fractional/negative shares are errors. The command computes the as-of account value using adjusted closes and supplies cash fraction, eligible fraction, and prior turnover consistently with evaluation/training.

## Typed module contracts

The new package must use dataclasses and explicit type annotations for these public boundaries:

- `MarketPanel`: sorted `dates`, sorted canonical `symbols`, adjusted-close matrix, source path, and data hash; includes `validate()`.
- `MonthlyDecision`: `decision_date`, `fill_date`, eligible symbols, and feature tensor.
- `ProbabilityPrediction`: mapping from symbol to finite float probability and a model/run version.
- `Selection`: ordered symbols, `selected_count`, probabilities, conceptual slot weights, `cash_slots`, `cash_weight`, desired integer shares, dates, and status.
- `PortfolioState`: cash, integer share counts and pending integer order quantities, account value, and cumulative turnover/costs.
- `StepResult`: account values, per-symbol fills, costs, reward, status, and audit fields.
- `SplitDefinition`: train/calibration/validation boundaries, locked holdout, withheld symbols, and purge/embargo rules.
- `RunManifest`: resolved config, canonical source revision, dependency versions, all seeds, input hashes, schema version, split definition, software status, economic assessment, and metrics.

Functions that cross these boundaries must not return loose dictionaries. A backtester accepts a selection function and `MarketPanel`, then returns deterministic `StepResult` records. A recommendation command never triggers training, model updates, quote downloads, or writes to the input data.

## Artifacts, concurrency, and resume

Under the configured artifact root, each run directory is:

```text
<run-id>/
  manifest.json
  events.jsonl
  config.toml
  checkpoints/
  metrics/
  report.json
```

`run-id` is the first 16 hexadecimal characters of SHA-256 over canonical JSON containing the schema version, resolved config, all input hashes, git commit, and source-tree hash. The source-tree hash covers tracked-file changes and untracked Python/TOML files under package/test/config paths, hashed in sorted relative-path order. It permits autonomous runs from an uncommitted implementation while uniquely identifying the code that ran; the manifest additionally stores the git dirty flag. Dirty runs are not valid candidates for locked-holdout evaluation. A duplicate run ID is an error unless `train --resume <run-id>` is passed. Directory creation is exclusive to prevent concurrent writers; a lock file records process ID and creation time and is removed on normal exit. Stale-lock recovery requires the explicit `--recover-lock` flag. Writes use a same-directory temporary file followed by an atomic rename.

`manifest.json` is authoritative; `events.jsonl` is append-only diagnostic data. The manifest contains only paths, hashes, config, metrics, and environment metadata and rejects credential-like keys. Checkpoints are named `epoch-<NNNNN>.pt` and include model, optimizer, scheduler/baseline state, PyTorch RNG state, Python RNG state, NumPy RNG state, epoch, and config hash. HDF5 files, raw prices, large logs, caches, and checkpoints are not committed. `software_status` values are `created`, `running`, `completed`, or `failed`; `economic_assessment` is separately `not_assessed`, `inconclusive`, or `human_review_required`.

`--resume` is valid only for a `running` run with a compatible checkpoint and manifest hash. Corrupt or incompatible checkpoints cause exit code 4 and `software_status=failed`; they are never ignored. Failed runs require a new run ID unless the failure is before the first checkpoint, in which case explicit `--recover-failed` deletes only the failed run's artifacts.

## Account, fills, and transaction-cost equations

The simulation starts with `initial_account_value` in cash. Fractional shares are forbidden; config validation requires `fractional_shares=false`.

Development-run fill and account values are calculated from `P_dev`. Fixed annual holdout evaluation uses `C`. Conversion is side-effect-free and logged with segment boundaries, excluded return boundaries, per-segment resets, and per-symbol permitted session counts.

At fill `F_m`:

1. Value every current holding at the active price `A(s,F_m)`.
2. Let `V_pre` be current cash plus those position values before trades.
3. Assign every selected symbol the conceptual slot budget `V_pre/K`; each of `K-N` empty slots remains cash.
4. Initially set selected target shares to `floor((V_pre/K)/A(s,F_m))`. Set every unselected symbol's target to zero. A selected symbol receiving zero shares leaves that slot in cash.
5. Define desired notional `D_s=target_shares(s)*A(s,F_m)`.
6. Define integer-share gross traded notional `T=sum_s abs(target_shares(s)-current_shares(s))*A(s,F_m)`.
7. Define cost `G=T*(commission_bps+slippage_bps+impact_bps)/10000`.
8. Compute residual cash `R=V_pre-sum(D_s)-G`. If negative, reduce target purchases by one whole share at a time, choosing the selected symbol with the largest notional shortfall below its slot budget and breaking ties by descending canonical symbol; recalculate after each reduction.
9. Execute all sells and buys atomically and retain nonnegative residual cash. If all target shares reduce to zero, produce successful `ALL_CASH`. Exit code 5 is reserved for invalid accounting such as negative account value, a non-finite active price, an unaffordable forced sale, or failure to conserve cash/shares.

The model applies costs to the full sell and buy notional on both sides of a rebalance. Slippage and impact are deterministic percentages, not stochastic fills. Turnover is `T/V_pre`. `account_value_after` is the post-cost cash plus positions immediately after fills. Reward for the month is `log(V_next_pre / account_value_after)`, where `V_next_pre` is valued immediately before the next monthly rebalance. Between fill dates, account values are marked to market daily for reporting but are not used as additional RL decisions.

If an existing holding lacks a valid price at a required fill/report date, fail the run with `INVALID_HOLDING_PRICE`; do not forward-fill.

## Proposed implementation layout

Create the package in Phase 0; objective phase exit tests replace informal approval:

- `pytaaadl_rl/data.py`: HDF5 and symbol-list adapter, audit, dated panel contract.
- `pytaaadl_rl/features.py`: point-in-time feature generation and fold-specific normalization.
- `pytaaadl_rl/environment.py`: monthly account simulator, fills, costs, constraints, and reward.
- `pytaaadl_rl/policy.py`: shared stock encoder, raw probability head, and custom REINFORCE policy.
- `pytaaadl_rl/training.py`: deterministic seed setup, splits, checkpoints, and training loop.
- `pytaaadl_rl/evaluation.py`: account metrics, calibration, baselines, confidence intervals, and reports.
- `pytaaadl_rl/experiments.py`: random parameter manifests and resumable batch execution.
- `scripts/`: small data-audit, train, evaluate, and recommendation entry points.
- `tests/`: focused unit and integration tests.
- `experiments/` (gitignored contents with checked-in configuration templates): run manifests and summaries only.

PyTorch is used for the encoder, optimizer, and REINFORCE implementation. The environment, selector, and backtester remain framework-independent. The first implementation does not depend on TensorFlow, TF-Agents, Stable-Baselines3, or Gymnasium.

## Phased delivery

### Phase 0: data and leakage audit

- Read the external HDF5 and symbol list without mutation.
- Document the exact schema and date coverage.
- Add missing-data, adjusted-price, leakage, and split-boundary tests.
- Add the future-price canary and a shuffled-return null test.

Exit criterion: a deterministic, versioned panel can be reconstructed and audited.

### Phase 1: deterministic backtester and baselines

- Implement monthly decisions, conservative fills, turnover, and costs.
- Implement equal-weight, momentum, random, and no-trade baselines.
- Produce account value, return, volatility, drawdown, turnover, and exposure metrics.

Exit criterion: every baseline is reproducible across repeated runs and independently checkable for a short fixture.

### Phase 2: supervised probability model

- Build monthly feature and threshold-label pipelines.
- Train the raw probability head with leave-year-out and withheld-stock validation; evaluate calibration without changing ranking probabilities.
- Establish ranking and calibration baselines.

Exit criterion: out-of-sample diagnostics are documented and the model adds no look-ahead.

### Phase 3: RL environment and direct policy baseline

- Add sampled training actions, deterministic threshold-filtered up-to-`K` evaluation, net-log-return reward, and account state.
- Implement the specified custom REINFORCE model.
- Run at least five seeds per candidate and report interquartile-mean performance.

Exit criterion: RL results are reproducible and evaluated against the supervised model under the same costs.

### Phase 4: experiment search and robustness

- Add random sampled manifests and resumable parallel runs.
- Sweep costs, lookbacks, thresholds, holdings, years, and withheld stocks.
- Report trial count and adjust selection claims for multiple testing.
- Test regime subperiods and concentrated-name failures.

Exit criterion: results for a frozen candidate set are reproducible across costs, seeds, subperiods, and randomized controls; superiority is not required for software completion.

### Phase 5: locked final evaluation

- Freeze code, data hash, baseline choice, hyperparameters, and checkpoints.
- Evaluate the final candidates once on the most recent two years.
- Generate a report, including negative or inconclusive findings.

Exit criterion: a repeatable result is available without retuning on the final holdout.

## Verification and acceptance matrix

The implementation is not complete until `uv lock --check && uv run pytest -q` passes from the repository root.

Required tests:

| Area | Required assertions |
| --- | --- |
| HDF5 adapter | Correct dates, symbols, transposed shape, key, hash, and read-only behavior; missing file and unknown key fail explicitly |
| Eligibility | Zero qualifying names produces successful `ALL_CASH`; invalid/non-finite prices do not enter features |
| Selection | Strict `>` qualification selects zero through `K` stocks; unfilled slots remain cash; symbol-order ties are deterministic |
| Monthly calendar | First trading session and next-session fill are correct across weekends, holidays, and month boundaries |
| Labels | `sessions[i+1+H]` is the exact endpoint; incomplete horizons are excluded; a deliberately leaked future feature raises `LOOKAHEAD_FEATURE` in the passing test |
| Plackett-Luce | For three symbols with probabilities 0.1, 0.2, and 0.7, the ordered `(3,2)` probability is checked to `1e-12`; fixed RNG seed reproduces the sampled order |
| Splits | A sample has only one role; held-out-year labels and `H`-session embargo are excluded; last two complete years never appear in training/calibration |
| Stock withholding | Withheld symbols do not contribute features, labels, or rewards to training; deterministic seed reproduces the same identities |
| Costs | A closed-form two-symbol account test reproduces buys, sales, commission, slippage, impact, and net return exactly |
| Whole shares | All target quantities are nonnegative integers; a stock above the slot budget receives zero shares and leaves cash |
| Cash accounting | A fixture verifies integer share counts, costs, gross traded notional, residual cash, and all-cash liquidation |
| Environment | The same selection stream and config reproduce identical account values and rewards |
| RL training | Fixed seed produces identical sampled portfolios and checkpoint hashes on CPU; all gradients are finite. On a four-symbol fixture where only two symbols have positive labels and exceed the selection threshold, mean BCE is below `0.20` and the two positive symbols occupy the selected up-to-`K` set after at most 100 epochs, with exact fixture assertions checked to `1e-12` |
| Baselines | Equal-weight, random, momentum, no-trade, and supervised fixtures have hand-checkable expected outputs |
| Artifacts | Duplicate run IDs reject recreation; atomic updates, resume compatibility, redaction, and `failed` status are tested |
| CLI | Help and invalid-config, missing-data, and invalid-accounting exit codes are tested; valid all-cash is asserted as exit 0 |
| Gap boundaries | A fixture with an omitted year verifies no price return, fill, feature, label, or reward crosses the boundary; pseudo prices reset to 100 and account state resets independently in the next segment |
| End-to-end | A small synthetic daily panel completes audit, train smoke test, evaluation, report, and recommendation without network access |

The synthetic fixture and its expected values must be checked into the repository. The fixture must include at least two months, four symbols, prices yielding hand-computable returns/costs, one month boundary on a weekend, a holiday gap, tied probabilities, missing data, and a symbol with no fill. No test may depend on the external 348 MB S&P 500 file. An optional integration test may use the local HDF5 when explicitly enabled.

Software phase gates are:

1. Phase 0 passes when the audit and leakage/split tests pass.
2. Phase 1 passes when baselines and a hand-checked cost fixture are reproducible.
3. Phase 2 passes when model/probability tests pass and the four-symbol BCE/up-to-`K` fixture succeeds.
4. Phase 3 passes when the CPU deterministic REINFORCE fixture meets the exact criteria in the test matrix.
5. Phase 4 passes when run manifests, repeated seeds, cost stress tests, and resume behavior are complete.
6. Phase 5 may begin only with an explicit frozen candidate and a new human-approved holdout-evaluation decision.

Economic claims have a separate research gate. A completed implementation does not imply profitability, statistical significance, or suitability for trading. The frozen holdout report uses `software_status=completed|failed` plus `economic_assessment=not_assessed|inconclusive|human_review_required`; no minimum return or Sharpe target is invented in this implementation plan.

## Reproducibility and reporting

Every run manifest will record:

- git commit and dirty-state flag;
- Python, PyTorch, pandas, and other dependency versions;
- HDF5 and symbol-file SHA-256 hashes;
- full configuration and sampled-parameter ranges;
- training/validation/final-holdout date boundaries;
- withheld years and stock identities;
- random seeds and deterministic-op settings;
- transaction-cost, slippage, and fill model;
- checkpoint paths, training duration, and metrics; and
- a generated report that labels invalid or incomplete runs.

Reports should show:

- terminal account value and cumulative return;
- annualized return and volatility;
- maximum drawdown;
- Sharpe and Sortino ratios;
- monthly return distribution;
- turnover, concentration, and average holdings;
- cost impact;
- bootstrap confidence intervals; and
- multiple-seed interquartile mean and dispersion.

No run should be silently retried, omitted, or reported from a best seed only.

## Risks and safeguards

- **Look-ahead leakage:** use as-of feature construction, explicit purge/embargo, and canary tests.
- **Survivorship and membership bias:** label current-universe limitations and acquire point-in-time membership before deployment claims.
- **Backtest overfitting:** lock the final two years and record every random-search trial.
- **Seed sensitivity:** require multiple seeds and aggregate distributions.
- **Unrealistic costs:** model costs inside the environment and report several cost levels.
- **Sparse monthly decisions:** use per-step net log returns and start with a simple policy.
- **Nonstationarity:** add walk-forward tests and regime subperiods.
- **Reward hacking:** enforce exposure/turnover constraints and inspect holdings.
- **Calibration drift:** calibrate out of sample and monitor reliability.
- **Large artifacts:** keep HDF5, checkpoints, images, and logs outside git; store summaries and manifests.

## Research reviewed

### Scholarly references

| Reference | Relevance | PDF | Paper page |
| --- | --- | --- | --- |
| Jiang, Xu, and Liang, "A Deep Reinforcement Learning Framework for the Financial Portfolio Management Problem" (2017) | Portfolio-vector memory, direct portfolio optimization, and explicit transaction costs | <https://arxiv.org/pdf/1706.10059> | <https://arxiv.org/abs/1706.10059> |
| Henderson et al., "Deep Reinforcement Learning that Matters" (2018) | Reproducibility, seed sensitivity, and statistically sound reporting | <https://arxiv.org/pdf/1709.06560> | <https://arxiv.org/abs/1709.06560> |
| Bailey et al., "The Probability of Backtest Overfitting" | Multiple-testing risk and backtest selection bias; the download endpoint may require browser access or an SSRN session | <https://papers.ssrn.com/sol3/Delivery.cfm/SSRN_ID2326253_code1507716.pdf?abstractid=2326253> | <https://ssrn.com/abstract=2326253> |
| Gu, Kelly, and Xiu, "Empirical Asset Pricing via Machine Learning" | Monthly out-of-sample panel design and non-linear cross-sectional return prediction | <https://www.nber.org/papers/w25398.pdf> | <https://doi.org/10.3386/w25398> |
| Schulman et al., "Proximal Policy Optimization Algorithms" | A practical policy-gradient training algorithm for the first RL agent | <https://arxiv.org/pdf/1707.06347> | <https://arxiv.org/abs/1707.06347> |
| Levine et al., "Offline Reinforcement Learning: Tutorial, Review, and Perspectives" | Risks of offline-policy extrapolation and distribution shift on a fixed historical path | <https://arxiv.org/pdf/2005.01643> | <https://arxiv.org/abs/2005.01643> |
| Agarwal et al., "Deep Reinforcement Learning at the Edge of the Statistical Precipice" | Multi-seed evaluation, uncertainty intervals, and interquartile-mean reporting | <https://arxiv.org/pdf/2108.13264> | <https://arxiv.org/abs/2108.13264> |
| Guo et al., "On Calibration of Modern Neural Networks" | Probability-calibration diagnostics for the stock-gain prediction head | <https://arxiv.org/pdf/1706.04599> | <https://arxiv.org/abs/1706.04599> |

### Reference repositories

| Repository | Intended use |
| --- | --- |
| [FinRL](https://github.com/AI4Finance-Foundation/FinRL) | Finance-specific RL environments and experiments; demonstrations must be independently validated |
| [PGPortfolio](https://github.com/ZhengyaoJiang/PGPortfolio) | Reference implementation for Jiang et al.; useful for portfolio-memory and action ideas, but legacy TensorFlow-era code |
| [TF-Agents](https://github.com/tensorflow/agents) | TensorFlow-native RL algorithms, replay, and environment patterns |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) | Mature PPO and other PyTorch reference implementations |
| [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) | Standard RL environment API |
| [skfolio](https://github.com/skfolio/skfolio) | Portfolio optimization, constraints, and walk-forward evaluation patterns |
| [Zipline Reloaded](https://github.com/stefan-jansen/zipline-reloaded) | Event-driven backtesting with fill, commission, and slippage concepts |
| [MLflow](https://github.com/mlflow/mlflow) | Experiment manifests, parameters, metrics, and artifact tracking |
| [PyTorch](https://github.com/pytorch/pytorch) | Selected framework for explicit autograd, custom REINFORCE, deterministic CPU tests, and checkpointing |

Reference frameworks will be evaluated for environment, reproducibility, and backtesting patterns. Their published demonstrations will not be accepted as validation of this strategy.

## Defaults resolved before implementation

The following decisions are normative for the initial implementation:

1. Decision information is available after the first trading day's adjusted close; execution occurs at the next trading day's adjusted close.
2. The supplied text symbol list defines a current-universe exploratory run; this is labeled as survivorship-limited until dated membership is available.
3. The primary cost model is 10 basis points commission plus 5 basis points slippage per changed portfolio value, with 0 basis points impact. Stress runs additionally cover 25 and 50 basis points total costs.
4. Initial weighting reserves `V_pre/K` per conceptual slot; probabilities must be strictly above `0.5`; unfilled slots remain cash; shares are whole integers; turnover is measured but not capped.
5. The initial RL implementation is PyTorch custom REINFORCE with a shared stock encoder and auxiliary BCE probability training.
6. Large artifacts default to `../pyTAAA_runs/rl-mode`, configurable in TOML or CLI.
7. Entering the locked final holdout requires explicit human approval after Phase 4; software correctness does not require an economic-performance threshold.

Any later change to these defaults requires a plan revision before it is implemented.
