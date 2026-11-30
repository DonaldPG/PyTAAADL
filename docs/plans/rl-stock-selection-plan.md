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
4. Generate a probability and policy score for every eligible symbol.
5. Select `K` symbols and target portfolio weights subject to risk constraints.
6. Apply the target at the next available fill under the configured fill model.
7. Mark the account to market through the next monthly decision.

Feature construction, target labels, and backtest execution will be tested for off-by-one errors. The implementation will include a leaked-future-feature canary that is expected to fail the data-integrity test.

## Model formulation

### State

The policy state at each monthly decision will contain:

- per-stock time-series features over a sampled lookback window;
- cross-sectional features normalized using only training-fold information;
- current portfolio weights after market drift;
- cash, turnover, and account-risk context;
- a symbol eligibility mask; and
- sampled experiment parameters required to condition the policy.

A shared stock encoder will score each stock independently, making the policy permutation-aware and avoiding a fixed 500-output network tied to symbol order.

### Probability head

The supervised auxiliary target is:

`P(next-horizon return >= x%)`

where `x` and the horizon are stored in every experiment manifest. The default comparison horizon will be the next 21 trading days, with the first experiment searching neighboring monthly horizons.

The probability output must be calibrated on a separate calibration slice and evaluated with:

- Brier score;
- expected calibration error;
- reliability plots;
- precision at the selected threshold; and
- cross-sectional ranking metrics.

### Portfolio action

The action head will produce one score per eligible stock. Scores become weights through a constrained projection:

- long-only;
- exactly `K` held stocks in the initial version;
- equal-weight or capped-softmax weighting;
- configurable per-name concentration cap;
- optional minimum retained weight and turnover cap; and
- cash and transaction costs included in the account state.

Probability calibration is useful for ranking and diagnostics, but it must not be confused with expected account return. Both the selection probability and the RL policy objective will be trained and evaluated.

### Reward

The primary per-step reward will be net log portfolio return:

`log(account_value_after / account_value_before)`

after commissions, modeled slippage, and impact. Summed log returns preserve the objective of terminal account value while reducing the credit-assignment difficulty of a single terminal reward.

Only after the baseline is stable may the experiment add:

- differential Sharpe ratio;
- downside or drawdown penalty; or
- turnover regularization.

Any reward-shaping term must be documented in the manifest and tested for policy distortion. Terminal value, return, drawdown, and risk-adjusted metrics will still be reported separately.

## Training and evaluation splits

### Locked final holdout

The most recent two complete years are always excluded from training, parameter search, calibration, and model selection. The locked holdout may be evaluated only after the experiment configuration is frozen.

### Development-year leave-out

Each development run samples one additional eligible calendar year as a validation year. Training excludes:

- the sampled development year;
- an embargo around its month-horizon labels;
- the locked final two years; and
- optionally, adjacent purge periods needed for overlapping features or labels.

For diagnostic comparison, a walk-forward expanding-window split will be added after the first leave-year-out baseline. A random-year split alone is not equivalent to deployment because it can train on future market regimes.

### Stock withholding

Each run randomly withholds a configurable fraction of symbols from training. The same symbols remain withheld throughout the run so rows from one stock do not leak through another split. Withheld and included symbols may all be used during the locked evaluation phase.

This tests cross-stock generalization. It does not replace time-based holdout and must not be used to leak index membership or future symbol knowledge.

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
- learning rate, batch size, and PPO or policy-gradient settings;
- transaction-cost and impact assumptions;
- calibration method; and
- portfolio concentration and turnover constraints.

The first search ranges will be centralized in configuration and intentionally conservative:

- lookback: 20, 40, 60, 120, 252 trading days;
- prediction horizon: 5, 21, 42 trading days;
- threshold `x`: -2, 0, 1, 2, 3, 5 percent;
- holdings `K`: 3, 5, 7, 10, 15, 20;
- withheld stocks: 10%, 20%, 30%; and
- seed count: at least 5 per retained configuration.

Random search will save every sampled configuration, not only successful runs. Performance comparisons must account for the number of trials.

## Baselines

The RL policy must first match or exceed these baselines under identical universes, fills, costs, and split rules:

1. equal-weight eligible-universe portfolio;
2. random top-`K` selection;
3. 12-1 momentum top-`K`;
4. equal-weight top-`K` from a supervised return classifier;
5. an equal-cap weighted S&P proxy to the extent the available data permits; and
6. a no-trade policy.

The environment must reject runs that cannot reproduce the baseline account curve deterministically.

## Proposed implementation layout

Create a package only after the data adapter and tests are approved:

- `pytaaadl_rl/data.py`: HDF5 and symbol-list adapter, audit, dated panel contract.
- `pytaaadl_rl/features.py`: point-in-time feature generation and fold-specific normalization.
- `pytaaadl_rl/environment.py`: monthly account simulator, fills, costs, constraints, and reward.
- `pytaaadl_rl/policy.py`: shared stock encoder, probability head, and RL policy.
- `pytaaadl_rl/training.py`: deterministic seed setup, splits, checkpoints, and training loop.
- `pytaaadl_rl/evaluation.py`: account metrics, calibration, baselines, confidence intervals, and reports.
- `pytaaadl_rl/experiments.py`: random parameter manifests and resumable batch execution.
- `scripts/`: small data-audit, train, evaluate, and recommendation entry points.
- `tests/`: focused unit and integration tests.
- `experiments/` (gitignored contents with checked-in configuration templates): run manifests and summaries only.

TensorFlow/Keras may be retained for neural-network implementation, but the environment and backtester should remain framework-independent. TensorFlow Agents or Stable-Baselines3 should be evaluated before building a custom optimizer. Avoid adding a framework until a baseline environment is executable and tested.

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
- Train a calibrated probability head with leave-year-out and withheld-stock validation.
- Establish ranking and calibration baselines.

Exit criterion: out-of-sample diagnostics are documented and the model adds no look-ahead.

### Phase 3: RL environment and direct policy baseline

- Add portfolio actions, net-log-return reward, account state, and hard constraints.
- Start with a simple direct policy-gradient model before PPO.
- Run at least five seeds per candidate and report interquartile-mean performance.

Exit criterion: RL results are reproducible and evaluated against the supervised model under the same costs.

### Phase 4: experiment search and robustness

- Add random sampled manifests and resumable parallel runs.
- Sweep costs, lookbacks, thresholds, holdings, years, and withheld stocks.
- Report trial count and adjust selection claims for multiple testing.
- Test regime subperiods and concentrated-name failures.

Exit criterion: a frozen candidate set survives costs, seeds, subperiods, and randomized controls.

### Phase 5: locked final evaluation

- Freeze code, data hash, baseline choice, hyperparameters, and checkpoints.
- Evaluate the final candidates once on the most recent two years.
- Generate a report, including negative or inconclusive findings.

Exit criterion: a repeatable result is available without retuning on the final holdout.

## Reproducibility and reporting

Every run manifest will record:

- git commit and dirty-state flag;
- Python, TensorFlow/Keras, pandas, and other dependency versions;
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

Reference frameworks will be evaluated for environment, reproducibility, and backtesting patterns. Their published demonstrations will not be accepted as validation of this strategy.

## Decisions required before implementation

The plan makes conservative defaults, while the first implementation ticket should confirm:

1. whether the HDF5 adjusted-close values are available from the first trading day after month start or require separate opening prices;
2. whether current HDF5 columns represent all historical symbols or only the current symbol list;
3. the commission, slippage, and impact assumptions to use as the primary and stress-test cases;
4. the initial RL framework after a focused dependency comparison;
5. the exact location for large run artifacts outside the repository; and
6. the minimum acceptable result and reporting threshold for moving from exploration to locked-holdout evaluation.
