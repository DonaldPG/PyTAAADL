# Current RL architecture

This document is the compact implementation reference for the active
PyTAAADL reinforcement-learning pipeline. Keep it synchronized with
implemented behavior; place historical reasoning and unimplemented proposals in
`docs/plans/`.

## Architecture and training

- `StockSelectionPolicy` independently scores eligible stocks with a shared
  nine-channel temporal CNN, a three-value global account context, and a raw
  logit head. Training exposes sigmoid probabilities as well.
- Training combines masked threshold-crossing BCE, optional RankNet pairwise
  ordering, cost-aware REINFORCE, and L2 regularization. Plackett-Luce sampling
  explores stocks without replacement.
- On MPS, pairwise ranking loss runs on the CPU and transfers gradients back
  to the model to preserve deterministic training. This transfer can affect
  training speed; PyTorch does not guarantee identical results across versions.
- The deterministic inference path uses clipped raw logits as the configured
  selection score and ranks qualifying stocks by the unclipped logits. Equal
  logits use symbol order.
- The optional `exposure_mode = "learned"` scenario adds a global-context
  categorical head for 0 through `number_stocks` active slots. Its stochastic
  joint action and deterministic decoder give all-cash and partial-cash
  exposure the same action support. The default remains `"fixed"` and
  preserves the legacy stock-only model state and checkpoint shape.
- Learned-exposure scenario artifacts add `epoch-metrics.csv`,
  `decision-metrics.csv`, fixed bull/neutral/bear regime metrics, and
  exposure-aware full-history overlays under the external run directory.
  Epoch CSVs additionally include traded and equal-weight benchmark Sharpe and
  Sortino ratios for 2007-2008, 2015, and 2021-2022.
- Training is multi-seed and saves every epoch. The best calibration checkpoint
  is the default inference checkpoint; a separate best development checkpoint
  is retained for comparison.
- Walk-forward split mode is the default. Leave-year-out is a non-temporal
  robustness diagnostic, not a deployment-like evaluation.

### Model and learning flow

```mermaid
flowchart LR
    classDef input fill:#EEF3F8,stroke:#5B7083,color:#17212B
    classDef train fill:#FFF4CC,stroke:#C69D10,color:#17212B
    classDef model fill:#E9F3FF,stroke:#3977A8,color:#17212B
    classDef reward fill:#F7E6D8,stroke:#A85A22,color:#17212B
    classDef inference fill:#E8F5EA,stroke:#438A4D,color:#17212B

    PRICE["Adjusted-close history<br/>known through decision date"]:::input
    FEATURES["Per-stock features<br/>(symbols, lookback, 9)"]:::input
    CONTEXT["Global account context<br/>cash fraction<br/>eligible-universe fraction<br/>prior turnover"]:::input
    PRICE --> FEATURES

    CNN1["Causal/same Conv1d<br/>9 -> 32, kernel 5<br/>convolution_mode"]:::model
    CNN2["Conv1d + ReLU<br/>32 -> 16, kernel 3"]:::model
    POOL["Global average pooling"]:::model
    STOCK["Stock projection<br/>16 -> 16"]:::model
    GLOBAL["Global projection<br/>3 -> 4"]:::model
    HEAD["Concatenate 16 + 4<br/>linear logit head"]:::model
    FEATURES --> CNN1 --> CNN2 --> POOL --> STOCK --> HEAD
    CONTEXT --> GLOBAL --> HEAD

    PROB["Sigmoid probability"]:::model
    LOGIT["Raw logit<br/>ranking score"]:::model
    HEAD --> LOGIT
    LOGIT --> PROB

    EXPOSURE["Optional exposure head<br/>K + 1 categorical logits"]:::model
    EXPOSURE_PROB["Exposure 0/K through K/K"]:::model
    GLOBAL --> EXPOSURE --> EXPOSURE_PROB

    BCE["Masked BCE label<br/>future gain >= threshold_percent<br/>weight: probability_loss_weight"]:::train
    RANK["Optional RankNet label<br/>higher horizon gain is winner<br/>weight: relative_score_weight"]:::train
    PROB --> BCE
    LOGIT --> RANK

    SAMPLE["Plackett-Luce sample without replacement<br/>training cutoff = 0"]:::train
    JOINT["Joint learned action<br/>exposure level + conditional stocks"]:::train
    PROB --> SAMPLE
    PROB --> JOINT
    EXPOSURE_PROB --> JOINT
    ACCOUNT["Whole-share rebalance<br/>cash + costs + next monthly fill"]:::reward
    MONTHLY["Monthly log reward<br/>log(next pre-trade / post-trade)"]:::reward
    EPISODE["Episode shaping<br/>discounted return-to-go<br/>Sharpe or Sortino bonus<br/>EMA baseline"]:::reward
    SAMPLE --> ACCOUNT --> MONTHLY --> EPISODE
    JOINT --> ACCOUNT

    LOSS["REINFORCE + BCE + RankNet + L2<br/>gradient clip; Adam optimizer"]:::train
    BCE --> LOSS
    RANK --> LOSS
    EPISODE --> LOSS

    SCORE["Clipped raw logit selection score<br/>strict minimum_selection_probability"]:::inference
    EXPOSE_DECODE["Learned decoder<br/>argmax 0 through K"]:::inference
    SELECT["Rank qualifying stocks or decoded exposure<br/>then top stocks or cash"]:::inference
    EXECUTE["Next-adjusted-close execution<br/>integer shares; cash remainder"]:::inference
    LOGIT --> SCORE --> SELECT --> EXECUTE
    EXPOSURE_PROB --> EXPOSE_DECODE --> SELECT
```

The future threshold labels and realized gains are training targets only. They
are not model inputs during inference or recommendation.

### Example split and seed configuration

The following example uses the selected reproduction configuration:
`train_start_year = 2007`, `train_end_year = 2013`,
`val_start_year = 2020`, `val_end_year = 2023`,
`seed = 23`, `seeds = [23]`, `epochs = 36`,
`withheld_stock_fraction = 0.20`, `lookback_sessions = 252`,
`horizon_sessions = 21`, `minimum_selection_probability = 0.0002`,
`number_stocks = 11`, `relative_score_weight = 0.7`,
`risk_metric = "sortino"`, `risk_adjusted_objective_weight = 1.0`,
`adaptive_threshold_enabled = true`, and `split_mode = "walk-forward"`.
Locked years are resolved from the loaded panel rather than configured by a TOML
field; the current panel's final two complete years are treated as holdout.

The selected seed determines model initialization, Python/NumPy/PyTorch random
state, Plackett-Luce action sampling, and the deterministic withheld-symbol
assignment. Each seed owns one withheld set for all its epochs. Other seeds in
`training.seeds` may receive different sampled identities; sets can overlap
because each seed samples independently from the same loaded universe.

When `training.fixed_withheld_symbols_path` is configured, the file's nonblank,
non-comment lines are treated as fixed withheld symbols. The seed samples only
the remaining identities needed to reach the configured
`withheld_stock_fraction`. For example, a 503-symbol universe and a 20% target
produce 101 withheld symbols: 31 fixed symbols plus 70 seeded symbols. The full
panel remains available to backtesting; fixed withholding affects training only.
Full-history CSV rows use `w_<seed>` in the `seed` column for these runs, while
checkpoint and manifest seed identities remain numeric.

### Two-seed stock-by-year training matrix

The chart shows a 10-stock example across 22 elapsed years, from 2005 through
2027. Inclusive calendar-year labeling produces 23 columns. Each annual column
represents the daily adjusted-close history available for that stock. For
selected rows, 2006 is the darker yellow `lookback_sessions = 252` warm-up and
2007-2013 is the light-yellow training window. With `validation_lookback_policy
= "overlap"`, 2019 is the darker blue 252-session validation lookback and
2020-2023 is the light-blue validation window. Narrow dark tails immediately
after the training and validation windows mark `horizon_sessions = 21`: the
future sessions needed after the final target decision to form its label and
outcome. They begin at the 2013-to-2014 and 2023-to-2024 boundaries. Because the
chart uses annual columns, the tails are conceptual markers rather than exact
session boundaries. Holdout and report policy must still be applied separately.
Because this illustrative panel runs through 2027, the final two complete
years, 2026-2027, are shown as the gray locked holdout. Production code derives
these years from the loaded panel rather than hardcoding them. The holdout
band spans every stock row; withholding excludes a stock only from that seed's
training, not from the panel's locked holdout definition.

![Two-seed stock-by-year training matrix](./rl-training-data-grid.svg)

The matrix uses two independently sampled seed examples. The visible list is
only an explanatory 10-symbol universe, while production withholding is
performed over every symbol in the loaded universe:

```toml
[training]
seed = 23                        # primary seed for this illustrative run
seeds = [23, 42]                 # illustrative two-seed comparison
withheld_stock_fraction = 0.20   # 2 of 10 in this simplified matrix
train_start_year = 2007
train_end_year = 2013
val_start_year = 2020
val_end_year = 2023
validation_lookback_policy = "overlap"
lookback_sessions = 252
horizon_sessions = 21
split_mode = "walk-forward"
```

`lookback_sessions` controls the prior 252-session history represented by each
warm-up band. The single-year shading is an illustrative annual summary; the
actual split builder and plot masks determine exact session-level boundaries.
Stock identities shown as withheld are examples, not recorded seed-23
membership. Actual withheld identities are the deterministic
`random.Random(seed).sample(...)` result for the loaded symbol universe and
are recorded in checkpoint and per-seed metrics.

Relevant TOML controls for these diagrams:

| TOML control | Role in the diagram |
| --- | --- |
| `seed`, `seeds` | model/RNG identity, Plackett-Luce order, and per-seed withheld symbols |
| `epochs` | number of complete training passes and epoch checkpoints per seed |
| `train_start_year`, `train_end_year` | yellow training-target window |
| `val_start_year`, `val_end_year` | blue development-validation window |
| `lookback_sessions` | required per-stock decision history and validation context size |
| `horizon_sessions` | darker tail after each target period: label/outcome endpoint and purge |
| `validation_lookback_policy` | `overlap` historical context or `disjoint` validation-only context |
| `withheld_stock_fraction` | fraction of the universe excluded from one seed's training |
| `fixed_withheld_symbols_path` | optional symbol list always included in the seed's total withheld set |
| `minimum_selection_probability`, `number_stocks` | deterministic inference qualification and top-`K` cap |
| `relative_score_weight` | RankNet strength alongside BCE and REINFORCE |
| `risk_metric`, `risk_adjusted_objective_weight` | episode and checkpoint risk shaping |
| `exposure_mode` | fixed legacy threshold action or learned 0-through-`K` exposure |
| `exposure_entropy_weight`, `exposure_policy_weight` | learned exposure exploration and policy-gradient scaling |
| `regime_windows_path` | fixed regime labels and scenario-report artifact generation |

## Hard invariants

- Features may use only information known by the monthly decision date.
  Normalizers are fitted only on the strict training slice and reused unchanged.
- Do not let features, labels, rewards, fills, or pseudo-price transitions cross
  omitted, validation, or locked-holdout boundaries.
- The final two complete panel years are locked holdout data. Holdout evaluation
  requires an approved, frozen, clean-source run with `holdout_approved = true`.
- Exploratory full-history reports can include holdout dates but are not an
  independent holdout test and must not be used to tune a locked candidate.
- The production simulator uses equal conceptual slot budgets, integer shares,
  cash remainders, and modeled transaction costs. Do not introduce fractional
  stock shares into the active path.
- Repeated-price exclusions, unavailable fills, and whole-share affordability
  must remain explicit; never silently invent a quote or exposure.
- Repeated-price exclusions count flat sessions and repeated absolute
  price-change runs as a heuristic for possible fills in loaded quotes. Counts
  are restricted to permitted contiguous segments for training and evaluation;
  they do not establish quote provenance.
- Preserve the distinction between raw execution quotes and retrospective
  repaired marks used only by exploratory full-history reports.
- The active package does not depend on `purgatory/`.

## Implemented versus planned

Implemented:

- threshold-based stock scoring and optional future-return RankNet ordering;
- sampled stock-selection training and deterministic top-`K` inference;
- cost-aware monthly log-return rewards and an episode-level Sharpe/Sortino
  bonus;
- adaptive threshold labels and risk-aware checkpoint ranking; and
- chronological validation windows, withheld stocks, and a locked holdout;
- optional learnable all-cash and partial-exposure actions with a shared
  stock-ranking path; and
- preregistered scenario configuration, fixed-regime epoch reporting, and
  exposure-aware artifact plots when `regime_windows_path` is configured.

Not implemented:

- market-wide trend, breadth, volatility, drawdown, or regime context for an
  exposure decision;
- stock-versus-cash targets, bounded-drawdown reward penalties, attention
  encoders, or true short accounting.

Read `docs/plans/` before treating bear-market protection, cash/exposure
learning, or capped Sortino proposals as current behavior.

## Epoch, episode, reward, and checkpoint terminology

- An **epoch** is one pass over the strict training decisions for one seed.
  Contiguous episodes are grouped into batches, and the model may be updated
  several times during the epoch. Episodes are not split to satisfy batch size.
- An **episode** is consecutive monthly training decisions within one
  contiguous permitted price segment. It starts with the configured cash
  value, no holdings, and zero prior turnover; purged or omitted boundaries
  start a new episode.
- The monthly reward is
  `log(next pre-trade value / post-trade value)` after whole-share allocation
  and transaction costs. Discounted return-to-go and an EMA baseline form the
  REINFORCE advantage.
- The optional episode bonus combines terminal growth with annualized Sharpe or
  Sortino, applies signed-log compression, and is added to episode decisions.
  It is distinct from checkpoint scoring. BCE and RankNet are supervised
  losses, not portfolio rewards.
- After training updates, deterministic calibration and development backtests
  evaluate the epoch without changing weights. Calibration chooses the default
  checkpoint, while development independently retains a comparison checkpoint.
  Adaptive threshold changes affect labels in subsequent epochs.

## Reward alignment and limitations

The current reward is approximately aligned with higher final portfolio value,
lower overall volatility, and lower downside volatility. It is not identical to
the research objective:

- Sharpe discourages overall return volatility;
- Sortino focuses on downside returns;
- neither directly optimizes maximum drawdown, drawdown duration, or return
  consistency;
- terminal growth can still favor occasional unusually large gains; and
- the current action learns stock selection, not a complete cash or partial
  equity-exposure decision when `exposure_mode = "fixed"`;
- `exposure_mode = "learned"` supplies a complete 0-through-`K` action and
  keeps the stock-ranking losses unchanged, but it has not yet received the
  planned paired development and locked-holdout evaluation.

The plans for market context, stock-versus-cash targets, bounded drawdown
objectives, and true short accounting remain unimplemented research proposals.

## Learnable-exposure Linux commands

From the repository root:

```bash
uv run pytaaadl-rl train \
  --config configs/learnable-exposure/control.toml

uv run pytaaadl-rl train \
  --config configs/learnable-exposure/candidate.toml

uv run pytaaadl-rl compare-exposure \
  --control-run-dir ../pyTAAA_runs/learnable-exposure-control/<control-run-id> \
  --candidate-run-dir ../pyTAAA_runs/learnable-exposure-candidate/<candidate-run-id> \
  --output ../pyTAAA_runs/learnable-exposure-comparison
```

Control and candidate must use identical data, seeds, costs, and split
overrides. Generated checkpoints, PNGs, JSON, and complete CSVs remain under
external artifact roots, not in Git.

## Validation

From the repository root:

```bash
uv sync --locked
uv lock --check
uv run pytest -q
uv run pytaaadl-rl --help
git diff --check
```

Prefer focused tests for the changed subsystem. Use `python -m py_compile` for
changed Python files. Avoid full RL training solely as an isolated code check
because it is slow and writes external artifacts.

For numerical or modeling changes, verify representative dates, symbols, tensor
shapes, account values, costs, and leakage boundaries. Do not weaken tests to
match legacy output.
