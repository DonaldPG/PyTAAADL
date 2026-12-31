# Learnable cash and partial-portfolio exposure implementation

Date: 2026-12-28
Updated: 2026-12-31 with the separate dual-score implementation follow-up.

## Scope

This session summarized the implementation of the optional
`training.exposure_mode = "learned"` action on
`experiment/learnable-exposure`. The work is an educational trading
experiment, not financial advice. A favorable backtest or a selected checkpoint
does not guarantee future portfolio value, a maximum drawdown limit, or returns
above buy-and-hold.

The implementation follows the approved scenario in
[Bear-market training strategy decision](../plans/2026-12-03__bear-market-training-strategies.md)
and the detailed
[Learnable long/cash exposure implementation plan](../plans/2026-12-04__bear-market-downside-learning-plan.md).
The original plans described the intended control, action, artifacts, and
promotion gates; the code and tests described below are the completed core
implementation.

## User and trading objective

The existing policy primarily answers which stocks to own. Its legacy training
path normally tries to fill every configured stock slot, even though
deterministic inference can hold partial cash or all cash through a stock-score
threshold. This creates a mismatch:

```text
legacy training:    usually sample and use all K conceptual stock slots
legacy inference:   retain only stocks above a threshold, permitting 0 through K
```

Learned exposure addresses that mismatch by making the portfolio-level cash
decision a real action with its own trainable probability and policy gradient.
The research objective is to seek higher terminal portfolio value over time
while:

- reducing losses and maximum drawdown in preregistered bear periods;
- retaining at least 90% of the fixed control's compounded bull and neutral
  returns;
- remaining competitive with, and ideally significantly outperforming, an
  equal-weight buy-and-hold-style benchmark; and
- paying the same modeled transaction costs and obeying the same whole-share
  and execution constraints as the control.

That wording is an experimental promotion objective, not a promised trading
result.

## Why partial cash can help

The strategy uses `K` equal conceptual slots. If the exposure action selects
`N` slots, the policy intends to own `N` stocks and reserve `K - N` slot
budgets as cash. For the current `K = 11` scenario:

| Active slots | Intended stock weight | Intended cash weight |
| ---: | ---: | ---: |
| 0 | 0/11 | 11/11 |
| 3 | 3/11 | 8/11 |
| 7 | 7/11 | 4/11 |
| 11 | 11/11 | 0/11 |

Fewer invested slots can reduce participation in broad declines and can lower
the portfolio's sensitivity to falling stock prices. Cash also gives the
policy capacity to re-enter when selected stocks become attractive. The
tradeoff is opportunity cost: holding cash too often can materially underperform
during rising markets. Transaction costs can further penalize frequent changes
between low and high exposure.

The conceptual slot cash weight is a target. Integer-share execution can leave
additional residual cash, and unavailable fills or whole-share affordability
must be recorded rather than silently replaced.

## What the learned mode changes

The stock and exposure decisions are intentionally separated:

```text
Stock head:    Which eligible stocks should receive the active slots?
Exposure head: How many of the K slots should be active?
```

### Exposure model input

The exposure head receives the same three-value point-in-time global context
used by the account-aware stock head:

1. current cash fraction;
2. current eligible-universe fraction; and
3. prior monthly turnover.

It does **not** directly receive the per-stock temporal feature tensor. It also
does not directly receive market trend, breadth, volatility, drawdown, a regime
label, or a fixed bear-market indicator. Consequently, this first
implementation creates a trainable cash action but does not claim to recognize
market regimes from explicit market-wide features.

The exposure head produces `K + 1` logits, corresponding to every legal target
from zero active slots through `K` active slots.

### Stochastic training action

During training, the policy:

1. softmaxes the exposure logits over the supported levels;
2. samples one exposure level from `0` through the smaller of `K` and the
   executable-stock count;
3. samples exactly that many stocks without replacement from the positive
   stock weights;
4. records the complete joint log probability as the sum of the exposure and
   conditional stock-selection log probabilities; and
5. executes the sampled portfolio with whole shares and modeled commission,
   slippage, and impact costs.

All-cash is a real action. It has a finite exposure log probability and an
empty stock action; it is no longer omitted from learned-mode policy-gradient
credit merely because no stocks were selected.

### Reward and learning signal

The monthly portfolio reward is:

```text
log(next pre-trade account value / post-trade account value)
```

The numerator and denominator use the simulated integer-share portfolio,
remaining cash, fills, and transaction costs. Monthly rewards are converted
to discounted return-to-go values. An episode-level terminal growth and
Sharpe-or-Sortino bonus is added according to the existing objective
configuration.

REINFORCE multiplies the centered advantage by the joint exposure-plus-stock
log probability. An exposure-entropy term encourages exploration among cash
levels. The existing threshold BCE and RankNet stock-ranking losses remain
active, preserving the stock-selection training objective.

This means a cash decision is rewarded indirectly through the simulated
portfolio outcome: when moving to fewer active slots produces a better
downstream reward, REINFORCE updates the exposure head toward that action.

### Deterministic inference

Training is stochastic, but deployed-style evaluation is deterministic:

1. run the stock model and exposure head on point-in-time data and current
   account state;
2. mask exposure levels that exceed the executable stock support;
3. softmax the remaining exposure logits;
4. choose the highest-probability level with `argmax`;
5. rank eligible stocks by raw model logit, then symbol for deterministic ties;
6. select exactly the decoded number of stocks; and
7. execute through the existing whole-share accounting path.

Learned mode does not use `minimum_selection_probability` as the exposure
switch. That threshold remains part of the fixed-mode compatibility path.
The learned mode's exposure probabilities and entropy are retained in
selection and report data for inspection.

## How the code measures behavior

The implementation records both desired exposure and executed portfolio
behavior:

- all-cash and partial-cash decision counts;
- mean selected exposure and exposure-slot histograms;
- exposure probability and entropy;
- previous versus current exposure slots and exposure churn;
- actual post-fill stock and cash weights;
- average holdings, turnover, costs, and unavailable fills;
- terminal account value, portfolio return, Sharpe, and Sortino;
- maximum and average drawdown, monthly CVaR, and negative-month fraction;
  and
- fixed-window bull, neutral, and bear metrics.

The fixed regime dates in the strategy plan are measurement and promotion
guardrails, **not model inputs**. They include:

- the 2007-2009 financial crisis;
- the 2020 correction;
- the 2022 decline;
- selected 2011, 2015, and 2018 neutral/choppy windows; and
- selected 2009-2010, 2013, and 2017 bull windows.

A learned candidate is not promoted merely because it holds cash during a
decline. The preregistered gate requires:

- at least 20% bear-period improvement in at least 4 of 5 paired development
  splits;
- at least 90% retention of the control return in each bull and neutral
  guardrail window;
- improvement corroborated by drawdown behavior;
- no seed failures hidden from the result;
- the highest terminal profit only after guardrails pass; and
- a separate approved, frozen, clean-source locked-holdout run.

The final two complete panel years remain locked, and exploratory full-history
results do not replace holdout evaluation.

## Artifacts and comparison workflow

The implementation added:

- backward-compatible exposure settings in TOML configuration;
- an opt-in `K + 1` exposure head that is absent in fixed mode;
- learned joint-action sampling and deterministic `argmax` decoding;
- learned exposure parameters in checkpoints;
- `epoch-metrics.csv` and `decision-metrics.csv`;
- exposure-aware full-history reports and plots;
- fixed-regime development metrics;
- five registered chronological split configurations; and
- `pytaaadl-rl compare-exposure` for control/candidate comparison.

On `experiment/learnable-exposure`, the checked-in control and candidate
configuration files are:

- `configs/learnable-exposure/control.toml`;
- `configs/learnable-exposure/candidate.toml`;
- `configs/learnable-exposure/regimes.json`; and
- `configs/learnable-exposure/splits.json`.

They are intentionally not present on `main` because the learned-exposure
implementation was not merged after the failed promotion evaluation.

Generated checkpoints, full CSV files, JSON evidence, and plots remain outside
Git under the external run roots.

## Current limitations

This option should be interpreted narrowly:

- it learns exposure from account state, not explicit market-condition
  features;
- it can learn a stable partial-cash level without learning a dynamic
  regime-responsive switch;
- the reward and Sortino shaping do not directly optimize maximum drawdown
  duration or a hard drawdown ceiling;
- fixed-regime dates can expose weak behavior but cannot teach the model
  because they are not features;
- equal-weight benchmark comparisons are not proof of an investable
  recommendation;
- true short positions, leverage, margin, and borrow accounting are not
  implemented; and
- paired development and locked-holdout evidence must still satisfy the
  preregistered promotion protocol.

Future market trend, breadth, volatility, drawdown, stock-versus-cash targets,
or bounded-drawdown objectives are separate research scenarios rather than
silent additions to `exposure_mode = "learned"`.

## Implementation and tests

The core work was recorded in these branch commits:

- `3918b31` (`Implement learnable portfolio exposure experiment`);
- `18b3438` (`Document learnable exposure training workflow`); and
- `cf7dc55` (`Tune exposure scenarios from rank 7 models`).

Focused tests cover:

- fixed versus learned config compatibility;
- opt-in exposure-head state-dict shape;
- zero, partial, and full stochastic exposure support;
- masking unsupported exposure levels;
- finite all-cash log probability and nonzero exposure gradient;
- deterministic `argmax` calibration;
- exact-slot stock decoding and insufficient-support errors;
- epoch and decision metrics; and
- paired control/candidate comparison.

The implementation preserves the existing fixed-mode checkpoint shape and
legacy stock-selection path. No generated quote stores, trained checkpoints,
full run CSVs, or model plots are committed by this documentation update.

## Status and outcome

The five paired development splits completed on 2026-12-30. The method was not
promoted. It protected the unseen 2007-2009 development window, but the
selected model converged to approximately 3 of 11 active slots and did not
re-enter strongly enough to retain bull-period and lifetime performance.
Only 5 of 500 paired checkpoints passed every preregistered guardrail.

The consolidated negative-result analysis and follow-up recommendation are in
[Learnable exposure experiment closeout](./2026-12-28-to-12-30__learnable-exposure-experiment-closeout.md).

## 2026-12-31 implementation follow-up: frozen dual-model scores

The subsequent work is a separate implementation on
`experiment/dual-long-inverse-exposure`, recorded in
[`e6ec010`](https://github.com/DonaldPG/PyTAAADL/commit/e6ec010).
It does not alter the historical learned-head result above, train new stock
models, or merge experiment source into `main`. Identical updated session
summaries and the temporal-policy plan are maintained in both worktrees.

### Added code and interfaces

- `pytaaadl_rl/exposure.py` aggregates 18 matched long/inverse score features,
  builds fit-only return/drawdown ordinal targets, fits balanced cumulative
  logistic classifiers, and decodes the modal requested slot count. Existing
  stock ordering and equal conceptual slot budgets remain unchanged.
- `pytaaadl_rl/exposure_experiment.py` loads and validates exact frozen
  checkpoints, constructs score histories, purges cutoff-crossing outcomes,
  simulates whole-share long/cash paths, and persists fit/report provenance.
  It adds CSV catalog pairing, resumable sweep outputs, and reconstruction-
  checked report regeneration.
- `pytaaadl_rl/cli.py` exposes `exposure-feasibility`, `exposure-sweep`, and
  `exposure-replot` through `python -m pytaaadl_rl.cli`.
- `pytaaadl_rl/full_history.py` accepts dated dynamic-value and cash-slot
  series, safe pair-specific filename stems, and verified cached original
  reports. Plot-only regeneration preserves saved original/dynamic monetary
  arrays and records rendering provenance separately.

Raw long and inverse logits are independently standardized across matched
eligible stocks each month; the aggregate normalizer is fitted only on the
controller fit slice. This is not a rolling model-history calibration.
Uniformly lowering inverse logits does not reliably express a preference
for fewer cash slots because its cross-sectional z-scores are unchanged.

### Accepted plotting behavior

The full-history plot preserves the main-style layout and adds a blue
dynamic-exposure curve. The histogram subplot overlays blue actual cash-slot
fraction on the same numeric scale as clipped raw-logit bins. Slots empty
because of exposure choice, qualification, or fill/affordability limits count
as cash slots; residual dollars inside occupied slots do not.

The Traded table cells display black original / blue dynamic statistics with
matching trailing windows and formatting; BH cells are unchanged. Cash-slot
history changes on fill dates and is saved in JSON, with monthly decisions
in an adjacent CSV.

The user initially requested limits `[-0.01, 1.01]`, then explicitly approved
preserving their wider `[-0.015, 1.015]` edit. Code, test, and architecture
notes now agree on the latter. Major/minor grid positions remain spaced by
0.1/0.05. The regression includes both 0% and 100% cash-slot intervals.

### Results, validation, and remaining work

The original 17-long x 10-inverse sweep completed with 170 pair-specific
full-history PNGs; checkpoint names are `.pt`, not `.ts`. A current check
confirmed 170 PNGs and rendering version 2 in all pair/sweep manifests.
The reporting range is 2002-01-02 through 2026-12-04, with 6,279 observations.
These are retrospective exploratory reports, not locked-holdout evaluations.
No generation or training command was started for this documentation update.

Compilation passed, and the focused exposure, exposure-experiment,
full-history, and operations tests passed **166/166** after aligning the
approved axis limits. Whitespace checks passed. The full suite was not rerun;
the known missing `configs/rl-experiment-rsp7.toml` fixture remains outside
this change. Generated checkpoints, plots, quote data, and local parameter
overrides remain outside Git.

The
[temporal score scaling and exposure-policy plan](../plans/2026-12-31__temporal-score-scaling-and-exposure-policy-plan.md)
is documentation, not implemented functionality. Its configurable two-year
history, nine additional features, upper-target-quantile preference, four-arm
pilot, and required 170-pair changed-policy plot set still require the
recorded implementation/execution gates. Completing the old sweep does not
satisfy that future changed-policy experiment.

See the
[updated closeout follow-up](./2026-12-28-to-12-30__learnable-exposure-experiment-closeout.md)
for interpretation, artifact status, and financial-evidence limitations.
