# Plan: improve bear-market performance without losing recovery participation

- Date: 2026-12-04
- Status: research plan; no implementation approval
- Scope: model, target, training objective, and evaluation changes for the
  active RL stock-selection pipeline
- Related plan:
  [2026-12-03 bear-market strategies](./2026-12-03__bear-market-training-strategies.md)

## Executive recommendation

Do not train a separate "bear-only" model first. The more direct problem is
that the model currently learns excellent stock ordering but does not learn
the complete action that is used in live backtesting: **how much capital
should be exposed to stocks at all?**

The recommended experiment sequence is:

1. freeze the resolved score contract and baseline, then add regime-specific
   diagnostics;
2. make training and inference use the same learnable cash/exposure action;
3. add point-in-time market context, especially volatility, drawdown, trend,
   and market breadth;
4. add a cash/stock ranking alternative and an optional downside target;
5. add a bounded drawdown penalty only after the cash action works;
6. investigate shorts only after long/cash performance is established.

The highest-value conceptual change is to separate two questions:

```text
Stock question:    Which stocks should rank highest?
Exposure question: How much of the account should be in those stocks now?
```

A single stock-rising probability is being asked to answer both questions.
That is difficult because a stock can rise relative to other stocks while the
whole market is falling, and a stock can be excellent for selection while
the correct portfolio exposure is still small.

## What the three plots show

The inspected plots are:

- `full-history-seed-97-epoch-00007.png`
- `full-history-seed-97-epoch-00015.png`
- `full-history-seed-97-epoch-00074.png`

Their matching JSON reports show:

| Epoch | Traded final value | Traded average drawdown | Traded Sortino | Months beating basket |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 209,639 | -0.0099 | 0.241 | 55.2% |
| 15 | 761,863 | -0.0416 | 0.400 | 54.2% |
| 74 | 3,021,336,241 | -0.1015 | 1.252 | 41.2% |

The benchmark's final value in the same reports is 3,240,256.

The plots suggest that training progressively discovers a powerful
recovery-period stock-selection pattern around the orange highlighted region.
That region follows a substantial market decline. At epoch 74 the black
traded line rises sharply after the trough and eventually achieves very large
outperformance, but it also has much more severe losses in earlier downturns
and a wider drawdown footprint than the red basket.

This is important evidence, but it is not proof that "more training" monotonically
improves the model:

- the comparison is on the same long history used to inspect and motivate the
  experiment, so it is diagnostic rather than an unbiased final test;
- the later epoch wins because it compounds exceptional recovery choices,
  which can coexist with poor bear protection;
- a single seed and three checkpoints are too few to separate a stable
  training effect from checkpoint, seed, and epoch selection effects; and
- the high terminal value can hide the practical cost of an intolerable
  intermediate drawdown.

The main conclusion is more useful: the learned ranking skill is valuable,
but it needs a separate mechanism that can reduce its exposure during
adverse markets.

## Current model and the principal training mismatch

The stock encoder receives nine per-stock channels in
[`features.py`](../../pytaaadl_rl/features.py):

- 1-, 5-, 21-, 63-, and 252-session returns;
- distance from the 21-, 63-, and 252-session moving averages; and
- 21-session stock-level volatility.

The policy combines each stock representation with only three global values in
[`policy.py`](../../pytaaadl_rl/policy.py): cash fraction, eligible fraction,
and prior turnover. Training uses sigmoid probabilities for BCE and stochastic
sampling. Evaluation intentionally uses `clip(raw_logit, 0, 1)` as its
selection/reporting score, while retaining the raw logit for diagnostics. A
label is `1` when the stock rises by at least the configured threshold,
currently 2%, over the next 21 sessions. The supervised component is binary
cross-entropy in [`training.py`](../../pytaaadl_rl/training.py).

Volatility is therefore already present at the **individual-stock** level,
but market-wide volatility, trend, breadth, and drawdown are not. The latter
describe the ocean in which all stocks are moving. A stock may have low
recent volatility while the broad market is entering a sharp risk-off
period.

There is an action and score-space mismatch:

- training samples up to `number_stocks` candidates from every positive
  probability with a threshold of zero, and positive sigmoid outputs normally
  fill all available slots;
- deterministic inference applies the configured
  `minimum_selection_probability` to clipped raw logits and can select fewer
  than `number_stocks` or hold all cash.

The clipped-logit behavior is intentional, tested, and documented; it is not
a sigmoid-conversion bug. The concern is instead that training and
deterministic deployment use different score spaces and, more importantly,
different action support.

An all-cash or low-exposure choice is therefore permitted at inference but
has no complete, differentiated policy-gradient path during training.
Changing the stock threshold through BCE is indirect. The model is not really
trained to decide, "In this state, no stock is worth owning."

This mismatch should be fixed before assigning most importance to
loss-weighting tricks.

## Independent reviewer reconciliation

A second agent reviewed the plan and active implementation. Both reviewers
agreed on the action mismatch and ranks 1-9; they disagreed with the original
financial probability estimates, which the independent reviewer considered
too high. A follow-up code/history check also corrected the review's initial
mistaken claim that the clipped-logit path was a bug.

The established contract is:

- training BCE uses sigmoid probabilities;
- training Plackett-Luce sampling uses sigmoid probabilities;
- calibration, backtesting, and report histograms use
  `clip(raw_logit, 0, 1)` as the intentional deterministic selection score; and
- raw logits are retained for ranking/diagnostics.

For the inspected run, the manifest records
`minimum_selection_probability = 0.0002` and
`relative_score_weight = 0.7`, so the clipping is part of that resolved
experiment, not an equivalent presentation of a 0.5 sigmoid cutoff.

The review also clarified two different uses of "probability":

1. **A - useful, testable evidence:** the experiment is likely to produce a
   causal, interpretable go/no-go result.
2. **B - financial success:** the experiment is likely to satisfy every
   out-of-sample performance condition below.

Ranks 1-6 exceed 75% under A. Neither reviewer believes any financial idea
exceeds 75% under B before new, unbiased testing; calling such a result likely
would manufacture confidence from a few overlapping market crises.

For B, a well-tested change must:

1. reduce a preregistered bear-period loss metric **or** maximum drawdown by
   at least 20% relative to the frozen control;
2. preserve at least 90% of the control's normal/recovery return;
3. pass at least 4 of 5 preregistered paired split runs, understood as repeated
   checks rather than five independent crises; and
4. use identical costs, eligibility, and share-accounting behavior.

Metric definitions, period boundaries, and the "or" choice must be fixed
before results are inspected. Multiple seeds quantify optimization variance;
they do not create additional independent historical bear markets. Multiple
explicit splits cover different chronological regimes, but they are still
individual user-configured runs rather than folds generated by one
cross-validation command.

## Consensus-ranked ideas

The B values below are subjective planning estimates, not calibrated
forecast probabilities.

| Rank | Experiment | Consensus A: useful evidence | Consensus B: financial success | Agreement and change |
| ---: | --- | ---: | ---: | --- |
| 1 | Training/inference parity plus learnable exposure | **95% (90-98%)** | **38% (30-45%)** | Rank agreed; original 45-60% B was lowered because monthly rewards provide few independent crises. |
| 2 | Point-in-time market context plus soft exposure scaling | **85% (80-90%)** | **28% (20-35%)** | Rank agreed; original 50-65% B was lowered because context needs a working exposure action and point-in-time basket validation. |
| 3 | Stock-versus-cash ranking | **90% (85-95%)** | **22% (15-30%)** | Rank agreed; the inspected run already enables stock-to-stock ranking, while stock-versus-cash remains a distinct test. |
| 4 | Bounded downside/drawdown reward | **80% (75-85%)** | **22% (15-30%)** | Rank agreed; original 35-50% B was lowered because the penalty may overlap existing risk feedback and has few crisis observations. |
| 5 | Auxiliary negative-return target | **80% (75-85%)** | **17% (10-25%)** | Rank agreed; original 30-45% B was lowered because a signal cannot change exposure by itself and monthly labels overlap. |
| 6 | Capped bear-period sample weighting | **80% (75-85%)** | **15% (10-20%)** | Rank agreed; original 30-45% B was lowered because weighting cannot create independent bear episodes. |
| 7 | Regime-conditioned architecture | **65% (55-75%)** | **10% (5-15%)** | Rank agreed; deferred because extra model capacity is poorly supported by few distinct regimes. |
| 8 | Long/short action space | **45% (35-55%)** | **6% (3-10%)** | Rank agreed; deferred until borrow, margin, and short-accounting risks are implemented. |
| 9 | Train only or mainly on bears | **45% (35-55%)** | **5% (2-8%)** | Rank agreed; dropped from the active roadmap because it directly sacrifices the recovery experience the objective must preserve. |

Ranks 1-6 are worth implementing as controlled experiments under the 75% A
criterion. Combining them without isolated ablations would still make the
financial contribution of any one component unknowable.

## Experiment prerequisite: freeze the score and action contract

Preserve the current distinction rather than silently converting all paths to
sigmoid probabilities. Freeze and document:

- sigmoid probabilities for training BCE and Plackett-Luce sampling;
- clipped raw logits for deterministic selection and report histograms;
- the resolved threshold in the same score space;
- raw logits retained alongside deterministic selection scores; and
- test fixtures proving each path behaves as intended.

Also preregister:

- explicit train and validation year ranges for each chronological split;
- whether overlapping validation lookback or disjoint validation-only history
  is being used;
- one fixed definition for bear, normal, trough, and recovery periods;
- the exact drawdown, tail, and return metrics;
- the checkpoint-selection rule;
- the paired split runs and untouched confirmatory locked holdout.

Before changing this contract in a future experiment, run the old and new
score paths as separate labeled controls. Changing sigmoid probabilities to
clipped logits is not a bug fix to apply implicitly inside the bear-market
experiments.

## Current user-controlled training and validation splits

The implementation no longer requires a randomly selected single validation
year. In [`config.py`](../../pytaaadl_rl/config.py), the user can set all four
inclusive year boundaries:

```toml
[training]
train_start_year = 2004
train_end_year = 2020
val_start_year = 2021
val_end_year = 2023
split_mode = "walk-forward"
validation_lookback_policy = "overlap"
```

All four fields must be set together to nonzero years; a partial explicit
window is rejected. The legacy `validation_year` path remains for configs
without an explicit window.

[`resolve_year_split`](../../pytaaadl_rl/experiments.py:123) validates that
all four years exist, training precedes validation, and validation ends before
the locked holdout. The configured split is then enforced by
[`_split_masks`](../../pytaaadl_rl/experiments.py:360):

- walk-forward training stops before validation;
- the horizon is purged around validation and holdout boundaries;
- feature construction can use `overlap` history through the end of validation
  or `disjoint` validation-only history;
- the final two complete years remain locked holdout years; and
- `leave-year-out` remains available only as a non-temporal diagnostic because
  it can train on dates after the validation interval.

The locked holdout years are selected by the code as the final two complete
calendar years; they are not part of the user-assigned training/validation
window.

The explicit multi-year validation window is valuable for this research:
the user can place 2000-2003, 2008-2009, 2020, or 2022 in different
development validation intervals while keeping a later locked holdout
untouched. A "bear-aware" split should nevertheless be chosen once and
recorded. Moving boundaries after inspecting a candidate result turns the
split itself into a tuned hyperparameter.

The code supports one resolved split per run. Five paired split runs must
therefore be five explicitly configured experiments, not one automatic
five-fold walk-forward routine. For each paired candidate/control split:

1. use the same train and validation ranges;
2. use the same seeds and withheld symbols;
3. use identical score, cost, and execution settings;
4. do not include the locked holdout; and
5. preserve the later holdout for one final confirmation.

The older wording in the base plan about a sampled single development year
still describes a compatibility path when these four bounds are absent. It
should not describe the current explicit-range experiments.

## 1. Learnable cash and partial exposure

### Design

Give the policy two related outputs:

```text
stock_scores[symbol]  -> rank eligible stocks
exposure_probabilities -> {0/K, 1/K, ..., K/K}
```

The exposure head selects how many conceptual portfolio slots are active.
The current stock-selection head then chooses that many stocks. The
Plackett-Luce log probability should represent both:

1. the selected exposure level, and
2. the ordered stock selection.

Zero exposure must be a real stochastic action in training. A trajectory that
stays in cash should contribute a valid policy-gradient term, not be
silently omitted because it has no stock action.

Inference should not use an independently tuned stock-probability cutoff.
Instead, it should use a deterministic version of the same exposure rule,
such as choosing the highest-probability exposure level or an explicitly
validated constrained quantile.

### Plain-language rationale

Think of a geophysical inversion with two unknowns: **which locations are
interesting** and **whether conditions support collecting data today**.
The stock probabilities answer the first unknown. The exposure head answers
the second. Sampling both in training lets the reward teach the whole
decision.

### Why this is first

- It fixes the largest mismatch between training and deployment.
- It preserves the useful learned stock-ranking behavior.
- It can protect capital before the architecture attempts to predict exact
  stock directions.
- It provides one mechanism through which every later regime, volatility,
  and downside objective can influence the account.

### Main risk

Cash can become a local optimum. If every decision receives substantial
supervised stock gradient but only a noisy monthly portfolio reward, the
exposure head may remain weak. Monitor exposure-head entropy, action
frequency, and the stock/BCE versus exposure-gradient magnitudes separately.

## 2. Point-in-time market context and soft risk gating

### Inputs

Add a versioned global-market tensor calculated only from prices available
at the decision date:

- equal-weight eligible-basket 21-, 63-, and 252-session returns;
- 21- and 63-session annualized realized volatility;
- drawdown from the trailing 252-session basket peak;
- fraction of eligible stocks above their 21-, 63-, and 252-session moving
  averages;
- cross-sectional return dispersion; and
- optionally, the fraction of stock correlations or market breadth that has
  deteriorated.

Fit any normalization only within the training fold. Do not define a feature
with the future return that later becomes a target.

### Architecture

Start with a small global-context projection. Multiply or add its output at
the exposure head, not at every stock head. Test a soft continuous exposure
function before a hard "bear versus bull" classifier:

```text
exposure = stock_evidence × soft_gate(trend, volatility, drawdown, breadth)
```

A soft gate can reduce from 100% to 50% or 25% exposure. A hard gate often
solves the declining part of a cycle and creates the opposite problem at the
first month of recovery.

### Why market volatility matters

The existing 21-session `volatility_21` channel compares each stock with
itself. It does not say that most stocks have become volatile together.
Market-level volatility is a measure of common conditions and can reduce
position size without changing which stock has the best relative rank.

This should be tested in two ablations:

1. context added, exposure head unchanged;
2. context used by a trainable exposure head.

The second is the intended design; the first measures whether adding context
accidentally helps stock-level classification by itself.

## 3. Stock versus cash pairwise comparison

The current system already has a cross-sectional pairwise-ranking term:
for realized future gains `G_i` and `G_j`, the model should rank the higher
gain first.

A useful extension is to include cash as a zero-return benchmark:

```text
compare stock_i with cash using:
    G_i > 0       -> stock ranks above cash
    G_i <= 0      -> cash ranks above stock
```

Cash need not be a neural prediction. It can be represented as a fixed
pseudo-asset with score/logit zero in a pairwise loss or as the neutral
decision in an exposure head.

This is better aligned than merely asking whether the stock exceeds a fixed
2% threshold because the cash comparison has an obvious economic meaning:
own the stock or keep this portion of capital unexposed.

Keep the current threshold-BCE head initially. Then compare:

- BCE only;
- BCE plus stock-to-stock ranking;
- BCE plus stock-to-stock and stock-versus-cash ranking.

Do not replace the threshold probability immediately. A multi-task setup
preserves its existing interpretation while determining whether the
absolute-return signal adds value.

## 4. Explicit negative-return or downside target

For each stock, add an auxiliary head predicting:

```text
P(return over the next 21 sessions < 0)
```

This complements the current:

```text
P(return over the next 21 sessions >= 2%)
```

The two probabilities are not necessarily complements because a stock can
land between 0% and 2%. That middle band is economically important: it is
not an outright crash, but it may not cover trading costs or justify
portfolio risk.

Consider one of these targets after a first implementation:

1. independent positive/negative auxiliary heads;
2. a three-class target: down, flat/low return, and high return; or
3. one return-direction probability plus one uncertainty estimate.

The downside head should first be used as a gate or reportable diagnostic.
It should not automatically become a short signal. A predicted loser in a
falling market is a reason to prefer cash, but shorting introduces borrow
cost, availability, margin, and asymmetric upside risk that the existing
environment does not model.

The expected benefit is modest because classification alone does not solve
how much capital to expose. Its best use is to help the exposure head and
to provide a clear warning metric when that head fails.

## 5. Bounded downside-aware portfolio reward

The current training already uses a transaction-cost-aware monthly log
return and a trajectory-level terminal Sortino-like bonus. That is close to a
good experiment, but the existing bonus is applied at episode scale and can
be a weak signal for the decision that created a drawdown.

Test, one at a time:

### A. Bounded incremental drawdown penalty

```text
reward_t =
    account_log_return_t
    - lambda * log(1 + excess_drawdown_t)
```

`excess_drawdown_t` should be a one-sided quantity only when the account's
drawdown becomes worse than a preregistered limit. Ordinary positive-return
volatility should not be penalized.

### B. Tail-return penalty

Use a CVaR-like lower-tail objective on a rolling window or an aggregate
episode:

```text
loss = -normal_return_objective
       + lambda * bounded_lower_tail_loss
```

Do not average only a few crisis months and call the result stable. Report the
tail directly, but fit the penalty with one fixed coefficient and multiple
seeds.

### C. Recovery participation constraint

As a second-stage selection rule, require that a candidate model preserve
recovery returns before promoting it. This is a safer discriminator than
trying to encode all desired behavior into one reward:

```text
promote if bear_drawdown improves
       and recovery compounded return >= 90% of control
```

## 6. Focus training on specific periods

Training "mainly on 2008" is unlikely to generalize. Financial data has many
observations but few independent market crises.

### Safer method: bounded sample weights

Define point-in-time period weights from known-at-time features, not from
future labels:

- high market drawdown;
- low market breadth;
- high realized volatility; or
- negative trailing 63-session basket trend.

Use a strict cap such as 1.0 to 2.0, report effective sample size, and
compare:

1. current uniform training;
2. one weighting rule;
3. the same rule with one alternative cap.

Do not use large weights for a handful of calendar dates. That can make the
model memorize a single crisis rather than learn a risk state.

### Curriculum option

A later experiment can begin epochs on ordinary mixed data, then gradually
increase the maximum bear-sample weight. This is less likely to destabilize
the optimizer than excluding normal periods. It is still a secondary
experiment because sample weighting cannot repair the missing cash-action
gradient.

### Explicit period loss

If the training system ultimately supports multiple losses, report separate
contributors:

- stock BCE;
- stock ranking;
- stock-versus-cash ranking;
- exposure-head policy gradient;
- downside auxiliary BCE; and
- drawdown penalty.

Report both the unscaled values and gradient norms. It is much easier to
diagnose a model when "focused on bears" means a measurable 1.5-times loss
contribution, not an anecdotal impression after changing six settings.

## 7. Regime-conditioned architecture

The simplest regime model is not a separate recurrent network. It is:

```text
shared stock encoder
       -> stock rank
global market encoder
       -> exposure soft gate
```

Only after that works should a mixture-of-experts model be considered. A
mixture of experts could have "normal" and "stressed" exposure experts, with
a continuous gate based on market state. The gate must be soft and
differentiable. A hard switch will often detect a bear after some losses and
then miss the first recovery moves.

This is a higher-variance solution because there are only a few independent
regime events. It is not the first architecture experiment.

## 8. Long/short portfolio

Shorting is different from predicting a fall.

A useful down probability can remain entirely long/cash:

```text
high P(down) -> hold cash or reduce exposure
```

A short portfolio needs new behavior:

- negative share quantities or a separate short account;
- borrow availability and fees;
- margin and leverage constraints;
- mark-to-market and rebalance logic for losses on rising shorts;
- position-size symmetry around a neutral portfolio; and
- separate failure and liquidation rules.

Without those pieces, a simulated short return can look much better than a
tradable result. The recommended first experiment is a long/cash exposure
head plus cash ranking. A later long/short experiment should start with a
small, market-neutral paper portfolio and explicit borrow/slippage
assumptions, not a rewrite hidden inside the current long-only environment.

## Proposed implementation sequence

### Phase 0: freeze and instrument

- Record the intended sigmoid-training/clipped-logit-evaluation score contract
  and add threshold/selection-count regression tests if coverage is missing.
- Regenerate and record the frozen control using that contract; reports from
  materially different resolved settings remain separate experiments.
- Record config, data hashes, seeds, train/validation boundary, checkpoint
  selection rule, and code revision.
- Record `split_mode` and `validation_lookback_policy`; use `walk-forward` for
  any result presented as deployment-like.
- Define a small preregistered set of explicit train/validation windows rather
  than implying the code automatically generates rolling-origin folds.
- Add fixed period definitions used only for reporting:
  - drawdown/bear;
  - trough and first 12 recovery sessions/months;
  - ordinary positive market;
  - high-volatility correction.
- Report:
  - terminal value;
  - maximum and average drawdown;
  - 5th-percentile monthly return;
  - bear return;
  - recovery return;
  - all-cash and partial-cash exposure;
  - turnover and costs;
  - stock BCE and ranking accuracy.

No hyperparameter should be selected on final holdout data.

### Phase 1: action-space parity

- Add a categorical or ordinal exposure head.
- Include cash and partial exposure in training and evaluation.
- Keep the existing stock BCE and stock ranking losses unchanged.
- Add deterministic action tests for 0, 1, and `number_stocks` slots.
- Compare exposure head on versus the current control across identical
  seeds.

### Phase 2: global market context

- Add market trend, drawdown, breadth, and realized volatility.
- Keep the stock feature dimension separate from the global context
  dimension.
- Run context with no learned exposure change, then with the exposure head.
- Use soft gates; reject hard binary regime rules unless separately superior.

### Phase 3: cash-relative targets

- Add stock-versus-cash pairwise pairs.
- Add an optional downside-probability head behind a default-off config flag.
- Run cash ranking and downside-head experiments separately.

### Phase 4: downside-aware objective

- Add one bounded drawdown term.
- Tune at most one coefficient per explicit validation split.
- Do not combine CVaR, drawdown, Sortino, and multiple sample weights in the
  same first experiment.

### Phase 5: advanced research

Only if earlier phases leave a bear-market gap:

- bounded regime sample weights;
- a curriculum from mixed periods toward higher bear weighting;
- a soft mixture of exposure experts.

Bear-only training is removed from the active roadmap because it is
inconsistent with preserving recovery behavior. Long/short remains a
separate future research track and should not begin until borrow, margin, and
short-position accounting have their own validated design.

## Ablation matrix

| Run | Exposure head | Market context | Stock/cash rank | Down head | Drawdown reward |
| --- | :---: | :---: | :---: | :---: | :---: |
| Frozen baseline | no | no | no | no | current |
| E1 | yes | no | no | no | current |
| E2 | yes | yes | no | no | current |
| E3 | yes | yes | yes | no | current |
| E4 | yes | yes | yes | yes | current |
| E5 | yes | yes | yes | one selected | bounded |

Each row is a separate paired-seed and paired-split experiment. E5 is not a
substitute for observing E1-E4.

## Promotion and stop rules

Promote a change only when it:

- improves the paired bear metric in at least 4 of 5 explicit split runs;
- keeps recovery and normal-period compounded return at at least 90% of the
  control;
- reduces turnover or demonstrates that added cost is already reflected and
  acceptable;
- does not depend on selecting only one final epoch or seed; and
- passes a preregistered untouched holdout.

Stop an experiment when:

- the exposure head rarely uses its defensive levels;
- all-cash becomes the stable action in normal markets;
- recovery return falls below 90% of control;
- performance is supported by one calendar crisis only;
- the gain disappears after realistic costs; or
- several risk objectives are tuned until the development history passes.

## Practical interpretation of the literature

Published work provides strong reasons to test the first mechanisms, but not
a guarantee that they will work on this dataset.

- Market-state conditioning is plausible because cross-sectional momentum
  behaves differently after up and down markets. The downside is delayed
  regime detection and missed rebounds [1, 2].
- Volatility scaling is a reasonable risk control, but evidence for broad,
  out-of-sample improvement is mixed [3, 4]. Treat it as an exposure control,
  not guaranteed alpha.
- Absolute long-versus-cash trend and position sizing have substantial
  precedent in time-series momentum and neural momentum work [5, 6].
- Ranking losses are better aligned than classification for selecting a top
  group of stocks, because the trading action is itself a ranking operation
  [7, 8].
- Drawdown and lower-tail penalties directly address loss concentration, but
  their gradients are noisy with monthly observations. Bounded, one-sided
  objectives and multiple seeds are important [6, 9].
- Sample weighting can make hard cases more visible, but it does not create
  independent crash observations [10].

## References

1. Kent Daniel and Tobias J. Moskowitz. “Momentum Crashes.” *Journal of
   Financial Economics* 122(2), 2016, 221-247.
   [DOI: 10.1016/j.jfineco.2015.12.002](https://doi.org/10.1016/j.jfineco.2015.12.002).
   Most relevant to the observed bear-then-rebound pattern and the danger of
   defensive rules that miss the recovery.

2. Michael J. Cooper, Roberto C. Gutierrez Jr., and Allaudeen Hameed.
   “Market States and Momentum.” *Journal of Finance* 59(3), 2004,
   1345-1365.
   [DOI: 10.1111/j.1540-6261.2004.00665.x](https://doi.org/10.1111/j.1540-6261.2004.00665.x).
   Supports conditioning a strategy on the prior market state.

3. Alan Moreira and Tyler Muir. “Volatility-Managed Portfolios.” *Journal of
   Finance* 72(4), 2017, 1611-1644.
   [DOI: 10.1111/jofi.12513](https://doi.org/10.1111/jofi.12513).
   Motivation for using lagged volatility to scale exposure.

4. Scott Cederburg, Michael S. O'Doherty, Feifei Wang, and Xuemin Yan. “On
   the Performance of Volatility-Managed Portfolios.” *Journal of Financial
   Economics* 138(1), 2020, 95-117.
   [DOI: 10.1016/j.jfineco.2020.04.015](https://doi.org/10.1016/j.jfineco.2020.04.015).
   Important counter-evidence: volatility scaling is not uniformly reliable
   out of sample.

5. Tobias J. Moskowitz, Yao Hua Ooi, and Lasse Heje Pedersen. “Time Series
   Momentum.” *Journal of Financial Economics* 104(2), 2012, 228-250.
   [DOI: 10.1016/j.jfineco.2011.11.003](https://doi.org/10.1016/j.jfineco.2011.11.003).
   Supports an asset-versus-cash or signed positioning decision, not just
   cross-sectional ranking.

6. Bryan Lim, Stefan Zohren, and Stephen Roberts. “Enhancing Time-Series
   Momentum Strategies Using Deep Neural Networks.” *Journal of Financial
   Data Science* 1(4), 2019.
   [arXiv:1904.04912](https://arxiv.org/abs/1904.04912).
   Directly relevant to learning exposure and position sizing while optimizing
   a portfolio-level risk objective.

7. Daniel Poh, Bryan Lim, Stefan Zohren, and Stephen Roberts. “Building
   Cross-Sectional Systematic Strategies by Learning to Rank.” 2020.
   [arXiv:2012.07149](https://arxiv.org/abs/2012.07149).
   Supports pairwise/listwise ranking when the final action is a ranked stock
   portfolio.

8. Christopher J. C. Burges, Tal Shaked, Erin Renshaw, et al. “Learning to
   Rank Using Gradient Descent.” *Proceedings of ICML*, 2005.
   [PMLR paper](https://proceedings.mlr.press/r5/burges05a.html).
   Background for the pairwise logistic ranking formulation.

9. R. Tyrrell Rockafellar and Stanislav Uryasev. “Optimization of
   Conditional Value-at-Risk.” *Journal of Risk* 2(3), 2000, 21-42.
   [DOI: 10.21314/JOR.2000.038](https://doi.org/10.21314/JOR.2000.038).
   Methodological background for lower-tail risk objectives.

10. Tsung-Yi Lin, Priya Goyal, Ross Girshick, Kaiming He, and Piotr Dollár.
    “Focal Loss for Dense Object Detection.” *ICCV*, 2017.
    [arXiv:1708.02002](https://arxiv.org/abs/1708.02002).
    Generic evidence that hard-example reweighting can redirect supervised
    gradients; it is not finance-specific evidence.

11. Shihao Gu, Bryan Kelly, and Dacheng Xiu. “Empirical Asset Pricing via
    Machine Learning.” *Review of Financial Studies* 33(5), 2020, 2223-2273.
    [DOI: 10.1093/rfs/hhaa009](https://doi.org/10.1093/rfs/hhaa009).
    Broad evidence that nonlinear models can improve monthly cross-sectional
    stock prediction, especially in evaluation that respects ranking.

12. Andrew Ang and Geert Bekaert. “International Asset Allocation with
    Regime Shifts.” *Review of Financial Studies* 15(4), 2002, 1137-1187.
    [DOI: 10.1093/rfs/15.4.1137](https://doi.org/10.1093/rfs/15.4.1137).
    Foundational support for treating high-volatility/low-return states
    separately, with the caveat that filtered regimes lag and are estimated.
