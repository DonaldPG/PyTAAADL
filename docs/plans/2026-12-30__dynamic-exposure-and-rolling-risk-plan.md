# Plan: dynamic market-state exposure with rolling risk gates

- Date: 2026-12-30
- Status: proposed experiment plan; not implementation approval
- Related failed experiment:
  [2026-12-28-to-12-30 learnable exposure closeout](../sessions/2026-12-28-to-12-30__learnable-exposure-experiment-closeout.md)
- Scope: test dynamic risk reduction and re-entry without sacrificing
  lifetime return or rolling risk-adjusted performance
- Branch policy: create a new branch from `main`; do not continue tuning the
  failed fixed-partial-cash candidate

## Non-advisory notice

This is an educational research plan, not financial advice. Passing historical
gates would not guarantee future profitability, a drawdown limit, or
outperformance.

## Problem statement

The prior learnable-exposure experiment made cash a trainable action, but the
selected policy converged to roughly 27% stock exposure. It reduced the
2007-2009 crash loss while remaining too defensive during recovery. Across 500
paired checkpoints, only 5 passed all existing guardrails.

The failure is not evidence that cash can never be useful. It is evidence that
cash support alone does not solve the dynamic problem. The next experiment must
answer:

```text
When should exposure fall?
By how much should it fall?
When should exposure recover?
Does the complete decision outperform buy-and-hold and stock-only trading?
```

The implementation must not be tuned to the prior development outcomes.

## Primary objectives

A promotable candidate must demonstrate all of the following on preregistered
development data:

1. **Dynamic protection:** materially reduce the depth and/or duration of
   extreme drawdowns relative to the fixed stock-selection policy.
2. **Recovery:** regain exposure and participate in the recovery without
   remaining permanently defensive.
3. **Lifetime value:** exceed both:
   - the fixed buy-and-hold benchmark; and
   - the fixed-exposure traded stock-selection control.
4. **Rolling risk consistency:** for every registered completed rolling
   36-month window ending from 2007 onward:
   - candidate rolling Sharpe is at least the B&H rolling Sharpe; and
   - candidate rolling Sortino is at least the B&H rolling Sortino.
5. **Required stress coverage:** include explicit windows ending during and
   after:
   - 2008;
   - 2009 recovery;
   - 2010 recovery;
   - 2015;
   - 2020; and
   - 2021-2022.
6. **Robustness:** the result must not depend on one favorable seed, epoch, or
   selected stock universe.

These are deliberately stricter than the failed experiment. Development data
must pass before any clean-source holdout is considered.

## Preregistered benchmark decisions

Before implementation:

1. Select a fixed, investable broad-market B&H instrument or clearly defined
   point-in-time benchmark portfolio.
2. Record its symbol, source, start/end dates, missing-price policy, corporate
   action treatment, and transaction-cost assumptions.
3. Freeze B&H rebalance behavior. It may not be selected after viewing the
   candidate result.
4. Keep the current equal-weight eligible-basket B&H path as a secondary
   diagnostic unless a fixed broad-market source is unavailable.
5. Use the same costs and execution-date convention for B&H and traded
   portfolios wherever the benchmark can be traded under the simulator.

If a current-symbol universe is the only available B&H proxy, label its
survivorship and membership limitations explicitly; do not present it as a
historical index replication.

## Required controls

Every candidate run must be compared against:

1. **Fixed stock-selection policy:** the current control using the same stocks,
   costs, data, seeds, and split.
2. **Constant cash allocations:** at minimum 0%, 25%, 50%, and 75% cash with
   the same stock-ranking output.
3. **Simple market-timing rule:** a transparent trend/drawdown/breadth rule
   using the same point-in-time market features.
4. **B&H:** the frozen benchmark.
5. **No-trade cash:** diagnostic lower-risk control.

The constant-cash controls are mandatory because the failed candidate was
almost a constant 27% exposure. A learned candidate must outperform its best
comparable constant allocation before dynamic behavior is credited.

## Market-state features

Create a separate market-context representation as of each monthly decision.
Features must use only information known by that date:

### Trend

- broad-market cumulative and annualized returns over 21, 63, 126, and 252
  sessions;
- distance from 21-, 63-, 126-, and 252-session moving averages;
- recent slope and short-versus-long trend spread; and
- eligible-basket and fixed benchmark trend, when both are available.

### Volatility and downside

- realized volatility over 21, 63, and 126 sessions;
- downside volatility and semi-variance;
- lower-tail return frequency; and
- volatility-of-volatility or short-versus-long volatility ratio.

### Drawdown and recovery

- drawdown from rolling 63-, 126-, and 252-session highs;
- sessions since peak;
- drawdown from the all-history high;
- recovery fraction from the most recent trough; and
- current return relative to a preregistered recovery threshold.

### Breadth and dispersion

- fraction above 21-, 63-, and 252-session moving averages;
- fraction with positive 21- and 63-session returns;
- cross-sectional return dispersion;
- upper/lower decile return spread; and
- eligible-universe fraction.

### Account state

- current stock and cash weights;
- prior exposure and turnover;
- recent realized portfolio drawdown;
- cumulative costs; and
- distance to the configured drawdown guardrail.

Do not use future regime labels as features. Missing or delayed benchmark
observations must be explicit and cannot be filled from future sessions.

## Architecture stages

Implement in stages so causal attribution remains possible.

### Stage A: metrics, benchmark, and controls

- Add rolling 36-month metrics and required endpoint coverage.
- Freeze the primary B&H source and all split dates.
- Add the constant-cash and no-trade controls.
- Reproduce the failed selected candidate as an external diagnostic only.
- Prove that all controls use identical fills, costs, and dates.

No learned-market model should be trained in this stage.

### Stage B: simple dynamic rule

Build a transparent rule-based exposure controller from the market features.
Candidate example outputs are discrete 0/K through K/K exposure.

Freeze all thresholds before evaluating the candidate. The purpose is to prove:

- the data contains a usable crash/recovery signal;
- the simulator supports changing exposure;
- the accounting and rolling metrics behave correctly; and
- the learned model has a nontrivial baseline to beat.

### Stage C: learned market-context exposure

Keep the stock ranker unchanged for the first learned dynamic experiment.
Feed the market-context representation to a compact exposure head.

Required head outputs:

- 0 through K target active slots;
- current exposure probability and entropy;
- previous versus proposed exposure change; and
- finite log probability for zero exposure.

Do not add a new stock encoder, new stock labels, or a new attention model in
this stage.

### Stage D: ablations

Test, one at a time:

- trend only;
- drawdown only;
- volatility only;
- breadth only;
- all market context; and
- account state added/removed.

This distinguishes a true market-state contribution from an exposure level or
entropy effect.

### Stage E: richer encoder, only if justified

A causal temporal or attention encoder is permitted only after Stage C improves
simple controls and passes the drawdown and recovery gates. A Transformer alone
is not the first intervention.

## Reward and objective

Preserve the monthly realized log reward and existing stock-ranking losses for
the first dynamic candidate. Add separately identified, bounded penalties:

- excess maximum drawdown;
- drawdown duration or failed recovery;
- undesirable exposure churn;
- excessive transaction costs; and
- rolling Sharpe/Sortino shortfall relative to the fixed B&H benchmark.

The penalty formula must:

- be finite and bounded;
- be evaluated only with point-in-time values;
- exclude locked-holdout dates from optimization;
- be recorded as separate terms in loss and metric outputs; and
- never be tuned after seeing holdout data.

Do not optimize on fixed calendar regime labels directly. Regime labels remain
reporting and evaluation guardrails, not model features or rewards.

## Rolling risk metrics

Calculate monthly returns for each of the following:

- B&H;
- fixed stock-selection control;
- best constant-cash control;
- simple timing rule; and
- learned dynamic candidate.

For every month-end `t` at or after 2007-01-31:

1. use the prior 36 complete monthly returns, including `t`;
2. annualize Sharpe from monthly arithmetic-return mean and sample standard
   deviation;
3. annualize Sortino using the monthly downside series;
4. calculate cumulative return, maximum drawdown, and drawdown duration in the
   same window; and
5. compare the candidate against B&H and the fixed stock-selection control.

The first evaluation point must have 36 complete returns. Metrics should also
be emitted for every required annual endpoint:

- 2008-12-31;
- 2009-12-31;
- 2010-12-31;
- 2015-12-31;
- 2020-12-31;
- 2021-12-31;
- 2022-12-31; and
- every later development year-end.

The implementation must define an explicit numerical tolerance for near-zero
denominators before training. It must not turn undefined or zero-variance
metrics into a pass.

## Pre-registered promotion gates

### Hard rejection

Reject the candidate immediately if:

- it is effectively constant exposure, defined before training using maximum
  exposure variability and transition counts;
- it depends on one seed or epoch;
- it breaches integer-share, fill, data-quality, or cost invariants;
- any rolling B&H Sharpe or Sortino requirement cannot be computed without
  future information; or
- a checkpoint or hyperparameter is selected using locked-holdout results.

### Development pass

The proposed candidate passes development only if:

1. every required completed 36-month window has candidate Sharpe and Sortino
   at least as high as B&H;
2. terminal value exceeds B&H and the fixed stock-selection control over the
   registered evaluation history;
3. 2007-2009 drawdown is materially lower than fixed stock selection and
   drawdown improvement persists through a defined recovery window;
4. the 2009-2010 recovery retains at least 90% of the fixed control's
   compounded return;
5. maximum drawdown is lower than the best constant-cash control or the
   candidate provides superior terminal value at no worse drawdown;
6. candidate exposure varies dynamically and transitions in both directions;
7. all seeds and splits are reported without dropping failures; and
8. the candidate outperforms the transparent timing rule or demonstrates a
   preregistered risk-adjusted improvement over it.

If these conditions are mutually infeasible, the plan fails honestly rather
than weakening gates after inspecting results.

## Split protocol

Primary analysis should preserve a model trained through 2006 for the
2007-2023 sequence so 2008, the 2009-2010 recovery, 2015, 2020, and 2021-2022
remain out-of-sample with respect to that fixed training cutoff.

Supplementary nested splits may test later training through 2008, 2010, 2012,
and 2014, but they must be clearly labeled as separate sensitivity analyses.
They cannot replace the fixed-cutoff 2008 test.

The final two complete panel years remain locked holdout. A holdout run
requires:

- approved frozen code and config;
- clean source checkout;
- complete development pass;
- immutable benchmark and gates; and
- `holdout_approved = true`.

## Required outputs

For every seed, epoch, control, and split:

- monthly portfolio value and actual/desired exposure;
- drawdown and underwater duration;
- rolling 36-month Sharpe and Sortino;
- rolling B&H and control comparisons;
- terminal value, CAGR, Sortino, Sharpe, and maximum drawdown;
- exposure transition counts and exposure-level histogram;
- market-context values used at each decision;
- component reward/loss terms;
- transaction costs and unavailable fills; and
- candidate, B&H, fixed control, constant-cash, and timing-rule overlays.

The primary plot must show:

1. normalized account value;
2. drawdown;
3. rolling 36-month Sharpe and Sortino;
4. stock/cash exposure; and
5. preregistered crisis/recovery windows.

## Analysis sequence

1. Verify B&H and data provenance.
2. Implement and test rolling metrics without changing model code.
3. Add constant-cash and rule-based controls.
4. Reproduce a failed prior selected checkpoint as a baseline overlay.
5. Freeze market features and ablations.
6. Run smoke tests for 2008, 2009-2010, and a recovery transition.
7. Run paired development training.
8. Audit all windows and seeds.
9. Reject, revise in a new preregistered plan, or approve a holdout run.
10. Record a negative or positive final session summary.

## Definition of done

The follow-up experiment is complete when the repository contains:

- frozen configs and benchmark provenance;
- focused tests for causality and rolling metrics;
- all required controls;
- reproducible paired runs and analysis scripts;
- a complete positive or negative development summary; and
- either a rejected candidate or an approved holdout result.

It is not complete merely because a cash head trains or a single selected epoch
looks good.
