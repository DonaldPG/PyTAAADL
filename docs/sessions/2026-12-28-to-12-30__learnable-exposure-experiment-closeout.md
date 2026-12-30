# Learnable exposure experiment: implementation, analysis, and closeout

Dates: 2026-12-28 through 2026-12-30

## Scope

This multi-session summary closes the
`experiment/learnable-exposure` branch. The branch implemented the option
`training.exposure_mode = "learned"`, ran five paired chronological
development splits, compared fixed and learned exposure, generated
buy-and-hold/control/candidate plots, and evaluated the result against the
preregistered research gates.

The experiment is complete as a negative result. It is not promoted for
trading, recommendation generation, or locked-holdout tuning.

This is educational research, not financial advice. A backtest does not prove
future profitability, predict a drawdown, or guarantee a return above a
benchmark.

## User objective

The intended user-level result was a stock portfolio that could:

1. detect deteriorating market conditions early enough to reduce stock
   exposure;
2. protect capital during deep declines such as 2008;
3. re-enter during recovery and bull markets;
4. exceed both a fixed buy-and-hold benchmark and the existing traded
   stock-selection policy over a lifetime backtest; and
5. maintain rolling three-year Sharpe and Sortino ratios at least as high as
   buy-and-hold throughout the evaluation history, including 2007 through
   2010.

## Implemented experiment

The implementation added a categorical exposure head with `K + 1` outcomes:
zero through `K` active conceptual stock slots. During training, it sampled an
exposure level and then sampled exactly that many stocks. During deterministic
evaluation, it selected the highest-probability supported exposure level.
Whole-share accounting, modeled transaction costs, unavailable fills, and the
existing stock-ranking losses remained active.

The original strategy and implementation are recorded in:

- [Bear-market training strategy decision](../plans/2026-12-03__bear-market-training-strategies.md);
- [Learnable long/cash exposure implementation plan](../plans/2026-12-04__bear-market-downside-learning-plan.md); and
- [Learnable cash and partial-portfolio exposure implementation](./2026-12-28__learnable-cash-and-partial-exposure-implementation.md).

The branch fixed an earlier action-space mismatch by giving all-cash and
partial-cash actions a real log probability and policy-gradient path. This
technical result is valid. The question that remained was whether the learned
behavior satisfied the economic and risk objective.

## What the model actually used

The exposure head received only three point-in-time account-state values:

- current cash fraction;
- eligible-universe fraction; and
- prior monthly turnover.

It did not receive explicit market trend, volatility, drawdown, breadth,
cross-sectional dispersion, lower-tail behavior, or a regime label. The
preregistered bull, neutral, and bear dates were report and guardrail windows,
not inputs.

This limitation is central to the closeout result. The model had a way to hold
cash, but it did not have a direct market-state representation from which to
learn when to reduce exposure and when to increase it again.

## Paired-split results

Five control/candidate pairs completed. Every comparison selected seed 85 and
evaluated 100 candidate/control seed-epoch rows.

| Split | Training | Validation | Selected epoch | Guardrail passes | Control max DD | Candidate max DD | Candidate mean exposure |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 01 | 2004-2006 | 2007-2023 | 79 | 0/100 | -59.68% | -25.54% | 27.27% |
| 02 | 2004-2008 | 2009-2023 | 59 | 0/100 | -51.62% | -28.60% | 27.27% |
| 03 | 2004-2010 | 2011-2023 | 28 | 0/100 | -2.18% | -30.49% | 27.27% |
| 04 | 2004-2012 | 2013-2023 | 36 | 1/100 | -49.39% | -32.77% | 27.27% |
| 05 | 2004-2014 | 2015-2023 | 39 | 4/100 | -62.56% | -25.39% | 27.27% |

Across 500 paired checkpoints, 5 passed every registered guardrail:
1% total. The stated promotion criterion required at least 4 of 5 paired
splits and at least 90% retention of the control return in bull and neutral
windows while improving bear behavior. That criterion was not met.

## Split 01: the 2008 test

Split 01 was the most direct test of the original defensive objective because
training ended in 2006 and the 2007-2009 financial crisis was unseen development
data.

For the selected candidate and control:

| Metric | Fixed control | Learned exposure |
| --- | ---: | ---: |
| Validation terminal value | $14.25M | $2.43M |
| Validation maximum drawdown | -59.68% | -25.54% |
| 2007-2009 bear return | -39.85% | +3.74% |
| Bear-window maximum drawdown | -43.49% | -23.13% |
| Bull-window 01 return | 349.30% | 63.79% |
| Mean stock exposure | 100.00% | 27.27% |

The learned portfolio protected capital during 2008, but the protection did
not result from a dynamic switch. The candidate used approximately 3 of 11
slots in all 204 partial-cash decisions. It was already defensive before the
crash and remained defensive during the recovery.

The result therefore passed the local bear-loss objective and failed the
re-entry objective. In the recovery window, it retained only 36.45% of the
control's compounded return, below the 90% guardrail.

## Full-history comparison

The generated plots compared:

1. the existing eligible-basket buy-and-hold baseline;
2. the fixed-exposure traded stock-selection policy; and
3. the learned partial-cash policy.

The full-history values are exploratory because some periods are training or
selection data. Selected results were:

| Split | Eligible basket terminal | Fixed control terminal | Learned terminal | Eligible B&H max DD | Fixed max DD | Learned max DD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | $3.58M | $62.39M | $7.02M | -52.95% | -79.86% | -39.96% |
| 02 | $3.58M | $53.46M | $2.29M | -52.95% | -75.27% | -38.30% |
| 03 | $3.58M | $0.30M | $2.22M | -52.95% | -28.63% | -39.84% |
| 04 | $3.58M | $17.67M | $1.58M | -52.95% | -51.29% | -43.34% |
| 05 | $3.58M | $50.96M | $3.39M | -52.95% | -79.94% | -42.28% |

The learned candidate beat the eligible-basket terminal value in split 01 but
not the fixed control. It was below the eligible basket in splits 02, 03, 04,
and 05. A lower drawdown therefore did not translate into robust terminal
outperformance.

## Analysis and observations

### Positive evidence

- A separate cash action is technically valid and backward-compatible.
- Zero, partial, and full exposure are legal stochastic and deterministic
  actions.
- All-cash actions receive finite, nonzero policy-gradient credit.
- Partial cash reduced severe drawdown in several unseen or development
  periods.
- Turnover and cumulative costs were often substantially lower.
- Split 01 demonstrates that a defensive exposure level can protect against a
  2008-style decline.

### Negative evidence

- The candidate converged to a near-constant defensive allocation rather than
  learning market timing.
- It did not detect a crash from explicit market state.
- It did not reliably re-enter after the crash.
- Lifetime terminal performance usually lagged the fixed stock-selection
  control and often lagged the eligible basket.
- The 1% aggregate guardrail pass rate is not robust evidence.
- Split 03 was an abnormal control comparison because the selected control
  itself held nearly all cash.
- The candidate's fixed 27.27% exposure explains much of the result, making
  simple constant-exposure controls necessary for future attribution.
- Rolling three-year Sharpe and Sortino requirements were not implemented as
  promotion gates.
- The existing eligible basket is an experimental simulation baseline, not a
  preregistered investable broad-market benchmark.

## Conclusions

The experiment's method is not useful as a promotable dynamic exposure policy.
It satisfies neither the desired dynamic behavior nor the desired lifetime
performance.

It should be retained as a negative-result experiment because it established
several useful boundaries:

1. Adding a cash action is not sufficient; the exposure head needs relevant
   point-in-time market-state inputs.
2. A policy that is always defensive can protect 2008 and still fail because
   it gives up the recovery.
3. Terminal value, drawdown, and rolling risk must be evaluated together.
4. Fixed bull and bear period return retention is not strong enough without
   rolling-window consistency.
5. Constant-cash and simple market-timing baselines are required to determine
   whether a learned model adds value.

## Recommendation

Do not promote, holdout-test, or use this learned exposure candidate for
recommendations.

Keep the cash-action machinery, accounting path, paired-split scripts, and
comparison/reporting patterns available for possible reuse, but begin a
separate experiment if dynamic exposure remains an objective. The replacement
must use:

- explicit market trend, volatility, drawdown, breadth, and dispersion inputs;
- a drawdown- and recovery-aware objective;
- constant-cash and rule-based timing controls;
- a fixed, preregistered buy-and-hold benchmark;
- lifetime outperformance requirements for both B&H and fixed stock selection;
  and
- rolling three-year Sharpe and Sortino guardrails from 2007 onward, including
  explicit 2008, recovery-through-2009, and recovery-through-2010 endpoints.

The proposed follow-up is documented in
[Dynamic exposure and rolling-risk experiment plan](../plans/2026-12-30__dynamic-exposure-and-rolling-risk-plan.md).

## Branch and artifact disposition

The implementation and analysis tooling remain on
`experiment/learnable-exposure`. The experiment was closed without promotion.
Large generated control, candidate, and comparison artifacts were removed from
the external `pyTAAA_runs/learnable*` directories after the result was
recorded. The reproducible configuration, implementation, tests, scripts, and
this negative-result summary remain the durable evidence.

## Validation

Before closeout:

- the focused scenario-reporting test passed;
- changed Python files compiled;
- Bash scripts passed syntax validation;
- all five paired comparison commands completed;
- five three-way plot outputs were valid PNG files; and
- generated comparison CSVs were inspected for the selected seed and epoch.

No locked-holdout run was approved or used.
