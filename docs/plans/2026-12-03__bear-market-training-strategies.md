# Bear-market training improvement strategies

- Date: 2026-12-03
- Status: planning only; no implementation approval
- Scope: improve downside resilience without sacrificing bull-market
  performance
- Primary recommendation: implement Strategy 1 first; use Strategy 2 as a
  likely co-requirement, then test Strategy 3 only as an isolated ablation

## Decision summary

The current traded model can lose much more than buy-and-hold during severe
declines because its training action does not match its production action.
Training samples a Plackett-Luce portfolio from every positive sigmoid
probability with a threshold of zero and normally selects exactly `K` stocks
([`training.py`](../../pytaaadl_rl/training.py)). Inference instead uses
`minimum_selection_probability`, permits fewer than `K` stocks, and permits a
successful `ALL_CASH` selection
([`selection.py`](../../pytaaadl_rl/selection.py)). In the current tagged
configuration the inference threshold is `0.55`
([`rl-experiment-Pp75.toml`](../../rl-experiment-Pp75.toml)).

The largest structural problem is therefore not merely insufficient
exploration. The training policy does not receive policy-gradient
credit for a cash or reduced-exposure decision. A policy can still change
its threshold-crossing probabilities through BCE and ranking losses, but its
sampled portfolio objective cannot directly learn when not to invest.

This plan proposes exactly three strategies:

1. add an explicitly learnable cash/exposure action;
2. add point-in-time market-regime context and regime-balanced importance
   weighting;
3. replace the overlapping risk bonus with a bounded downside objective.

The three estimates below are research forecasts, not measured or calibrated
probabilities. No repository artifact supports a 70% probability that any
standalone strategy will produce the requested long-horizon gain.

## Independent two-agent review

A second Copilot agent reviewed the code, the tagged configuration, and the
three proposed strategies. The planner and independent reviewer iterated to
the following bounded estimates.

| Strategy | Planner estimate | Independent reviewer | Agreed planning range |
| --- | ---: | ---: | ---: |
| 1. Learnable cash/exposure action | 42% | 40% | 35-50% |
| 2. Regime context and balanced weighting | 35% | 32% | 25-40% |
| 3. Bounded downside objective | 25% | 22% | 20-30% |

Here, the probability means:

> the probability that a well-executed standalone strategy increases
> out-of-sample 25-year cumulative terminal traded value by at least 20%
> relative to the current method, while bull-period compounded return remains
> at least 90% of the current method.

The requested condition was not met: neither agent is at least 70% confident
that any strategy has at least a 70% probability of achieving that result.
The maximum agreed point estimate is 40-42%. Claiming otherwise would
manufacture confidence from no 25-year out-of-sample evidence.

What both agents do agree on with at least 70% confidence is that:

- the current train/inference action mismatch is real;
- Strategy 1 is the most causally aligned intervention;
- Strategy 2 will be substantially less useful until the policy can receive
  gradient for cash or exposure decisions;
- the estimates are too uncertain to be used as performance promises;
- a result must be promoted only after a preregistered rolling-origin
  evaluation, not after tuning on the current development years.

## Strategy 1: explicit learnable cash or exposure action

### Proposed change

Give the policy an explicit, stochastic exposure decision in training:

```text
exposure in {0/K, 1/K, ..., K/K}
then select that many stocks with Plackett-Luce sampling
```

An equivalent compact design is an exposure head with a categorical
distribution and a conditional stock-ranking sampler. `0/K` is a genuine
action whose log probability enters the policy-gradient term. Inference uses
the corresponding deterministic exposure rule, not a separate probability
threshold whose behavior cannot be sampled during training.

The exposure policy needs a market-wide state. At minimum, calculate past-only
broad-market or eligible-basket trend, breadth, realized volatility, and
drawdown. Do not use future benchmark outcomes.

### Strengths

- Directly repairs the training/inference action-space mismatch.
- Gives bearish behavior explicit credit when avoiding losses and explicit
  blame when missing recoveries.
- Supports partial cash rather than forcing a binary all-stock/all-cash choice.
- Keeps the existing stock encoder and pairwise ranking objective useful.
- Aligns REINFORCE with whole-account, cost-aware accounting.

### Weaknesses

- Monthly training provides few independent decisions, so REINFORCE variance
  will be high.
- A separate exposure head increases optimization and checkpoint complexity.
- Cash can become a local optimum if stock BCE/ranking gradients overwhelm the
  exposure gradient.
- Greedy or quantile inference must be designed and tested separately from
  stochastic training.
- The existing development-validation and adaptive-label feedback can cause
  selection bias unless nested or held out.

### Risks

- Repeated defensive misses after a market trough can erase crisis savings.
- Month-to-month exposure oscillation can increase costs and whipsaw.
- The exposure and stock-selection heads can become poorly calibrated relative
  to each other.
- Changing the action interface can invalidate old checkpoint/resume state.
- A 0% exposure action can receive support only if the accounting path and
  excluded-symbol behavior are also correct.

### Opportunities

- Add entropy regularization or a nonzero final exploration floor only to the
  exposure distribution.
- Add a turnover or hysteresis cost in the sampled environment.
- Learn conservative transitions from risky to cash while requiring stronger
  evidence to re-enter.
- Compare binary cash decisions with a 0-to-`K` exposure ladder; prefer the
  smallest model that improves paired out-of-sample folds.

### Difficulty and implementation notes

- **Difficulty:** high (8/10).
- **Complexity:** high.
- Update the policy output contract, sampled-action type, action log
  probability, checkpoint schema, and resumed-state validation.
- Make all-cash and partial-exposure cases contribute to policy gradient.
- Version the inference decoder and selection interface explicitly.
- Add unit tests for action support, log probabilities, costs, no-stock
  actions, and exposure transitions.
- Run seeded A/B experiments before enabling by default.

### Probability estimate and falsification gate

- Agreed estimate: **35-50%**; point estimate approximately **40%**.
- Reject the strategy if cash/low-exposure actions are inactive on bearish
  decisions, the bear-period compounded result improves in fewer than 3 of 5
  fixed folds, or aggregate bull-period return falls below 90% of the control.

## Strategy 2: point-in-time regime context plus regime-balanced weighting

### Proposed change

Add a versioned market-context vector available at the decision date:

- 21-, 63-, and 252-session basket return;
- 21-session annualized basket volatility;
- fraction of eligible stocks above their 21-, 63-, and 252-session moving
  averages;
- drawdown from the trailing 252-session basket peak;
- recent downside dispersion or lower-tail breadth.

Normalize these values only on the training fold. Pass them through the
global-context branch and retain actual account state as separate inputs.

Then compare:

1. no regime context;
2. regime context only;
3. regime context plus bounded importance weighting for scarce bearish
   decisions.

Do not replay stale REINFORCE trajectories. If episodes are sampled online,
use preregistered per-episode importance weights derived only from the
decision-date state. Clamp weights and report effective sample size.

### Strengths

- Gives the policy information that individual-stock features do not fully
  provide.
- Trend, breadth, volatility, and drawdown are interpretable and available
  before a trading decision.
- Balanced weighting can increase optimization pressure from rare crisis
  observations.
- Context-only can be tested with a moderate architectural change.
- A bull/bear ablation makes failure easier to diagnose than changing several
  objective terms at once.

### Weaknesses

- Oversampling does not create independent historical crisis examples.
- Weighting can overfit 2008-like markets and weaken ordinary bull performance.
- A current symbol list or recomposed eligible basket can be survivorship
  biased.
- Feature correlation and normalization shift can be substantial across
  rolling folds.
- Without Strategy 1, this signal still depends on shifting stock
  probabilities below the inference threshold; it cannot directly learn cash.

### Risks

- Defining a regime with future returns would leak the target.
- Large crisis weights can destabilize REINFORCE gradients.
- The model can specialize to slow crashes and miss abrupt corrections.
- Historical market composition may not match a point-in-time tradable index.
- Validation-based feature or weight tuning can turn this into selection
  bias rather than generalization.

### Opportunities

- Use a market-wide gate to modulate the exposure head from Strategy 1.
- Test symmetric weighting by both bearish and bullish regimes so bull
  robustness is part of the optimization target.
- Report feature importance and performance by transition type: bull, bear,
  trough recovery, and ordinary correction.
- Treat rare-regime performance as a conditional test rather than pooling it
  into a single mean metric.

### Difficulty and implementation notes

- **Difficulty:** medium (6/10).
- **Complexity:** moderate, with strict data-governance requirements.
- Extend feature construction, normalization, policy dimensions, config,
  manifests, and backward checkpoint compatibility.
- Define and version the basket/regime source.
- Store raw feature values and regime weights in training diagnostics.
- Use one fixed weighting cap and report how often it is reached.
- Run context-only and context-plus-weighting separately.

### Probability estimate and falsification gate

- Agreed estimate: **25-40%**; point estimate approximately **32-35%**.
- Reject the weighted variant unless it outperforms context-only on paired
  bearish folds without reducing aggregate bull return below 90% of control.
  Reject the strategy overall if it improves bear performance in fewer than 3
  of 5 fixed folds.

## Strategy 3: bounded downside-aware portfolio objective

### Proposed change

Replace, rather than stack on top of, the current trajectory-wide risk bonus
with a preregistered, bounded penalty. A suitable first experiment is:

```text
objective_t = absolute cost-aware monthly log return
              - lambda * bounded_excess_drawdown_shortfall_t
```

The drawdown shortfall should be measured from the policy account's running
peak and smoothly bounded, for example with `log1p`, and scaled so its typical
range is comparable to the monthly growth reward. Keep current transaction
costs and turnover accounting. Report terminal value, maximum drawdown,
lower-tail return, CVaR, and negative-month count separately.

Do not call a zero-return cash baseline a new advantage signal: cash already
earns zero in the simulator, so subtracting it from absolute return changes
nothing. The substantive change is the downside or drawdown term.

### Strengths

- Directly targets the reported failure mode.
- Penalizes persistent capital loss rather than only monthly volatility.
- Bounded penalties avoid extreme values from near-zero downside deviation.
- Lower implementation risk than a new action-space design.
- Produces interpretable pre-registered ablations for one coefficient.

### Weaknesses

- It does not create a learnable all-cash action.
- Drawdown and CVaR estimates are noisy with few monthly crisis decisions.
- The optimizer can become too defensive around troughs and miss bull
  recoveries.
- Existing checkpoint and adaptive-threshold selection already depend on
  risk-oriented metrics, so another risk term can duplicate rather than add
  information.
- A drawdown penalty can penalize temporary bull-market volatility and
  discourage participation.

### Risks

- Coefficient tuning can overfit the small number of bear regimes.
- Combining drawdown, Sortino, and excess-return terms makes attribution
  ambiguous.
- A bounded transform can underweight the most damaging tail events.
- A long-horizon bonus added identically to every step can provide poor
  temporal credit assignment.

### Opportunities

- Use delayed or rolling return-to-go for a penalty attributable to the
  action that created exposure.
- Test a one-sided drawdown threshold so ordinary volatility is unaffected.
- Pair the objective with Strategy 1 so the exposure head has both downside
  and recovery information.
- Use CVaR only as a reporting and checkpoint constraint after a simpler
  drawdown experiment has passed.

### Difficulty and implementation notes

- **Difficulty:** medium (4/10 for an isolated reward experiment; 6/10 once
  checkpoint and adaptive-threshold logic are included).
- **Complexity:** moderate.
- Version the reward and scoring contract in config and checkpoints.
- Log unscaled components and gradient contributions, including existing
  probability and ranking losses.
- Test finite behavior with zero, flat, continuously rising, and crashing
  account paths.
- Test one coefficient per run; do not tune multiple risk terms jointly on
  the same validation set.

### Probability estimate and falsification gate

- Agreed estimate: **20-30%**; point estimate approximately **22-25%**.
- Reject the experiment if median maximum drawdown or lower-tail return does
  not improve, if terminal value improves in fewer than 3 of 5 folds, or if
  aggregate bull-period return is below 90% of control.

## Recommended experiment order

1. **Baseline freeze:** record the current config hash, data hashes, fixed
   seed set, checkpoint-selection policy, and per-regime metrics.
2. **Strategy 1 A/B:** compare the existing fixed-`K` sampler with learnable
   exposure and otherwise identical data, objective, and seeds.
3. **Exposure plus context:** add Strategy 2 only after Strategy 1 creates a
   real cash gradient path; isolate context-only before adding weighting.
4. **Objective ablation:** replace the current trajectory risk bonus with
   Strategy 3 for one fixed coefficient; do not stack objectives.
5. **Promotion gate:** promote only a result that passes fixed rolling-origin
   folds and a final untouched holdout.

## Evidence needed before assigning a 70% probability

A credible 70% claim should be earned only after all of the following:

- fixed, point-in-time data and no full-history checkpoint peeking;
- rolling-origin folds covering multiple independent decline/recovery types;
- identical seed sets and paired bootstrap or block-bootstrap comparisons;
- an untouched final holdout;
- explicit bull, bear, and transition-period results;
- terminal traded value, drawdown, lower-tail return, turnover, costs, and cash
  exposure reported together;
- no tuning after the holdout is opened;
- a preregistered 20% terminal-value superiority test;
- at least 70% of blocked resamples and a clear majority of rolling folds
  meeting the required 20% improvement without violating the bull constraint.

Until then, the correct forecast is the conservative range above, not a 70%
success probability.
