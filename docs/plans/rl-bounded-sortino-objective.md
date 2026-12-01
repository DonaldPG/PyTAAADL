# Bounded Sortino and Optional Excess-Cash Penalty

## Status and recommendation

Research and implementation plan, researched on 2026-12-01. Logit ranking and
the interim square-root Sortino scoring described below are implemented; the
capped objective and temperature proposals remain unimplemented. This is
experimental methodology, not financial advice.

Implementation order:

1. **First update (implemented): expose logits and rank by them, only.** Preserve existing
   probability filtering and training behavior. Do not introduce temperature,
   capped Sortino, or a cash penalty in this update.
2. **Interim update (implemented):** use account value times signed square-root
   Sortino for the development checkpoint gate and calibration ranking. Keep
   raw ratios in reports. This compresses high ratios but is not a cap.
   The proposed capped objective below remains a separate future experiment.
3. Consider temperature calibration or a cash penalty as separate experiments,
   only after ranking is fixed and diagnostics justify them.

There is no universal upper bound of 3 for Sortino. None of the references below
prescribes clipping at 3. CFI gives 2 or above as a favorable rule of thumb and
emphasizes multi-year/full-cycle measurement [1]. A cap of 3 is therefore a
project-specific saturation hyperparameter, not a financial validity rule.
Compare caps of 2, 3, and 5 on permitted chronological calibration data.

## First update: expose logits and rank by them

**Bottom line:** expose the model's pre-sigmoid logits and use them to rank
qualifying stocks. Assess calibration and consider fitted temperature scaling
later; temperature is not part of this first implementation.

Before this update, the [model](../../pytaaadl_rl/policy.py) returned only
sigmoid probabilities, and the [selector](../../pytaaadl_rl/selection.py)
ranked by probability and then alphabetically by symbol. Distinct large logits can round to identical
`1.0` float32 probabilities, causing the alphabetical tie-breaker to determine
which stocks fill the available `number_stocks` slots.

Scope of the implemented first code update:

1. Expose pre-sigmoid logits while preserving existing probability outputs and
   compatible callers.
2. Keep eligibility and strict `minimum_selection_probability` filtering based
   on the existing, unmodified sigmoid probabilities.
3. Rank qualifying stocks by descending logits in deterministic calibration,
   development backtests, evaluation, and recommendation paths. Use the existing
   alphabetical tie-breaker only when logits themselves are equal.
4. Preserve stock/logit/probability alignment through eligibility masks and
   candidate filtering.
5. Leave training losses, stochastic action sampling, probability thresholds,
   Sortino calculations, checkpoint objective formulas, and adaptive-threshold
   rules unchanged. Selected portfolios and downstream metrics may change
   because formerly saturated probability ties now use model scores.

Focused validation should show that distinct logits such as `20`, `24`, and
`28` remain correctly ordered even when their float32 sigmoid probabilities
are all exactly `1.0`; that genuine equal-logit ties remain deterministic; and
that probability filtering and ordinary nonsaturated ranking are preserved.

### Temperature review and conclusion

For an independent binary stock prediction, temperature uses
`p = sigmoid(logit / T)`, with `T > 0`. Values above 1 soften probabilities
toward 0.5; values below 1 sharpen them toward 0 and 1. Applying temperature
before sigmoid can reduce numerical saturation, but cannot recover information
from probabilities already rounded to `1.0`.

Sigmoid with any shared positive temperature is mathematically strictly
increasing, so ranking by logits preserves its intended ordering without
sigmoid-rounding ties. Equal logits still tie, and distinct logits do not prove
economically meaningful predictive differences.

At the current strict probability cutoff of `0.5`, temperature preserves
qualification mathematically because `sigmoid(logit / T) > 0.5` exactly when
`logit > 0`. Other probability cutoffs need separate consideration.

Guo et al. [5] support testing post-training temperature scaling for confidence
calibration: freeze the model and fit a positive temperature using classification
log loss on chronological calibration data, not the locked holdout. Their
results do not establish effectiveness for this financial policy. A fixed
training-time temperature is not a hard anti-saturation constraint because the
network can learn larger logits. Sampling temperature controls exploration,
not deterministic inference ties or event-probability calibration.

Do not hard-clip probabilities to `0.99`, which creates additional ties, or
replace independent stock sigmoids with a cross-stock softmax: multiple stocks
can simultaneously beat `threshold_percent`, so their event probabilities need
not sum to one.

## What the current code does

- [Training](../../pytaaadl_rl/training.py) computes an episode bonus as a signed
  `log1p` of terminal account multiple times the selected risk ratio. A signed
  logarithm compresses a score but does **not** mathematically bound it.
- [Calibration and experiment control](../../pytaaadl_rl/experiments.py) use
  account value times signed square-root Sortino for calibration ranking and
  the development-year checkpoint gate; Sharpe scoring remains value times raw
  Sharpe. Negative Sortino uses `-sqrt(abs(sortino))`. Adaptive labels still
  respond to raw ratio highs, and the episode training bonus is unchanged.
  Existing raw-product Sortino checkpoints cannot be resumed under this scoring
  method. Square-root compression is unbounded, not the proposed cap.
- Training and [evaluation](../../pytaaadl_rl/evaluation.py) use
  `sqrt(mean(negative_monthly_returns**2))` as downside deviation, with a zero
  target return. Tiny losses make the denominator tiny even when it is nonzero.
  Exactly zero downside is handled differently across paths: calibration uses
  `None`, the episode bonus uses zero, and account metrics report zero.
- The displayed development year influences checkpoint eligibility. It is
  already a tuning signal, not independent evidence of generalization.

The supplied stdout does not establish that the policy holds too much cash.
For example, eleven monthly returns of `+2.5%` and one of `-0.015%` produce
Sortino about `528.949` under the current formula without any cash assumption.
Inspect monthly returns, downside deviation, negative-month count, actual
post-fill cash weights, and exposure before attributing the result to cash.

Uniformly scaling a fixed return series toward cash at a zero target scales
both its mean and downside deviation, leaving Sortino unchanged (ignoring
costs). Selectively avoiding losing months can change it substantially.

### Cash and risk-free benchmarks

Gross invested-stock diagnostics were tried and removed; current reporting
uses whole-account metrics. Excluding all-cash periods would make an
invested-only ratio conditional on invested periods rather than a complete
calendar-year strategy return.

Sharpe's framework uses return relative to a benchmark, often a risk-free
rate [6]; cash actually earns zero in this simulator, which is not necessarily
the same as an external risk-free rate. Subtracting a benchmark does not credit
interest to cash. A fixed positive stock weight and zero-interest cash with a
zero target scale both return and downside deviation equally, leaving the ratio
unchanged; changing exposure can change it. Cash exclusion cannot cure
near-zero-denominator ratios. CFA Institute highlights the importance of
understanding holdings- and transaction-based attribution [7]; gross
invested-stock performance must not be confused with net whole-account
performance.

### Metric-definition caution

Empyrical's implementation includes zero shortfalls for above-target periods
when averaging squared shortfalls [2]:

```text
excess_t = monthly_return_t - monthly_target_t
downside = sqrt(mean(min(excess_t, 0)**2))  # average over all months
sortino = sqrt(12) * mean(excess_t) / downside
```

The repository instead averages only over negative months. Switching to the
all-month convention reduces the denominator for a series with both positive
and negative months and can make Sortino **larger**, not smaller. Treat that
as a separately versioned metric migration, not as the fix for the outliers.
Keep monthly targets and annualization consistent. Do not equate the classifier's
`strategy.threshold_percent` with the Sortino minimum acceptable return.

## Later update: suggested capped-Sortino objective

Defer this objective change until the logit-ranking update has been implemented
and validated. It can be addressed in a continued or separate session.

Prefer an additive objective over `policy_value * signed_sqrt(sortino)`.
Multiplication reverses the preference for higher account values when Sortino
is negative, even with the signed square root.
For equal-duration episodes, propose:

```python
# Sketch only: validate finite inputs, positive values, and months > 0 first.
annual_log_growth = (12.0 / months) * math.log(policy_value / initial_value)
sortino_utility = min(raw_sortino, 3.0)
mean_excess_cash = sum(max(c - 0.20, 0.0) for c in cash_weights) / months
score = annual_log_growth + 0.02 * sortino_utility - cash_weight * mean_excess_cash
```

Use `cash_weight = 0.0` in the first cap-only experiment. Test `0.02` separately.
The numerical weights and 20% allowance are starting hypotheses, not sourced
industry defaults. At weight `0.02`, each Sortino unit below the cap earns
0.02 annual log-return units; the positive Sortino bonus cannot exceed 0.06.
Negative ratios remain negative, with no lower clipping to hide poor results.

Properties:

- Higher value always improves the score at fixed Sortino and cash exposure.
- Higher Sortino improves the score until 3; 45 and 455 receive equal utility.
- Above-cap ratios are not penalized. Penalizing `max(S - 3, 0)` could reward
  adding losses merely to bring a very good measured ratio below 3.
- The optimized contribution is at most 3; the raw ratio can still exceed 3.
  This does not claim that a genuine financial ratio must be less than 3.

For the supplied rounded stdout values, assuming 12 months and zero cash penalty:

| Epoch | Policy value | Raw Sortino | Capped utility | Proposed score |
| --- | ---: | ---: | ---: | ---: |
| 33 | 116,738 | 235.156 | 3.000 | 0.214762 |
| 34 | 115,785 | 45.275 | 3.000 | 0.206565 |
| 37 | 122,961 | 313.266 | 3.000 | 0.266697 |
| 38 | 134,506 | 455.701 | 3.000 | 0.356439 |

These are illustrative arithmetic checks, not recomputed backtests.

### Undefined or weakly estimated ratios

Do not silently map missing/non-finite raw ratios to the cap. Preserve a nullable
raw metric with an explicit reason such as `no_downside_observations`, and retain
sample and negative-month counts. For a finite, nonempty return series with
exactly zero downside, an explicit proposed fallback is zero **risk bonus**:
rank using growth minus the cash penalty and log that Sortino was unavailable.
This is not a reported Sortino of zero. Other non-finite inputs invalidate the
score and must raise or emit the existing explicit error.

This fallback is discontinuous at zero downside. A separately tested alternative
is a documented economic downside floor, for example 1% annualized, applied only
to the optimization denominator before clipping. Unlike a machine epsilon, that
floor has interpretable units. Its magnitude is another calibration choice; keep
the unfloored raw ratio and a `floor_applied` diagnostic. Neither this floor nor
the cap makes a one-year estimate statistically reliable.

## Cash penalty: soft preference, not forced investment

Cvxportfolio describes soft inequality constraints as a positive-part violation
penalty [3]. Applying that pattern to `cash_fraction <= allowance` gives:

```text
excess_cash_t = max(actual_post_fill_cash_fraction_t - allowance, 0)
cash_penalty = lambda_cash * mean(excess_cash_t)
```

Use actual cash divided by post-fill account value, not just unfilled-slot count:
whole-share rounding and transaction costs affect executable exposure. With
allowance `0.20` and annual-objective weight `0.02`, constant 80% cash costs
`0.012` score units; 10% cash costs zero. For irregular periods, use duration
weights and consistent elapsed-time annualization.

Keep the penalty in the objective, not in simulated dollar balances, returns,
or costs: it is an exposure preference, not an actual brokerage fee. Cash
remains legal, including all-cash decisions when nothing qualifies. Do not
lower the production probability threshold or bypass eligibility rules to
force investment. A very large penalty can push investment in losing regimes.

**Important current limitation:** [action sampling](../../pytaaadl_rl/policy.py)
samples a fixed `min(K, candidate_count)` stocks; training uses a zero exploration
threshold, and [the trainer](../../pytaaadl_rl/training.py) excludes all-cash
actions from its active policy-gradient terms. Cash/stop allocation is not a
learnable sampled action. A cash penalty can affect checkpoint ranking and
preferences among stock selections, but cannot directly teach a missing
cash-versus-invest decision or reliably lift probabilities across the
deterministic deployment threshold.

After the logit-ranking update, start objective experiments with cap-only scoring
and cash diagnostics. If a learnable exposure
preference is required, propose a separate explicit cash/stop or invested-slot
count action with its correct log probability. That is a larger policy change,
not a penalty-only patch; validate it independently.

## Implementation boundaries for the later capped-Sortino update

These steps are not part of the first, logit-ranking-only update. A cash penalty
remains a separate experiment, disabled in the initial capped-Sortino update.

1. Define one shared, validated scoring helper for growth, capped risk utility,
   optional cash penalty, and explicit unavailable-metric handling.
2. Replace the signed-log product episode bonus with this score as a detached
   REINFORCE advantage bonus. Keep existing base return-to-go and auxiliary BCE
   initially; log their relative scales. Include the cash penalty only once,
   not in both base monthly rewards and the episode score.
3. Use the same score definition for calibration ranking and the development
   checkpoint-saving gate. Do not retain raw Sortino as a tie-breaker after
   saturation; prefer higher growth and then existing non-risk tie-breakers.
4. For adaptive labels, compare capped risk utilities for both policy and basket;
   track capped highs with strict comparison. Once at 3, higher raw ratios must
   not reset patience or raise the label threshold. Preserve current
   patience-driven threshold decreases; log raw and capped comparisons.
5. Add separate raw Sortino, effective utility, objective components, mean cash,
   all-cash count, downside deviation, and negative-month count to artifacts and
   progress diagnostics. Keep raw financial returns unchanged.
6. Add validated config fields and persist a scoring-version identifier in
   checkpoints/manifests. Old selected-checkpoint scores and adaptive high-water
   marks are incompatible; start a new run rather than silently resuming.

## Later objective validation and experiment design

- Unit tests: finite ratios 1, 2, 3, 45, and 455; unchanged raw diagnostics;
  increasing value at negative Sortino; missing/zero downside; non-finite
  inputs; cash below/at/above allowance; rounding residuals; all-cash episodes.
- Integration tests: episode bonus, calibration ranking, checkpoint gate,
  adaptive highs/patience, and saved/resumed state use the intended scoring
  version. A larger raw ratio above the cap cannot win a score tie.
- Compare existing objective, cap-only additive objective, and cap plus cash
  penalty with identical chronological splits, costs, and multiple fixed seeds.
  Report value, drawdown, raw Sortino, negative-month count, turnover, actual cash,
  and selection coverage. SB3 recommends separate evaluation and multiple runs,
  and warns that reward modifications can distort evaluation [4].
- Tune on calibration only. Because the current development year gates saving,
  do not call it independent test performance. Leave the locked holdout untouched
  until the objective, selection procedure, and candidates are frozen.

The illustrative objective arithmetic and a constructed float32 PyTorch
sigmoid/temperature check were executed during the discussion. The latter
confirmed that logits `20`, `24`, and `28` produced identical `1.0` probabilities
at `T=1` but distinct probabilities at `T=4`; equal logits still tied. No
training, market-data updates, or model selection experiments were performed
for this proposal.

## References consulted

1. [CFI: Sortino Ratio](https://corporatefinanceinstitute.com/resources/wealth-management/sortino-ratio-2/).
   Supports downside-risk interpretation, the favorable-ratio rule of thumb,
   and caution about short samples and illiquid/smoothed prices. It does not
   prescribe a cap of 3; use the explicit Empyrical implementation below for the
   target-shortfall calculation.
2. [Empyrical: `sortino_ratio` and `downside_risk` source](https://quantopian.github.io/empyrical/_modules/empyrical/stats.html#sortino_ratio).
   Concrete reference for minimum acceptable return, annualization, and
   averaging squared shortfalls with zeros for above-target observations.
3. [Cvxportfolio: Soft constraints](https://www.cvxportfolio.com/en/stable/constraints.html#soft-constraints).
   Supports positive-part penalties for inequality violations. The cash
   allowance and coefficient here are an adaptation, not a quoted cash policy.
4. [Stable-Baselines3: Reinforcement Learning Tips and Tricks](https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html).
   Supports multi-seed comparisons, separate evaluation, iterative reward
   engineering, and caution when comparing modified rewards.
5. [Guo et al.: On Calibration of Modern Neural Networks, ICML 2017](https://proceedings.mlr.press/v70/guo17a.html).
   Supports post-training temperature scaling as a method to test for probability
   calibration, not as evidence of improved financial stock ranking. The
   project-specific conclusion is to expose logits and rank by them first:
   shared positive-temperature sigmoid preserves mathematical ordering, while
   ranking logits avoids losing that ordering to saturated probabilities.
   Temperature calibration, training-time temperature, and sampling temperature
   are distinct later considerations; none is included in the first update.
6. [William Sharpe: The Sharpe Ratio](https://web.stanford.edu/~wfsharpe/art/sr/SR.htm).
   Explains differential returns relative to a benchmark, scale independence,
   and combinations of a risky investment with risk-free cash.
7. [CFA Institute: Portfolio Performance Evaluation](https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/portfolio-performance-evaluation).
   Discusses holdings- and transactions-based attribution and the importance of
   understanding how performance measures are constructed.
