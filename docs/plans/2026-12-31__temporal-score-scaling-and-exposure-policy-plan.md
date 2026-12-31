# Plan: temporal score scaling and an explicit long-exposure preference

- Date: 2026-12-31
- Status: proposed experiment plan; implementation not approved
- Tracking: [issue #17](https://github.com/DonaldPG/PyTAAADL/issues/17)
- Scope: frozen long/inverse stock models, causal monthly score-history
  comparisons, a separately testable exposure-decision preference, and
  full-history backtest plots for all 17 x 10 frozen checkpoint pairs
- Audience: an agentic implementation assisting the repository's human author
- Branch policy: use the isolated, maintainer-approved experiment worktree;
  never edit the main or short-only checkout for this experiment
- User-requested default: a rolling two-year comparison, with the length
  controlled by a user-specified variable; one- and three-year comparisons
  must also be supported
- Required final reporting phase: 170 full-date-range pairwise backtest PNGs,
  following the previous `dual-long-inverse-exposure-pairwise` reports.
- This documentation request does not authorize implementation, execution,
  stock-model retraining, or regeneration of existing artifacts.

## Non-advisory notice

This is educational research, not financial advice. Historical results cannot
establish future profitability or guaranteed drawdown protection.

## Problem and research question

The current paired-score controller can remain too defensive. Merely shifting
the inverse logits does not create an explicit long-exposure preference:
same-date cross-sectional standardization cancels a uniform shift, while the
learned mapping has no guaranteed directional response to its remaining raw
features.

The primary question is:

> Can each model's score distribution relative to its own recent history
> improve monthly risk reduction and re-entry, while a separately identified
> policy preference preserves neutral/good-market participation?

The controller should receive explicit evidence about:

1. Each model's current score median relative to its own earlier months.
2. Current raw-score dispersion and the fraction of stocks exceeding that
   model's selection threshold.
3. Whether long conviction is weakening while inverse conviction is
   strengthening.

Here, "conviction" means a model-score diagnostic, not a calibrated probability
that a stock, market, or portfolio will rise or fall.

Keep evidence and preference separate:

- Historical score context describes the observed state.
- The exposure rule expresses how much model evidence is required to leave
  stock slots in cash.

Better context and a larger stock allocation are different outcomes. A higher
return caused solely by holding more stocks is not proof of better timing.

## Decisions already made and proposed defaults

| Decision | Status | Value |
| --- | --- | --- |
| Immediate task | User requested | Write the plan; do not change source code or execute experiments |
| History window | User requested | Two rolling years by default, controlled by a user-specified variable |
| Alternative windows | User requested | Support one and three years; do not assume two is optimal |
| Research questions | User confirmed | Own-history median, score dispersion, threshold breadth, and opposing long/inverse trends |
| Executed assets | Existing invariant | Ordinary long stocks and cash only; never trade inverse pseudo-symbols |
| Stock models | Proposed preservation | Keep the frozen checkpoints, feature normalizers, score thresholds, and stock ranking unchanged |
| Temporal scaling | Proposed | Prior-window percentile with deterministic ties; current month excluded |
| Trend lag | Proposed | Three monthly decisions, distinct from the user-controlled reference window |
| Exposure preference | Proposed | Optional 0.75 upper ordinal-target quantile, separately compared with the current modal rule |
| First run | Proposed | One fixed pair, development-only, with matched evidence/policy ablations |
| Final reporting scope | User requested | All 17 long x 10 inverse frozen checkpoint pairs, with full-date-range backtest PNGs in the previously accepted layout |
| Financial success tolerances | Approval required | Freeze before candidate evaluation; do not relax existing stronger gates |

Support for alternative history lengths is not approval to run a parameter
search. Writing this plan is not approval to implement its proposed defaults.

## Critical evidence limitation

The saved stock checkpoints were trained or selected using later development
dates and prior reports. A new controller split does not undo that selection.
The first experiment is retrospective feasibility work, not an independent
out-of-sample test of the complete stock-model/exposure pipeline.

The final two complete panel years remain locked. Full-history exploratory
plots are not promotion evidence and must not determine a window, feature set,
policy threshold, or selected checkpoint. A later holdout run requires a
separately approved, frozen, clean-source pipeline and `holdout_approved = true`.

## Agentic implementation workflow

### Branch and publication requirements

Before any future source edit:

1. Verify the approved experiment branch and inspect its worktree status.
   The current exposure work is on `experiment/dual-long-inverse-exposure`.
2. Read the maintained architecture and relevant existing tests. Preserve
   outstanding work; do not reset, discard, relocate, or automatically commit
   unrelated changes.
3. If the branch needs a baseline commit, a new branch, or a published-history
   change, obtain the human author's approval before performing that operation.
4. Do not edit `main`, modify source checkpoint directories, or merge the
   short-only branch. Frozen inverse checkpoints are inputs, not executable
   short positions.
5. After implementation is approved, use focused source/test/documentation
   commits and record their identities. Publish only to the explicitly
   approved experiment branch; a merge or pull request is a separate step.
6. Never commit generated plots, quote stores, model checkpoints, full
   generated decision CSVs, credentials, or local absolute paths.

### Incremental execution and approval gates

Work in bounded stages: inspect, describe the next change, implement it, run
focused validation, review the diff, and report the result.

Stop for approval before changing frozen models, label semantics, classifier
weights, the proposed feature/policy choices, preregistered financial gates,
holdout access, or the execution budget. Source implementation, controller
fitting, and report regeneration are not implied by a documentation request.

## Current implementation and limitations

Relevant existing code:

- [Monthly model inference](../../pytaaadl_rl/evaluation.py)
- [Score aggregates and ordinal controller](../../pytaaadl_rl/exposure.py)
- [Score histories, fit splits, and simulation](../../pytaaadl_rl/exposure_experiment.py)
- [Maintained architecture reference](../rl-architecture.md)

The current implementation:

1. Uses checkpoint feature normalizers unchanged during inference.
2. Clips raw stock logits to [0, 1] for stock qualification and histogram
   display. These clipped values are not calibrated probabilities.
3. Separately standardizes long and inverse logits across the matched eligible
   stocks on each decision date.
4. Supplies 18 aggregate features to a cumulative-logit controller. These
   include raw medians, but most distribution comparisons use same-date
   cross-sectional z-scores.
5. Normalizes aggregate inputs with fixed fit-slice means and standard
   deviations, and chooses the largest-probability ordinal class.
6. Interprets class 0 through 11 as the requested number of long-stock slots.

There is no rolling historical reference for each model's score distribution.
Same-month z-scores can remove common shifts in score level and spread. Raw
medians preserve some level information, but do not by themselves say whether
the current median is unusual relative to that model's recent history.

The existing selected-stock fraction is capped by the top-K selection. It is
not the fraction of all eligible stocks exceeding the threshold. The new
threshold-breadth feature must count all qualifying eligible stocks before
the top-K cap.

The ordinal labels are bins of historical reference-portfolio return/drawdown
utility. They are not counterfactually optimized stock-slot counts or labels
of real-world crash probability. Retain that limitation explicitly.

## Configuration contract: user-controlled rolling window

Proposed setting:

```text
score_history_years = 2
```

This is a proposed experiment setting, not a currently accepted TOML key.
Implementation should expose it as a runner setting and CLI argument
`--score-history-years`, defaulting to 2, and persist the resolved value.

| User setting | Required prior monthly score snapshots |
| --- | ---: |
| 1 | 12 |
| 2, the default | 24 |
| 3 | 36 |

Contract:

- Accept a positive integer number of years; reject booleans, fractional
  years, zero, and negative values explicitly.
- Resolve `history_months = 12 * score_history_years`.
- Use monthly decision observations, not daily observations or an expanding
  all-history sample. The reference advances by one month at each decision.
- At month `t`, compare the current statistic only with months
  `t-history_months` through `t-1`. Exclude month `t` from its reference.
- Require the complete consecutive history. Do not silently shorten the
  requested window or fill missing score months.
- Changing the setting produces a distinct experiment identity. Never change
  it automatically in response to recent performance.

One, two, and three years are a small optional robustness study, not a claim
that any of them is best. No window search is started without approval.

### Configuration and compatibility

The future experiment configuration should resolve and persist:

| Setting | Proposed default | Contract |
| --- | --- | --- |
| `score_context_mode` | `existing` | Explicit opt-in `temporal` enables the new features; old runs retain their current feature schema |
| `score_history_years` | `2` | Positive integer; controls only the historical score reference |
| `exposure_decision_rule` | `mode` | Explicit opt-in `upper_target_quantile` enables the preference |
| `bearish_evidence_threshold` | `0.75` when the quantile rule is enabled | Finite and strictly between 0 and 1; reject an explicitly supplied value when the rule is `mode` |

Resolve these in the separate exposure runner rather than reinterpret
stock-model training configuration or alter old checkpoint payloads. Validate
unknown settings explicitly. Changing an active setting must change the
experiment identity and output directory.

Do not silently treat an 18-feature controller as a 27-feature controller,
pad old coefficients with zeros, or reuse a fitted normalizer against a
different feature order. Persist feature names and schema version, and fail
explicitly on mismatches.

## Monthly statistics and comparable historical scaling

For model `M` in `{long, inverse}` and matched eligible universe `E_t`, compute:

```text
median_M(t) = median of M's unclipped raw logits over E_t
spread_M(t) = population standard deviation of those raw logits
breadth_M(t) = count(clip(logit, 0, 1) > threshold_M) / count(E_t)
```

Each model uses its own stored selection threshold. The eligible symbol set
is identical between the paired models on a given date; it need not be
identical across months.

Use the median's percentile among its own previous monthly medians as the
primary temporal scaling:

```text
H_M(t) = prior history_months medians for model M

rank(x, H) = [count(h < x) + 0.5 * count(h == x)] / len(H)

level_M(t) = rank(median_M(t), H_M(t))
```

Interpretation:

- Near 0: unusually low for this model compared with its recent history.
- Near 0.5: near the middle of its own recent history.
- Near 1: unusually high for this model compared with its recent history.

Thus long and inverse historical levels share a bounded [0, 1] scale without
claiming that their raw logits or profit probabilities are equivalent.

This scaling needs no variance denominator. An unchanged median against a
constant history ranks at 0.5; a value above that history ranks at 1 and a value
below it ranks at 0. Preserve raw values alongside ranks because ranks saturate
outside the historical range and are coarse for short windows.

Keep the existing cross-sectional z-score features. They answer which stocks
are favored relative to other stocks today; temporal ranks answer whether
today's scores are unusual for that model over time. Do not substitute one
question for the other.

## Signal features

Start with four additional features for each model:

| Feature | Definition | Question answered |
| --- | --- | --- |
| `median_history_percentile` | `level_M(t)` | Is the overall score level unusually high or low? |
| `raw_score_dispersion` | `spread_M(t)` | Are current scores tightly clustered or widely dispersed? |
| `threshold_breadth` | `breadth_M(t)` before top-K | How much of the eligible universe currently qualifies? |
| `median_trend_3m` | `rank(median_M(t), H_M(t)) - rank(median_M(t-3), H_M(t))` | Has the model's median strengthened or weakened over three months? |

Both terms in the trend use the same current reference, which contains only
earlier observations. The three-month trend lag is a fixed initial design
choice, independent of the user-controlled one/two/three-year reference.
It is not a second parameter search.

Add one joint interaction:

```text
opposing_trend =
    min(max(-long_median_trend_3m, 0),
        max(inverse_median_trend_3m, 0))
```

It is positive only when long scores weaken and inverse scores strengthen.
It is zero if either condition is absent. This is a deterministic interaction
feature, not a hard instruction to sell.

Total initial controller inputs: the existing 18 plus these 9, for 27.
Persist diagnostics such as historical dispersion percentile, breadth change,
eligible count, and universe overlap, but do not silently add them as more
fitted features. Any expansion requires a separate ablation.

Raw dispersion receives per-feature normalization fitted only on the controller
fit slice. Do not compare long raw dispersion directly with inverse raw
dispersion as though their logit units were identical.

The learned controller is not monotonic in these features. Their availability
does not guarantee the desired response; development diagnostics must show
whether it actually learns useful reductions and re-entry.

## Temporal history module, causality, and warm-up

The temporal feature module must:

1. Read the prior history state.
2. Compute the current statistics from decision-date information.
3. Compare them with prior observations only.
4. Return explicit readiness/provenance information and, if ready, features.
5. Append the current statistics after the comparison for use next month.

Recommended interface:

```text
observe(snapshot, history_state, history_months)
    -> temporal_features_or_warmup_status, updated_history_state
```

The state belongs to one fixed checkpoint pair and one permitted chronological
segment. Do not share it between seeds, epochs, model pairs, or omitted
segments. Log both the first and last reference dates.

Warm-up and split rules:

- Require `history_months` consecutive valid prior score months.
- Treat incomplete history as `INSUFFICIENT_SCORE_HISTORY`, not neutral,
  bearish, all-cash, or fully invested evidence.
- Start the compared portfolio paths at a common eligible evaluation start,
  after warm-up. Do not invent a trading policy for the warm-up interval.
  Full-history plots retain the complete original date axis and baseline
  curves, but explicitly mark any unavailable temporal-policy interval;
  plotting requirements do not waive this warm-up contract.
- Fit every ablation on the same eligible fit months.
- For a 1/2/3-year comparison, align all arms to the common dates supported by
  the longest requested history. Otherwise different date coverage can
  masquerade as a window-length benefit.
- With score histories first available in January 2002, the default 24-month
  history first becomes ready in January 2004, absent missing months. A
  three-year comparison first becomes ready in January 2005.
- Earlier real score snapshots may be computed only if permitted source
  history and checkpoint inference support them; never fabricate them to
  recover an earlier start.
- A missing score month or omitted segment resets the consecutive history.
  Do not bridge a forbidden gap with stale scores.
- Prior fit-period scores may seed a later validation period only as
  explicitly permitted chronological feature context. Earlier observed
  validation scores may update that validation history; future scores and
  validation outcomes may not update fit statistics or model coefficients.
- Purge next-fill outcomes crossing the fit/evaluation cutoff as today.
  Preserve pseudo-price resets across omitted/forbidden segments.

Holdout data must not supply history for any earlier decision. The first
development pilot must not load locked-holdout scores at all.

## Frozen inference context

Existing paired inference supplies both models with context from a reference
long-only account, including cash fraction and prior turnover.

For this experiment, freeze that reference-account convention and use exactly
the same score snapshots for every evidence/policy arm. Do not feed each
candidate's own changing cash balance back into scoring: that would change
both the evidence and the exposure policy simultaneously.

For the development pilot, derive features and account context from causal
raw observations under the permitted quote policy. Retrospective repaired
marks used by exploratory full-history plots must not become decision inputs.
An unresolved raw-quote gap is an explicit blocked/error condition, not
permission to interpolate a future quote.

Universe composition can also change the median and dispersion. Persist the
eligible counts and month-to-month universe overlap. Review this confounder;
do not describe every distribution change as a genuine market-regime change.

## Separate exposure-policy preference

Keep the current largest-class-probability rule as the baseline.

Proposed optional preference:

```text
policy = upper_target_quantile
bearish_evidence_threshold = 0.75
```

For predicted ordinal masses `p(k)`, `k = 0..11`, select:

```text
h = smallest k with sum(p(j), j=0..k) >= threshold
```

Equivalently, place slot `j` in cash when the predicted mass on classes below
`j` reaches the threshold. Raising the threshold never decreases the requested
stock-slot count for fixed model outputs.

Important semantics:

- This is an upper quantile of a learned ordinal utility target, not a
  calibrated 75% probability of a bear market.
- Compared with the existing modal rule, a quantile can choose either more or
  fewer slots for particular distributions. Monotonicity holds between
  quantile thresholds, not relative to the old modal rule.
- A threshold of 0.5 is the median rule; it does not reproduce the old rule.
- Keep 0.75 as a proposed initial setting, not a proven optimal value.
- Do not add a raw inverse-score offset, hysteresis, or an exposure floor in
  the same initial change.
- Both rules operate each decision month using the available features. The
  quantile rule adds no previous-target state or persistence requirement.
- Preserve the stock qualification threshold, ranking, integer shares,
  transaction costs, and raw-quote execution constraints.

Higher requested exposure cannot force unqualified stocks into the portfolio.
Distinguish requested cash slots, selection-limited cash slots, actual unfilled
slots after execution, and dollar cash remainders.

## Required controls and split protocol

Run the following four arms on identical scores, fit rows, evaluation dates,
costs, and starting values:

| Arm | Inputs | Decision rule |
| --- | --- | --- |
| A | Existing 18 features | Existing modal rule |
| B | Existing + temporal features | Existing modal rule |
| C | Existing 18 features | Proposed 0.75 quantile |
| D | Existing + temporal features | Proposed 0.75 quantile |

B versus A tests new evidence; C versus A tests preference alone; D versus B
tests preference given temporal evidence. Preserve long-only, B&H, no-trade,
and registered constant-slot controls.

Refit A on the same warm-up-qualified rows as B. Keep previous saved reports
as historical references, not as the matched experimental baseline.

Proposed bounded pilot, subject to approval:

- Freeze the previously registered long run `d35826cc188e97c1`, seed 85,
  epoch 72, and inverse run `39c84772e1d26a80`, seed 81, epoch 91.
- Start with the requested two-year history only.
- Fit through 2018 on ready development observations, and evaluate 2019-2023.
  Fit-slice normalization and target cut points remain frozen in evaluation.
- Fit two controllers, not four: A/C share a controller; B/D share another.
- Reuse the current regularization and label definitions. Do not silently
  relabel utility percentiles as optimal exposure or tune classifier weights.
- The pilot is the first validation gate, not the final deliverable. The
  required 170-pair reporting phase follows it under the execution gates
  below. Do not begin that phase, stock-model training, holdout evaluation,
  or regeneration merely because this plan has been updated.

The extra features and reduced warm-up-qualified fit sample can overfit.
Report fit counts, feature count, class coverage, convergence, and validation
behavior. Fail explicitly if a required ordinal boundary cannot be fitted.

A 2019-2023 pilot does not establish protection during 2007-2008. Subsequent
registered chronological windows must cover that period, 2015, 2020,
2021-2022, and the 2009-2010 recoveries. Early fit windows may have too little
post-warm-up history; report that limitation rather than silently relaxing
the window or fitting on future data.

## Required final phase: 17 x 10 full-history pairwise backtests

The user requires the same catalog-wide reporting scope as the existing
external `dual-long-inverse-exposure-pairwise` experiment: every selected long
checkpoint paired with every selected inverse checkpoint, for exactly
`17 * 10 = 170` unique pairs. The one-pair pilot and development-only plots
are not substitutes for this deliverable.

### Frozen catalogs and execution

- Use the exact 17-entry `long-models.csv` and 10-entry `inverse-models.csv`
  from the previous sweep, checked against its `sweep-manifest.json`.
  Their schema is `run_id,seed,epoch`; resolve and verify every checkpoint
  and its hash before fitting or producing reports.
- These are the selected models from the
  [long-model catalog](../besttrainedmodels/besttrainedmodels.html) and the
  [short-only catalog](https://github.com/DonaldPG/PyTAAADL/blob/experiment/short-only/docs/best-short-models/best-short-models.html).
  Use the actual `.pt` checkpoint files, not a `.ts` reinterpretation.
  Do not rescan all epochs, substitute models, or select pairs by results.
- Keep all stock models frozen. Run the approved A/B/C/D comparison for
  every pair, using two controller fits per pair: A/C share the existing
  feature controller and B/D share the temporal feature controller.
  This is 340 controller fits, not stock-model retraining.
- Use the two-year history and the approved, frozen feature/policy settings.
  One- and three-year catalog sweeps are outside this required phase unless
  separately requested.
- Fit controllers only on the approved ready development rows through 2018,
  with frozen normalization, target cuts, and cutoff purging. Full-history
  reporting must not refit on later outcomes. Identify in-fit portions of
  the plotted history rather than calling the whole curve out of sample.
- Save to a distinct temporal-policy output root; preserve the previous
  pairwise artifacts and source checkpoints. A replot of existing monetary
  curves cannot demonstrate this changed strategy: recompute its decisions,
  cash-slot histories, and account values.
- Use per-pair resumable manifests keyed by checkpoint, source, data,
  controller, and active-setting hashes. Resume only exact matches. Record
  failed or blocked pairs explicitly and return an incomplete sweep status;
  never silently skip them or count stale plots as new results.

### Full date coverage and warm-up

- Match the original report's complete daily date index. For the previously
  used frozen data snapshot this is 6,279 observations from 2002-01-02 through
  2026-12-04. Verify against the original report JSON rather than silently
  shortening the history to the pilot or to post-2018 dates.
- Plot the original long-only and full-history BH benchmark over that complete
  range. Reuse verified cached baseline arrays where available, and preserve
  their dates and values exactly for unchanged source data.
- Compute real pre-start score history when permitted data and checkpoint
  inference support it, so the temporal curve can start as early as possible.
  If prior scores begin only in January 2002, the default temporal policy
  cannot become ready until January 2004. Keep the full plot axis, visibly
  shade/label the unavailable warm-up interval, and leave the dynamic value
  and cash-slot series unavailable there. Never backfill from future scores,
  draw a fabricated all-cash/fully-invested curve, or conceal the missing span.
- Start all four arm comparisons at their common ready date with equal
  account values. Rebase displayed long-only/BH comparison overlays at that
  date without modifying the saved original full-history baseline arrays.
  Calculate paired statistics only over matching available dates; show
  unavailable statistics rather than mixing full-range and shorter samples.
- Preserve per-pair/segment history isolation and existing raw-execution versus
  report-valuation distinctions. Any quote or history gap must be recorded;
  full-date-range reporting is not permission to invent executable quotes
  or bridge forbidden segments.
- Mark every plot and manifest as an exploratory full-history report. Its
  inclusion of locked-holdout dates is not a holdout evaluation and must not
  inform model, window, feature, or policy selection. Pilot development
  scoring and independent holdout controls remain separate.

### Plot layout, files, and acceptance

- Produce at least one primary PNG per pair: 170 primary backtest plots.
  The primary dynamic curve is the approved temporal-plus-preference arm D;
  save all four arms' account values, decisions, and statistics for attribution.
  Additional per-arm plots are optional and do not replace the primary set.
- Reuse the previously accepted main-style full-history layout, not the
  rejected multi-panel feasibility format: account values in the main
  subplot, clipped raw-logit bins below, and the risk/return table underneath.
- Show the dynamic-exposure account curve in blue. In the lower subplot,
  overlay actual post-fill cash-slot fraction in matching blue on the [0, 1]
  scale; preserve the raw clipped-logit bins and selection threshold.
- Retain black original / blue dynamic numbers in the table, separated by
  `/`, using identical formatting and matched statistic windows. Keep BH
  columns unchanged in meaning and explicitly identify the common-date
  rebasing used for comparison.
- Each PNG and adjacent JSON/monthly-decision CSV filename must contain both
  checkpoint filenames and run IDs, plus an unambiguous arm/settings identity
  in the filename or pair directory. Include both model identities, history
  setting, policy, actual coverage, warm-up, and exploratory status on the plot.
- Write a sweep manifest and summary index linking every pair to its PNG,
  data, fitted controllers, and provenance. Record expected, completed,
  failed/blocked pair counts and actual date/readiness bounds.
- Verify exactly 170 unique expected pairs and 170 nonempty, decodable primary
  PNGs, excluding AppleDouble `._*` files and stale rendering variants. Check
  every report's daily date index, baseline equality, monetary/slot-series
  alignment, and referenced file existence. Visually inspect representative
  outputs for readable labels, warm-up treatment, the blue curve, and table.
  Unresolved failures mean this final phase is incomplete.

The earlier implementation-plus-small-pilot cost estimate excluded this
170-pair phase. Update the execution/AI budget before running it; local
backtest runtime and artifact validation are additional work.

## Required outputs and interpretation

Persist:

- Checkpoint/config/data hashes, feature schema/version, policy, threshold,
  `score_history_years`, resolved history months, and trend lag.
- Monthly raw medians, raw dispersions, true threshold breadth, historical
  ranks, trend features, interaction, and history readiness/count/date bounds.
- Fitted aggregate normalization and controller state, fit date bounds,
  outcome-purging policy, target cuts, and the exact matched fit rows.
- Per-arm class masses, modal and policy targets, selected/filled stock counts,
  cash-slot fractions, dollar cash, turnover, costs, and execution failures.
- Development-date PNGs and JSON showing long-only, B&H, and dynamic account
  values, cash-slot histories, and paired risk/return statistics.
- The required 170 full-date-range pairwise PNGs, adjacent report data and
  monthly-decision CSVs, all-arm comparison results, and audited sweep index.
- A plain-language comparison of up/neutral-market participation, stress
  protection, re-entry, and whether cash reduction came from policy alone.

Use explicit experiment IDs and separate output directories. Do not overwrite
the existing catalog sweep or confuse a changed-policy rerun with a replot.

Report compounded returns, annualized return, maximum and average drawdown,
Sharpe/Sortino, time in cash, turnover/costs, and stress/recovery windows.
Include the existing registered rolling-risk summaries.

For comparable market-period reporting, preregister stress windows and show
all calendar years with their benchmark returns; do not choose favorable
subperiods after looking at results.

Implementation correctness is not financial success. Fewer cash slots alone,
or improved return with worse bear drawdowns, does not fulfill the user's
combined objective. Numerical tolerances for "similar" neutral/good-period
performance and "better" bear-period protection require approval before
candidate evaluation. Do not replace stronger gates from related plans with
weaker ones implicitly.

## Focused validation required before a pilot

Tests must establish:

1. Settings 1, 2, and 3 resolve to exactly 12, 24, and 36 prior snapshots.
2. Invalid settings fail explicitly; the requested window is never shortened.
3. The current snapshot is excluded from its own reference. Appending or
   altering future scores/outcomes cannot alter earlier features.
4. A common shift of all current logits changes temporal evidence even if
   same-month cross-sectional z-scores are unchanged.
5. Constant historical medians handle ties deterministically without NaNs.
6. The dispersion uses raw logits, and breadth counts every stock strictly
   above the configured threshold, before clipping the selected set to K.
7. Joint opposing-trend evidence is positive only for weakening-long and
   strengthening-inverse directions.
8. Missing months and forbidden gaps reset warm-up. State is not shared
   between model pairs or temporal segments.
9. Fit-only normalization, fixed cut points, and cutoff purging remain intact.
10. The quantile rule has correct boundary behavior and never requests fewer
    stocks when its threshold increases for fixed model outputs.
11. Selection, whole-share execution, cash-slot attribution, and accounting
    remain unchanged for identical requested slots.
12. All ablations/window comparisons use common dates and initial values, and
    persisted settings/features can reproduce their decisions.
13. Small synthetic catalog fixtures exercise the Cartesian product, unique
    pair/checkpoint filenames, exact-match resume, and explicit failure status.
14. Full-history reports preserve the baseline date index and values, represent
    warm-up as unavailable, and use matched dates for the colored statistics.

Compile changed files and run the narrow existing exposure/selection/reporting
tests after future implementation. Do not run training to validate feature
construction.

## Implementation surfaces

Reuse the current helpers rather than duplicating inference, portfolio
accounting, or reporting.

| Surface | Future responsibility |
| --- | --- |
| `pytaaadl_rl/exposure.py` | Versioned temporal statistics/history transformation and opt-in ordinal decision rule; preserve existing aggregation and modal defaults |
| `pytaaadl_rl/exposure_experiment.py` | Resolve history settings, own per-pair/segment state, align fit/evaluation rows, run controlled arms and the resumable 170-pair reporting phase, and persist provenance |
| `pytaaadl_rl/cli.py` | Explicit exposure-runner and catalog-sweep settings, preflight, and validation; no sweep triggered by a pilot or replot command |
| `pytaaadl_rl/full_history.py` | Reuse accepted account-value, cash-slot, and paired-statistic rendering; handle full-axis warm-up gaps and common-date comparisons explicitly |
| `tests/test_exposure.py` | Numerical scaling, ties, trend interaction, and quantile-decision tests |
| `tests/test_exposure_experiment.py` | Warm-up, temporal causality, common-date ablations, boundary purging, and artifact-reproduction tests |
| `tests/test_operations.py` | Runner/CLI settings and backward-compatibility checks |
| `docs/rl-architecture.md` | Update implemented-versus-planned behavior only after the corresponding source change passes validation |

These are intended change locations, not instructions to edit every file.
Keep the temporal feature module's interface small: a dated snapshot, explicit
history state, and resolved settings in; reproducible features/readiness and
updated state out. Keep the decision-rule module separate from feature
scaling so each can be tested independently.

## Approval gates and implementation sequence

This document records the requested configurable default of two years. Other
settings below remain proposals, not an instruction to execute:

1. Approve the nine added features, complete-history warm-up, and fixed
   three-month trend definition.
2. Approve separate baseline/modal and 0.75-quantile arms.
3. Approve the fixed model pair, pilot dates, and numerical financial-success
   tolerances before any candidate evaluation.
4. Implement causal feature/state handling with focused tests first.
5. Implement the opt-in policy and explicit provenance/reporting.
6. Run only the bounded approved development pilot.
7. Review pilot correctness/accounting, freeze settings and catalogs, and
   approve the revised execution budget before the required 170-pair
   full-history reporting phase. A negative financial pilot result must be
   reported, not hidden by tuning against the catalog plots.
8. Run and audit all 170 pairwise reports; this required phase is not optional
   merely because the bounded pilot completed.
9. Keep any additional 1/2/3-year robustness study, stock-model training,
   independent holdout run, or expanded catalogs behind separate approval.

Related broader proposal:
[dynamic market-state exposure and rolling risk gates](./2026-12-30__dynamic-exposure-and-rolling-risk-plan.md).
That proposal's additional market-price features and stronger promotion gates
are not declared implemented or superseded by this narrower score-history
design.

## Definition of done

### Design deliverable

This planning task is complete when this Markdown file:

- specifies the requested two-year default and configurable one/three-year
  alternatives;
- defines exact formulas, causality, configuration, warm-up, and split behavior;
- separates confirmed requirements from proposed research decisions;
- requires full-date-range backtest PNGs for all 170 frozen catalog pairs,
  including explicit warm-up treatment and artifact acceptance checks;
- identifies implementation surfaces, tests, outputs, and approval gates; and
- does not imply that source implementation or experiments have already run.

### Future implementation and experiment

After separate approval, implementation is complete only when:

1. the default legacy path is preserved and opt-in settings are validated;
2. the exact causal reference and policy contracts pass focused tests;
3. all approved arms use identical matched dates, inputs, and accounting;
4. resolved settings, fitted state, monthly features, decisions, and risk
   statistics reproduce the external artifacts;
5. all 170 frozen catalog pairs have verified full-date-range primary PNGs
   with account value, actual cash-slot history, paired original/dynamic
   statistics, and explicit unavailable warm-up spans; pilot-only plots or
   CSVs alone do not satisfy completion;
6. fit failures, missing history, unavailable quotes, and skipped periods are
   explicit and never presented as successful zero-risk results;
7. the agreed development gates receive a documented positive or negative
   verdict, without changing tolerances after seeing candidate results; and
8. the final sweep manifest/index accounts for exactly 170 unique pairs,
   with all required artifacts present and no unresolved failed/blocked pairs;
9. source/test/documentation changes pass compile checks, focused tests,
   `git diff --check`, and an artifact audit.

A technically correct implementation may still fail the experiment's
financial objectives. Report that outcome directly rather than promoting the
least unsuccessful window or increasing exposure merely to improve a chart.
