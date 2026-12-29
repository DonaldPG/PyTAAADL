# Bear-market training strategy decision

- Date: 2026-12-03
- Updated: 2026-12-28
- Status: approved planning baseline; core implementation completed on
  `experiment/learnable-exposure`; paired training not started
- Selected scenario: learnable cash and partial portfolio exposure
- Implementation plan:
  [2026-12-04 bear-market downside learning plan](./2026-12-04__bear-market-downside-learning-plan.md)
- Scope: improve bear-period protection without sacrificing bull and neutral
  period profit

## Purpose

This document records the scenario decision after reviewing the current `main`
branch and `experiment/short-only`. The companion implementation plan turns
that decision into an agent-executable specification.

This is experimental educational research, not financial advice. A backtest
or a favorable model-selection result does not establish a guaranteed or
tradable investment result.

## Approved decisions

The following decisions were supplied before planning began:

| Decision | Approved value |
| --- | --- |
| Scenario branches | `experiment/learnable-exposure` only |
| Primary selection rule | Maximize traded portfolio profit subject to fixed bull, neutral, and bear guardrails |
| Use of `experiment/short-only` | Treat the inverse-return result as a possible cash/partial-cash indicator; do not treat it as a short account |
| Regime definition | Preregistered historical date ranges |
| Generated artifacts | Keep checkpoints, PNGs, and full CSVs outside Git; commit reproducible config, code, schema definitions, manifests, and small aggregate summaries |
| Promotion gate | Existing gate: 4 of 5 paired splits, at least 90% of control bull/neutral or recovery return, and at least 20% bear-loss or drawdown improvement |

No market-context, ranking, sample-weighting, downside-objective, or true-short
scenario branch is approved in this plan. If another scenario is approved
later, it must receive a new branch created directly from `main`.

## Branch comparison

### `main`

`main` currently:

- trains stock ranking with threshold BCE, optional RankNet, and cost-aware
  REINFORCE;
- samples exactly as many eligible stocks as possible, normally filling every
  slot because Plackett-Luce sampling uses a cutoff of zero;
- permits fewer than the configured slot count at deterministic inference by
  applying `minimum_selection_probability`;
- can reach all cash at deterministic inference without giving an all-cash
  policy-gradient term to the corresponding training action;
- retains whole-share accounting, modeled costs, explicit unavailable fills,
  and cash remainders; and
- already writes per-epoch full-history CSV rows and optional plots, but does
  not report fixed-regime exposure behavior or complete training parameters
  per epoch.

The central defect is therefore not a lack of stock-ranking outputs. It is an
action-space mismatch:

```text
training:    select stocks and normally use all K slots
inference:   apply a stock-score threshold and choose 0 through K slots
```

The inference action is allowed, but stochastic training does not give that
cash or partial-exposure decision a complete, differentiable action
probability.

### `experiment/short-only`

The reviewed branch is not a true short-account implementation. It adds
`strategy.price_mode = "inverse_daily_returns"`, which replaces each raw
daily adjusted-close factor with its reciprocal. The resulting positive proxy
series drives features, labels, fills, portfolio marks, rewards, and reports.
This is useful for inverse-return research, but it does not model:

- borrow availability or lendable shares;
- borrow fees or recalls;
- negative share quantities;
- margin requirements or leverage;
- mark-to-market losses and margin calls;
- short liquidation; or
- asymmetric short payoff and position limits.

Its report reproduces ten selected inverse-proxy runs and compares three fixed
periods. The reported evidence is useful only as exploratory model-selection
evidence:

- 2007-2008 (bear-like);
- 2015 (neutral-like); and
- 2021-2022 (bear-like).

The best listed aggregate run has high exploratory results, but the report
explicitly selects among checkpoints and periods using full-history
development results. It is not an untouched holdout result and must not be
used to set the exposure branch's checkpoint or tune hyperparameters.

For this plan, inverse-model output is therefore a **diagnostic overlay or
potential risk-off indicator only**. It may suggest that the long/cash policy
should hold cash or reduce exposure. It must never be relabeled as a tradable
short or counted as short profit.

## Selected scenario

### Learnable cash and partial exposure

The policy will make one joint portfolio decision:

```text
1. sample exposure_slots in {0, 1, ..., K}
2. sample exactly exposure_slots stocks without replacement
3. assign one conceptual slot to each selected stock
4. assign K - exposure_slots slots to cash
5. use the complete joint log probability in REINFORCE
```

The exposure logits answer a different question from stock logits:

```text
Stock head:    Which eligible stocks rank highest?
Exposure head: How many of K whole-share conceptual slots should be active?
```

The exposure decision will initially use the existing point-in-time global
account context:

- cash fraction;
- eligible-universe fraction; and
- prior turnover.

Adding market-wide trend, breadth, volatility, drawdown, or a regime classifier
is out of scope. It would create a second scenario and require another branch.

## Independent branch topology

The branch must be created directly from the current approved `main`:

```bash
git fetch origin main
test "$(git rev-parse main)" = "$(git rev-parse origin/main)"
git switch -c experiment/learnable-exposure "$(git rev-parse main)"
```

The branch must not be created from, merged with, or rebased onto
`experiment/short-only`. The short-only branch remains a read-only research
reference. If a later implementation needs a small inverse diagnostic, it must
reimplement and test the minimum diagnostic independently on this branch.

`main` is an immutable base during scenario implementation. After creating and
switching to `experiment/learnable-exposure`, the agent may not edit files,
commit, push, merge, rebase, reset, or generate run outputs while `main` is
checked out. Any checkout of `main` ends the implementation session until the
branch-safety gate is passed again. Merging through a reviewed pull request is
outside the autonomous implementation workflow and requires separate maintainer
approval.

The branch is complete only when it can merge cleanly to its originating
`main` commit or to a later explicitly reviewed rebase. Its control run must
not contain any candidate-only code path.

## Primary research questions

The selected experiment must answer:

1. Does a learned exposure action improve a preregistered bear-period metric
   without falling below the retained bull or neutral return guardrails?
2. Does the exposure head receive a measurable policy-gradient path for
   all-cash and partial-cash actions?
3. Does stochastic exposure use the same 0-through-`K` action support as
   deterministic evaluation?
4. Is the result stable across paired seeds and the five fixed split
   configurations, rather than being one favorable epoch or seed?
5. Does an optional inverse-proxy agreement overlay add useful evidence for
   cash behavior without changing execution accounting or being presented as
   a short return?

## Preregistered regime periods

Dates are fixed for all runs and must not be changed after candidate results
are inspected. Dates outside the loaded panel are reported as unavailable,
not silently shortened.

| Regime | Window | Intended use |
| --- | --- | --- |
| Bear | 2007-10-09 through 2009-03-09 | sustained financial-crisis decline |
| Bear | 2020-02-19 through 2020-03-23 | abrupt correction |
| Bear | 2022-01-03 through 2022-10-14 | sustained inflation/rate decline |
| Neutral | 2011-01-03 through 2011-12-30 | mixed annual market |
| Neutral | 2015-01-02 through 2015-12-31 | low-return/choppy market |
| Neutral | 2018-01-02 through 2018-12-31 | volatile, low-return market |
| Bull | 2009-03-10 through 2010-12-31 | trough recovery |
| Bull | 2013-01-02 through 2013-12-31 | broad rising market |
| Bull | 2017-01-03 through 2017-12-29 | broad rising market |

These are reporting and guardrail windows, not inputs to the policy. Their
future labels must never be turned into features.

## Success definition

The candidate passes only if all of the following hold:

1. It improves the preregistered bear metric by at least 20% relative to the
   frozen control in at least 4 of 5 paired split runs.
2. Each bull and neutral window retains at least 90% of the control's
   compounded return.
3. The same cost, execution, eligibility, whole-share, and data-quality rules
   are used for control and candidate.
4. The result is not dependent on one seed. All configured seeds must be
   reported; failures cannot be dropped from an aggregate.
5. No checkpoint, epoch, threshold, or regime boundary is chosen after viewing
   locked-holdout results.
6. A fixed, clean-source, approved holdout run confirms the development result.

If the control bear return is negative, the primary bear metric is reduction
in loss magnitude. Maximum-drawdown improvement is the required corroborating
metric. If the control is positive in a labeled bear window, the candidate
must still retain profit and improve maximum drawdown; a percentage "loss
reduction" must not be fabricated from a positive denominator.

Profit remains the primary ranking objective after the guardrails pass.
Cross-regime consistency is a secondary selection overlay, not permission to
hide lower terminal profit:

- profit overlay: highest terminal traded value among guardrail-passing
  candidates;
- consistency overlay: smallest normalized worst-regime return shortfall and
  then the highest average bull/neutral/bear guardrail coverage; and
- control overlay: frozen main-equivalent checkpoint and equal-weight
  benchmark.

## Required outputs

Each run must generate, outside Git:

1. one resolved `config.toml`;
2. an input and source manifest;
3. one checkpoint per retained epoch;
4. `epoch-metrics.csv`, with all resolved training parameters and all
   per-epoch training, backtest, exposure, and fixed-regime metrics;
5. `decision-metrics.csv`, with one row per monthly decision and exposure,
   stock count, cash weight, turnover, costs, and account value;
6. one per-epoch backtest plot;
7. a combined epoch plot;
8. profit and consistency overlay plots with fixed-regime shading; and
9. a machine-readable comparison summary for control versus candidate.

The repository may commit only:

- implementation and tests;
- scenario configuration templates;
- stable CSV/JSON schemas;
- hash- and source-level run manifests;
- small aggregate CSV summaries that contain no private paths; and
- plan/report updates that contain relative references or sanitized paths.

Do not commit checkpoints, HDF5 files, quote data, full generated CSVs, private
absolute paths, credentials, or PNGs unless the maintainer explicitly changes
the artifact policy.

## Why only this scenario is planned

Learnable exposure is the highest-value first intervention because it changes
the action that receives reward credit. Adding several regime features,
targets, and risk terms at once would make causal attribution impossible.

The unselected ideas remain future scenarios only:

- market context and soft gating;
- stock-versus-cash ranking;
- auxiliary downside targets;
- bounded drawdown rewards;
- capped regime sample weighting;
- regime-conditioned architectures; and
- true borrow/margin short accounting.

Each future idea must have its own `main`-derived branch and isolated
control/candidate comparison. In particular, a true-short branch must not
reuse the inverse-price proxy's accounting semantics.

## Required safety and governance invariants

The implementation plan must preserve every current architecture invariant:

- features use only prices known by the monthly decision date;
- normalizers are fit only on the strict training slice;
- features, labels, rewards, fills, and pseudo-price paths do not cross
  omitted, validation, or holdout boundaries;
- the final two complete panel years remain locked holdout;
- exploratory full-history output is never an independent holdout test;
- the simulator continues to use integer shares, cash remainders, and modeled
  transaction costs;
- unavailable fills and unaffordable shares remain explicit;
- execution quotes and exploratory repaired marks remain distinct; and
- active production does not depend on `purgatory/`.

The detailed implementation contract is in
[the companion plan](./2026-12-04__bear-market-downside-learning-plan.md).
