# Plan: train portfolio exposure with reinforcement learning

- Updated: 2026-12-31
- Tracking: [issue #17](https://github.com/DonaldPG/PyTAAADL/issues/17)
- Status: implementation proposal; the temporal/modal baseline already exists,
  but the RL exposure policy described here does not.
- Audience: the human author and an agentic coding assistant using assisted
  permissions.
- Immediate authorization: update this plan only. Source implementation,
  training, report generation, publication, and holdout evaluation require
  their respective approvals below.

This is educational research, not financial advice. Neither RL training nor
historical backtest results establish future profitability.

## 1. Purpose and scope

Replace the exposure controller's indirect classification objective with
learning from the actual portfolio produced by its own decisions:

> Given frozen long/inverse stock-model scores and their recent history,
> learn how many long-stock slots to hold so that the resulting portfolio
> compounds effectively, with an explicit, configurable Sharpe or Sortino
> preference.

Keep the stock models frozen. The new action is the requested number of
ordinary long-stock slots, from 0 through 11; all remaining slots are cash.
The inverse model supplies evidence, not executable short positions.

The smallest useful implementation changes the exposure learner, not stock
ranking, quote policy, portfolio accounting, or the feature-history design.
The final reporting scope remains all 17 long x 10 inverse frozen checkpoint
pairs: 170 selected-checkpoint primary backtest PNGs plus per-exposure-epoch
backtest PNGs, after a separately approved development pilot.
The user intends to launch expensive training/report commands in a terminal.

This revision supersedes the earlier unimplemented quantile-preference and
four-arm ordinal-classification proposals. Those are not prerequisites for RL.

## 2. Background: what exists and why change it

### Implemented temporal/modal baseline

The existing `exposure-temporal-sweep` command:

- verifies frozen `.pt` checkpoint catalogs and processes their Cartesian product;
- builds 18 same-date score aggregates plus nine temporal features;
- defaults to 24 consecutive prior monthly snapshots, excluding the current
  month from its own historical reference;
- fits a cumulative-logit classifier using outcomes completed by the end of
  2018, then applies its largest-probability class as a requested slot count;
- saves fit-only normalization, controller state, decisions, diagnostics, and
  provenance, with exact-match resume checks; and
- renders the accepted main-style exploratory reports, showing only rebased
  Traded, rebased BH, and blue dynamic exposure curves.

Its training target is:

```text
utility = 0.5 * percentile(next-month reference-account return)
        + 0.5 * percentile(next-month reference-account average daily drawdown)
```

Utility is divided into 12 ordered bins. Bin `k` becomes a request for `k`
stock slots. These labels describe reference long-only outcomes; they are not
the best actions discovered by executing all possible slot counts.
The classifier therefore does not directly optimize its own sequential,
compounded portfolio value.

Retain this baseline and its artifacts for comparison. Source availability
does not establish that any particular external sweep has finished; inspect
its manifest before reporting an execution status.

### Existing stock-model RL training

Inspection of the experiment branch and local `main` found the same
stock-model reward/training implementation:

| Component | Current behavior |
| --- | --- |
| Monthly reward | `log(next_pre_trade_value / current_post_trade_value)` |
| Credit assignment | Discounted return-to-go; the inspected long/inverse runs use 0.99 |
| Episode shaping | Signed-log compression of reward-derived terminal growth multiplied by annualized Sharpe **or** Sortino |
| Other losses | Stock-label BCE, optional pairwise ranking, and regularization |
| Checkpoint selection | Calibration terminal account value times Sharpe, or times signed square root of Sortino |

Drawdown is not an explicit stock-model REINFORCE reward or episode-shaping
term. Sortino measures downside returns, not drawdown from a prior peak.
Reporting drawdowns does not make them training rewards. The new exposure
policy will not inherit BCE, ranking losses, or ordinal utility labels.

### Accounting issue to avoid copying

The existing monthly stock reward starts **after** the current transaction
costs. Its exponentiated reward sum is therefore not exactly the actual
net terminal/start account-value ratio.

A verified flat-price example started at $100,000, paid $149.70 in costs,
and ended at $99,850.30, but emitted reward 0 and reward-derived growth 1.
Costs are modeled in the account; that immediate loss is absent from this
particular reward ratio.

Implement a net-growth reward for the new exposure learner. Leave historical
stock rewards and frozen checkpoints unchanged. Fixing or retraining the
stock-model pipeline is a separate task.

## 3. Goals, non-goals, and evidence limits

### Goals

1. Learn from the exposure policy's own realized portfolio path, including
   whole-share effects, cash, turnover, and modeled transaction costs.
2. Make compounded growth and the optional risk preference explicit, rather
   than mapping drawdown/return bins to stock counts.
3. Preserve causal two-year score context and chronological data boundaries.
4. Make training, deterministic inference, checkpoint selection, and report
   rendering independently reproducible.
5. Produce auditable development comparisons and, after approval, 170
   exploratory full-history primary PNGs plus full-history epoch-level PNGs.

### Non-goals

Stock-model retraining, short execution, new market-price features, recurrent
policies, large neural networks, exposure floors, hysteresis, window searches,
or a new drawdown penalty are outside the initial implementation.

### Interpretation

Adding Sharpe/Sortino preference changes the objective from pure wealth growth
to a growth/risk trade-off. Maximizing expected log wealth also differs from
maximizing arithmetic expected terminal dollars, although log wealth orders
individual positive terminal values identically. Approve that choice before
training; do not describe the result as a guaranteed maximum of final value.

The frozen stock checkpoints were trained or selected using later development
dates. A 2018 exposure-training cutoff does not make the entire pipeline an
independent out-of-sample experiment. The final two complete panel years
remain locked for independent evaluation. Holdout-inclusive plots are
exploratory and cannot be used to tune a locked candidate.

## 4. Proposed RL contract

The dedicated TOML, all-pairs final scope, and chronological date boundaries
below are agreed planning decisions. Other numerical settings remain proposals
to freeze at the pilot approval gate. Neither authorizes implementation or
training.

### Dedicated exposure-training configuration

Implement a small, strict `configs/exposure-training.toml` for this learner,
separate from the existing stock-training TOML. Create it with the source
implementation, not as part of this documentation-only update.

Deliver a meaningful, populated configuration, not an empty schema or a file
of placeholders. Include the known frozen catalog/root paths, agreed date
boundaries, two-year history, explicit pilot checkpoint identities, and
concrete approved learner settings. Use short comments to explain the objective,
seed, epoch budget, pair mode, output location, and required plot volume.
Resolve relative paths consistently with the existing config loader and
document their base. Keep machine-specific overrides outside the committed
example; verify the user's resolved input paths before handing off execution.
If an optimizer/objective/budget value still needs approval, resolve it at
Stage 1 rather than substituting a hidden default.

Keep its surface limited to:

- frozen long/inverse model roots and checkpoint catalogs;
- an explicit pilot pair or the complete catalog Cartesian product;
- `score_history_years`, defaulting to 2;
- training end year 2018 and validation start/end years 2019/2023;
- an exposure-training seed, epoch budget, learning rate, discount,
  risk metric/weight, baseline update, regularization, and gradient clipping;
- a distinct output root.

Full-history epoch and selected-pair plots are required outputs, not optional
score-filtered artifacts. Include their execution/storage cost in the approved
budget; the initial TOML does not need switches to disable required plots.

The pilot pair defaults to the explicit checkpoint identities in Section 5;
allow explicit configuration overrides and verify the resolved identities
against the catalogs. The final reporting mode always selects all 17 x 10
pairs. Random pair selection and a pair-selection seed are outside this scope.
The exposure-training seed controls policy initialization and action sampling,
not stock identities or date selection. Use the same configured seed for each
pair's independent learner and persist it with that pair.

Use the full permitted stock universe with the existing eligibility rules.
Do not add `withheld_stock_fraction`, seeded stock withholding, or sampled
training periods. Preserve fixed chronological episodes and the existing
history/readiness requirements.

Reuse strict config-validation and repeatable `--set section.key=value`
override patterns. Reject unknown or incompatible settings, and save/hash the
fully resolved exposure configuration. The initial implementation must enforce
the agreed date boundaries rather than exposing sampled or alternative split
modes. Read stock inference/execution settings from the verified frozen run
configurations; do not duplicate stock-specific BCE, ranking, convolution, or
adaptive-threshold parameters in this TOML. This keeps the experiment
reproducible without extending stock training or making its settings ambiguous.

### Observations and historical context

Start with the existing ordered 27-feature score vector. Reuse
`TEMPORAL_FEATURE_NAMES` and `temporal_snapshots`; do not recreate their
statistics in the learner.

The nine temporal features are, for each model, historical median percentile,
raw-score dispersion, pre-top-K threshold breadth, and a three-month median
trend, plus the joint weakening-long/strengthening-inverse interaction.
The reference is the previous `12 * score_history_years` monthly medians.
The default is two years; positive integer alternatives remain supported
without launching a search.

Keep these existing contracts:

- compare before appending the current observation;
- deterministic half-weight ties;
- complete consecutive history, explicit insufficient-history status, and
  history resets at missing or forbidden segments;
- pair-local histories and fixed feature order;
- fit-only feature means/scales, frozen for validation and reporting; and
- identical frozen stock-score snapshots for RL and baseline comparisons.

Frozen stock inference continues to use its causal raw-observation reference
long-only account. The RL simulator maintains a separate candidate account.
Do not feed candidate cash or future fill prices back into the frozen stock
models.

The initial 27-feature policy does not directly observe its own holdings or
cash balance. It is a deliberately restricted observation policy, not a claim
of a fully observed Markov state. Any additional account inputs or recurrent
state require an approved, versioned schema change.

### Actions and execution

Use a small categorical policy: a linear head from 27 normalized features to
12 logits, followed by softmax.

- Training samples `h` in `{0, ..., 11}` from those probabilities.
- Deterministic validation/reporting chooses the largest-probability action;
  document a stable tie rule.
- Keep the first `min(h, qualifying_long_stock_count)` stocks in the existing
  long-model ranking.
- Each occupied slot retains a budget of account value divided by **11**,
  not divided by `h`. Execution remains whole-share and cost-aware.
- Action 0 is a valid all-cash action. Include its log probability and
  advantage in learning; do not copy the stock trainer's all-cash exclusion.

Softmax probabilities describe exposure actions, not calibrated bear-market
probabilities. Ordinal boundaries and the old target cut points are not used.

### Transitions and net-growth rewards

Let `V_t` be the candidate account value immediately before the current
monthly fill/rebalance, and `V_(t+1)` its value immediately before the next
monthly rebalance. Both use permitted raw observations and the same accounting
convention. The selected action is executed between those endpoints.

```text
r_t = log(V_(t+1) / V_t)
G   = V_T / V_0

With discount_factor = 1:
sum(r_t) = log(G)
```

This includes current rebalance costs and the subsequent holding return.
Propose discount factor **1.0** for this explicit alignment. A smaller factor
prioritizes earlier rewards and must be treated as an intentional objective
change.

Use observed fill prices to execute and calculate rewards only after the
decision. Policy observations must use information available on the decision
date. Never mark the candidate account at the upcoming fill to manufacture
an input.

Carry shares, cash, prior fills, and costs across consecutive decisions.
Reset only at permitted episode boundaries, not at arbitrary minibatches.
Reward intervals must be complete within their chronological segment.
Terminal wealth is marked account value, not assumed cost-free liquidation;
any terminal liquidation convention must be explicit and consistent.

### Optional episode-level Sharpe/Sortino shaping

Use the candidate account's **net** simple monthly returns
`m_t = exp(r_t) - 1`. For compatibility with existing stock training:

```text
Sharpe  = sqrt(12) * mean(m_t) / sample_std(m_t)
Sortino = sqrt(12) * mean(m_t) / RMS(negative m_t only)

R = the configured Sharpe OR Sortino
B = sign(G * R) * log(1 + abs(G * R))
J = log(G) + risk_adjusted_objective_weight * B
```

This is a stock-training-style shaping term with actual net `G`, not a
claim that the two learners have identical objectives.

Propose `risk_metric = "sortino"` and weight **1.0** for the risk-shaped pilot,
matching the inspected stock-run setting. Support weight **0** as the
net-log-growth-only setting. The author must approve the actual pilot choice;
a second objective run is not automatic.

Define numerical edge behavior before fitting. For the initial compatible
implementation, a zero risk denominator or too few observations yields
ratio 0 with an explicit diagnostic flag, not infinity or an arbitrary
epsilon-amplified reward. This also means an all-positive episode receives
no Sortino bonus; its growth reward remains active. Persist these counts
and report this limitation. Invalid/nonfinite account values are errors,
not zero rewards. Drawdown stays a reporting metric, not a reward term.

### Policy-gradient update and checkpoints

Implement a small REINFORCE loop over complete chronological episodes:

1. Run a sampled exposure trajectory and retain differentiable action
   log probabilities. Execution/accounting itself need not be differentiable.
2. Compute net rewards, return-to-go, and the optional episode bonus.
3. Form advantages using an action-independent baseline. For a minimal
   implementation, use a moving baseline from prior completed rollouts;
   specify its update order and persist it.
4. Minimize the mean negative log probability times detached advantage.
   Apply explicit regularization and gradient clipping if configured.
5. Update only exposure-policy parameters. Freeze stock models and their
   normalizers.

For discount 1, each action's return target is its remaining net log rewards
plus the configured episode bonus. Do not accidentally add terminal log
growth a second time to rewards that already telescope.

Persist every candidate checkpoint needed by the approved selection protocol.
Propose selecting the largest deterministic **training-period** `J`, with
ties resolved by higher actual net terminal value, then earlier epoch.
Keep that selection separate from stochastic training loss. Freeze the epoch
budget and selection rule before validation; validation dates must not
silently become checkpoint-selection data.

## 5. Splits, controls, and rollout protocol

### Development pilot

Default fixed pilot pair, explicitly overridable in the exposure TOML:

- long run `d35826cc188e97c1`, seed 85, epoch 72;
- inverse run `39c84772e1d26a80`, seed 81, epoch 91.

Verify the resolved pair's files/hashes against the frozen catalogs before
use. If absent, stop rather than substitute another checkpoint.

Train on ready decisions with complete reward intervals ending by
2018-12-31. Evaluate the frozen policy on 2019-2023 development dates, using
complete permitted intervals. Purge any training transition whose next fill
crosses into validation. Generate development scores only; the pilot must
not load or score locked-holdout months.

Keep these dates fixed for now. Neither the training seed nor a checkpoint
override changes the split or withholds stocks. All episodes use the full
permitted stock universe and complete chronological transitions.

Prior permitted score observations may seed validation history, and later
observed validation scores may update that rolling context. They cannot
update feature normalization or policy weights. Start compared accounts with
equal values on their common eligible start date. Clearly distinguish
continuous training trajectories from independently initialized validation
accounts.

Required controls on matched dates:

- the existing temporal/modal classifier, fit on the same eligible historical
  outcomes and with its original label semantics;
- the frozen long-stock selection with all 11 slots requested;
- the existing full-history BH benchmark, with its documented semantics; and
- an all-cash/no-trade reference for diagnostics.

For the pilot, calculate these controls only on the permitted development
panel and rerun their accounts from the same validation start/value as RL.
Rebasing a cached full-history curve changes its display scale, not its
holdings, integer-share decisions, or transaction history; it is not a
substitute for a matched-start control simulation.

Report actual net terminal value, compounded/annualized return, monthly
Sharpe/Sortino, drawdowns, turnover, costs, and exposure/cash-slot behavior.
Keep raw-reward metrics distinct from any repaired-mark exploratory metrics.
Compare training and deterministic inference performance; sampled training
returns alone are not acceptance evidence.

A 2019-2023 evaluation does not establish independent protection in
2007-2008. Full-history curves before 2019 include in-fit dates. Existing
stronger research/promotion gates remain in force; any additional split study
needs its own predeclared budget and approval.

### Required final catalog reporting phase

After pilot correctness review and separate execution approval:

1. Freeze the exact 17-entry long and 10-entry inverse catalogs from the
   original `dual-long-inverse-exposure-pairwise` sweep. Verify
   `run_id,seed,epoch`, checkpoint filenames/hashes, and the original sweep
   manifest. Select the complete Cartesian product: all 170 unique pairs,
   with no random pair sampling. Do not rescan epochs or select pairs by
   their results.
2. Train a separate exposure policy for every pair, using only approved
   pre-2019 transitions and fixed settings/selection rules from the dedicated
   exposure TOML. Approve the exposure-training seed and total training budget
   first; this is no longer a sweep of inexpensive logistic fits. Validate
   each frozen policy during 2019-2023 without refitting or selecting epochs
   on validation results.
3. Freeze each selected exposure checkpoint before producing its exploratory
   full-history report. Freeze the complete epoch-checkpoint set and selection
   decision before generating any full-history epoch plots. Later dates cannot
   refit the learner or change checkpoint selection.
4. Recompute RL decisions and account paths. Replotting old modal monetary
   curves is not an RL backtest.
5. Write to a distinct RL output root and preserve both previous sweeps.

Retain the complete original report daily axis and baseline arrays. The
previous frozen snapshot has 6,279 observations from 2002-01-02 through
2026-12-04; verify the actual input JSON rather than hardcoding that length.
Represent unavailable temporal warm-up values as unavailable and shade the
interval. Never invent pre-start scores or an all-cash warm-up policy.

The primary account-value subplot has exactly the accepted three curves:
rebased Traded, rebased BH, and blue RL dynamic exposure. Hide the original
unrebased curves while preserving their saved arrays. Retain the clipped-logit
histogram, selection threshold, and blue actual post-fill cash-slot fraction
below, with the current axis/grid conventions. Preserve black/blue paired
statistics over matched available windows and the documented BH columns.
Save modal-control comparisons alongside the primary report rather than
adding clutter to its account-value subplot.
Identify rebased legacy curves as visual references; use the separately
simulated matched-start controls for controlled performance claims.

Each pair needs one primary PNG and adjacent report JSON/monthly-decision CSV
whose names identify both frozen stock checkpoints, run IDs, and RL settings
identity. Show actual readiness/coverage, exposure checkpoint, training cutoff,
objective, and exploratory status. A legend must say "RL exposure", not imply
that an ordinal classifier was fitted.

### Required epoch-level and selected-pair plots

Produce both levels over the complete original portfolio-data daily axis:

- **Exposure epoch:** one full-history backtest PNG and adjacent report
  JSON/monthly-decision CSV for every completed exposure-training epoch of
  each pair. Epoch means the new exposure learner's epoch, not another scan
  or training of the frozen stock-model epochs. Use deterministic actions
  from that epoch's frozen checkpoint and normalizer.
- **Selected pair:** one explicitly identified primary PNG and adjacent
  artifacts per pair using its training-selected exposure checkpoint. These
  are the 170 required primary plots. Link each primary report to its selected
  epoch report and checkpoint.

Both levels retain the three accepted account curves, dynamic exposure and
cash-slot history, statistics, and explicit temporal warm-up gaps. Full range
means retaining the original axis, not inventing RL values before readiness.
Use pair/epoch-specific filenames and keep epoch outputs separate from primary
outputs so counting cannot confuse the two.

With `E` completed epochs per pair, require `170 * E` epoch PNGs in addition
to the 170 selected-pair primary PNGs. For differing approved budgets, use the
sum of completed epochs across pairs and record failures against expected
epochs. Every epoch is required; stock training's optional score-based plot
filter is not sufficient here.

Keep the development-only pilot restricted to its permitted dates. Full-range
epoch and primary plots belong to the separately approved exploratory
reporting phase, including explicit authorization for holdout-date access.
Generate them after training/checkpoint selection is frozen, not as feedback
for selecting epochs, pairs, or settings. They are exploratory visualizations,
not independent holdout tests.

Acceptance requires exactly 170 unique expected pairs and 170 nonempty,
decodable primary PNGs, excluding AppleDouble `._*` files and stale variants.
Also require the exact expected pair/epoch report set and nonempty, decodable
epoch PNGs. Validate baseline equality, full daily-axis monetary/cash alignment,
all referenced files, and representative visual readability at both levels.
Record incomplete pairs/epochs explicitly; they cannot be silently omitted
from the final count.

## 6. Implementation instructions and completion gates

Follow these stages in order. Complete each stage's check before requesting
permission for its dependent execution stage.

### Stage 1: preflight and freeze the pilot specification

- Read the [maintained architecture](../rl-architecture.md), the relevant
  [ADRs](../adr/), and the code references below.
- Verify the approved experiment worktree/branch and preserve outstanding
  edits. Inspect `main` read-only when comparing rewards; source checkpoint
  directories and other worktrees are inputs, not edit targets.
- Record the existing baseline implementation/artifact identities. Confirm
  the Python environment and installed numerical-library versions.
- Present the proposed objective, risk edge convention, exposure-training seed, learning
  rate, baseline update, regularization, epoch budget, checkpoint-selection
  rule, date boundaries, output root, and numerical acceptance tolerances.
- Request approval for unresolved choices rather than optimizing them
  against reports. The 24-month window does not determine the training span.

**Complete when:** the human has approved a reproducible pilot specification
and the implementation scope. No training has run.

### Stage 2: implement the smallest separate RL path

- Reuse snapshot construction and add only the policy, rollout/training
  adapter, checkpoint schema, and explicit CLI integration needed for RL.
- Add the dedicated exposure TOML and strict loader with explicit overrides,
  resolved-config persistence, fixed dates, and pilot/all-pairs selection.
  Populate and validate the shipped TOML as specified in Section 4. Keep stock
  withholding and date/pair sampling outside this implementation.
- Keep existing modal commands/artifacts compatible. RL checkpoints must
  have a distinct type/schema; reject cross-loading and feature-order
  mismatches rather than padding or reinterpreting coefficients.
- Share the execution transition between training and deterministic
  evaluation where possible. If extracting a helper, preserve existing
  behavior with focused regression tests.
- Keep candidate raw-price rewards separate from repaired report marks.
  Missing observations, unavailable execution, and accounting failures must
  follow explicit repository-standard error/status paths. A failed
  trajectory cannot become a successful zero-reward sample.
- Use explicit proposed pilot/sweep entry points. Their names/options must
  be documented only after implemented; current `exposure-temporal-sweep`
  remains the modal baseline, not an RL training command.
- Update maintained architecture/README once behavior is implemented and
  tested. Do not mark proposals as implemented merely because a plan exists.

**Complete when:** compilation and the focused tests below pass, the diff is
reviewed, the populated TOML resolves successfully, README/architecture match
the implemented behavior, and the user has received the full manual Linux
terminal command described in Section 10. Real-data training and report
regeneration have not started.

### Stage 3: execute only the approved development pilot

The user runs the supplied terminal command, or explicitly authorizes the
assistant to execute that bounded command. Check configuration and expected
external writes first.

**Complete when:** fixed-action replay agrees between training and evaluation
accounting; restored checkpoints reproduce deterministic actions and values;
controls use matched dates; diagnostics and development results are saved and reviewed.
A negative financial result must be reported without post-hoc retuning.

### Stage 4: freeze and report all 170 pairs

Request a separate catalog-sweep approval covering the execution budget,
settings, output root, and exploratory holdout-date access. Respect the user's
choice to run it in their own terminal.

**Complete when:** all 170 reports pass the catalog acceptance checks and the
required epoch reports pass the same checks. The sweep manifest/index reports
separate expected/completed/failed/pending counts for primary pairs and
pair/epoch reports. A development pilot is not a substitute for this final
reporting deliverable.

### Assisted permissions and publication

- Treat each permission-gated prerequisite as a standalone action. Wait for
  its successful result before dependent work; a pending prompt is not
  approval.
- Keep branch/worktree switches and any authorized merge atomic. Do not
  bundle them with training, credential setup, or publication.
- Request source implementation, real-data training, full-history generation,
  and independent holdout evaluation as distinct scopes. Holdout evaluation
  additionally requires the existing clean/frozen-source protocol and
  `holdout_approved = true`.
- Commit, push, PR creation, or merge requires explicit publication
  instructions. Do not automatically publish while completing an execution
  gate or commit generated plots, quote stores, model binaries, full decision
  dumps, credentials, or local absolute paths.
- If an input, approval, or budget is missing, record a blocked/incomplete
  status and stop that stage. Report the exact prerequisite rather than
  changing the experiment to make it run.

## 7. Focused validation required before real-data training

Add a few focused cases in the existing relevant suites, reusing current
fixtures. Validate the requirement, not just finite loss:

1. **Net reward:** a flat-price trade with costs produces negative reward;
   zero-cost flat prices produce zero. Compounded raw-account values and
   summed undiscounted log rewards agree within a stated numeric tolerance.
2. **Own trajectory:** changing sampled exposure changes holdings, costs,
   subsequent rewards, and the learning signal. Reference-account outcomes
   or ordinal labels cannot substitute for candidate rewards.
3. **Valid actions:** all 12 actions have finite probabilities; sampling is
   seed-reproducible; action 0 participates in learning; deterministic ties
   resolve consistently. An all-cash episode remains finite.
4. **Risk shaping:** Sharpe and Sortino match small hand-calculated net
   return sequences. Test zero downside/variance, insufficient history, and
   weight 0; confirm no implicit drawdown reward or double-counted growth.
5. **Causality/splits:** future scores, outcomes, and fill availability cannot
   change earlier observations. Normalization uses training rows only;
   complete transitions, histories, and account states respect boundaries.
6. **Execution parity:** fixed actions produce identical training/evaluation
   fills and monetary paths, including costs, qualification limits, integer
   affordability, and cash remainders. Failure cases stay explicit.
7. **Learning/replay:** a small synthetic learnable market shifts probability
   toward the better net action under a bounded fixed-seed test; restored
   checkpoints reproduce deterministic actions and values. Do not demand
   financial success from real-data tests or mask failed learning with
   assertion changes.
8. **Compatibility/reports:** modal behavior remains unchanged; RL checkpoints
   reject wrong schemas; synthetic catalogs cover exact-match resume and
   failed-pair accounting; saved baseline arrays and warm-up gaps remain
   intact and only the accepted three account curves appear. A small synthetic
   multi-epoch catalog produces every expected epoch report and one selected
   primary report per pair over the original daily axis. Verify separate
   counts, selected-epoch linkage, and that a missing/corrupt epoch artifact
   prevents reporting completion.
9. **Configuration/scope:** resolve the dedicated TOML and explicit overrides;
   reject invalid/unknown settings and unsupported date splits. Verify an
   overridden pilot checkpoint is honored, all-pairs mode enumerates exactly
   the catalog Cartesian product, and changing the training seed leaves pair
   membership, dates, and the permitted stock universe unchanged. Load the
   shipped populated TOML without launching training and test that the
   documented command's arguments reach the correct handler/configuration.

Compile changed Python files and run the narrow existing test selectors that
cover the change. Synthetic rollouts are sufficient for this stage; full
model training is not a syntax or unit-test check.

## 8. Provenance and reproducibility

Persist the following for each pair and link them from the sweep index:

- frozen stock-checkpoint, source-tree, data, config, baseline, feature-schema,
  and exposure-checkpoint hashes, with separate rendering provenance;
- fully resolved exposure TOML and overrides, pilot/all-pairs mode, history,
  objective formula/version, risk convention/weight, discount,
  exposure-training seed, optimizer, baseline state, epoch budget, and selection rule;
- exact training/validation transition dates, exclusions, normalizer state,
  episode boundaries, and selected exposure-policy parameters;
- monthly action probabilities, sampled/deterministic requested slots,
  selected/filled counts, cash slots, dollar cash, turnover/costs, execution
  status, and pre-/post-trade/next-pre-trade values;
- net monthly rewards, episode growth/risk components, loss/gradient
  diagnostics, risk-degeneracy flags, and deterministic control comparisons;
- daily raw-account histories and any distinct exploratory valuation
  histories, report files, output hashes, and readiness/coverage bounds.

Resume only an exact identity match. Changed source, data, active objective,
feature order, checkpoint, seed, or training budget requires a distinct run.
Validate completed artifacts rather than counting stale PNGs. Incomplete
training directories require explicit inspection/recovery; do not silently
restart with new random state or append to another experiment.

## 9. Code map and related documents

These are reuse targets, not a requirement to edit every file:

| Existing surface | Responsibility to inspect/reuse |
| --- | --- |
| [temporal_exposure.py](../../pytaaadl_rl/temporal_exposure.py) | Implemented temporal features, baseline orchestration, and artifact validation |
| [exposure.py](../../pytaaadl_rl/exposure.py) | Existing same-date aggregates, ordinal baseline, and slot-limited long selection |
| [exposure_experiment.py](../../pytaaadl_rl/exposure_experiment.py) | Frozen inference, reference-account context, chronological splits, simulation, catalogs, and replotting |
| [training.py](../../pytaaadl_rl/training.py) | Stock REINFORCE mechanics and risk-shaping reference; inspect before reuse rather than copying stock-specific loss/action logic |
| [environment.py](../../pytaaadl_rl/environment.py) | Whole-share execution, mark-to-market, and existing post-trade-denominator reward |
| [experiments.py](../../pytaaadl_rl/experiments.py) | Existing stock checkpoint selection and chronological training infrastructure |
| [full_history.py](../../pytaaadl_rl/full_history.py) | Accepted main-style report layout and preserved baseline arrays |
| [cli.py](../../pytaaadl_rl/cli.py) | Explicit command integration and error handling |
| [tests](../../tests/) | Existing exposure, accounting, training, operation, and rendering fixtures |

Keep a small separate exposure-policy module if stock-training classes cannot
be reused without coupling or changing their public behavior. Reuse the
accounting core, not the ordinal target or stock-specific sampler.

The [maintained architecture](../rl-architecture.md) describes implemented
behavior. The
[broader dynamic-exposure proposal](./2026-12-30__dynamic-exposure-and-rolling-risk-plan.md)
contains additional research/promotion gates; this narrower implementation
plan does not silently weaken them.

## 10. Required implementation handoff: manual Linux training command

Finish source implementation by telling the user exactly how to launch
training manually in their own terminal. This is a required deliverable, not
an instruction for the assistant to start the run.

- Provide a complete copy/paste Linux Bash command, including the repository
  working directory, verified environment launcher, implemented RL subcommand,
  populated exposure TOML, and any necessary explicit path/mode overrides.
  Use unbuffered Python output so progress is visible in the terminal.
- First give the bounded development-pilot command. After the separate
  all-pairs/reporting approval, provide the full 170-pair command and any
  separate full-history rendering command required by the implemented CLI.
  State which command trains, validates, or generates required plots.
- Explain the resolved output root, fixed date split, epoch count, and expected
  epoch/primary plot counts. Identify holdout-inclusive plotting as exploratory
  and separately authorized, not an independent holdout evaluation.
- Verify command syntax against the actual parser/help and config resolution
  without launching expensive training. Provide concrete verified values for
  the user's environment; do not leave model IDs or required flags as
  unexplained placeholders.
- Put the same implemented command and configuration explanation in README,
  and update the maintained architecture to distinguish the new RL path from
  the preserved modal baseline and stock trainer.

At the documentation-only stage, the RL command and TOML do not yet exist.
Present the runnable command only after implementation and verification;
`exposure-temporal-sweep` is not a substitute for RL training. End the
implementation response with the applicable manual terminal command and leave
execution to the user unless they explicitly authorize otherwise.
