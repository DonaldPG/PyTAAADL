# Implementation plan: learnable long/cash exposure

- Date: 2026-12-04
- Updated: 2026-12-28
- Status: core implementation complete on the scenario branch; paired training
  and locked-holdout evaluation not run
- Branch: `experiment/learnable-exposure`, created directly from `main`
- Related decision:
  [bear-market training strategy decision](./2026-12-03__bear-market-training-strategies.md)
- Scenario count: one
- Short-only role: inverse-return indicator/overlay only, never a true short
  account or promoted short profit

## Implementation status (2026-12-28)

Implemented on `experiment/learnable-exposure`:

- backward-compatible learned/fixed exposure configuration;
- `K + 1` exposure head and joint stochastic action;
- all-cash and partial-exposure REINFORCE credit;
- deterministic argmax exposure inference with legacy fixed-mode preservation;
- integer-share accounting integration and checkpoint compatibility;
- development-validation-only fixed-regime metrics;
- exploratory full-history metrics explicitly namespaced `exploratory_*`;
- `epoch-metrics.csv`, `decision-metrics.csv`, and paired comparison output;
- exposure/regime backtest plots and all-epoch overlays; and
- `compare-exposure` CLI support plus focused and full test coverage.

Not performed:

- the five full paired development runs;
- checkpoint promotion;
- locked-holdout evaluation; or
- a final economic assessment.

## Goal

Implement one independently branched scenario that teaches a stochastic
policy to choose `0` through `K` active conceptual stock slots, gives the
cash/partial-cash decision a REINFORCE gradient, and uses the same action at
deterministic inference. Preserve the existing stock-ranking objective and
whole-share accounting.

The scenario must optimize traded portfolio profit subject to fixed bull,
neutral, and bear guardrails. It must also produce complete per-epoch
parameters and metrics, decision-level evidence, and backtest overlays that
make profit and return consistency inspectable.

## Definition of done

The scenario is complete when an agent can:

1. create the branch directly from `main`;
2. run the frozen control and candidate from resolved TOML files;
3. demonstrate that 0, partial, and full exposure are legal stochastic and
   deterministic actions;
4. demonstrate that an all-cash action has a finite, nonzero exposure log
   probability and receives policy-gradient credit;
5. reproduce an existing fixed-slice control with exposure learning disabled;
6. emit all required external run artifacts, including `epoch-metrics.csv`;
7. generate profit, consistency, regime, exposure, and benchmark overlays;
8. compare all configured seeds and five paired split runs;
9. preserve locked-holdout controls; and
10. pass focused tests, compile checks, `git diff --check`, and an artifact
    audit.

## Branch bootstrap

The implementation agent must first inspect and stop if the current worktree
has changes that overlap its target files. It must not discard, reset, commit,
or transfer unrelated uncommitted work. Ask the maintainer to preserve or
commit the outstanding planning/configuration work before branch creation.

```bash
git status --short --branch
test "$(git branch --show-current)" = "main"
MAIN_BASE="$(git rev-parse main)"
git fetch origin main
test "$MAIN_BASE" = "$(git rev-parse origin/main)"
git switch -c experiment/learnable-exposure "$MAIN_BASE"
test "$(git branch --show-current)" = "experiment/learnable-exposure"
git rev-parse main
```

Persist the printed base commit in the scenario run manifest; do not create a
temporary tracked or untracked file. Never branch from or merge
`experiment/short-only`.

`main` must remain an immutable base after this point. Before every edit batch,
commit, generated run, or push, the agent must assert:

```bash
test "$(git branch --show-current)" = "experiment/learnable-exposure"
test "$(git rev-parse main)" = "$MAIN_BASE"
```

Do not commit a literal `MAIN_BASE` shell variable into source. Record the
resolved SHA-256 Git commit hash in the external source manifest.

Implementation commits are allowed only on `experiment/learnable-exposure`.
Because each shell invocation may not retain `MAIN_BASE`, use the resolved
commit hash recorded in the run manifest for later comparisons. Push only the
scenario branch explicitly:

```bash
git push -u origin experiment/learnable-exposure
```

Never run an unqualified `git push`, `git commit` while on `main`, or a command
that updates `main`. Do not merge to `main` as part of implementation. A merge
or pull request is a separate maintainer-approved publication step.

## A. Freeze the control contract

### A1. Record baseline provenance

Before model edits, create these checked-in scenario inputs:

```text
configs/learnable-exposure/control.toml
configs/learnable-exposure/candidate.toml
configs/learnable-exposure/regimes.json
configs/learnable-exposure/splits.json
```

`control.toml` must resolve exposure learning to disabled and otherwise match
the approved main control. `candidate.toml` must differ only by the exposure
scenario controls described below. The first implementation run must not change
data, stock labels, costs, seed sets, split windows, or selection settings at
the same time.

`splits.json` must freeze the five paired development checks below. The shared
`validation_end_year = 2023` boundary is intentional: every check can observe
the 2020 and 2022 bear windows plus the applicable earlier bull/neutral
windows, while remaining before the locked holdout.

| Split | Train start | Train end | Validation start | Validation end |
| --- | ---: | ---: | ---: | ---: |
| 01 | 2004 | 2006 | 2007 | 2023 |
| 02 | 2004 | 2008 | 2009 | 2023 |
| 03 | 2004 | 2010 | 2011 | 2023 |
| 04 | 2004 | 2012 | 2013 | 2023 |
| 05 | 2004 | 2014 | 2015 | 2023 |

These checks are nested and not independent crises. Each candidate run uses
the listed split with identical control, seeds, and artifact rules. If the
loaded panel's locked holdout begins in or before 2023, stop and reject the
config rather than shortening the registered window after results are known.

The source manifest must contain:

- base and current Git commit;
- `git_dirty`;
- Python and PyTorch versions;
- config source and SHA-256;
- data and symbol-list SHA-256;
- resolved train, validation, and holdout dates;
- seed list and withheld symbols;
- normalizer fit range; and
- control/candidate label.

### A2. Freeze score semantics

With exposure disabled, preserve:

- sigmoid probabilities for training BCE and Plackett-Luce sampling;
- unclipped raw logits for ranking;
- clipped raw logits for the current deterministic selection/report score;
- the existing strict `minimum_selection_probability` behavior; and
- `ALL_CASH` only through the existing stock threshold path.

The new learned-exposure decoder applies only when enabled. Changing these
legacy semantics is a separate bug or migration, not part of this experiment.

### A3. Fixed regimes

`regimes.json` must freeze these inclusive date ranges:

```json
{
  "schema_version": 1,
  "bear": [
    ["2007-10-09", "2009-03-09"],
    ["2020-02-19", "2020-03-23"],
    ["2022-01-03", "2022-10-14"]
  ],
  "neutral": [
    ["2011-01-03", "2011-12-30"],
    ["2015-01-02", "2015-12-31"],
    ["2018-01-02", "2018-12-31"]
  ],
  "bull": [
    ["2009-03-10", "2010-12-31"],
    ["2013-01-02", "2013-12-31"],
    ["2017-01-03", "2017-12-29"]
  ]
}
```

The reporting code must treat these values as labels, not model features. If a
window has no permitted decisions, it must emit `unavailable` and not derive a
zero from missing data.

## B. Configuration contract

Add exposure settings without changing existing defaults. Extend
`TrainingRuntimeConfig` in `pytaaadl_rl/config.py` with:

| Setting | Default | Meaning |
| --- | ---: | --- |
| `exposure_mode` | `"fixed"` | `"fixed"` preserves main; `"learned"` enables the scenario |
| `exposure_entropy_weight` | `0.01` | fixed entropy bonus for exposure exploration |
| `exposure_policy_weight` | `1.0` | scale for the joint exposure/stock policy gradient |
| `exposure_inference_mode` | `"argmax"` | deterministic decoder used in evaluation |
| `exposure_minimum_probability` | `0.0` | initial support floor, not the stock threshold |

Add one artifact setting:

| Setting | Default | Meaning |
| --- | ---: | --- |
| `regime_windows_path` | `None` | optional relative path to `regimes.json` |

Validation rules:

- fixed mode retains all old behavior and accepts old configs;
- learned mode requires `number_stocks >= 1`;
- learned mode currently supports `argmax` only;
- entropy, policy, and floor values are finite and nonnegative; and
- a configured regime file must exist and match the schema above.

Update `config.py` coercion for `regime_windows_path` so it is resolved as a
path, not a generic string. Include it in `config_dict`, TOML serialization,
resolved-config comparisons, and tests.

Write unknown-key, invalid-enum, negative-value, and old-checkpoint tests. Do
not overload `minimum_selection_probability` as an exposure setting.

## C. Policy contract

Modify `pytaaadl_rl/policy.py` while preserving the current stock-only public
methods.

### C1. Add an exposure head

Extend `StockSelectionPolicy` with:

```python
def forward_exposure_logits(self, global_context: Tensor) -> Tensor:
    """Return K+1 logits for exposure levels 0 through K."""
```

The model constructor should accept `number_stocks: int | None = None`. A
`None` value means fixed mode and creates no exposure parameters, preserving
the exact fixed-mode state-dict shape and legacy checkpoint fixtures. Learned
mode must pass `number_stocks` explicitly from `TrainingConfig`. The agent
must update the model construction in `train_run` and checkpoint restoration;
it must not instantiate a learned-capable model with an inconsistent `K`.

The exposure head should initially be a small projection from the same global
account context, not a new per-stock encoder:

```text
global_context(3) -> global_projection -> exposure_head -> (K + 1)
```

The stock `forward` and `forward_logits` methods retain their current meaning.

### C2. Extend the sampled action

Extend `SampledAction` without removing existing properties:

```python
@dataclass(frozen=True, slots=True)
class SampledAction:
    ordered_indexes: tuple[int, ...]
    ordered_probabilities: tuple[float, ...]
    log_probability: Tensor
    exposure_slots: int = 0
    exposure_log_probability: Tensor | None = None
    stock_log_probability: Tensor | None = None
    exposure_probability: float | None = None
```

Compatibility constructors must remain valid for current tests. In learned
mode, require both component log probabilities and set:

```text
joint log probability =
    exposure_log_probability + stock_log_probability
```

`all_cash` means `exposure_slots == 0` when
`exposure_log_probability is not None`; otherwise it means no ordered indexes
for legacy stock-only actions.

### C3. Joint sampler

Add a separate `sample_portfolio_action(...)` function rather than hiding
exposure behavior inside the legacy stock sampler.

Required algorithm:

1. Validate the finite stock probability vector and `number_stocks`.
2. Determine `eligible_count`.
3. Allow exposure levels `0` through `min(K, eligible_count)`.
4. Normalize exposure probabilities only over those allowed levels.
5. Sample one exposure level with the seeded trainer generator.
6. If the exposure is zero, return a real action with no stock indices, finite
   exposure log probability, and a zero stock log-probability tensor.
7. Otherwise sample exactly that many stocks without replacement from all
   positive sigmoid weights, using a cutoff of zero.
8. Return the sum of the exposure and stock log probabilities.

The zero-exposure path must not use `probabilities.sum() * 0.0` as a replacement
for the exposure probability; that legacy zero term is only a stock-action
artifact.

## D. Training change

Modify `pytaaadl_rl/training.py`.

### D1. Preserve legacy and candidate paths

Branch only at the action boundary:

```python
if config.exposure_mode == "learned":
    action = sample_portfolio_action(
        stock_probabilities,
        exposure_logits,
        number_stocks=config.number_stocks,
        generator=self.generator,
    )
else:
    action = sample_plackett_luce(
        stock_probabilities,
        number_stocks=config.number_stocks,
        minimum_selection_probability=0.0,
        generator=self.generator,
    )
```

Do not change BCE or RankNet formulas for the first candidate. Their loss
weights and the current reward formula must remain identical to control.

### D2. Build the exact executed selection

For learned mode:

- use `action.exposure_slots` as the selected count;
- set `conceptual_slot_weights` to `1 / K` for every selected stock;
- set `cash_slots = K - exposure_slots`;
- set `status = "ALL_CASH"` only at zero exposure; and
- preserve the sampled stock order for a given action.

Mask reward-excluded or unavailable candidate stocks before the joint sampler.
If that reduces stock support, exposure levels above the executable count
must be masked. Do not sample a stock and later silently drop it while
retaining an exposure decision for a larger slot count.

### D3. Gradient contract

The candidate policy-gradient term is:

```text
loss_pg = -mean(
    exposure_policy_weight
    * advantage
    * (exposure_log_prob + stock_log_prob)
)
```

All valid actions, including all cash, contribute. Keep an action excluded
only for an explicit hard failure such as missing execution data, and record
that reason. Do not use `not action.all_cash` as the active mask in learned
mode.

Add the exposure entropy bonus separately:

```text
loss_entropy = -exposure_entropy_weight * mean(exposure_entropy)
```

Do not subtract entropy from the supervised BCE or ranking components.

Extend `LossBreakdown` with:

- `exposure_policy_gradient`;
- `exposure_entropy`;
- `stock_policy_gradient`;
- `mean_exposure_slots`;
- `all_cash_action_fraction`;
- `exposure_action_counts` for levels `0..K`; and
- `exposure_head_gradient_norm`.

Keep aggregate metric names backward compatible by reporting the total policy
gradient in `policy_gradient`.

### D4. Checkpoint contract

Increment the checkpoint format version. A checkpoint must record:

- exposure mode and all exposure settings;
- model state for the exposure head;
- optimizer state;
- sampler RNG state; and
- action/decoder schema version.

Loading behavior:

- an old fixed-mode checkpoint may be loaded by fixed-mode control code;
- a learned checkpoint is rejected if the exposure `K` or decoder version
  differs;
- an old checkpoint must never be silently loaded with missing exposure head
  weights in learned mode; and
- resume validation still rejects an incompatible objective.

## E. Deterministic selection and evaluation

Modify `pytaaadl_rl/evaluation.py`, and add a decoder in
`pytaaadl_rl/selection.py` only for the new action. Preserve the existing
`select_probabilities` function for fixed mode.

### E1. Learned-exposure decoder

At inference, calculate:

1. stock logits and exposure logits;
2. mask exposure levels that exceed eligible stock support;
3. choose the highest-probability allowed exposure level (`argmax`);
4. sort eligible stocks by raw logit, then symbol for ties;
5. select exactly the decoded number of stocks;
6. ignore `minimum_selection_probability` for stock eligibility in this mode;
   it remains available and recorded for the legacy control only;
7. retain clipped logit values for reporting histograms and diagnostics; and
8. continue to apply exclusions, whole-share affordability, fills, and costs
   in the current environment.

If the decoder cannot select a stock because its fill is unavailable, retain
the existing explicit execution failure status; do not silently substitute a
different stock or invent a quote.

### E2. Legacy selection tests

The following must remain bit-for-bit behaviorally compatible in fixed mode:

- clipped raw logits form deterministic selection scores;
- the threshold is strict `>`;
- ties use raw score and then symbol order;
- all-cash is possible; and
- existing report fields keep their meanings.

### E3. Calibration metrics

Extend calibration, validation, full-history, and recommendation metrics to
include:

- selection/exposure coverage;
- all-cash and partial-cash decision counts;
- mean/min/max desired exposure;
- exposure-level histogram;
- exposure-head entropy;
- actual post-fill stock weight and cash remainder; and
- exposure transitions and whipsaw turnover.

## F. Inverse-price indicator use

Do not add true shorts, negative quantities, borrow cost, or margin code.

The existing `experiment/short-only` branch may be used only as a read-only
comparison to produce an external inverse-proxy overlay:

1. reproduce a preregistered inverse-proxy run externally;
2. load its decision dates and selected-count history;
3. normalize the inverse model's selected fraction to a 0-through-1
   `inverse_activity_fraction`;
4. use that fraction directly as a provisional `inverse_cash_indicator`; and
5. overlay it against the learned exposure model's actual cash weight.

The overlay must not feed the exposure model, change its reward, select its
checkpoint, or be included in account values. Agreement is a descriptive
research result:

```text
high inverse activity
    + low long exposure
    + poor benchmark
```

may support the interpretation that inverse-return selection is a useful
cash indicator. Disagreement is not a reason to retune the exposure candidate
on the same development data.

If the team later wants to use the inverse model as an actual input, that is a
new independent scenario. It must branch from `main`, freeze the companion
models, prevent training-data self-leakage, and prove point-in-time inference.

## G. Epoch and run metrics

Add `write_scenario_epoch_csv(...)` or an equivalent module used by
`train_run`. It must append or replace one unique row for
`(run_id, seed, epoch)`, never merge rows from multiple configs accidentally.

### G1. Required identity and parameter columns

Every epoch row must contain:

```text
scenario, branch, base_commit, run_commit, run_id, git_dirty
config_sha256, data_sha256, control_or_candidate, datetime_local
seed, epoch, epochs
train_start_year, train_end_year, val_start_year, val_end_year
lookback_sessions, horizon_sessions, threshold_percent
number_stocks, minimum_selection_probability, weighting
withheld_stock_fraction, fixed_withheld_symbols_path
learning_rate, batch_size, discount_factor, baseline_update_rate
probability_loss_weight, relative_score_weight, l2_weight
risk_metric, risk_adjusted_objective_weight
gradient_clip_norm, deterministic, convolution_mode, split_mode
validation_lookback_policy, adaptive_threshold_enabled
adaptive_threshold_increase, adaptive_threshold_decrease
adaptive_threshold_patience, adaptive_threshold_minimum, adaptive_threshold_maximum
exposure_mode, exposure_policy_weight, exposure_entropy_weight
exposure_inference_mode, exposure_minimum_probability
regime_windows_path
```

Paths written to a committed aggregate must be relative repository paths or
sanitized labels. Full private absolute paths may exist only in external run
artifacts.

### G2. Required epoch training columns

```text
training_decisions, loss, policy_gradient
exposure_policy_gradient, stock_policy_gradient, exposure_entropy
probability_bce, relative_ranking_loss, l2, grad_norm
baseline, exposure_head_gradient_norm
mean_exposure_slots, all_cash_action_fraction
exposure_level_0 ... exposure_level_K
```

### G3. Required performance columns

For every epoch and seed:

```text
calibration_terminal_value, calibration_return
calibration_sharpe, calibration_sortino
validation_terminal_value, validation_return
validation_sharpe, validation_sortino
validation_max_drawdown, validation_average_drawdown
validation_monthly_cvar_5, validation_negative_month_fraction
selection_coverage, mean_exposure, exposure_churn
all_cash_decisions, partial_cash_decisions
average_holdings, average_turnover, cumulative_costs
unavailable_fills, unaffordable_fill_count
best_calibration, best_development
```

Each epoch CSV must also contain traded and eligible-basket Sharpe and Sortino
columns for the fixed historical comparison periods:

```text
traded_sharpe_2007_2008, bh_sharpe_2007_2008
traded_sortino_2007_2008, bh_sortino_2007_2008
traded_sharpe_2015, bh_sharpe_2015
traded_sortino_2015, bh_sortino_2015
traded_sharpe_2021_2022, bh_sharpe_2021_2022
traded_sortino_2021_2022, bh_sortino_2021_2022
```

For each fixed window in `regimes.json`, add:

```text
<regime>_<window_id>_decision_count
<regime>_<window_id>_traded_return
<regime>_<window_id>_control_return
<regime>_<window_id>_return_ratio
<regime>_<window_id>_traded_max_drawdown
<regime>_<window_id>_control_max_drawdown
<regime>_<window_id>_sharpe
<regime>_<window_id>_sortino
<regime>_<window_id>_mean_exposure
<regime>_<window_id>_cumulative_costs
```

Regime metrics used for ranking must be calculated from the permitted
development-validation mask. Full-history regime metrics can be generated for
diagnostics only and must be stored under an `exploratory_*` prefix. Never use
an exploratory fixed-window value as a checkpoint-selection or promotion
metric.

If a prerequisite metric is unavailable, use an empty CSV value and a
machine-readable reason in JSON. Do not use zero, `NaN`, or infinity as a
success-shaped fallback.

### G4. `decision-metrics.csv`

One row per seed, epoch, decision, and fill attempt must include:

```text
decision_date, fill_date, segment
regime, regime_window_id
exposure_slots, exposure_probability, exposure_entropy
stock_count, stock_symbols
cash_slots, desired_cash_weight, actual_cash_weight
previous_exposure_slots, exposure_change
turnover, gross_traded_notional, costs
reward, account_value_before, account_value_after
ineligible_count, unavailable_fill_count
status, inverse_cash_indicator
```

`inverse_cash_indicator` may be blank. Its source run ID and SHA-256 must be
present in the run manifest whenever it is populated.

## H. Required plots

All plots are generated by an implementation-owned report module, not by a
one-off notebook.

### H1. Per-epoch plot

For every retained epoch:

- traded portfolio value;
- equal-weight eligible-basket benchmark;
- fixed-regime background bands;
- desired and actual cash percentage in a lower panel;
- optional inverse cash indicator as a dashed diagnostic line;
- drawdown in a second lower panel;
- selected seed/epoch, config hash, and "exploratory" or holdout role label.

Use raw executable prices for buy/sell actions and retain the current
repaired-mark distinction for exploratory valuation.

### H2. Combined profit overlay

One plot must overlay:

- frozen control;
- candidate best-calibration checkpoint;
- candidate best-development checkpoint;
- best-profit epoch subject to development guardrails;
- best-consistency epoch;
- equal-weight benchmark; and
- all-epoch candidate histories in low-opacity gray.

Every overlaid candidate must use the same initial value and permitted
evaluation dates.

### H3. Consistency overlay

Generate one normalized plot by fixed regime:

- bull, neutral, and bear panels;
- control, best profit, and best consistency;
- panel return and maximum drawdown annotations;
- exposure/cash overlay beneath each panel; and
- a 90% guardrail line for each control-return ratio.

The "best consistency" line is descriptive. It cannot override failed
profit/guardrail constraints during promotion.

### H4. Epoch scatter

Plot terminal validation profit on the y-axis, worst regime-to-control return
ratio on the x-axis, and marker size by turnover/cost. Mark the 90% bull and
neutral constraint and the 20% bear improvement threshold. Every seed and
epoch must appear, not only selected checkpoints.

## I. Evaluation and checkpoint selection

### I1. Paired runs

Five explicit chronological train/validation split configurations must be
preregistered before running candidates. The control and candidate must use:

- the same five splits;
- the same seed list;
- the same withheld symbols;
- the same panel and hashes;
- the same costs and fills;
- the same epoch count; and
- the same allowed checkpoint classes.

The five splits are repeated paired checks, not five independent economic
crises.

### I2. Guardrail calculation

For each split and regime window:

- `control_return` and `candidate_return` are compounded over permitted
  decisions;
- `bull_retention = candidate_return / control_return` only when both returns
  are positive; otherwise use the absolute terminal-value ratio and report
  the exact formula used;
- a candidate passes bull or neutral if retained traded profit is at least 90%
  of control;
- bear loss improvement is calculated from loss magnitude when the control
  return is negative; and
- a candidate also corroborates the bear result with a lower maximum drawdown
  magnitude or an explicitly documented loss-as-positive control.

No aggregate may average away a failed fixed window without retaining the
window-level failure in the report.

### I3. Profit and consistency ranking

After hard guardrails:

1. `best_profit` is the candidate epoch with highest permitted validation
   terminal value.
2. `best_consistency` is the candidate epoch with highest worst
   regime-to-control ratio, then highest average regime ratio.
3. Promotion requires profit and consistency to survive the 4-of-5 split gate.
4. Ties use lower maximum drawdown, then lower cumulative cost, then smaller
   epoch number.

The agent must not optimize the consistency formula against the holdout or
change this tie order after candidate results are inspected.

## J. Test plan

Add focused tests before each integration stage. At minimum:

### Policy tests

In `tests/test_policy_training.py`:

- exposure logits have shape `(K + 1)`;
- all exposure levels have finite sampled probability;
- exposure level zero has a finite, negative log probability when enabled;
- zero exposure has an empty stock action and valid gradient;
- joint action log probability equals the sum of components;
- the sampler never repeats a stock index;
- the sampler masks exposure levels above eligible support;
- CPU and MPS sampling remain reproducible for fixed seeds;
- legacy stock-only output and checkpoint fixtures remain unchanged.

### Training tests

- fixed mode reproduces the existing update/checkpoint fixture;
- learned zero exposure contributes nonzero policy-gradient input;
- learned partial exposure produces `K`-slot Selection cash weights;
- all-cash actions can be followed by recovery exposure without state errors;
- excluded/unavailable stocks are masked before sampling;
- a learned episode's exposure and stock gradient norms are finite;
- checkpoint round-trip reproduces action, RNG state, and next update.

### Selection and accounting tests

In `tests/test_selection.py`, `tests/test_environment.py`, and evaluation
tests:

- decoder argmax selects 0, partial, and full exposure;
- exact slot and cash weights sum to one;
- ties resolve consistently;
- whole-share affordability still creates cash remainder;
- costs and turnover are calculated from actual quantities;
- unavailable fill and unavailable holding paths remain explicit;
- no negative or fractional share can enter the active path.

### Report and CSV tests

- CSV contains every config and metric column;
- one row replaces only the same run/seed/epoch tuple;
- fixed-regime dates are inclusive;
- missing windows are marked unavailable rather than zero;
- external/private paths are not copied into committed aggregate schemas;
- plots contain control, candidate profit, consistency, benchmark, regime, and
  exposure overlays; and
- inverse indicator absence does not prevent report generation.

## K. Agent execution sequence

The implementation should proceed in small, independently verifiable commits.
Do not commit trained artifacts.

1. **Bootstrap and issue**
   - verify the repository and branch;
   - create or locate a GitHub issue if maintainer policy requires one;
   - record the base commit.

2. **Config and tests**
   - add fixed defaults, validation, and config round-trip tests;
   - run config-focused tests.

3. **Action policy**
   - add exposure logits and joint sampler;
   - run policy tests only.

4. **Training path**
   - add all-cash and partial exposure gradients;
   - preserve the fixed-mode fixture;
   - run training tests.

5. **Inference path**
   - add learned deterministic decoder;
   - run selection, environment, and evaluation tests.

6. **Metrics and reports**
   - add epoch and decision CSVs, regime metrics, and plots;
   - run CSV/report tests.

7. **Smoke training**
   - run a tiny synthetic smoke test and one short real-data control/candidate
     pair with a reduced epoch count; do not tune based on it.

8. **Full paired experiment**
   - run the five preregistered splits externally;
   - produce aggregate results;
   - do not approve holdout yet.

9. **Review and promotion**
   - inspect the Git diff, test output, manifests, CSV schemas, and plot
     legends;
   - verify the current branch is `experiment/learnable-exposure`;
   - verify the local and remote `main` refs still equal the recorded base
     commit;
   - stop before holdout;
   - require an approved, clean-source holdout execution.

## L. Commands and validation

From the repository root:

```bash
uv sync --locked
uv lock --check
uv run pytest -q tests/test_policy_training.py
uv run pytest -q tests/test_selection.py tests/test_environment.py
uv run pytest -q tests/test_full_history.py tests/test_operations.py
uv run pytaaadl-rl --help
uv run python -m py_compile pytaaadl_rl/config.py
uv run python -m py_compile pytaaadl_rl/policy.py
uv run python -m py_compile pytaaadl_rl/selection.py
uv run python -m py_compile pytaaadl_rl/training.py
uv run python -m py_compile pytaaadl_rl/evaluation.py
uv run python -m py_compile pytaaadl_rl/full_history.py
git diff --check
test "$(git branch --show-current)" = "experiment/learnable-exposure"
test "$(git rev-parse main)" = "$(git rev-parse origin/main)"
```

The branch checks are mandatory. If `origin/main` legitimately advances, the
agent must report it and stop; it must not rebase, fetch over, or update
`main` implicitly or during implementation. After implementation starts, a
later `main` advance is recorded as an external repository event and is not
incorporated without a separate maintainer-approved rebase review.

The exact long experiment commands must be generated from the two checked-in
TOMLs and documented in the branch README/report. A run command must set
external output roots and must not write generated plots or CSVs into tracked
source paths.

Use the narrowest focused test after each step. Run the full suite only after
the complete implementation passes focused tests. Do not run 100-epoch model
training merely to validate an isolated code change.

## M. External artifact layout

The external run root must be a sibling or configured location outside the Git
worktree:

```text
<external-root>/
  learnable-exposure/
    <run-id>/
      config.toml
      source-manifest.json
      checkpoints/
        seed-<seed>-epoch-<epoch>.pt
      json/
        seed-<seed>-epoch-<epoch>.json
      csv/
        epoch-metrics.csv
        decision-metrics.csv
        paired-comparison.csv
      plots/
        full-history/
          seed-<seed>-epoch-<epoch>.png
        overlays/
          profit-overlay.png
          consistency-overlay.png
          epoch-profit-consistency.png
```

A committed aggregate file may contain only run IDs, hashes, sanitized
parameter columns, aggregate metrics, and relative source references. It may
not contain private paths, model weights, quote data, credentials, or HDF5
contents.

## N. Stop and rejection rules

Stop or reject the scenario when:

- the exposure head almost always selects full or zero exposure;
- all-cash becomes persistent in normal or bull validation periods;
- bull or neutral retained return falls below 90% of control;
- bear improvement depends on only one seed, epoch, or crisis;
- the apparent gain disappears after the existing costs;
- exposure adds churn without a compensated return improvement;
- a candidate needs the locked holdout to select an epoch;
- inverse-proxy results must be relabeled as short profit to claim success;
- the code weakens unavailable-fill, whole-share, no-leakage, or report-price
  invariants; or
- the implementation combines this scenario with an unselected market-context,
  target, reward, weighting, or true-short change.

If the candidate fails, retain the branch, tests, and negative result as
research evidence. Do not merge a failed strategy into `main` merely because
the infrastructure is useful.

## O. Holdout approval

The final two complete panel years remain locked. The branch must first pass
development and artifact audits. A holdout evaluation is permitted only when:

- the branch is a clean source revision;
- code and config are frozen;
- checkpoint selection is fixed;
- `holdout_approved = true` is explicitly set in the approved run;
- source, data, symbol, and config hashes are recorded; and
- no result from the holdout is used for retraining or checkpoint retuning.

Any exploratory full-history plot remains labeled exploratory even if it
contains the final years.
