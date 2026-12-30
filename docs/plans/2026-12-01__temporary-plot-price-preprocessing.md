# Temporary full-history plot price preprocessing

Status: revision 4 approved and implemented; validated, awaiting final commit approval.
Date: 2026-12-01.

## Goal and approved scope

Temporarily repair prices in memory for the exploratory full-history backtest
plot and its companion JSON/summary while the source HDF5 is repaired elsewhere.
Never write to the HDF5 or mutate the supplied `MarketPanel`. Do not change
training, calibration, checkpoint selection, ordinary evaluation, forward
testing, or legacy numbered scripts.
Despiked/interpolated stock quote histories exist only in memory or temporary
arrays. Do not persist them to HDF5, JSON, CSV, or another quote store. Report
artifacts may contain derived account values, aggregate repair counts, and
individual fallback audit events, not a replacement stock-history matrix.
Despiking removes suspected outlier anchors before interpolation; it can
stabilize downstream averages/trend fits, but this change does not add or
alter SMA measures or extrapolation algorithms.

The user confirmed:

- Scope is the exploratory full-history plot and its companion report only.
- Commit existing code, tests, README, and dependency changes before implementing;
  exclude `docs/stock-holding-price-scan.csv`.
- Missing held prices use the latest observed valid price on or before the
  valuation date in that calendar month. Allow the preceding month-end price
  for next-session liquidation, but never a future quote or unlimited carry.

Baseline commit: `3084d11` (exploratory full-history reporting).
Baseline validation: 44 passed, 1 skipped with
`uv run --frozen pytest -q tests/test_full_history.py tests/test_segments_features.py tests/test_operations.py`;
compilation of changed Python files and `git diff --check` passed. An initial
test invocation named a nonexistent test file; no tests ran, then the corrected
command above succeeded.

Read-only inspection of the configured real HDF5 on 2026-12-01 found a
6,776-session by 697-symbol panel (2000-01-03 through 2026-11-25).
Across 299 qualifying monthly decisions, all 167,596 raw eligible fill quotes
were present. There were zero missing eligible fill quotes. This is evidence
that strict missing-buy rejection is feasible on the current data, not a
guarantee for subsequently changed data.

A read-only finite-median despiking audit flagged 17,089 observations across
531 symbols (maximum 61 per symbol), including 640 eligible fill quotes
across 138 qualifying months. Rejecting all these execution observations
would prevent completion. The user therefore additionally confirmed:
**use repaired prices for plot valuation, actual raw same-day quotes for
trades, and the approved held-position fallback when raw prices are missing.**
Flagged raw execution quotes are permitted because they are observed, not
interpolated; expose this distinction instead of claiming they were repaired.

Revision 4 read-only held-path audit: simulated the monthly BH candidate
superset, which covers every possible traded holding, over 323 calendar
months. Found 181 missing raw held marks across 8 months (maximum 47 in one
month), including 17 missing decision quotes and 17 missing fill quotes.
There were zero retained symbols with missing fill quotes. Of those marks,
34 had no earlier quote in the current month; all 34 were within the
decision/fill bridge window and had a preceding-month observed quote.
There were zero unrecoverable cases under the planned fallback policy.
No model inference, training, write access, or output quote files were used.
This audit establishes feasibility for current raw gaps, not causality or
performance of the retrospective repaired marks.

## Reference findings

Reviewed DonaldPG/PyTAAA branch `refactor-2026-08-30`, pinned to
`cb76faf1f238e6a42056bdcc940b2a5b8a9e9fd0`:

- [Data cleaning implementation](https://github.com/DonaldPG/PyTAAA/blob/cb76faf1f238e6a42056bdcc940b2a5b8a9e9fd0/functions/ta/data_cleaning.py)
- [Quote update call sites](https://github.com/DonaldPG/PyTAAA/blob/cb76faf1f238e6a42056bdcc940b2a5b8a9e9fd0/functions/UpdateSymbols_inHDF5.py)

`cleanspikes` scores adjacent forward/reverse price ratios using
median-centered deviations, standard deviations of non-unit valid ratios,
a `1e-5` stabilizer, and a default threshold of `5.0`. Its `periods=20`
argument is unused. It replaces flagged observations with NaN.
NaNs in any ratios can contaminate the unfiltered medians and disable
spike detection; its explanatory docstring is not an exact algorithmic contract.

`interpolate` actually fills only interior NaNs between first and last valid
observations, linearly in session-index space. Contrary to its example,
current Python execution preserves trailing NaNs. Entirely missing series
are returned unchanged.

`cleantobeginning` replaces leading NaNs with the first valid value and leaves
interior/trailing gaps unchanged; entirely missing series remain missing.

Quote-update call sites mostly use
`cleanspikes -> interpolate -> cleantobeginning`; another uses an additional
leading fill before interpolation, with the same boundary result. They write
back to HDF5; this plan deliberately does not.

Local prior art lives in `functions/TAfunctions.py`, but importing that legacy
module loads unrelated plotting, scientific, and model dependencies. The RL
package should not acquire those imports or modify shared legacy behavior.

## Implementation design

### 1. One strict report-only configuration flag

Add `[data].preprocess_backtest_prices = true` to `configs/rl-experiment.toml`.
Add the same default to `DataConfig` and `DEFAULTS`, and strict boolean
coercion in `config.py`, including existing `--set` support. Reject strings,
numbers, and other non-booleans. Existing TOML files that omit it default to
true; false disables the three preprocessing steps, not the holdings fallback.

The flag is consumed only by `report_full_history`. Config serialization will
include it naturally, so configuration hashes/manifest metadata may change;
training calculations must not consult it.

### 2. Isolated in-memory report prices

Implement small private NumPy helpers in `pytaaadl_rl/full_history.py`,
using the reference algorithm rather than importing the legacy module:

1. Despike a copied float64 series.
2. Interpolate interior gaps in session-index space.
3. Replace leading gaps with the first surviving valid price.

Keep the reference threshold, ratio scoring, and stabilizer. One intentional
numerical deviation is required: compute medians from finite adjacent ratios
so a separate missing observation does not suppress all spike detection.
Do not compress the series and create false adjacency across gaps.
Handle zero/one valid observations, all-NaN arrays, and constant series without
empty-statistic warnings. No extra `cleantoend` or cross-month trailing fill.
Record the deviation in documentation and test it explicitly.
Spikes directly adjacent to a gap may remain undetected because the reference
score needs adjacent observations; do not invent adjacency to fix that.
Report flagged counts per symbol and disclose that legitimate unusual moves
may be flagged. A read-only numerical audit against the real panel will be
reviewed before final update approval; threshold tuning is out of scope.

Use the original raw panel as the provenance source for fallback quotes in
both modes. No interpolated/leading-filled value is an observed fallback.
The repaired matrix has exactly the same dates, symbols, and shape.

Keep eligibility, repeated-price filtering, feature construction, and model
inputs on the original raw panel. Repaired prices are used only for this
report's daily portfolio valuation. Trades execute at raw same-day quotes,
including quotes flagged by retrospective despiking, with fallback only for
existing holdings whose raw quote is missing. Thus preprocessing does not
invent eligible pre-listing candidates or change historical feature tensors.
Portfolio values can affect the model's existing portfolio context within the
exploratory report; this is not a promise of identical report selections.

Interior interpolation, leading fill, and global spike statistics use later
observations: this is explicitly retrospective/exploratory, not a causal
price simulation or investable result. This information must appear in the
PNG annotation and companion JSON, not only in the README.
The no-future-quote restriction below applies to fallback provenance, NOT to
the retrospective repaired matrix. The report must not claim that all of its
marks are causal. Global despiking also makes quote rejection retrospective.

### 3. Explicit held-price resolver confined to this report

Do not weaken `environment.mark_to_market` or `rebalance` globally.
Resolve the per-session price mapping before report-only accounting. Use one
small resolver parameterized by the portfolio's holdings and purpose, and
separate mappings for traded and BH portfolios when their holdings differ.
Keep provenance/observed masks explicit rather than treating every finite
repaired value as an executable quote.

- Normal finite positive report prices remain usable for daily marking.
  Interior interpolation is deliberately usable for such marks, except the
  month-end rule below; this can incorporate later observations.
- When an existing holding lacks a usable report price, use the latest
  raw observed finite positive quote at or before the current session
  in the same calendar month.
- At the last available panel session of a calendar month, including a final
  partial month, a missing raw observation must use that month's last
  raw observed quote instead of an interpolation with a later month.
- Never choose a future observation, use a synthetic interpolated quote as
  fallback provenance, or carry a quote from an arbitrary older month.
- Every buy or increase requires a raw observed finite positive quote
  on that exact fill session, regardless of preprocessing status.
  Neither an interpolated quote, leading fill, nor stale fallback authorizes
  a buy. Missing current execution data remains explicitly unavailable; do
  not silently drop a candidate or continue with a different portfolio.
- All trades use raw exact-session observed quotes when present, even if the
  daily plot mark is repaired. Missing raw sale quotes for existing holdings
  may use the same-month raw observed fallback, but
  never to increase quantity. Check the proposed integer-share traded result
  and fractional BH result against each portfolio's prior quantities before
  assigning either state. An increased quantity without an observed fill
  quote is an explicit error. Accounting helpers are pure; reject their
  proposed results before committing state or writing report artifacts.
  Define increase as `new_qty > old_qty` for integer shares and
  `new_qty > old_qty + 1e-12 * max(1.0, abs(old_qty))` for fractional BH.
  An absent symbol has old quantity zero; a new positive holding always
  requires a raw fill quote, regardless of floating-point tolerance.
  Retention or reduction with same-month fallback is allowed; retention with
  preceding-month fallback is forbidden and must fail rather than force-sell.

For month-boundary liquidation, bridge an existing holding from the preceding
calendar month's last raw observed quote on the new month's first
decision session and immediately following fill session only. This narrowly
permits valuation until the scheduled liquidation. A provisional bridged
pre-rebalance valuation may be used to construct portfolio context, but the
subsequent selection must remove that symbol completely. Validate this for
both traded and BH before execution; retaining or buying it is unavailable.
There is no grace period after that fill. In unusual sparse calendars, still
require the immediately preceding calendar month; do not treat an arbitrary
previous trading month as equivalent.
Anchor this preceding month to the calendar month of `decision_index`,
not separately to the fill date. The bridge is available only at that
decision index and its paired fill index, even when a one-session decision
month places the fill in the following month. No intervening/extra sessions
are permitted; full removal is still checked at the paired fill. Month-end
mark precedence and the ordinary same-month lookup remain based on the
actual valuation date. An ordinary same-month quote takes precedence over
the bridge; do not expand the bridge to a second older calendar month.

Exact loop wiring for each scheduled `(decision_index, fill_index)`:

1. At the prior holding period's daily mark on `decision_index`, the mark resolver
   may bridge preceding-month observed prices for existing holdings; record
   these as provisional month-boundary liquidation events.
2. On `fill_index`, resolve existing held prices for the traded
   `state_at_fill` mark before `_predict_selection`. This supplies report-only
   portfolio context, not repaired stock feature tensors.
3. Build separate execution mappings from raw same-session prices for all
   trades, with allowed raw observed fallback for existing holdings only.
   Build proposed traded and BH rebalances; check quantity restrictions and
   full removal of every bridged symbol before adopting either result.
4. Mark post-fill portfolios using the same session's report mark mappings
   for their new holdings. No preceding-month bridge is available for a
   retained/new symbol. If any guard fails, the entire report is unavailable
   and no completed PNG/JSON is emitted.

Precompute month-start/fill and month-end indexes once; do not add a new
calendar abstraction or change `monthly_decision_indexes`.

No observed quote in the allowed month, invalid output, or impermissible
retention/increase raises the existing explicit data/accounting error with
symbol/date/context. The training caller already records unavailable reports
and emits stderr messages; do not introduce broad catches or silent success.

Record deduplicated fallback events with portfolio, valuation date, symbol,
source date, price, and reason (`same_month` or `month_boundary_liquidation`).
Include purpose (`mark` or `execution`) to distinguish the two price mappings.
Expose preprocessing status, algorithm version/reference, and repair counts
in JSON; annotate the PNG as repaired retrospective prices when enabled.
Preserve current return keys, costs, whole/fractional share rules, scaling,
dates, and risk/beat_BH calculations.
Per-symbol repair counts and execution policy metadata make retrospective
changes auditable without adding a new per-trade logging subsystem.

## Focused tests and acceptance criteria

Extend existing test files rather than creating a new test framework:

1. Configuration: missing flag defaults true, explicit false and overrides
   work, and non-boolean inputs fail.
2. Numerical fixtures: leading/interior/trailing gaps, an isolated spike,
   spike plus unrelated NaN, constant, one-valid, and all-NaN series.
   Assert exact output shape and expected values/masks, finite positive
   repaired values where present, unchanged input, and no runtime warnings.
3. Resolver: month-end latest valid price, last valid date anywhere earlier
   in the same month, final partial month, no future quote, no valid quote
   that month, year boundary, and no arbitrary cross-month carry.
4. Integration for both traded and BH: missing held daily/month-end quotes
   complete using permitted fallback; new-month missing quotes survive only
   until actual next-session liquidation. Retention/increase and new purchases
   at stale prices fail explicitly. Include disabled preprocessing.
   Use one hand-computed month-boundary fixture spanning month-end, decision
   day, fill day, and post-fill mark, including expected provenance dates.
   A finite interpolated/leading-filled quote must still fail a buy when the
   raw fill quote is missing. Conversely, an observed fill quote flagged by
   despiking must remain executable under the user's clarified policy.
   Include a one-session month with next-month fill and fractional BH drift
   immediately below/above the quantity tolerance. Write resolver fixtures
   and failing tests before integrating the report loop.
5. Scope isolation: spy on raw panel/model feature inputs and verify
   eligibility remains raw; source matrix remains read-only and unchanged.
   A tiny temporary HDF fixture loaded through `MarketPanel.from_hdf5`
   retains the same bytes/hash after reporting. Never open the real HDF in
   write mode or run training/quote-update scripts for validation.
6. Report consistency: generated PNG and JSON share the repaired valuation
   histories and metrics; provenance and annotations exist; normal clean
   data retains baseline numerical results. Retain existing full-history
   and checkpoint-selection regression tests.

Run the smallest combined suite covering the change:
`uv run --frozen pytest -q tests/test_full_history.py tests/test_operations.py tests/test_market_panel.py tests/test_segments_features.py tests/test_environment.py`.
Compile changed Python files using `uv run --frozen python -m py_compile ...`,
then inspect `git diff --check`, `git diff --stat`, and the complete changed-code
diff. No training, downloads, actual HDF repairs, or generated artifacts in git.

Implement in two internal steps, validating each before proceeding:
numeric helpers/config first, then resolver/report integration. This is one
approved change and one final commit, not two independently activated features.

## Review and approval gates

Before implementation, independently review this exact plan with:

1. A Copilot code-assistant agent (general-purpose).
2. A second independent design reviewer (rubber-duck).

Each must explicitly agree to the plan, predict technical-goal success
**greater than 80%**, and predict successful implementation by a Copilot
agentic assistant **greater than 75%**. These are subjective forecasts, not
measured guarantees. Record assumptions, concerns, revisions, and final
estimates below. If either disagrees or falls below either strict threshold,
revise and obtain agreement to the same revised plan from both before
implementing. Do not inflate estimates to satisfy the gate.

Present the reviewed plan to the user and wait for implementation approval.
Any unresolved scope issue must be clarified before code changes.
After approved implementation and validation, obtain the user's approval of
the resulting update, then immediately commit its code/tests/config/docs with
the required Copilot co-author trailer. Exclude the scan CSV and generated data.

## Agent review record

Revision 1:

- Copilot code assistant: disagreed; technical 83%, implementation 78%.
  Required exact observed-price buy execution and explicit quantity guards
  for traded and fractional BH.
- Independent rubber-duck: disagreed; technical about 72%, implementation
  about 65%. Required resolving interpolation/fallback precedence, exact
  month-transition loop wiring, clear missing-buy policy, and real-data
  evidence/provenance. A hypothetical partial revision was estimated at
  about 80%/72%, which did not satisfy the strict thresholds.

Revision 2 clarified precedence, quantity guards, and loop wiring.
The subsequent actual despiking audit showed strict rejected-quote execution
would be infeasible, prompting the user's explicit raw-execution clarification.
Revision 3 incorporates that policy and uses raw fallback provenance.
Final agreement/forecasts are recorded below.

Revision 3 reviews:

- Copilot code assistant agreed: technical 84%, implementation 77%.
  Emphasized that a bridge used for either marks or execution requires
  subsequent complete liquidation.
- Independent reviewer conditionally disagreed: technical about 80%,
  implementation about 72%. Requested a read-only held-path audit, explicit
  same-month retention versus boundary liquidation, a decision-index-anchored
  bridge for sparse calendars, and concrete quantity tolerances. Estimated
  the revised design at about 84%/77%, subject to an actual re-review.

Revision 4 incorporates these specifications and the user's clarified
memory-only quote-history invariant. The held-path audit above passed.
Final revision 4 reviews:

| Reviewer | Agreement | Technical-goal success | Copilot implementation success |
| --- | --- | --- | --- |
| Copilot code assistant | Agree; no blocking revisions | 85% | 78% |
| Independent rubber-duck | Agree; no blocking revisions | About 85% | About 77% |

Both reviewed revision 4 and clear the strict >80% and >75% gates.
Forecasts are subjective and conditional on the recorded audit being accurate,
the source data remaining comparable, keeping shared accounting unchanged,
and testing pure helpers before loop integration. They are not guarantees.
The independent reviewer additionally emphasized eligibility excluding
boundary-bridged symbols and testing fallback with preprocessing disabled;
both are covered by the raw-eligibility and liquidation/disabled-mode tests.

The user approved implementation after both revision 4 reviews.

## Implementation and validation

Implemented the strict default-true data flag, private NumPy price repairs,
report-only observed-price resolver and quantity guards, separate raw execution
and repaired mark mappings, bounded liquidation, and PNG/JSON annotations.
Shared accounting, training, raw eligibility/features, and HDF write paths
were not modified. Documentation and focused tests were updated.

- Pure-helper/config stage: 18 passed. An initial constant-series spike
  fixture did not meet the reference algorithm's detection threshold; the
  replacement fixture uses a smooth varying history with a detectable isolated
  spike and still checks exact expected prices with/without an unrelated gap.
- Full-history integration tests: 32 passed, including hand-computed
  month-end/decision/fill liquidation, both portfolios, raw flagged execution,
  stale buy/retention rejection, clean-data equivalence, and byte-identical HDF.
- Approved combined regression command: **80 passed, 1 skipped**:
  `uv run --frozen pytest -q tests/test_full_history.py tests/test_operations.py tests/test_market_panel.py tests/test_segments_features.py tests/test_environment.py`.
- Changed Python files compiled successfully; `git diff --check` passed.
- Pylance reports no diagnostics for `full_history.py`, and no syntax errors
  for `full_history.py` or `config.py`. Syntax checks initially required an
  explicit workspace root; corrected calls succeeded.
- Actual configured HDF read-only repair validation preserved shape
  `(6776, 697)` and its SHA-256 hash. Independent read-only arrays recorded
  17,089 flagged spikes, 17,086 interior fills, and 3 leading fills.
  No stock quote-history arrays were written to disk.
- No heavy training, full actual-data model backtest, quote downloads, or
  HDF repairs were run. Actual model inference is covered on synthetic input;
  the real-data checks cover price repairs and the candidate-superset held path.

Awaiting the user's approval of the validated update before its immediate
code/tests/config/documentation commit. The scan CSV remains excluded.

The user subsequently requested combining this uncommitted update with
independent calibration/development checkpoint saving and a comparison plot.
The combined regression suite passed 87 tests. Comparison plot tests verify
20-year rows, annualized model profit, separate model columns, and the BH curve.
Old checkpoint-policy runs must be restarted rather than resumed.
