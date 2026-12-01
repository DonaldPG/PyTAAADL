# RL Plan Agent-Review Log

## Purpose

Track disagreements between the planning agent and independent review agents while the reinforcement-learning implementation plan is being made safe for autonomous coding.

Agent labels in this file:

- **Planning agent:** the Copilot SDK agent in the VS Code session that created and revised the plan.
- **Independent reviewer:** `rl-plan-review`, a separate `gpt-5.6-luna` rubber-duck review agent.

The labels identify reasoning roles; they do not imply that either agent is a human reviewer.

## Review round 1

The planning agent initially considered the research-and-phases document sufficient to begin planning and implementation discovery. The independent reviewer rated it **38/100** and estimated only about **15%** likelihood of correct autonomous end-to-end implementation without clarification.

| Issue | Raised by | Why the agents disagreed | Resolution |
| --- | --- | --- | --- |
| Top-`K` probability membership was not normative | Independent reviewer; planning agent accepted this as a valid blocker | The plan described a policy/action score that could determine selection, while the user intended selection by the highest predicted probabilities. The original planning wording treated this as implementation detail; the reviewer correctly considered it the primary behavioral contract. | Added a normative invariant: exactly the `K` highest finite `p(return >= x%)` values are selected, ties use symbol order, and no secondary score can replace membership. |
| RL design and framework were unresolved | Independent reviewer | The plan left TensorFlow Agents, Stable-Baselines3, and custom optimization open. The planner initially viewed framework evaluation as appropriate Phase 0 work; the reviewer treated unresolved architecture as a blocker to autonomous implementation. | Revision 1 selected custom TensorFlow 2 REINFORCE. After the user requested the more trusted/common option for this ecosystem, the planner changed the normative framework to PyTorch with explicit custom autograd, PyTorch checkpoints, and CPU deterministic tests. Both choices used the same model and sampling contract. |
| Fill, label, and reward dates were ambiguous | Independent reviewer | The planner's “next available fill” and “next 21 trading days” wording was readable by a human but did not provide equations for a deterministic implementation. | Defined `D_m`, `F_m`, `H`, the exact threshold-label equation, next-month realized return interval, and incomplete-horizon behavior. |
| Exact-`K`, cash, caps, and turnover could conflict | Independent reviewer | The planner listed possible portfolio constraints; the reviewer identified combinations that can make the requested exact-`K` action infeasible. Later user clarification explicitly replaced exact-`K` with up-to-`K`. | Removed exact-`K` as a success condition. Each selected stock can consume one `1/K` conceptual slot, unused slots remain cash, and zero qualifying stocks creates successful `ALL_CASH`. |
| Data eligibility and external-data portability were underspecified | Independent reviewer | The planner had documented the external path and survivorship caveat, but had not defined valid prices, missing-data rules, symbol normalization, or clean-checkout behavior. | Added explicit path/hash checks, read-only behavior, symbol normalization, eligibility rules, missing-data handling, and a visible current-universe limitation. |
| Interfaces and CLI were missing | Independent reviewer | The plan proposed files but not callable boundaries or commands, leaving an agent to design the user surface. | Added TOML schema, commands, exit codes, typed dataclasses, and framework-independent function boundaries. |
| Acceptance criteria were qualitative | Independent reviewer | Research-style language such as “stable” and “survives” was appropriate conceptually but not executable as a test gate. | Added a verification matrix, deterministic synthetic-fixture requirement, `pytest -q` gate, and phase-specific pass conditions. |
| Artifacts, failure, and resume behavior were incomplete | Independent reviewer | The planner intended generated results to remain outside git but had not defined manifests, status values, atomic writes, duplicate runs, or corrupt checkpoints. | Added run-directory layout, deterministic run IDs, atomic writes, manifest schema/status values, and resume/failure behavior. |
| Human decisions remained in the plan | Independent reviewer | The planner expected framework, costs, and data decisions during implementation; the reviewer considered them necessary before autonomous coding. | Resolved initial defaults for fill timing, universe labeling, costs, weighting, framework, artifact root, and holdout promotion. |
| Economic success threshold versus implementation completeness | Planning agent and independent reviewer partially disagreed | The reviewer grouped the absent profitability threshold with blockers. The planning agent agrees that no trading-promotion decision should be made without a user-defined economic threshold, but considers software implementation acceptance separable: tests and reproducibility can pass even when a strategy is inconclusive or unprofitable. | Software phase gates are now explicit. Economic claims remain a separate human approval gate, and the locked-holdout report supports `completed`, `failed`, or `inconclusive`. The reviewer will be asked to confirm that this separation is sufficient. |

## Planner assessment after revision 1

The planning agent estimates that the revised plan raises autonomous software-implementation plausibility to **80/100**, conditional on the external HDF5 and symbol list being supplied to the environment. This is an estimate, not a guarantee of profitability or model performance.

Pending: independent reviewer re-score and final agreement.

## Review round 2

The independent reviewer rated revision 1 **60/100** and estimated a **30%** chance of correct autonomous end-to-end implementation. A second model assessment cited by that reviewer rated it **58/100**. The planner's 80/100 estimate was therefore not accepted.

| Issue | Raised by | Why the agents disagreed | Resolution |
| --- | --- | --- | --- |
| Holdout interval did not actually cover two years | Independent reviewer | The planner considered “two complete years” clear enough from prose, while the reviewer correctly noted that the interval formula covered only the latest year. | Defined `Y2`, `Y1=Y2-1`, and the exact two-year interval, with pinned NYSE-calendar completeness checks. |
| Threshold units were ambiguous | Independent reviewer | The plan mixed percentages and decimal returns despite recording `threshold_percent` in TOML. | Defined `x=threshold_percent/100.0` and required decimal `x` internally while retaining both values in manifests. |
| Session indexing was not executable | Independent reviewer | Human-readable date wording could be implemented several ways. | Defined the sorted HDF5 session index, exact `i+1`, `i+1+H`, and independent next-month fill lookup. |
| Eligibility used future fill data | Independent reviewer | The planner included a valid fill-date price in eligibility, which could leak future availability information into selection. | Eligibility now uses only data through `D_m`; a later missing fill cancels that month's orders and retains holdings. |
| Raw and calibrated probability conflicted | Independent reviewer | The planner used raw sigmoid and “calibrated” probability interchangeably. | Raw sigmoid is normative for ranking; calibration is diagnostic-only in the initial version. |
| Deterministic top-`K` conflicted with REINFORCE exploration | Independent reviewer | The planner had not formally separated deployed selection from sampled training actions. | Deterministic top-`K` is mandatory for evaluation/recommendations; ordered Plackett-Luce sampling is the sole training exception, with its probability and loss equations specified. |
| REINFORCE defaults were missing | Independent reviewer | The planner considered algorithm selection sufficient; the reviewer required concrete optimizer/loss/tensor behavior for autonomous implementation. | Added architecture, optimizer, loss, baseline, discount, masking, clipping, batch, seed, and deterministic-device defaults. |
| Feature and account contracts were missing | Independent reviewer | The planner named feature categories and costs without equations. | Added fixed feature channels/tensor shape/normalization and exact turnover/cost/reward equations. After the later whole-share clarification, replaced fractional-share bisection with integer target shares, affordability reductions, residual cash, and all-cash liquidation. |
| Split construction remained leakage-prone | Independent reviewer | A held-out-year prose rule did not say whether post-validation data or overlapping features were allowed. | Added feature/label intervals, `leave-year-out` versus strict `walk-forward` semantics, and exact purge/embargo rules. |
| CLI, config, and artifact identity were incomplete | Independent reviewer | Commands existed, but path resolution, precedence, holdout access, dirty trees, locking, and manifest authority were unresolved. | Added normative path/override rules, holdout approval, authoritative manifest, dirty-run rejection, canonical hash identity, locking, checkpoint schema, and recovery behavior. |
| Baseline outperformance looked like a software gate | Independent reviewer | The planner intended economic separation but retained “must match or exceed.” The reviewer considered this contradictory. | Baseline determinism/reporting is required; outperformance is explicitly an economic result, not a software failure. |
| Acceptance criteria lacked tolerances | Independent reviewer | Broad test coverage was not enough to execute exact expected outcomes. | Added synthetic fixture requirements, exact Plackett-Luce check, fixed CPU REINFORCE convergence criteria, and explicit exception/status expectations. |

## Framework decision

The user requested PyTorch if it was the more trusted/common choice. TensorFlow has a larger cumulative open-source footprint, but PyTorch is widely used for custom policy-gradient research and is a stronger fit for the explicit custom REINFORCE/autograd design and the Stable-Baselines3 ecosystem. The plan therefore uses PyTorch rather than TensorFlow/Keras.

## Planner assessment after revision 2

The planning agent estimates **85/100** autonomous software-implementation plausibility after the exact contracts above, conditional on the external data inputs being supplied and the locked holdout being excluded without explicit approval.

Pending: independent reviewer final re-score.

## Review round 3

Before the final score, the user added two binding holding rules:

1. fractional shares are forbidden; and
2. cash may replace any or all stock slots when fewer than `K` probabilities exceed the configured minimum.

The user also required `uv` package management and a root TOML dependency file.

| Issue | Raised by | Why the agents disagreed | Resolution |
| --- | --- | --- | --- |
| Fractional shares versus cash rounding | User clarification; independent reviewer identified stale plan contradictions | Revision 2 treated fractional positions as the easiest way to match slot weights. The reviewer and user require integer shares and preserve cash from rounding or unaffordable shares. | Config requires `fractional_shares=false`; integer target quantities and an exact affordability loop now define orders, costs, turnover, and residual cash. |
| Fewer than `K` qualifying stocks | User clarification; independent reviewer | The plan still retained exact-`K`/`INSUFFICIENT_UNIVERSE` behavior. The desired behavior is a valid portfolio with fewer holdings and more cash, including all cash. | Added strict `minimum_selection_probability=0.5`, up-to-`K` selection, `ALL_CASH`, and liquidation of all non-selected holdings. |
| Threshold comparison | Independent reviewer | “Exceed the prediction threshold” did not define equality. | Uses strict `p > minimum_selection_probability`; equality does not qualify. |
| `uv` ownership of dependencies | User clarification | The plan named dependencies but did not name the required package manager or a TOML package file. | Root `pyproject.toml` is authoritative, `uv` is required, `uv.lock` must be committed during implementation, and validation runs through `uv run`. |

## Planner assessment after revision 3

The planning agent estimates **82/100** autonomous implementation plausibility with the revised cash and whole-share contract, conditional on the external data being supplied.

Pending: independent reviewer re-score of the cash/whole-share and `uv` revision.

## Review round 3 cleanup

The independent reviewer scored the first cash/whole-share revision **70/100**, not yet sufficient for agreement. The final cleanup resolved its remaining blockers:

| Issue | Resolution |
| --- | --- |
| Stale exact-`K` timeline and probability-head wording | Replaced every normative deployed-selection reference with strict threshold filtering followed by stable `min(K, qualifying_count)` selection; retained up-to-`K` language. |
| Unaffordable targets treated as an error | Reducing all stock targets to zero is now successful `ALL_CASH`; exit 5 is only invalid/impossible accounting. |
| Feature warmup | Eligibility and feature intervals now require `(lookback_sessions - 1) + 252` prior sessions for the fixed feature set. |
| `uv` CLI installability | `pyproject.toml` now declares the `pytaaadl-rl` script and hatchling package build. The implementation must pass `uv run pytaaadl-rl --help`. |
| Network state mismatch | Removed vague state fields and fixed the encoder input to `(S,L,9)` plus the three-value global context vector. |
| Dirty-tree rejection | Source-run identity now hashes modified and untracked implementation/config files while marking dirty status. Dirty code remains barred from locked-holdout evaluation. |

## Planner assessment after final cleanup

The planning agent estimates **83/100** autonomous implementation plausibility. No economic-performance claim is implied.

Pending: independent reviewer final agreement at or above 75/100.

## Clarification: omitted-year price continuity

The user clarified that intermittently omitted years must not produce artificial jumps when price histories are spliced.

| Issue | Resolution |
| --- | --- |
| Raw-price splicing across purged years | Prohibited. A development pseudo-price path chains only consecutive permitted daily returns from a base value of 100.0. |
| Prediction history after an omission | The original unspliced calendar still governs eligibility and requires `(lookback_sessions - 1) + 252` contiguous valid sessions. |
| Labels across an omission | A sample is invalid if either its feature or label interval intersects an omitted interval. |
| Account/backtest values | Development fills, mark-to-market, costs, returns, and account values use pseudo prices; locked holdout uses the complete original path. |

The independent reviewer then scored the first clarification **68/100** because the plan did not define segment resets or an active price consistently. Final resolution defines:

- `A(s,t)=P_dev(s,t)` in development and `A(s,t)=C(s,t)` for complete holdout;
- maximal contiguous permitted segments;
- pseudo normalization to 100 at every segment start;
- a fresh account episode and return-to-go at every segment boundary;
- prohibition of any feature, label, fill, price return, or reward crossing a boundary; and
- a gap-boundary fixture.

Baseline names were also made unique. Random/momentum baselines do not consume RL probabilities; only `logistic_top_k` uses a fitted probability threshold. Valid all-cash behavior is tested as exit code 0.

## Final agreement

The independent reviewer performed a final targeted pass and rated the plan **84/100**, with a positive answer to the required ≥75% threshold. The reviewer found no remaining direct implementation blocker.

Both agents agree the plan can guide autonomous Copilot implementation:

- Planning agent estimate: **83/100**.
- Independent reviewer estimate: **84/100**.
- Agreement status: **approved for implementation planning at or above 75/100**.
- Scope of approval: software implementation from the planning document and branch.
- Excluded from approval: claims of trading profitability, statistical investment significance, or suitability for real-money use.

## Post-approval clarification: repeated-price months

The user identified a local-HDF5 convention: repeated values can mean the stock is untraded, out of the S&P 500, or missing, producing zero daily return. The approved plan is updated so a stock with more than five repeated-price sessions in a calendar month is unavailable for that entire month. It is excluded from features, labels, actions, losses, and portfolio reward. Existing holdings are liquidated at the next valid fill so repeated prices do not falsely support traded account value.

This clarification narrows eligibility and does not change the approved selection, whole-share, cash, or omitted-year contracts.

The reviewer confirmed resolution of strict probability filtering, up-to-`K` selection, whole shares, cash and `ALL_CASH`, feature warmup, `uv` packaging, network inputs, dirty-source identity, pseudo-price/active-price definitions, segment resets, and no cross-boundary calculations.
