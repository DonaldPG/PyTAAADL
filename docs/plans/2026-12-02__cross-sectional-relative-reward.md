# Cross-sectional relative stock-ranking objective

- Date: 2026-12-02
- Status: implementation plan; not implemented
- Implementation scope: Phase 1 only
- Approval: requires recorded approval from two independent reviewers before
  implementation begins

## 1. Background: current training and inference

The current RL pipeline has two distinct training signals:

1. **Portfolio-level policy-gradient reward.** Each monthly sampled selection
   is executed with modeled costs. The reward is
   `log(next_pre_trade_value / account_value_after)`, followed by
   return-to-go discounting, batch centering, an EMA baseline, and the existing
   terminal risk-adjusted bonus.
2. **Per-stock supervised signal.** The policy outputs a sigmoid probability
   for each eligible stock. A label is `1` when its pseudo-price return over
   `horizon_sessions` reaches `threshold_percent`, otherwise `0`; the labels
   are trained with masked binary cross-entropy (BCE).

The portfolio reward is signed and transaction-cost aware. The per-stock
signal is binary and therefore loses relative magnitude: a -40% stock and a
+1.9% stock can receive the same label.

At inference, the model still needs to answer one question for each stock:

```text
P(return over horizon_sessions >= threshold_percent)
```

Stocks are filtered by a strict probability threshold, ranked by raw logits,
and the top `number_stocks` candidates are selected. Missing slots remain in
cash. Future returns and future benchmark returns are not inference inputs.

The selected implementation changes the training objective while preserving
the inference model shape, output meaning, and stock-selection interface.

## 2. Rejected alternatives

Everything in this section is archival background. **None of it is to be
implemented by this plan.**

### 2.1 Rejected option: original four-branch reward table

Definitions:

```text
G = stock return from fill through the configured horizon
Gavg = contemporaneous cross-sectional mean G
```

The original proposal assigned rewards using absolute return sign and
relative return sign:

| Case | Originally proposed reward | Original clamp |
| --- | --- | --- |
| `G > 0`, `G > Gavg` | `10 * (G - Gavg)` | minimum `+3` |
| `G > 0`, `G < Gavg` | `5 * (G - Gavg)` | maximum `-2` |
| `G < 0`, `G > Gavg` | `5 * (G - Gavg)` | minimum `+3` |
| `G < 0`, `G < Gavg` | `20 * (G - Gavg)` | maximum `-5` |

This corrected form fixes the earlier inverted sign in the negative-return
relative-winner branch.

**Reason for rejection:** it is not a good implementation target:

- realistic monthly excess returns are often too small to move beyond the
  `+3`, `-2`, and `-5` clamps, creating flat regions and destroying
  magnitude information;
- the floors and caps create discontinuities, including a branch change at
  `G = 0`;
- arbitrary reward magnitudes would overwhelm the existing log-return reward
  and EMA baseline;
- the rule contains several disconnected multipliers and thresholds without
  evidence that their policy improves model learning;
- a per-stock shaped reward is not a complete portfolio objective because
  commissions, turnover, cash, and share constraints exist only at portfolio
  level.

The cross-sectional demeaning idea is retained below, but this table is
rejected in full.

### 2.2 Rejected option: replacing BCE with the clipped standardized score

The considered alternative was:

```text
Z_i = (G_i - Gavg) / max(S, 0.01)
w_i = 1 if G_i >= 0 else lambda
score_i = clip(w_i * Z_i, -3, +3)
```

It was considered as either:

- a weighted-BCE target using `1 + abs(score_i)`; or
- a regression target such as `sigmoid(score_i)`.

**Reason for rejection:** it confuses relative-performance intent with the
output contract:

- weighted BCE still trains the same absolute threshold label; a high relative
  score does not teach the model to rank one stock above another if both
  labels have the same value;
- regression to `sigmoid(score_i)` changes the meaning of inference from
  "probability of exceeding `threshold_percent`" to an undefined relative
  score probability;
- the downside multiplier is discontinuous at `G = 0`;
- clipping creates tied targets and can erase ordering;
- the choice combines target-shaping, scale, and label semantics in one
  experiment, making failures difficult to attribute.

This option remains useful historical context but is not Phase 1.

### 2.3 Rejected option: using the equal-weight benchmark as the only reward

Another considered option was:

```text
reward = portfolio_log_return - equal_weight_eligible_basket_log_return
```

**Reason for rejection as the implementation plan's primary reward:**

- subtracting an action-independent benchmark is primarily a variance-reduction
  baseline and does not change the expected-return maximizer by itself;
- the repository does not contain historical point-in-time index membership,
  so the available basket is survivorship-biased;
- benchmark-mode accounting has additional membership, missing-price, and
  terminal-risk semantics to validate;
- replacing the existing reward would weaken cost-aware portfolio learning
  before a smaller, lower-risk experiment proves useful.

Benchmark-relative reward may be investigated only in a separately approved
follow-on experiment. It is not part of the implementation below.

### 2.4 Rejected option: adding benchmark history to inference

Future benchmark returns must never be supplied to inference. Historical
equal-weight basket returns were considered as an extra feature describing
market regime.

**Reason for rejection:** adding channels to the model input changes the
checkpoint contract and requires a separate feature-ablation study. It is not
needed to train a relative ordering objective because the relative target is
available only as a historical training outcome, while inference can continue
using each stock's existing past-only features.

## 3. Selected concept and rationale

### 3.1 Selected Phase-1 concept

Keep the current threshold-BCE head and portfolio reward unchanged, and add a
small, default-off **pairwise ranking loss on raw model logits**:

```text
For each valid stock pair where G_i != G_j:
  winner = stock with larger G
  loss = log(1 + exp(-(logit_winner - logit_loser)))

ranking_loss = mean(pair losses)
total_loss =
    policy_gradient
    + probability_loss_weight * existing_BCE
    + relative_score_weight * ranking_loss
    + existing_L2
```

Pairs are ordered by the raw future realized gain `G`, not by a clipped or
downside-transformed score. The pairwise term teaches relative ordering while
the BCE term preserves the current probability interpretation. The
`relative_score_weight` default is `0.0`, so existing behavior remains
available and testable.

### 3.2 Why this concept was selected

- **The target matches the selection operation.** Inference already ranks
  stocks and takes the top `K`; a pairwise ordering loss trains the same
  operation more directly than scalar absolute-threshold weighting.
- **It preserves the existing contract.** BCE remains present, so a sigmoid
  output continues to represent the configured threshold-crossing target.
- **It preserves cost-aware portfolio learning.** REINFORCE still uses the
  transaction-cost-aware portfolio reward; the pairwise loss is auxiliary.
- **It is low-risk and reversible.** Weight `0.0` is the old path, and the
  enabled path is a single additive objective term.
- **It separates concerns.** Raw return ordering is the target, while the
  rejected clipping/downside transform is not allowed to reverse or tie that
  target.
- **It has no inference leakage.** Future `G` is only used to construct training
  targets. The recommendation forward pass remains unchanged.

Cross-sectional relative performance is established in asset-return research
(Jegadeesh and Titman 1993) and cross-sectional portfolio learning
(Cong et al. 2021). Pairwise logistic ordering is the RankNet learning-to-rank
formulation (Burges et al. 2005): it directly penalizes an incorrect ordering
without changing the score-to-probability semantics used elsewhere in the
system. Baseline subtraction and auxiliary objective design are consistent
with the policy-gradient objective used here (Williams 1992) and with the
existing signed portfolio-return reward (Moody and Saffell 2001; Jiang et al.
2017).

## 4. Implementation plan for a Copilot coding agent

This section is the sole implementation instruction. Do not implement options
from Sections 2.1-2.4.

### 4.1 Required repository and branch procedure

1. Inspect `git status` and identify every pre-existing tracked and untracked
   change.
2. Present an explicit path list for the prior changes. Obtain user approval
   for the exact commit contents before committing. Do not use `git add -A`,
   and do not infer that an existing change is intended for the commit.
3. Do not include generated HDF5 data, plots, trained models, downloaded quote
   data, credentials, private paths, local configuration overrides, or unknown
   untracked files.
4. If ownership or intent for any existing path is unclear, stop and ask for a
   path-by-path decision rather than carrying that file into the commit.
5. After that approval and commit complete, create and switch to the branch
   `experiment/reward-shaping`. If the worktree cannot be made clean without
   making an ownership decision, stop and ask rather than switch branches.
6. Confirm the branch starts from the committed baseline and the worktree is
   clean.
7. Make only Phase-1 changes on that branch.

### 4.2 Configuration change

Add one training option to the strict TOML/runtime configuration:

```toml
[training]
relative_score_weight = 0.0
```

Requirements:

- nonnegative finite scalar;
- recorded in resolved configuration and run manifests;
- omitted from old manifests with a default of `0.0`;
- changing this field from `0.0` to an enabled value must not break inference
  with the corresponding saved checkpoint;
- changing the field must be rejected explicitly for an incompatible resume
  whose training objective differs.

Do not add `reward_mode`, `relative_score_bonus_weight`, a benchmark reward,
or a new inference feature in Phase 1.

The enabled A/B value is `0.1`. A later sensitivity value of `0.05` may be used
only after the primary result is recorded.

### 4.3 Training-decision data

Extend `TrainingDecision` with one per-stock tensor:

```text
horizon_gains: Tensor  # shape: [number of eligible symbols]
```

Compute it in both `build_training_decisions` and
`relabel_training_decisions` from the same pseudo-prices already used for
labels:

```text
G_i = pseudo_price[fill + horizon_sessions, i]
      / pseudo_price[fill, i] - 1
```

Requirements:

- preserve symbol-to-gain ordering exactly;
- treat "active prices" as the fill/endpoint prices for all eligible symbols
  before label generation; invalid active prices trigger the skip/error policy
  below;
- after active-price validation, use the existing `label_mask` to define valid
  pair members;
- exclude withheld and repeated-price-ineligible symbols under the existing
  mask rules;
- reject nonpositive/nonfinite fill or endpoint prices as the existing
- reject nonpositive/nonfinite fill or endpoint prices explicitly before
  calculating gains or labels;
- with fewer than two valid symbols, produce a ranking-loss value of exactly
  zero;
- exclude exact `G_i == G_j` ties from the pairwise loss.

Do not store or use a standardized/clipped reward score in Phase 1.

Use the same invalid-price policy in both functions. If a built decision has
any invalid active price, `build_training_decisions` skips that incomplete
decision with an explicit validation reason. `relabel_training_decisions`
raises `MarketDataError` because it is being given an already-built decision
that should have valid prices. Neither function may silently turn an invalid
endpoint into a `False` label or a finite-looking pairwise target.

### 4.4 Pairwise ranking loss

In `ReinforceTrainer._train_batch`:

1. Obtain the model's raw logits with
   `StockSelectionPolicy.forward_logits` from the same features and context
   that feed the existing probability path.
2. Build every valid unordered stock pair.
3. Exclude pairs with equal horizon gains.
4. Assign the pair winner from raw `horizon_gains`.
5. Compute:

   ```text
   log1p(exp(-(logit_winner - logit_loser)))
   ```

6. Average by the number of non-tied valid pairs.
7. Add the mean term to the existing objective, multiplied by
   `relative_score_weight`.
8. Retain the existing BCE, REINFORCE reward, terminal bonus, normalization,
   clipping, optimizer, and checkpoint update behavior.

Use a numerically stable implementation equivalent to the expression above,
such as `softplus(-(logit_winner - logit_loser))`.

Do not invert sigmoid probabilities to recover logits.

### 4.5 Inference contract

Do not add future gains, average basket returns, benchmark returns, or
relative labels to `StockSelectionPolicy` inference.

After the change:

- `StockSelectionPolicy` continues to output the same sigmoid probability per
  eligible stock;
- `forward_logits` continues to support stable ranking;
- `select_probabilities` retains the same threshold, top-K, tie-break, cash,
  and weighting behavior;
- recommendation JSON fields and CLI behavior remain unchanged.

### 4.6 Tests

Add focused tests that would fail without this implementation.

Required deterministic cases:

1. Two stocks with unequal horizon gains: the higher-gain stock is the
   pairwise winner.
2. Moving the winner's logit above the loser's logit lowers the ranking loss.
3. A one-step optimizer update with positive weight moves the ordering in the
   intended direction.
4. Equal gains contribute no pair.
5. Fewer than two valid stocks yields ranking loss exactly zero.
6. `label_mask` exclusions cannot enter pair construction.
7. Invalid fill/endpoint values follow the existing explicit error path.
8. The default `relative_score_weight=0.0` preserves loss, gradients, model
   state, optimizer state, and RNG state for a pre-change fixture.
9. Old manifests infer the default and old checkpoints remain loadable for
   inference. This test uses an actual pre-change checkpoint fixture. For a
   legacy manifest lacking `relative_score_weight`, compute the checkpoint
   integrity hash from a projection matching the old serialized configuration
   schema; for new checkpoints, hash the expanded schema. Do not compare an old
   payload against a hash recomputed with newly inserted default fields.
10. Resume with incompatible objective semantics is rejected explicitly.
11. TOML round-trip and strict validation cover the new key.
12. Inference feature shape, global context, probability semantics, selection,
    and recommendation behavior are unchanged.

Do not require a byte-identical new checkpoint hash when configuration
serialization changes. Verify numerical update/state parity for the disabled
path; use a legacy projection to verify a pre-change checkpoint hash.

Use narrow validation:

```text
python -m py_compile on changed Python files
focused tests in tests/test_policy_training.py
focused tests in tests/test_operations.py
new horizon-gain/ranking-loss tests
```

### 4.7 Phase-1 A/B evidence

Before changing any default:

1. Preregister exactly five complete chronological development years from the
   unlocked, non-holdout data. Use `split_mode="walk-forward"` for each fold
   so the model trains only on dates before the evaluated development year.
   Excluding the evaluated year alone is insufficient.
2. Use exactly five identical seeds.
3. Compare:
   - control: `relative_score_weight = 0.0`;
   - ranking enabled: `relative_score_weight = 0.1`.
4. Keep all other configuration identical. Run one fold per preregistered
   evaluation year and both arms for each of the five seeds, for 50 total
   runs. A fold's evaluation output contains only that fold's development year.
   The implementation must not use the repository's full-history report to
   aggregate these A/B results.
5. Disable adaptive threshold changes
   or predefine one schedule shared by both arms.
6. Exclude each evaluated year from its model's training labels and feature
   statistics; use the existing chronological calibration slice for
   checkpoint selection.
7. Measure held-out raw-logit pairwise ranking loss and pair-count-weighted
   pairwise accuracy,
   portfolio return, Sortino, BCE, selection coverage, and policy-gradient
   variance.
8. For each fold/year and seed, aggregate pairwise ranking loss as
   `sum(pair losses) / sum(valid pairs)` over every held-out monthly
   decision. Aggregate accuracy the same way from winning ordered pairs.
   Then calculate the paired enabled-minus-control effect for the same
   fold, seed, and metric.
9. Store fold/seed metrics in a dedicated A/B summary output. Bootstrap paired
   effects with 5,000 fixed-seed resamples clustered by year,
   retaining all decision dates and all five seeds in each sampled year.
10. No full-history or locked-holdout metric may select weights, seeds,
   checkpoints, or configurations.

The ranking experiment is considered technically effective when the controlled
fixture and single-update tests pass, and the enabled control comparison lowers
paired ranking loss. Pair-count-weighted accuracy is reported as a separate
generalization diagnostic.

Do not enable the feature merely because the technical test passes. Portfolio
adoption additionally requires:

- positive pairwise-accuracy median effects in at least three of five years;
- a positive year-clustered 80% accuracy interval;
- positive portfolio-return median effects in at least three of five years;
- a positive year-clustered 80% portfolio-return interval; and
- a nonnegative paired Sortino point estimate.

Otherwise retain `relative_score_weight = 0.0`.

### 4.8 Required staged follow-ons

Do not implement these in the Phase-1 patch:

1. **Equal-weight benchmark reward.** If Phase 1 passes, conduct a separately
   reviewed design and implementation for `training.reward_mode`, with the
   current portfolio reward as the default and a benchmark-only A/B before
   any combined mode.
2. **Standardized score auxiliary reward.** Re-evaluate the rejected Phase-2
   proposal only after Phase 1 and horizon-alignment analysis; do not add its
   config key in Phase 1.
3. **Historical benchmark inference feature.** Requires its own feature
   ablation and checkpoint-contract review.

### 4.9 Required session summary

After Phase-1 code is implemented and focused tests pass, write a session
summary containing:

- changed files and implementation decisions;
- configuration/default compatibility;
- exact tests and commands run;
- A/B results, if run;
- validation skipped and why;
- remaining risks and deferred work;
- confirmation that no generated artifacts or sensitive data were added.

Save the summary in the requested session/project artifact location. Do not
overwrite this plan.

## 5. Review gate and approval record

Before implementation, two reviewers must independently state:

- **A:** probability that Phase 1 achieves its controlled technical goal,
  namely learning raw-gain relative order through the specified pairwise
  objective, greater than 80%; and
- **B:** probability that a Copilot agentic coding assistant can implement
  and test Phase 1 successfully, greater than 75%.

The reviewers must evaluate the implementation plan in Section 4, not
rejected alternatives in Section 2. Portfolio profitability is not part of
probability A; it is covered by the separate empirical adoption gate.

### Approval record

- Copilot code-assistant reviewer: **APPROVE**, `A = 90%`, `B = 87%`.
- Independent reviewer: **APPROVE**, `A = 84%`, `B = 79%`.

Both strict thresholds are met. These approvals apply to Phase 1 in Section 4
only; rejected alternatives and separately gated follow-on experiments remain
unapproved for implementation.

## 6. Risks and framing

- Pairwise ordering can improve ranking loss without improving portfolio
  returns; that is why the enablement gate is stricter than the technical
  implementation test.
- Cross-sectional monthly observations are limited and market regimes are
  nonstationary.
- The project is educational and experimental. Historical tests and
  recommendations are not investment advice and do not guarantee future
  results.

## References

- Burges et al. (2005), "Learning to Rank using Gradient Descent."
  <https://doi.org/10.1145/1102351.1102363>
- Cong et al. (2021), "AlphaPortfolio: Direct Construction through Deep
  Reinforcement Learning and Interpretable AI."
  <https://doi.org/10.2139/ssrn.3554486>
- Jegadeesh and Titman (1993), "Returns to Buying Winners and Selling Losers:
  Implications for Stock Market Efficiency."
  <https://doi.org/10.1111/j.1540-6261.1993.tb04702.x>
- Jiang, Xu, and Liang (2017), "A Deep Reinforcement Learning Framework for
  the Financial Portfolio Management Problem."
  <https://arxiv.org/abs/1706.10059>
- Moody and Saffell (2001), "Learning to Trade via Direct Reinforcement."
  <https://doi.org/10.1109/72.935097>
- Ng, Harada, and Russell (1999), "Policy Invariance Under Reward
  Transformations: Theory and Application to Reward Shaping."
  <https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf>
- Schulman et al. (2017), "Proximal Policy Optimization Algorithms."
  <https://arxiv.org/abs/1707.06387>
- Williams (1992), "Simple Statistical Gradient-Following Algorithms for
  Connectionist Reinforcement Learning."
  <https://doi.org/10.1007/BF00992696>
