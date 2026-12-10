# Attention-assisted bear-market exposure and defensive selection

- Date: 2026-12-05
- Status: research and experiment plan; not an implementation approval
- Scope: use temporal or cross-sectional attention to support the decisions
  that matter in falling markets: cash versus stocks, portfolio exposure, and
  defensive stock selection. The current data, label, accounting, and split
  contracts remain the control conditions.
- Non-advisory notice: PyTAAADL is educational research. The architectures and
  estimates below are not a prediction of profitability or investment advice.

## Executive answer

The important conclusion is that a Transformer **alone does not fix the
bear-market problem**. The current model has to rank stocks, but the main
failure is the action: when broad market conditions deteriorate, it is not
given a separately learnable choice to hold cash, reduce exposure, or preserve
capital in stable low-momentum stocks. Improving stock forecasting inside the
same action space can still leave the account fully invested.

The primary change should therefore be:

1. a learnable portfolio-exposure action, including zero and partial exposure;
2. point-in-time market context that can inform that action;
3. absolute stock-versus-cash targets so defensive but low-momentum names can
   remain valid when they are preferable to cash, even if they do not meet the
   fixed 2% threshold; and only then
4. optional attention encoders to extract richer recent/older regime patterns
   from that context.

A compact causal PatchTST-style Transformer is a suitable **supporting
encoder** for the market context and/or stock histories [1]. It is not the
recommended first intervention by itself. Its role is to detect relations
between recent market stress and older regimes; the exposure head is what turns
that information into a cash or partial-cash action.

This plan should be read with
[2026-12-03__bear-market-training-strategies.md](./2026-12-03__bear-market-training-strategies.md)
and
[2026-12-04__bear-market-downside-learning-plan.md](./2026-12-04__bear-market-downside-learning-plan.md).
Those plans already establish the action-space mismatch and the prerequisite
evaluation gates.

Recommended architecture order:

1. **Learnable cash/partial-exposure head**: primary intervention.
2. **Point-in-time market-context encoder**: trend, drawdown, breadth, and
   volatility for the exposure head.
3. **Stock-versus-cash and downside targets**: add an absolute score so stable
   defensive names can outrank cash and retain a selection path even when they
   do not clear the existing 2% positive-threshold head.
4. **Causal Patch Transformer market encoder**: first attention experiment,
   tested on the action that can use its regime representation.
5. **MASTER-inspired market-conditioned stock attention**: higher-risk
   candidate for changing which stocks are selected under stress [3].
6. **Dilated TCN, multiscale MLP, or Mamba controls**: determine whether
   attention itself is the useful part of the proposal [4-7].

## Current model facts

[`StockSelectionPolicy`](../../pytaaadl_rl/policy.py) receives:

```text
stock_features: (eligible_stocks, lookback_sessions, 9)
global_context: (3,)
```

The default lookback is 252 sessions. The nine channels are:

- 1-, 5-, 21-, 63-, and 252-session returns;
- distance from 21-, 63-, and 252-session moving averages; and
- 21-session annualized volatility.

Each row already summarizes longer raw history. Constructing all 252 rows
therefore requires 503 point-in-time sessions. See
[`FEATURE_NAMES`](../../pytaaadl_rl/features.py) and
[`build_monthly_decision`](../../pytaaadl_rl/features.py).

The current temporal encoder has two causal convolution layers with kernels 5
and 3 followed by global average pooling. Its direct receptive field is seven
adjacent timesteps; it processes the full 252-session sequence only through
the pooled average. The complete policy has 3,333 parameters. This is
remarkably small and regularized by construction, which is useful when monthly
decisions are scarce.

The current policy scores eligible stocks independently, then combines the
16-value stock representation with three global state values. Training uses:

- 21-session threshold labels;
- masked BCE;
- optional RankNet pairwise ranking loss;
- Plackett-Luce REINFORCE with a portfolio reward; and
- rolling chronological validation and a locked holdout.

Consequently, an architecture change affects both a supervised ranking signal
and a policy-gradient signal. An apparent forecasting gain is relevant only if
it improves the resulting stock-selection and portfolio behavior.

## The actual bear-market design problem

The current action path samples from positive stock probabilities and normally
chooses up to `number_stocks`. At deterministic inference, the system may hold
cash when no stock clears the configured selection score, but training gives
that decision no complete, differentiated policy-gradient path. A model can
learn that one stock is preferable to another without learning that all
stocks are unattractive in absolute terms.

The encoder also scores each stock independently. The global branch currently
contains cash fraction, eligible fraction, and prior turnover. It has no
common market trend, drawdown, volatility, breadth, or market-stress history.
Thus the policy cannot directly represent the familiar 2008 transition:

```text
broad market falling and correlations rising
    -> reduce exposure or hold cash
    -> if remaining exposed, prefer resilient names
    -> re-enter at a trough without remaining permanently defensive
```

The model should answer three distinct questions:

```text
Stock question:      Which names are best if capital is invested?
Exposure question:   How much capital should be exposed?
Absolute question:   Is each stock preferable to cash/right now?
```

Attention only belongs in this design if it improves one of the second or
third decisions. Better stock-only forecasting is not success if the policy
continues to deploy 100% capital during broad declines.

## Attention candidate: compact causal market/exposure encoder

### Proposed shape

Keep the existing stock-scoring contract initially, but add a separate
market-state stream consumed by an exposure head. The Transformer is first
tested where it can affect cash exposure, rather than only replacing the
independent stock encoder.

```text
Stock history (unchanged stock ranker): [252, 9] per stock
Market-wide history: [252, market-context channels]
                    |
                    v
Patch into 16 sessions with stride 8
    -> 30 or 31 patch tokens
                    |
                    v
Linear patch projection -> 48/64 dimensions
+ learned position or time-scale embedding
+ causal self-attention mask
                    |
                    v
2 small Transformer encoder blocks
    4 heads, pre-norm, FFN 2x width
                    |
                    v
Take latest token + causal masked attention pooling
                    |
                    v
Market/regime representation
                    |
                    v
Categorical exposure head: {0/K, 1/K, ..., K/K}
and market-conditioned residual to the stock ranking
                    |
                    v
Joint action: exposure level + stock ranking
```

The market-wide sequence should be built causally from:

- eligible-basket and broad-basket returns over 21, 63, and 252 sessions;
- market realized volatility and drawdown;
- breadth above 21-, 63-, and 252-session moving averages;
- cross-sectional return dispersion and lower-tail breadth; and
- optionally a point-in-time account-state suffix.

Do not encode a future-known bear label. The Transformer learns relationships
among known market-state histories; the policy and reward determine the
response. The existing per-stock sequence continues to feed the stock ranker
unless a later ablation proves a different input is beneficial.

Why this is a good match:

- Patch tokens preserve local multi-session patterns while reducing the
  attention matrix from 252-by-252 to roughly 31-by-31.
- Causal self-attention can directly connect a recent token to a relevant token
  from much earlier in the year.
- The market state can be encoded once per decision rather than once per stock.
- It accepts the existing feature tensor and label timeline without changing
  selection or accounting.
- A last-token readout emphasizes the state available at the decision date,
  while masked attention pooling can retain useful older context.

Important deviations from the PatchTST paper:

1. **Causality:** use an explicit lower-triangular mask. The original
   forecasting backbone is not the same as an auto-regressive policy state.
2. **Feature interaction:** start with patch-by-channel linear flattening,
   because this project's nine handcrafted channels are designed to interact.
   A channel-independent ablation should be run as a control.
3. **Action output:** the market embedding drives an exposure distribution and
   can condition stock ranking, rather than predicting an exact future price.
4. **Regularization:** target roughly 30,000-120,000 trainable parameters at
   first, with dropout only during training. Keep model size much closer to the
   available monthly sample count than to a standard natural-language
   Transformer.

### Similar/better estimate relative to the user's concern

These are subjective planning estimates, not calibrated financial
probabilities. "Better" must now mean:

- lower broad-bear-period drawdown or loss than the control in a majority of
  preregistered windows;
- cash or defensive exposure is selected in measurable stressed periods;
- recovery and ordinary-market compounded return remains at least 90% of the
  control; and
- the result persists after costs and across paired seeds.

| Change | Chance it behaves usefully without worsening ordinary periods | Chance it improves the bear-market goal | Main reason |
| --- | ---: | ---: | --- |
| Learnable exposure head, no new encoder | 90-98% useful technical evidence | 30-50% | Directly creates a learnable cash action; estimates carried from the bear-market plans |
| Exposure head + explicit market trend/drawdown/breadth context | 80-90% | 20-35% | Gives the exposure action point-in-time regime information |
| Exposure + stock-versus-cash and downside targets | 85-95% | 20-35% | Lets low-momentum defensive names compete with cash instead of only with high-return labels |
| Causal Patch Transformer for market/exposure state | 55-75% | 20-35% | May capture old/new regime relations, but the action-space and scarce crises remain dominant limits |
| MASTER-inspired attention conditioning stock scores | 45-65% | 20-40% | Potentially useful for selecting relative winners in stress, with much higher overfitting risk |
| Stock encoder replacement with no exposure head | 50-70% similar policy behavior | less than 20-30% | Can improve ranking while leaving the fully-invested action mismatch intact |

The stock-encoder-only row is deliberately not the recommendation. Its
forecasting gains would be real, useful technical evidence, but they do not
answer how much of the account should remain in equities.

## How stable but low-momentum stocks remain selectable

Keeping the existing `return >= 2%` BCE target alone would still bias the
selection problem toward relatively strong positive momentum. Preserve it as
an auxiliary diagnostic, but add one of:

1. **Stock-versus-cash pairwise ranking:** compare each stock's 21-session
   gain with a fixed zero-return cash pseudo-asset;
2. **Three-class target:** down, modest/flat, and high-return outcomes, where
   modest-but-defensive stocks are not collapsed into the same class as large
   losses; or
3. **Downside-adjusted utility:** score return relative to cash while also
   predicting a negative-return or drawdown tail.

The exposure head first decides how many portfolio slots are active. Among
those active slots, a cash-relative score may select a low-volatility stock
that does not clear 2% but is preferable to cash after configured costs. If no
stock has a positive cash-relative score, the correct action remains all cash.

This design can express three desirable bear-market outcomes rather than
forcing one rule:

- all cash in a broad selloff;
- partial exposure to genuinely defensive holdings; and
- full exposure again when market conditions recover.

## Higher-upside alternative: regime-conditioned MASTER-style stock attention

MASTER alternates intra-stock and inter-stock aggregation and uses market
information to guide feature selection [3]. That structure matches a relative
selection task better than an independently encoded stock model.

Adapt it conservatively:

1. Encode each stock's 31 causal patches independently.
2. Take one temporal embedding per stock.
3. Apply one or two **cross-stock attention** layers over the eligible-stock
   set.
4. Add point-in-time market/basket context through a FiLM or additive gate.
5. Preserve a residual path from the independent stock encoder so one stock's
   score is not determined only by the other names present that day.
6. Add a stock-versus-cash score or pairwise loss to the existing stock BCE
   and stock-to-stock ranking.
7. Feed the same market representation to the exposure head.

Potential benefits:

- captures relative rotation and momentary cross-stock relationships;
- naturally supports cross-sectional ranking;
- can use market context to change which temporal features matter.

Principal risks:

- the eligible set changes over time, so attention must be mask-aware;
- the current universe is a current symbol list and may be survivorship
  biased;
- cross-stock interactions increase optimization variance and overfitting;
- a stock score becomes partly dependent on the composition of the current
  batch/universe, which must be tested for order and padding invariance.

This should be tested only after the learnable exposure head and market
context work. A controlled temporal-only or exposure-only version is much
easier to attribute to attention. It is not a substitute for the cash action.

## Alternatives and controls

### Dilated causal TCN

Add 3-5 residual convolution layers with exponential dilations, such as 1, 2,
4, 8, and 16 and a kernel of 3. With 16 feature channels, this can provide a
receptive field covering the complete 252-session sequence while remaining
small and robust.

This is a strong lower-risk alternative and a control for the attention claim.
If it feeds the same exposure head and matches the Transformer at lower
variance and faster training, prefer it. Expected similarity: 65-80%; chance
of better paired performance: 20-35%.

### Mamba/selective state-space encoder

Mamba is a causal, linear-time selective state-space model and scales much
better than full attention on long sequences [5]. Those properties fit a
252-to-503-session state. MambaStock applies the family to single-stock price
prediction [6], but its evidence is weak: it is a preprint, reports several
stocks, and arXiv flags substantial text overlap with an earlier paper.

Use a small Mamba-like block only if a maintained implementation works
reliably on the project's MPS/CPU/PyTorch targets. It has no published evidence
of superiority for the bear-market exposure task. Expected similarity:
50-65%; chance of better performance: 20-40%.

### TimeMixer/MLP multiscale control

TimeMixer explicitly combines microscopic and macroscopic scales [4]. The
concept is relevant because the policy needs recent event detail and older
trend context, but its future-mixing forecasting modules should not be copied
into a causal policy encoder. A simpler project-specific multiscale MLP can:

- encode the last 21 sessions daily;
- encode the prior 63 sessions in weekly blocks;
- encode the older history in monthly/quarterly aggregates; and
- concatenate or mix the three representations.

This is a useful non-attention control. Expected similarity: 60-75%; chance of
better performance: 20-35%.

### Kronos and other pretrained financial models

Kronos is a 2025 financial foundation model pretrained autoregressively on a
large K-line corpus [10]. It is not a drop-in encoder for PyTAAADL because the
active panel contains adjusted close history, not the candlestick K-lines and
trade activity used by its tokenizer. More importantly, pretraining data can
overlap validation dates. Glasserman and Lin demonstrate the wider risk of
using a pretrained model whose training window overlaps a financial backtest
[9].

Do not use Kronos weights in the primary result. A future isolated experiment
would require:

- point-in-time pretraining cutoff information;
- no overlap with any validation or holdout date;
- compatible point-in-time OHLCV inputs;
- frozen weights and a separately trained policy head; and
- confirmation that the source preprocessing does not reconstruct future
  information.

## What the publications support, and what they do not

PatchTST, iTransformer, and TimeMixer are primarily evaluated as forecasting
models on broad time-series datasets, not as monthly RL stock policies
[1, 2, 4]. They support the proposed architecture mechanics and long-context
efficiency, not a claim of financial outperformance.

MASTER is the closest direct stock-market match because it models temporal and
cross-stock information for stock price forecasting [3], but its experiments
do not establish that it improves a 21-session US-stock RL policy or that it
captures year-long context.

iTransformer is particularly relevant for the cross-sectional variant because
it treats variates as tokens and learns multivariate correlations [2]. For this
project, that idea can be applied to stocks as variates after a separate causal
time encoder. It is not a reason to make individual timestamps attend across
hundreds of stocks without patching.

The DLinear/LTSF-Linear study is an important counterexample: very simple
linear forecasters outperformed several sophisticated earlier Transformers on
the tested long-term forecasting datasets [7]. TFB further recommends diverse
statistical, machine-learning, and deep-learning methods and broad metrics
instead of assuming a new architecture wins because it is complex [8]. The
experiment must therefore retain simple controls.

Financial literature on momentum crashes is directly relevant to this goal:
Daniel and Moskowitz show that momentum strategies can suffer extreme
downturn-period crashes and rapid reversals [11]. That supports explicit
cash/exposure learning and a recovery constraint rather than expecting a
more elaborate stock-ranking encoder to solve the complete problem.

No reviewed source establishes a dominant Transformer-RL policy for this exact
long-history, 21-session, long/cash stock-selection contract. More important,
none shows that replacing the stock encoder is sufficient to learn bear-market
exposure control. MASTER supports cross-stock attention as a supervised
ranking idea; it does not establish a cash action.

## Evaluation plan

### Frozen controls

Use identical:

- data hash and symbol eligibility;
- training and explicit validation year windows;
- locked holdout;
- 21-session labels;
- threshold and adaptive-threshold behavior;
- costs, accounting, and fill timing;
- optimization seed lists;
- BCE/ranking/policy-gradient weights; and
- checkpoint-selection metric.

Run paired candidates so seed and split are matched to the current control.
Do not tune on the locked holdout.

### Action-and-architecture ablation ladder

Run in this order:

1. existing CNN and fixed-action control;
2. learnable exposure head using the existing CNN stock scores;
3. exposure head plus explicit market trend, drawdown, breadth, and volatility;
4. add stock-versus-cash ranking and an optional downside target;
5. replace the global-context MLP with a small causal Patch Transformer;
6. add a local-convolution residual or use a dilated TCN control with the same
   exposure head;
7. test MASTER-inspired cross-stock attention only if steps 2-6 are stable;
8. optional Mamba or multiscale MLP after the main comparison.

This order distinguishes:

- action-space parity versus encoder quality;
- explicit market context versus implicit stock information;
- larger receptive field versus attention;
- causal attention versus convolution;
- temporal modeling versus cross-stock modeling; and
- an architecture gain versus a parameter-count gain.

Try matched parameter-count variants, not only matched depth:

- tiny: 5,000-15,000;
- medium: 30,000-60,000;
- upper bound: 120,000.

More parameters should not count as success if the baseline is materially
smaller.

### Metrics

Report paired deltas for:

- exposure-level action frequency, including all-cash and partial-cash;
- exposure transition accuracy around preregistered bear, trough, and
  recovery boundaries;
- monthly return and drawdown conditional on the exposure action;
- stock-versus-cash ranking accuracy and downside-label accuracy;
- threshold-label BCE and Brier score;
- stock-to-stock and stock-versus-cash RankNet loss, plus RankIC where defined;
- precision/NDCG at the configured portfolio size;
- defensive-stock selection diagnostics: realized volatility, historical
  downside, and 21/63/252-session momentum of selected names;
- validation account value, annualized return, drawdown, Sharpe, and Sortino;
- monthly turnover and transaction costs;
- seed dispersion and epoch-selection sensitivity;
- `beat_BH` month/point score and period `beat_BH2` score;
- calibration by chronological period, especially bear, recovery, and
  ordinary regimes; and
- wall time and peak memory on both CPU and the configured MPS device.

The promotion metric must be exposure and portfolio behavior on the
preregistered development splits, not merely lower forecasting MSE. A model is
not better for this project if it improves cross-sectional ranking while
remaining fully invested through 2008-style stress. A direct price forecast
is allowed only as an auxiliary diagnostic.

### Leakage and robustness requirements

- Every patch, attention key, and pooling operation must be strictly causal
  with respect to the monthly decision date.
- Test a future-token perturbation canary: changing later session values must
  not alter earlier token embeddings or the decision logit.
- Purge the 21-session target overlap at split boundaries and retain the
  existing point-in-time fill/endpoint contract.
- Fit normalizers only on training-fold tensors.
- Use point-in-time market context, not a future-known regime label.
- Treat variable cross-stock attention sets with explicit eligibility masks
  and prove permutation invariance for scores.
- Do not use pretrained weights whose source dates overlap evaluation.
- Verify that the exposure head receives a valid cash action in training and
  that its all-cash log probability contributes to policy-gradient credit.
- Verify that defensive low-momentum stocks can outrank cash even when they do
  not meet the fixed 2% positive-return threshold.
- Run paired seeds and multiple explicit chronological windows, but do not
  describe them as independent market samples.
- Compare to simple linear/MLP and momentum baselines; TFB and DLinear warn
  against evaluating only sophisticated models [7, 8].

## Recommendation

Do **not** make a Transformer encoder the first implementation step. First
implement the learnable exposure action and stock-versus-cash ranking described
in the two bear-market plans. That is the smallest change that directly
expresses "cash, fewer stocks, or stable defensive names" in the sampled
training action.

After that action works, test a **compact causal Patch Transformer as the
market/exposure encoder**. It can attend across recent and older stress
patterns while the exposure head decides how much capital remains invested.
A dilated causal TCN should be run with the same head as the principal control.

Only then consider MASTER-inspired cross-stock attention to improve which
defensive names are selected when exposure is nonzero. That variant may have
more upside for regime-conditioned stock rotation, but it also has the highest
overfitting and universe-composition risk.

Attention is promoted only if, with matched actions and objectives, it:

1. activates cash or partial-cash exposure in stressed periods;
2. lowers the preregistered bear drawdown/loss metric;
3. preserves recovery return at or above 90% of the control;
4. beats the non-attention dilated/multiscale control; and
5. is stable across paired seeds and explicit chronological windows.

This reframing answers the user's concern: the benchmark is not "does a
Transformer forecast 21-session returns better?" It is "does the complete
policy make a better stock/cash/exposure decision during a broad decline and
recover without missing the subsequent rebound?"

## References

1. Nie, Yuqi; Nguyen, Nam H.; Sinthong, Phanwadee; Kalagnanam, Jayant.
   "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers."
   ICLR 2023. <https://arxiv.org/abs/2211.14730>
2. Liu, Yong; Hu, Tengge; Zhang, Haoran; Wu, Haixu; Wang, Shiyu; Ma, Lintao;
   Long, Mingsheng. "iTransformer: Inverted Transformers Are Effective for Time
   Series Forecasting." arXiv:2310.06625, 2023.
   <https://arxiv.org/abs/2310.06625>
3. Li, Tong; Liu, Zhaoyang; Shen, Yanyan; Wang, Xue; Chen, Haokun; Huang, Sen.
   "MASTER: Market-Guided Stock Transformer for Stock Price Forecasting."
   AAAI 2024. <https://arxiv.org/abs/2312.15235>
4. Wang, Shiyu; Wu, Haixu; Shi, Xiaoming; Hu, Tengge; Luo, Huakun; Ma, Lintao;
   Zhang, James Y.; Zhou, Jun. "TimeMixer: Decomposable Multiscale Mixing for
   Time Series Forecasting." arXiv:2405.14616, 2024.
   <https://arxiv.org/abs/2405.14616>
5. Gu, Albert; Dao, Tri. "Mamba: Linear-Time Sequence Modeling with Selective
   State Spaces." arXiv:2312.00752, 2023/2024.
   <https://arxiv.org/abs/2312.00752>
6. Shi, Zhuangwei. "MambaStock: Selective state space model for stock
   prediction." arXiv:2402.18959, 2024.
   <https://arxiv.org/abs/2402.18959>
7. Zeng, Ailing; Chen, Muxi; Zhang, Lei; Xu, Qiang. "Are Transformers Effective
   for Time Series Forecasting?" arXiv:2205.13504, 2022.
   <https://arxiv.org/abs/2205.13504>
8. Qiu, Xiangfei; et al. "TFB: Towards Comprehensive and Fair Benchmarking of
   Time Series Forecasting Methods." PVLDB 2024.
   <https://arxiv.org/abs/2403.20150>
9. Glasserman, Paul; Lin, Caden. "Assessing Look-Ahead Bias in Stock Return
   Predictions Generated By GPT Sentiment Analysis." arXiv:2309.17322, 2023.
   <https://arxiv.org/abs/2309.17322>
10. Shi, Yu; Fu, Zongliang; Chen, Shuo; Zhao, Bohan; Xu, Wei; Zhang, Changshui;
    Li, Jian. "Kronos: A Foundation Model for the Language of Financial
    Markets." arXiv:2508.02739, 2025.
    <https://arxiv.org/abs/2508.02739>
11. Daniel, Kent; Moskowitz, Tobias J. "Momentum Crashes." *Journal of
    Financial Economics* 122(2), 2016, 221-247.
    <https://doi.org/10.1016/j.jfineco.2015.12.002>
