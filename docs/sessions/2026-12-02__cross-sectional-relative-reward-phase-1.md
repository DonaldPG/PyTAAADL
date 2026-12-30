# Cross-sectional relative reward Phase-1 session summary

Date: 2026-12-02

## Implementation

- Added strict `training.relative_score_weight` configuration with a default of
  `0.0`, finite/nonnegative validation, TOML round-trip support, resolved-manifest
  serialization, and trainer propagation.
- Added raw `horizon_gains` to `TrainingDecision`.
- Added one active-price validator used by both decision construction paths.
  `build_training_decisions` skips incomplete decisions with an explicit
  warning; `relabel_training_decisions` raises `MarketDataError`.
- Added a stable pairwise RankNet-style loss on raw logits. Pairs use the
  configured `label_mask`, exclude exact gain ties, and return exactly zero when
  fewer than two valid symbols remain.
- Kept the disabled `0.0` path on the original `model(...)` forward path so its
  gradients, optimizer/model updates, and RNG behavior remain unchanged.
- Preserved probability output, raw-logit ranking, selection, recommendation,
  REINFORCE, BCE, L2, clipping, and optimizer behavior.
- Added objective-specific resume rejection while allowing objective-only
  weight changes for inference-only checkpoint loading.
- Added legacy manifest integrity handling: manifests without
  `relative_score_weight` use the old serialized schema for checkpoint config
  hashes and infer the default `0.0`.
- Fixed a MPS-specific float64 failure. Raw horizon-gain ordering and validation
  remain on CPU, while only integer pair indexes move to MPS for the
  differentiable logit calculation.

## Reward-shaping files

- `pytaaadl_rl/config.py`
- `pytaaadl_rl/experiments.py`
- `pytaaadl_rl/training.py`
- `configs/rl-experiment.toml`
- `tests/test_policy_training.py`
- `tests/test_operations.py`
- `tests/fixtures/pre_relative_score_checkpoint.pt`
- `tests/fixtures/pre_relative_score_update.pt`
- `docs/sessions/2026-12-02__cross-sectional-relative-reward-phase-1.md`

The two checkpoint fixtures are intentional test fixtures. The first is a
real checkpoint serialized by the pre-change implementation; the second is
its pre-change disabled-path update result, including gradients.

## Compatibility decisions

- The default remains `0.0`; no adoption default was changed.
- Old resolved manifests infer `relative_score_weight = 0.0`.
- Old checkpoint config hashes are verified against a legacy projection that
  omits the new field.
- New checkpoint hashes use the expanded resolved configuration schema.
- Inference accepts a corresponding checkpoint regardless of the
  objective-only auxiliary weight; training resume rejects a changed weight
  explicitly.
- The model architecture and inference feature/context contract are unchanged.

## Validation

Commands run:

```text
python -m py_compile pytaaadl_rl/config.py pytaaadl_rl/training.py pytaaadl_rl/experiments.py tests/test_policy_training.py tests/test_operations.py
pytest -q
pytest -q tests/test_policy_training.py tests/test_operations.py tests/test_review_blockers.py
git diff --check
```

The command environment used the repository `.venv`.

Results:

- Full suite: `169 passed`
- Focused policy/operations/review suite: `82 passed`
- Syntax compilation: passed
- Diff whitespace check: passed
- Final diff audit found no added credentials, private paths, generated market
  data, HDF5 stores, trained-model artifacts, or downloaded quote data.

Focused coverage includes winner direction, loss monotonicity, one-step
optimizer direction, ties, fewer than two symbols, mask exclusions, invalid
active prices, strict TOML behavior, disabled-path loss/gradient/model/
optimizer/RNG parity, legacy manifest/checkpoint inference loading, and
incompatible resume rejection.

An explicit MPS regression test verifies that float64 horizon gains remain off
MPS while pairwise loss is still returned on MPS.

## A/B results

No completed formal Phase-1 A/B result is available. At the time of this
summary, the standard control configuration is actively running as:

```text
uv run pytaaadl-rl train --config configs/rl-experiment.toml
run ID: ccf74b97f8f9a102
```

This is not yet the complete preregistered 50-run comparison. That protocol
requires five preregistered complete chronological development years, fixed
seeds, both 0.0 and 0.1 arms, and paired aggregation. No enablement or adoption
decision has been made.

## Remaining risks and deferred work

- Pairwise ordering improvement does not establish portfolio profitability.
- The auxiliary weight remains disabled at `0.0` pending the preregistered A/B
  adoption gates.
- Historical benchmark reward, standardized/clipped score experiments, and
  benchmark inference features remain deferred and were not implemented.
- The full, data-dependent 50-run A/B protocol remains to be completed before
  enablement.
- `leave-year-out` can train on years after the evaluation year and should not
  be treated as chronologically unbiased validation. `walk-forward` is the
  appropriate chronology for A/B evaluation.

## Repository state

Implementation is on `experiment/reward-shaping`.

User-designated pre-existing untracked files remain uncommitted and are outside
the reward-shaping commit:

- `docs/plans/2026-12-02__cross-sectional-relative-reward.md`
- `configs/rl-experiment-2.toml`
- `studies/`

The user-requested deletion of `docs/stock-holding-price-scan.csv` was
completed. No generated artifacts or sensitive data were added; the two
intentional checkpoint test fixtures are included for backward-compatibility
verification.
