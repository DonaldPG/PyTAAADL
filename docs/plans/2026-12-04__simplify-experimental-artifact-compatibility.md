# Simplify Experimental Artifact and Runtime Compatibility

## 1. Purpose

Remove backward-compatibility machinery that was added while the active
reinforcement-learning pipeline was only a few days old. The simplification
should make the current experiment schema explicit and reduce the number of
conditional paths, but it must not change numerical results for a supported
configuration:

```toml
[training]
split_mode = "walk-forward"
train_start_year = 2004
train_end_year = 2020
val_start_year = 2021
val_end_year = 2023
validation_lookback_policy = "overlap"
```

The intended tradeoff is:

- preserve the supported training, validation, checkpoint, and evaluation
  calculations;
- reject obsolete manifests, checkpoints, and unsupported runtime options
  clearly;
- stop reconstructing older artifact schemas at runtime; and
- remove obsolete tests and fixtures that make those paths appear supported.

Old artifact directories should remain readable with the Git revision that
created them. They do not need to remain loadable by the simplified `HEAD`.

## 2. Evidence reviewed

This plan is based on the active package, tests, Git history, current local
run configurations, and the repository's session summaries.

### Git history

- `d1e2350` introduced the RL pipeline and its first checkpoint/manifest
  format.
- `be8c4c9` added `relative_score_weight` and special handling for the
  immediately preceding checkpoint schema.
- `85b0357` introduced the all-epochs checkpoint policy and
  `selected`-checkpoint behavior.
- `d45b357` introduced chronological split fields and reconstruction paths
  for the immediately preceding split schema.

The repository's RL implementation is experimental and these compatibility
paths were introduced within a few days of each other, not after a long-lived
public artifact contract.

### Session summaries

- `docs/sessions/2026-12-02__cross-sectional-relative-reward-phase-1.md`
  explicitly records the old `relative_score_weight` projection and legacy
  checkpoint fixture.
- `docs/sessions/2026-12-03__chronological-training-windows-and-legacy-archive.md`
  explicitly records compatibility defaults, old manifest reconstruction, and
  legacy inference handling.

The old pre-RL implementation is already archived under `purgatory/`; this
plan concerns compatibility inside `pytaaadl_rl/`, not restoration or reuse of
that archive.

### Current artifact evidence

At the time of review, the local run directory contained 34 run
configurations:

- 32 used `split_mode = "walk-forward"`;
- 2 used `split_mode = "leave-year-out"`; and
- 7 used explicit `train_start_year`, `train_end_year`, `val_start_year`, and
  `val_end_year` bounds.

The newer tagged configuration and `configs/rl-experiment.toml` use explicit bounds
and walk-forward mode. The remaining automatic/leave-year-out paths are
therefore candidates for removal rather than the primary supported runtime.

## 3. Compatibility and transitional code to remove

### 3.1. Strict configuration reconstruction

Current location:

- `pytaaadl_rl.config.config_from_dict`

Current behavior:

- merges manifest values with all current dataclass defaults;
- accepts manifests missing newer fields;
- applies the old `leave-year-out` default when `split_mode` is absent.

Proposed change:

1. Require manifest `training`, `data`, `strategy`, `costs`, and `artifacts`
   sections to contain exactly the keys serialized by the current schema.
2. Remove the default merge and the missing-`split_mode` special case.
3. Keep TOML defaults in the user configuration loader if they are still useful
   for authoring configurations; this is distinct from accepting incomplete
   artifacts.
4. Raise `ArtifactError` with the unsupported schema/version when
   `config_from_dict` is called for an old manifest.

Result-preservation constraint: new `config_dict` output must reconstruct to
an equal `ExperimentConfig`.

### 3.2. Remove legacy split reconstruction

Current locations:

- `pytaaadl_rl.experiments.resolve_year_split`
- `pytaaadl_rl.experiments._legacy_manifest_split`
- the `split is None` branch in `pytaaadl_rl.experiments._split_masks`
- the missing-`split_kind` branches in
  `pytaaadl_rl.experiments.load_trainer_checkpoint`,
  `pytaaadl_rl.evaluation.evaluate_run`, and
  `pytaaadl_rl.evaluation.report_run`

Current transitional paths:

- `legacy_validation_year` and `legacy_locked_years`;
- one-year automatic validation selection from `validation_year = 0`;
- construction of a `SplitWindow` from `validation_year` and
  `locked_holdout`;
- legacy `mode` handling; and
- synthesized `split_kind`, chronology, and warning metadata.

Proposed change:

1. Require all four explicit year bounds in every supported training config.
2. Remove the `validation_year` runtime field after updating
   `sample-configs`, tests, docs, and serialized run artifacts.
3. Remove `legacy_validation_year`, `legacy_locked_years`,
   `_legacy_manifest_split`, and the alternate `_split_masks` calling
   convention.
4. Make `_split_masks` require a resolved `SplitWindow`.
5. Require complete, current split metadata when loading an artifact.
6. Use `split_mode` as the sole serialized mode field; remove the duplicate
   `mode` field.
7. Remove `legacy_single_year_walk_forward` from the supported
   `split_kind` vocabulary.

Result-preservation constraint: with the explicit 2004-2020/2021-2023
walk-forward configuration, the train, validation, purge, and feature
permission masks must be bit-for-bit identical before and after this change.

### 3.3. Remove the training-level `seed` primary-model concept

Training produces a run hierarchy:

```text
run_id
  seed
    epoch/checkpoint
```

Every seed is an independent repetition. The current scalar `training.seed`
also acts as an implicit “primary” checkpoint, but it does not supervise the
other seeds and provides no information that cannot be stated more clearly
after training. It should therefore be removed from the training schema
rather than replaced by an implicit `seeds[0]` rule.

Recommended contract:

1. Training TOMLs contain `seeds = [...]` only. That list identifies the
   independent repetitions to train.
2. Training artifacts contain results and summaries per seed and per epoch.
3. Run-level metrics may aggregate completed seeds, but must not duplicate the
   loss or metrics of one seed as if it represented the whole run.
4. `evaluate` and `report` operate across the available checkpoints, or accept
   an explicit seed/epoch filter.
5. Any operation that emits a trading decision must resolve exactly one
   checkpoint through an explicit `run_id`, `seed`, and `epoch`.
6. If a later UI or named selection policy chooses “best” or “latest,” the
   resolved seed and epoch must be written into its output. It must not be
   inferred solely from list order.
7. RNG uses that are genuinely global and not part of a trained model should
   receive an explicitly named seed in the relevant command or config, rather
   than reuse a model seed.

Do not retain `seed` merely for compatibility or default it to `seeds[0]`.
List order is not a scientifically meaningful model-selection policy. Future
detailed design should decide whether the non-training commands take
`--run-id --seed --epoch` directly, or load a named selection manifest that
resolves to those values, while preserving the same exact checkpoint identity.

This change removes the need for:

- `seed must be included in seeds`;
- primary-seed loss/metrics in `manifest.metrics`;
- primary-seed split/decision metadata that may differ from another withheld
  symbol set;
- fallback checkpoint selection using `config.training.seed`;
- implicit recommendation selection; and
- use of `training.seed` for baseline, sample-config, or automatic-split
  randomness unless a separate operation-specific seed is intentionally
  introduced.

Result-preservation constraint: training calculations for every value already
present in `seeds` must remain unchanged. Artifact identity and top-level
manifest summaries are expected to change because the implicit primary-seed
contract is being removed.

### 3.4. Remove the non-recommended leave-year-out runtime

`leave-year-out` intentionally trains on dates after the evaluation year and
is labelled as a non-temporal diagnostic. Only two of the 34 local run
configurations used it.

After confirming that no active analysis still depends on those two runs:

1. allow only `split_mode = "walk-forward"`;
2. remove `non_temporal_diagnostic` branching, chronology warnings, and
   alternate training masks;
3. remove `split_mode` entirely if walk-forward becomes the only possible
   split; or retain a fixed serialized marker if it remains useful to describe
   artifacts; and
4. update `SplitWindow` so chronology is represented by the actual boundaries
   instead of by a diagnostic branch.

This is intentionally a separate phase because it removes a runtime option,
not merely an old artifact reader. It should be implemented only after
checking the two local diagnostic runs' consumers.

### 3.5. Remove old checkpoint-hash projections

Current locations:

- `pytaaadl_rl.experiments.load_trainer_checkpoint`
- `pytaaadl_rl.training.ReinforceTrainer.load_checkpoint`

Current transitional behavior:

- drops any current config fields absent from an old resolved manifest;
- accepts checkpoints whose config hash predates split metadata;
- supplies missing `relative_score_weight` as `0.0`;
- ignores an objective-only `relative_score_weight` difference during
  inference; and
- reconstructs one of two checkpoint hash shapes depending on whether
  `split_kind` exists.

Proposed change:

1. Compute the checkpoint hash from the current resolved config and resolved
   split only, using `_training_config_hash`.
2. Require exact equality with the serialized hash.
3. Remove the manifest-key projection.
4. Require `relative_score_weight`, all resolved split fields, and all other
   current training fields in checkpoint and manifest records.
5. Keep only the intentional device normalization needed to perform CPU
   inference on a checkpoint trained with MPS or CUDA.
6. Continue rejecting a resume that changes any training configuration or
   objective.

For current checkpoints, training a fixed model and loading it for inference
must produce identical logits and selections. Device portability remains
supported; old objective/schema inference does not.

### 3.6. Remove checkpoint-policy and scoring migration markers

Current locations:

- `CHECKPOINT_POLICY = "all_epochs_v1"`
- `SORTINO_SCORE_METHOD`
- resume guards in `pytaaadl_rl.experiments.train_run`
- `checkpoint_policy` and `policy_value_risk_method` checkpoint records

These fields were introduced to distinguish artifact generations at a time
when immediately older runs used a different selection/scoring policy.

Proposed change:

1. Require the current manifest/checkpoint schema version instead.
2. Derive scoring behavior from the configured `risk_metric`.
3. Remove the two marker constants, their per-checkpoint fields, and their
   legacy resume guards.
4. Retain hash and model-configuration checks; those still verify artifact
   integrity and training compatibility.

Do not remove the `selected` checkpoint record flag without replacing it with
one explicit selected-epoch selection. That flag is current behavior, not
legacy compatibility.

### 3.7. Require complete per-seed checkpoint metadata

Current locations:

- checkpoint record filtering in `train_run`;
- `load_trainer_checkpoint`; and
- per-seed completion/evaluation logic.

Current fallbacks:

- `item.get("seed", config.training.seed)`;
- selecting the latest primary-seed record when no record is marked
  `selected`; and
- checkpoint paths ending in the old `epoch-*.pt` form.

Proposed change:

1. Require `seed`, `epoch`, `selected`, `path`, `sha256`, and current
   `withheld_symbols` on every checkpoint record.
2. Select a checkpoint only through the exact selected record for that seed.
3. Keep an explicit error for skipped seeds rather than falling back to
   another checkpoint.
4. Remove `_latest_checkpoint`, which searches an obsolete filename pattern
   and has no active caller.

The per-seed `withheld_symbols` list must remain authoritative at
`metrics.seed_metrics["<seed>"].withheld_symbols`. No run-level
`split.withheld_symbols` compatibility field should be restored.

### 3.8. Require current recommendation dates

Current location:

- `pytaaadl_rl.evaluation.recommend`

Current fallback:

- use `split.training_last_decision` when
  `training_last_information_date` is absent.

Proposed change:

1. Require `training_last_information_date`.
2. Remove `training_last_decision` if no other current report, plot, or
   analysis consumes it; otherwise reduce it to a derived display field
   generated from the current split.

Result-preservation constraint: current manifests must reject recommendations
at the same pre-training or within-training dates before and after the
simplification.

### 3.9. Remove old compatibility fixtures and tests

Current fixtures:

- `tests/fixtures/pre_relative_score_checkpoint.pt`
- `tests/fixtures/pre_relative_score_update.pt`

Compatibility-only tests to delete or rewrite:

- old resolved-manifest defaults for `relative_score_weight`;
- `test_legacy_manifest_and_checkpoint_load_for_inference`;
- pre-change checkpoint update parity;
- old split/default/report reconstruction tests;
- missing `checkpoint_policy` rejection;
- missing `split_kind` config-hash acceptance; and
- old `validation_year`/`locked_holdout` reconstruction.

Do not delete deterministic disabled-objective parity tests that compare the
current implementation against a current, independently calculated result.
Only remove tests whose purpose is to prove obsolete files still load.

### 3.10. Collapse the transitional stateful backtest callback API

Current location:

- `pytaaadl_rl.environment.run_monthly_backtest`
- `_impossible_legacy_callback` in `pytaaadl_rl.evaluation`

The function currently requires a nominal `selection_function` while current
model-policy call sites use `stateful_selection_function` and pass a callback
that must never execute.

Proposed change:

1. Use one callback contract that always receives the current decision
   context and optional portfolio state.
2. Add a small adapter for simple baselines that ignores the additional
   state.
3. Remove `_impossible_legacy_callback` and the runtime choice between
   callback shapes.

This is an internal API cleanup rather than artifact compatibility, but it
removes the same kind of transitional branch. It must preserve monthly
trades, costs, statuses, account values, and rewards.

## 4. Simplifications to consider after the compatibility cutoff

These are adjacent cleanup opportunities, not proof of backward-compatibility
requirements:

- `RunManifest.seeds` duplicates the resolved training seed list and has no
  consumer. Remove it after confirming external report consumers.
- `run_training_smoke = training_smoke_test` appears to be an unused alias;
  remove it if no external CLI or documentation uses it.
- `ReinforceTrainer.save_checkpoint` is unused by the active all-epochs
  writer; either make it the single writer or remove the wrapper.
- `create_checkpoint_payload` is unused and may be redundant with
  `trainer.checkpoint()`.
- `split_mode` and `split_kind` may become duplicate after leave-year-out is
  removed. Keep only the field needed to describe the fixed walk-forward
  contract.
- `development_years` is serialized but does not appear to drive current
  execution. Remove it from artifacts if it is only duplicated context.

These items should be handled after the larger schema decision so a version
change does not acquire unrelated fields incrementally.

## 5. Compatibility-like code to retain

Do not remove these merely because they contain a fallback or compatibility
mechanism:

- the raw observed-price fallback in `full_history.py`; it is an explicit
  accounting/data policy, not old-artifact support;
- device normalization for CPU inference after MPS/CUDA training;
- checkpoint hash and file hash verification;
- strict resume rejection for changed configuration or objective;
- the `inference_only` distinction that avoids restoring optimizer and RNG
  state when only evaluating a policy, while still requiring current schema;
- `validation_lookback_policy = "disjoint"` as a legitimate experimental
  alternative unless separately retired;
- causal versus same convolution modes, which are model experiments;
- Sharpe and Sortino selection as configured experiments; and
- the `relative_score_weight = 0.0` disabled path as a current experimental
  control, even though old checkpoint compatibility should be removed.

## 6. Implementation phases

### Phase 0: Freeze the supported behavior

1. Add characterization tests for an explicit-bound walk-forward synthetic
   run.
2. Capture:
   - resolved split metadata;
   - train/validation/holdout masks;
   - per-seed withheld symbols and decision counts;
   - normalizer state;
   - one-epoch loss and model update;
   - checkpoint logits after serialization; and
   - monthly trade, cost, status, and account-value results.
3. Run the focused tests on the current implementation and save their
   expectations in normal test assertions, not generated binary artifacts.
4. Inventory and record the two local `leave-year-out` runs before deciding
   whether to remove that diagnostic mode.
5. Document the intended run/seed/epoch selector for `evaluate`, `report`,
   and `recommend` before changing artifacts.

### Phase 1: Introduce the artifact cutoff

1. Increment the manifest schema version.
2. Require exact current config keys and split metadata.
3. Define one current checkpoint record schema and one config-hash shape.
4. Update all current fixture manifests to that schema.
5. Replace compatibility behavior with one clear error:
   `unsupported manifest/checkpoint schema; rerun with the current code`.
6. Verify that current-schema completed runs still evaluate, recommend, and
   resume as expected.
7. Remove `training.seed`, all primary-seed aggregate fields, and the
   `seed must be included in seeds` rule. Recommendation must no longer
   select a checkpoint without an explicit or explicitly resolved
   run/seed/epoch identity.

This phase changes artifact support but no model, selection, or accounting
calculations.

### Phase 2: Remove config and split branches

1. Require explicit year bounds.
2. Remove `validation_year`, automatic year sampling, and the legacy split
   helpers. Any future automatic configuration search receives a command-level
   seed instead of borrowing a model seed.
3. Make `_split_masks` accept only a `SplitWindow`.
4. Update `sample-configs` and docs for explicit-bound configurations.
5. Remove old split reconstruction tests.
6. Run mask and training characterization tests; expect no numerical change
   for the supported config.

### Phase 3: Remove checkpoint migration code

1. Remove manifest-key/hash projection.
2. Require exact current checkpoint config and per-seed metadata.
3. Remove checkpoint policy/scoring markers and their resume guards.
4. Remove old fixture binaries and compatibility-only tests.
5. Keep device-only normalization and all integrity checks.
6. Run checkpoint round-trip, resume, evaluation, and recommendation tests.

### Phase 4: Retire non-recommended diagnostic runtime

1. Confirm the local leave-year-out runs have no active downstream consumer.
2. Remove `leave-year-out` and `non_temporal_diagnostic` branches.
3. Simplify split metadata and console/report warnings.
4. Verify the supported walk-forward outputs remain unchanged.

If those diagnostics are still useful, defer this phase rather than retain
compatibility code in unrelated paths. Keep it documented as an intentional
experiment, not a backward-compatibility claim.

### Phase 5: Remove adjacent transitional duplication

1. Collapse the stateful callback API.
2. Remove `_latest_checkpoint`.
3. Remove unused manifest fields and aliases after confirming consumers.
4. Consolidate checkpoint writing into one helper.
5. Update README configuration and artifact documentation.

## 7. Validation gates

No simplification phase is complete until all applicable gates pass:

1. `python -m py_compile` succeeds for changed Python files.
2. Focused split-mask assertions are unchanged.
3. Fixed-seed synthetic training produces identical loss, gradient/model update,
   normalizer state, and selected decisions.
4. Current checkpoint round-trip, resume, and per-seed loading pass.
5. Validation and holdout evaluation produce identical numerical metrics on
   the same current-schema checkpoint.
6. Old schemas fail immediately with a clear unsupported-artifact error rather
   than being partially interpreted.
7. `pytest` passes after obsolete compatibility tests are replaced or removed.
8. `git diff --check` and the final artifact audit pass.
9. No old compatibility path is silently reintroduced through `dict.get`,
   merged defaults, or alternate metadata hashes.

Full heavy RL training is not required for each phase. Run it only for a
numerical change to the supported training path or as a separately approved
experiment, because it is slow and writes external artifacts.

## 8. Expected outcome

After the plan is implemented:

- one supported resolved config schema exists;
- one supported manifest/checkpoint schema exists;
- one current config-hash calculation exists;
- split masks have one input path;
- every checkpoint belongs to one explicit seed and withheld-symbol set;
- no scalar training-level seed implies a primary model;
- trading recommendations identify the resolved run, seed, and epoch;
- old artifacts fail clearly instead of being reinterpreted; and
- supported walk-forward training and evaluation calculations remain
  unchanged.
