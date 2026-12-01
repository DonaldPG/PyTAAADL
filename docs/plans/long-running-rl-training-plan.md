# Long-Running RL Training Plan

## Status

Planning document for training `pytaaadl-rl` over many hours, days, or weeks.
This is an engineering and experimentation plan, not evidence of profitability
or a recommendation for real-money use.

## Goal

Allow a run to continue as long as it is producing useful out-of-sample
improvement, while avoiding three failure modes:

1. treating repeated passes through finite historical data as unlimited new data;
2. collapsing to either random actions or one deterministic behavior; and
3. spending a long run optimizing the development year or final epoch rather than
   a robust policy.

The locked holdout remains unavailable unless its existing approval rules are
satisfied.

## Current baseline

The current trainer is custom REINFORCE with:

- a shared stock encoder and sigmoid probability head;
- stochastic Plackett-Luce action sampling during training;
- deterministic top-`K` inference using strict `p > 0.5`;
- an auxiliary BCE target;
- monthly net log-return rewards;
- a finite chronological calibration slice; and
- one selected calibration checkpoint per seed.

Training decisions are finite. More epochs mean more updates on repeated or
resampled versions of those same decisions; they do not create independent
market observations.

## Training schedules

### 1. Separate train exploration, selection, and inference

Use three distinct concepts:

1. **Training action distribution:** stochastic and exploratory.
2. **Calibration selection:** deterministic and identical to deployment.
3. **Development monitoring:** deterministic and identical to deployment.

The configured production threshold remains `0.5` for evaluation,
recommendation, and checkpoint scoring. Exploration must not change that
contract.

### 2. Temperature schedule

Sample Plackett-Luce actions from tempered probabilities:

```text
weight(s) = max(p(s), floor) ** (1 / temperature)
temperature > 1: flatter, more exploratory distribution
temperature = 1: current probability-proportional sampling
temperature < 1: sharper, more exploitative distribution
```

Recommended initial schedule:

- updates `0` through `10,000`: temperature `2.0` to `1.0`;
- updates `10,001` through the stopping point: continue at `1.0`, with optional
  per-run exploration bursts to `1.5`;
- configurable minimum and maximum temperatures, persisted in the manifest; and
- `temperature=1.0` as the reproducibility baseline.

Do not use a permanently high temperature. It increases action diversity but
also adds gradient variance and can overwhelm a small monthly dataset.

### 3. Entropy floor

Add a small entropy-bonus term during training:

```text
loss = policy_gradient
     + probability_weight * BCE
     + l2_weight * parameter_penalty
     - entropy_weight * action_entropy
```

Start with `entropy_weight=0.001` and treat it as an experiment, not a
permanently justified default. Log action entropy by update. A useful schedule
can decay the weight when calibration performance stabilizes.

### 4. Occasional exploration bursts

For deterministic reproducibility, use the seeded RNG to trigger bounded
exploration bursts. For example, every 5,000 updates:

- switch to temperature `1.5` for 250 updates;
- optionally mask or withhold additional training-only symbols; and
- return to temperature `1.0`.

Bursts create a controlled chance to leave a local behavior without replacing
the normal exploitative policy. They must not alter deployment selection or
evaluation.

### 5. Seed policy

Keep each configured seed independent:

- reset model parameters, optimizer, action RNG, Python RNG, NumPy RNG, and
  PyTorch RNG from the seed;
- do not fine-tune seed 1 from seed 0;
- give every seed a different withheld-symbol assignment where practical;
- report each seed separately; and
- aggregate terminal values and selected epochs, never parameter vectors.

For a longer campaign, use both:

- a fixed seed set for comparisons; and
- a separate random-seed sweep for robustness.

## Effective use of finite data

### 1. Count unique information, not just wall-clock time

Every event and manifest must distinguish:

- configured epochs and completed epochs;
- optimizer updates;
- number of unique decision dates visited;
- number of decision-date/action samples;
- number of full passes over strict training data;
- selected/calibration epoch; and
- time, memory, and device type.

Repeated epochs are useful for learning but are not independent samples. The
runner must display this explicitly so a long process does not imply a larger
market dataset.

### 2. Preserve episodes, shuffle only safe boundaries

Within a contiguous permitted segment:

- never shuffle monthly decisions; portfolio state and return-to-go depend on
  their order; and
- do not carry an account or return-to-go across a purge boundary.

At a larger unit:

- randomize the order of complete episodes or segments between epochs;
- use the seed to control the order; and
- preserve chronology inside every episode.

This provides optimizer variation without inventing market histories.

### 3. Multiple on-policy actions per decision

The same decision can be sampled more than once per epoch because REINFORCE
actions are stochastic. Use a configurable `actions_per_decision` value,
initially `1`, and test `2` or `4` only after the baseline is stable.

Rules:

- use fresh seeded action sampling;
- recompute the portfolio outcome for each sampled action;
- average advantages across only the current policy samples; and
- never replay actions or advantages generated by an older policy without
  importance-correction logic.

REINFORCE is on-policy, so an ordinary replay buffer of old trajectories is
invalid. A replay buffer or off-policy method requires a separate algorithm
change, not a long-running configuration option.

### 4. Random but bounded symbol withholding

Use two forms of withholding:

- the existing run-level withheld-symbol set to estimate symbol robustness; and
- a small, training-only per-epoch mask with a configured maximum.

Random masks must:

- be generated deterministically from the seed and epoch;
- exclude the same symbol consistently for an entire monthly action sample;
- never remove information from validation or production inference; and
- be logged as a hash/count rather than as a noisy full list in every event.

Start with zero per-epoch masking. Add only after unmasked learning improves.
This is exploration regularization, not additional data.

### 5. Regime-aware resampling

The chronology and account path remain fixed, but episode-level batch sampling
may overweight underrepresented contiguous regimes. Candidate regimes include:

- positive versus negative market month;
- high versus low volatility;
- bull, bear, and transition periods; and
- high versus low cross-sectional opportunity.

Do not use future-regime labels to augment an earlier feature. Regime metadata
may control training-batch frequency, but held-out evaluation must retain its
natural calendar frequency.

### 6. Rolling-origin folds

For the next research stage, run several strict walk-forward folds rather than
spending all time on one training/validation year:

1. train only on history before a validation year;
2. calibrate using the last 20% of that history;
3. evaluate on the next untouched development year;
4. advance the fold; and
5. keep the locked final years untouched.

Report per-fold results and the across-fold median/IQM. A random development-year
leave-year-out run is useful for diagnosis but should not be the only evidence.

### 7. Conservative data augmentation

Do not add random returns, random label flips, or synthetic market paths to the
core training loop. These can create unrealistic price dynamics and invalidate
accounting signals.

Acceptable first experiments are limited to:

- feature-channel dropout with very small probability;
- per-epoch symbol masking;
- mild input-noise sensitivity tests; and
- multiple policy actions for the same real market path.

Any augmentation must have an ablation that demonstrates it is not solely
improving in-sample fit.

## Checkpoint selection and overfitting control

Continue using the chronological calibration slice for automatic selection.
Rank checkpoints by:

1. Sharpe ratio;
2. portfolio return;
3. lower BCE;
4. selection coverage; and
5. lower all-cash frequency as a final tie-breaker.

The current score is appropriate for an initial implementation, but selection
coverage must remain secondary to economic and predictive quality so the model
is not rewarded merely for holding stocks.

Add these explicit stopping rules:

- minimum run duration: 5,000 optimizer updates;
- evaluation frequency: every 250 updates, with a full epoch report;
- `patience`: 4,000 updates without materially better calibration metrics;
- minimum improvement: configurable, initially `1e-4` for Sharpe or return
  objectives after normalized scaling;
- stop on finite-gradient, NaN, or unbounded resource conditions;
- require both economic and BCE stability before stopping; and
- permit `--force-continue` for research sweeps.

Also monitor:

- strict-training BCE versus calibration BCE;
- strict-training return versus calibration return;
- probability mean, standard deviation, and quantiles;
- calibration all-cash rate;
- policy-gradient-active fraction;
- action entropy;
- gradient norm; and
- parameter drift from the selected checkpoint.

A widening train/calibration gap is overfitting. Stop the affected seed and
retain its selected checkpoint even if later training loss improves.

## Long-run process management

### Budgets and resumability

Replace “run until epoch 100” with explicit alternative budgets:

- `max_updates`;
- `max_epochs`;
- `max_wall_seconds`; or
- `unlimited`, subject to stop/patience rules.

The first satisfied hard budget stops the run. Resume must restore:

- model, optimizer, baseline, and normalizer;
- action and global RNG states;
- current epoch/update counters;
- exploration schedule position;
- selected-checkpoint identity and metrics;
- training/calibration progress; and
- per-seed withheld/masking state.

### Checkpoint retention

Saving every epoch for days or weeks is too expensive. Retain:

- latest checkpoint for resume;
- selected checkpoint for evaluation;
- best checkpoint per objective;
- one periodic snapshot per configured interval; and
- a small emergency recovery snapshot.

Delete only checkpoints already marked as superseded, and record all deletion
decisions in `events.jsonl`. Never let retention cleanup remove a selected
checkpoint.

### Crash and resource handling

Add:

- heartbeat events at a configurable interval;
- disk-space checks before checkpoint writes;
- bounded event-log writes;
- atomic latest-checkpoint promotion;
- stale-lock recovery as currently defined;
- clean SIGINT/SIGTERM checkpointing;
- checkpoint integrity verification after load; and
- a status summary command that reports selected epoch, last update, elapsed
  time, learning metrics, and stopping reason.

## Configuration additions

Proposed additions under `[training]`:

```toml
max_updates = 200000
max_wall_seconds = 604800
actions_per_decision = 1
action_temperature_start = 2.0
action_temperature_end = 1.0
temperature_warmup_updates = 10000
entropy_loss_weight = 0.001
episode_shuffle = true
per_epoch_symbol_mask_fraction = 0.0
calibration_every_updates = 250
early_stopping_patience_updates = 4000
minimum_calibration_improvement = 0.0001
exploration_burst_every_updates = 5000
exploration_burst_length_updates = 250
exploration_burst_temperature = 1.5
checkpoint_every_updates = 250
retained_periodic_checkpoints = 8
```

`0` disables an optional schedule feature. Config loading must reject invalid
combinations, negative durations, temperatures outside a safe positive range,
and retention settings that could delete resume state.

## Implementation phases

### Phase 1: measured long-run baseline

- Add update/wall-time counters and resource-aware resume.
- Add deterministic episode shuffling.
- Add temperature and entropy reporting.
- Retain the current deterministic calibration selection.
- Run CPU fixture and one real short run for parity.

### Phase 2: controlled exploration

- Implement tempered Plackett-Luce sampling.
- Implement an entropy bonus.
- Add a test proving inference behavior is unchanged.
- Add update and checkpoint schedule tests.
- Compare against temperature `1.0` and entropy `0.0`.

### Phase 3: finite-data utilization

- Add configurable actions per decision.
- Add seed-specific random symbol withholding.
- Add optional training-only per-epoch masks.
- Add train/calibration generalization-gap metrics.
- Keep old-policy replay out of scope.

### Phase 4: stopping and retention

- Add calibration patience and hard budgets.
- Add selected/latest/periodic checkpoint retention.
- Add graceful signal handling and disk-space checks.
- Test crash recovery from a retained latest checkpoint.

### Phase 5: rolling-origin campaign

- Add multiple walk-forward folds.
- Keep the final locked holdout untouched.
- Report fold medians/IQM and seed dispersion.
- Produce an economic result as `inconclusive`,
  `human_review_required`, or an otherwise documented outcome; no profitability
  claim is implied by successful training.

## Acceptance criteria

1. Production inference remains deterministic and uses the configured strict
   selection threshold.
2. Re-running the same seed and configuration reproduces action samples,
   exploration schedule, and selected epoch on the deterministic CPU fixture.
3. A process can pause/resume without changing the next stochastic action.
4. Repeated epochs are clearly distinguished from unique market decisions.
5. A run can continue beyond the initial epoch count under an explicit update or
   wall-time budget.
6. Early stopping retains the calibration-selected checkpoint, not the latest
   overfit checkpoint.
7. Checkpoint growth is bounded for a week-long run.
8. No implementation reopens the locked holdout automatically.
9. `pytest -q` and changed-file compilation pass.

## Non-goals

- Claiming that a long training run guarantees better investing performance.
- Reusing off-policy trajectories in REINFORCE as if they were valid fresh
  samples.
- Tuning directly to the locked holdout.
- Assuming the current symbol list reconstructs point-in-time S&P 500
  membership.
- Treating model training output as financial advice.
