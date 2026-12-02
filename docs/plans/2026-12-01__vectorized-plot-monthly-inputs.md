# Vectorized monthly inputs for post-training backtest plots

## Scope

Implement only in the exploratory full-history report generated after each
seed completes its configured epochs (currently 100). Keep training,
calibration scoring, ordinary evaluation, recommendations, eligibility,
raw prices, checkpoint selection, costs, and portfolio accounting unchanged.
Do not add CPU workers or change model architecture in this first phase.

## Implementation sequence

1. Implement a private NumPy monthly feature builder in `full_history.py`.
   Preserve the `(stocks, lookback_sessions, 9)` float64 tensor, stock order,
   required 252-session warmup, exact session-index returns, moving-average
   windows, and 21-return population standard deviation.
   Use `sliding_window_view` and reductions, not Python stock/session loops.
2. Compare against `features.build_monthly_decision` before integrating:
   normal, constant, rescaled, boundary, reordered/subset stocks, missing
   histories, empty candidates, and several lookback lengths. Require
   `rtol=1e-12, atol=1e-12`; do not weaken tolerances to accept drift.
3. Introduce per-seed shared report preparation: eligibility, repaired
   valuation prices, calendar, and a compact daily feature cache. Cache
   feature rows by original date/symbol, not entire overlapping monthly
   tensors. For the current 6,776 by 697 panel, nine float64 channels require
   about 324 MiB, rather than roughly 3 GiB of monthly tensors.
   Populate the cache only from validated eligible monthly histories;
   missing/raw-ineligible stocks must never become eligible through caching.
   Reuse it when loading the second checkpoint, then release after the seed.
4. Keep two separate chronological model/portfolio simulations. Share only
   model-independent inputs, never model weights, portfolio context, holdings,
   turnover, or inferred probabilities. Preserve existing plot/JSON/stdout
   outputs and the BH equality check.
5. Use fixed saved best-calibration and best-development checkpoints and
   identical read-only input data to compare old versus new reporting.
   Include both model simulations and final combined plot in elapsed time.
   Compare all three complete value histories, selections, final values, and
   BH/beat_BH metrics, not just a feature benchmark.

## Validation and benchmark

Run focused full-history, operations, and feature-boundary regression tests,
compile changed files, inspect the diff, and verify the HDF hash is unchanged.
Use temporary report directories, never overwrite live training artifacts.
Record device, panel shape, checkpoints, timing boundary and interference
limitations. A concurrent training process may affect wall-clock timings.
Do not run training to benchmark this report optimization.

The preliminary synthetic one-month experiment (600 stocks, 252 sessions,
nine channels) measured 1.715 seconds scalar versus 0.020 seconds vectorized,
with identical output. This is not an end-to-end speedup guarantee.

## Results

Implemented the private vectorized builder and shared per-seed plot inputs.
The scalar builder in `features.py` and non-plot workflows remain unchanged.

- Scalar/vectorized equivalence and cache tests: 14 passed, including the
  required `rtol=1e-12, atol=1e-12` comparisons and future-data isolation.
- Focused regression suite: 101 passed with
  `uv run --frozen pytest -q tests/test_full_history.py tests/test_operations.py tests/test_segments_features.py tests/test_market_panel.py tests/test_environment.py --tb=short`.
- Changed Python files compile; `git diff --check` passes.

### Real-data end-to-end comparison

Both runs used saved seed-0 checkpoints from run `a3795f5f54fc8c67`:
best calibration epoch 39 and best development epoch 69. The same MPS
device, 6,776-session by 697-symbol panel, configuration, and verified
checkpoint hashes were used. Timing includes input preparation, both
chronological portfolio simulations, individual reports, and the combined
plot; it excludes HDF loading and initial trainer construction.

| Curve | Before final value | After final value | Difference |
| --- | ---: | ---: | ---: |
| Best calibration (epoch 39) | 76,096,026.01150943 | 76,096,026.01150943 | 0 |
| Best development (epoch 69) | 444,286,708.2252753 | 444,286,708.2252753 | 0 |
| BH | 3,240,255.9288059417 | 3,240,255.9288059417 | 0 |

| Measurement | Before | After |
| --- | ---: | ---: |
| Elapsed time | 1,048.299 seconds (17m 28.3s) | 29.661 seconds |

Measured speedup: **35.34x**, or **97.17% less elapsed time**. All 6,273
daily values in each of the three curves were exactly equal (maximum
absolute difference zero), exceeding the required
`rtol=1e-12, atol=1e-8` tolerance. Both selected-stock histories and
beat_BH percentages matched exactly.

The HDF SHA-256 was unchanged within and between runs:
`15eb0831e9e1e4930176a161e23884ba8e781b24ac0d3795738c1f6595043439`.
All report outputs were written to temporary directories and removed;
live run artifacts and stock-price stores were not modified.

These are single-run wall-clock measurements, not a controlled repeated
benchmark. Concurrent training may affect the timing ratio.
