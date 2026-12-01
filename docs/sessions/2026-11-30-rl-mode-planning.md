# Session Summary: RL-mode planning and implementation

- Date: 2026-11-30
- Branch: `experiment/rl-mode`
- Scope: plan and implement the initial monthly reinforcement-learning stock-selection system.

## Work completed

- Verified the local S&P 500 HDF5 and symbol-list paths exist outside the repository.
- Created `experiment/rl-mode`.
- Reviewed reinforcement-learning portfolio-management, reproducibility, calibration, offline-evaluation, and backtest-overfitting references.
- Reviewed mature reference repositories including FinRL, PGPortfolio, TF-Agents, Stable-Baselines3, Gymnasium, and Zipline Reloaded.
- Recorded the proposed architecture, split strategy, decision timeline, reward, constraints, baselines, and phased implementation in the RL plan.
- Implemented the `pytaaadl_rl` package, strict TOML configuration, `uv` environment, CLI, manifests, checkpoints, reports, and external artifact handling.
- Added the read-only HDF5/symbol audit and verified the local data shape as 6,776 dates by 697 symbols under `SP500_Symbols`.
- Implemented whole-share, cash-aware accounting; deterministic selection; repeated-price month exclusion; purged pseudo-price segments; and omitted-year protection.
- Implemented return-based features, training-only feature normalization, PyTorch temporal CNN, REINFORCE, Plackett-Luce exploration, multi-seed training, and action-dependent account rewards.
- Added selectable `causal` and `same` temporal convolution modes, defaulting to causal left-only padding.
- Added deterministic baselines, development-only fitting, locked-holdout safeguards, evaluation, recommendation, and forward-testing documentation.
- Replaced the legacy README with branch-specific setup, training, evaluation, model-portfolio, limitations, and troubleshooting guidance.
- Added `.gitignore` rules for Python bytecode, HDF/HDF5 data, virtual environments, caches, and logs; retained `logs/` with `.gitkeep`.
- Completed independent review iterations and fixed all identified implementation blockers before merge.

## Key planning decisions

- Keep the RL implementation separate from the numbered legacy scripts during experimentation.
- Do not commit the external HDF5, checkpoints, generated plots, or large run artifacts.
- Use the first trading-day close as the monthly information boundary.
- Use the next available close as the initial fill because the audited input currently appears to provide adjusted closes only.
- Train on a fixed historical path with repeated independent trials, not literal AlphaGo-style self-play.
- Always exclude the latest two complete years as a locked final holdout.
- Exclude an additional randomly selected development year and a random set of stocks from each training run.
- Optimize net log account return after costs while reporting terminal account value and risk metrics.
- Require deterministic baselines, leakage canaries, multiple seeds, and recorded trial counts.
- Use scale-independent return features rather than raw share-price levels, with training-fold-only z-score normalization.
- Permit either causal or symmetric convolution padding through `training.convolution_mode`; causal is the default.
- Keep cash as an explicit portfolio state and permit zero through `K` selected stocks.
- For development runs, exclude repeated-price stocks from the relevant month and never splice prices across omitted years.

## Known gaps

- Point-in-time S&P 500 membership and explicit delisting history are not established.
- Transaction costs and fills remain research assumptions and are not brokerage-grade execution models.
- Economic profitability, robustness, and suitability for real-money trading have not been established.
- Full multi-run searches and the locked two-year holdout evaluation have not been performed.

## Verification

- `uv lock --check` passes.
- `uv run pytest -q` passes with 54 tests.
- `uv run pytaaadl-rl --help` passes.
- A one-epoch real-data training/evaluation smoke completed with manifests and checkpoints outside the repository.
- The plan and implementation-review agents reported no remaining direct implementation blockers.

## Recommended next session

1. Run longer multi-configuration training experiments using the documented `uv` CLI.
2. Compare reinforcement-learning candidates against all baseline strategies and cost assumptions.
3. Add point-in-time index membership and delisting data if available.
4. Review seed robustness, calibration, and regime performance before approving the locked holdout.
5. Perform model-portfolio forward testing only with frozen run artifacts and explicit paper-trading records.
