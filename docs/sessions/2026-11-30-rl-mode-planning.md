# Session Summary: RL-mode planning

- Date: 2026-11-30
- Branch: `experiment/rl-mode`
- Scope: establish the experiment branch, documentation layout, and an implementation plan for monthly reinforcement-learning stock selection.

## Work completed

- Verified the local S&P 500 HDF5 and symbol-list paths exist outside the repository.
- Created `experiment/rl-mode`.
- Reviewed reinforcement-learning portfolio-management, reproducibility, calibration, offline-evaluation, and backtest-overfitting references.
- Reviewed mature reference repositories including FinRL, PGPortfolio, TF-Agents, Stable-Baselines3, Gymnasium, and Zipline Reloaded.
- Recorded the proposed architecture, split strategy, decision timeline, reward, constraints, baselines, and phased implementation in the RL plan.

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

## Known gaps

- The local data file was not opened successfully with the editor-selected Python interpreter because `h5py` is not installed there. Existing repository code identifies the HDF5 as a pandas table whose dates are rows and symbols are columns.
- Point-in-time S&P 500 membership and explicit delisting history are not established.
- Transaction costs, a production data/artifact location, and the RL framework are not yet selected.

## Recommended next session

Implement Phase 0 from the plan:

1. choose or verify a Python environment containing the legacy-compatible HDF5 stack;
2. add a read-only data-audit module and command;
3. generate a schema/date/missingness report without copying the HDF5 into the repository;
4. add tests for as-of dates, purged years, withheld stocks, and future-data canaries; and
5. select the first RL/backtesting framework only after the data and environment contracts pass.
