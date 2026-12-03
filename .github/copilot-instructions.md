# Copilot Instructions

## Project overview

PyTAAADL is an educational research project for tactical asset allocation. The
active branch uses a PyTorch reinforcement-learning pipeline to train, select,
backtest, and evaluate stock portfolios. It is experimental and is not
financial advice.

The pre-RL deep-learning implementation is archived under `purgatory/` for
historical reference. The active `pytaaadl_rl/` package, its CLI, and tests do
not import or depend on that archive.

## Repository structure

- `pytaaadl_rl/`: active RL model, data, training, evaluation, and CLI code.
- `tests/`: focused RL synthetic, regression, and integration tests.
- `rl-experiment.toml`: primary RL experiment configuration.
- `pyproject.toml` and `uv.lock`: active dependencies and lock file.
- `docs/plans/` and `docs/sessions/`: RL design and implementation history.
- `purgatory/`: archived pre-RL scripts, helpers, dependencies, and sample data.

## Working conventions

- Run scripts from the repository root.
- Reuse helpers in `pytaaadl_rl/` before duplicating data-loading, modeling,
  portfolio-accounting, or evaluation logic.
- Keep active public function signatures compatible unless a requested change
  intentionally migrates them.
- Make small, focused changes and avoid unrelated modernization or broad formatting.
- Do not commit generated HDF5 files, plots, downloaded quote data, trained-model artifacts, credentials, or local parameter overrides unless the user explicitly requests them.
- Preserve the educational and non-advisory framing when changing documentation or user-facing output. Do not present predictions, backtests, or recommendations as guaranteed investment results.

## Runtime and dependencies

- The active project targets Python 3.11 and 3.12 with dependencies declared in
  `pyproject.toml` and locked in `uv.lock`.
- Confirm the selected environment and installed versions before changing
  compatibility-sensitive PyTorch, pandas, or data-store code.
- Heavy RL training may be slow, use substantial memory, and overwrite external
  run artifacts. Inspect configuration before executing it.

## Validation

Use the narrowest safe validation for the changed code:

1. Compile changed Python files with `python -m py_compile <file>`.
2. Run a focused function-level or existing test when available.
3. Run a full pipeline stage only when it is necessary and configuration/data prerequisites are available.
4. Do not run full model-training commands just to validate an isolated change;
   they can be slow and overwrite external artifacts.

When validating numerical or modeling changes, compare against representative input/output shapes, dates, symbols, or prior results. Avoid weakening tests solely to make legacy output pass.

## Change review

Before completing a change:

- Inspect `git diff` for unrelated generated files.
- Confirm relative paths still work from the repository root.
- Check that no API keys, credentials, private paths, HDF5 stores, or large generated artifacts were added.
- Report any skipped validation and the prerequisite it requires.
