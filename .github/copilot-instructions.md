# Copilot Instructions

## Project overview

PyTAAADL is a Python project that trains deep-learning models for tactical asset allocation, selects ensemble models, backtests them, and generates stock recommendations. It is educational and experimental, not financial advice.

The repository is a script-oriented pipeline rather than an installable package. Most workflows assume commands are run from the repository root because scripts use relative paths and current-working-directory changes.

## Repository structure

- `PyTAAADL__0_train_many_DL_models.py`: trains candidate TensorFlow/Keras models.
- `PyTAAADL__1_choose_best_performing_trained_models.py`: chooses models for the ensemble.
- `PyTAAADL__2_create_dynamic_persistence_inputs.py`: creates ensemble and persistence inputs.
- `PyTAAADL__3_evaluate_dynamic_persistence_inputs.py`: evaluates persistence parameters.
- `PyTAAADL__4_choose_stocks_using_best_dynamic_ensemble_model_with_persistence.py`: selects stocks using a persisted ensemble.
- `PyTAAADL__5_suggest_stocks_and_investing_percentages.py`: produces final recommendations.
- `PyTAAADL_update_quotes_now.py`: updates market quote data.
- `re-generateHDF5.py`: rebuilds the initial HDF5 market-data store.
- `functions/`: shared data, model, statistics, and technical-analysis helpers.
- `PyTAAADL.params`: runtime configuration and path/parameter values.
- `pngs/`: generated plots and model artifacts.
- `symbols/`: symbol-list inputs.

## Working conventions

- Preserve the numbered pipeline order unless a requested change explicitly targets another workflow.
- Run scripts from the repository root.
- Reuse helpers in `functions/` before duplicating data-loading, indicator, model-building, or statistics logic.
- Keep existing script behavior and public function signatures compatible unless a change intentionally migrates them.
- Make small, focused changes. Many scripts are stateful and legacy, so avoid unrelated modernization or broad formatting.
- Do not commit generated HDF5 files, plots, downloaded quote data, trained-model artifacts, credentials, or local parameter overrides unless the user explicitly requests them.
- Preserve the educational and non-advisory framing when changing documentation or user-facing output. Do not present predictions, backtests, or recommendations as guaranteed investment results.

## Runtime and dependencies

- The codebase is legacy Python and includes old pinned dependencies in `requirements.txt`, including `pandas=0.20.3` and Keras/TensorFlow APIs that may not match current releases.
- Do not blindly upgrade or rewrite dependency/API usage. Confirm the active Python environment and installed versions before changing compatibility-sensitive code.
- Prefer extending the existing TensorFlow/Keras patterns. If modernizing an API, preserve support for the repository's existing workflow where practical and document any intentional compatibility floor change.
- Heavy training scripts may be slow, use substantial memory, access market-data services, and overwrite generated artifacts. Inspect their configuration before executing them.

## Validation

Use the narrowest safe validation for the changed code:

1. Compile changed Python files with `python -m py_compile <file>`.
2. Run a focused function-level or existing test when available.
3. Run a full pipeline stage only when it is necessary and configuration/data prerequisites are available.
4. Do not run `re-generateHDF5.py`, quote-update scripts, or model-training scripts just to validate an isolated change; they have external-data and side-effect risks.

When validating numerical or modeling changes, compare against representative input/output shapes, dates, symbols, or prior results. Avoid weakening tests solely to make legacy output pass.

## Change review

Before completing a change:

- Inspect `git diff` for unrelated generated files.
- Confirm relative paths still work from the repository root.
- Check that no API keys, credentials, private paths, HDF5 stores, or large generated artifacts were added.
- Report any skipped validation and the prerequisite it requires.
