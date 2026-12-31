"""Retrospective, pre-holdout dual-score exposure feasibility runner."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import io
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .artifacts import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json,
    environment_metadata,
    file_sha256,
    git_identity,
    load_manifest,
    local_timestamp,
    source_tree_hash,
)
from .baselines import eligible_universe_equal_weight
from .config import ExperimentConfig, config_from_dict
from .data import MarketDataError, MarketPanel, load_market_panel
from .environment import PortfolioState, mark_to_market, rebalance
from .evaluation import _predict_selection
from .exposure import (
    EXPOSURE_FEATURE_NAMES,
    OrdinalExposureController,
    aggregate_dual_scores,
    apply_ordinal_cut_points,
    comparison_ratio,
    fit_ordinal_targets,
    rolling_year_end_metrics,
    selection_for_held_slots,
)
from .experiments import (
    _load_checkpoint,
    _split_masks,
    load_trainer_checkpoint,
    resolve_year_split,
    split_feature_masks,
)
from .features import (
    contiguous_history_eligible,
    eligibility_at_decision,
    monthly_decision_indexes,
)
from .full_history import (
    _FullHistoryInputs,
    _FullHistoryPrices,
    _price_calendar,
    _report_price_matrix,
    _risk_metrics,
    split_overlay_masks,
    _vectorized_monthly_decision,
    report_full_history,
)
from .selection import Selection
from .splits import PseudoPricePanel

LONG_SEED = 85
LONG_EPOCH = 72
INVERSE_SEED = 81
INVERSE_EPOCH = 91
FIRST_CONTROLLER_YEAR = 2002
LAST_DEVELOPMENT_YEAR = 2023
ROLLING_WINDOW_SESSIONS = 3 * 252
CONSTANT_HELD_SLOTS = (0, 3, 6, 8, 11)
STRESS_PERIODS = {
    "2007_2008": (date(2007, 1, 1), date(2008, 12, 31)),
    "2009_recovery": (date(2009, 1, 1), date(2009, 12, 31)),
    "2010_recovery": (date(2010, 1, 1), date(2010, 12, 31)),
    "2015": (date(2015, 1, 1), date(2015, 12, 31)),
    "2020": (date(2020, 1, 1), date(2020, 12, 31)),
    "2021_2022": (date(2021, 1, 1), date(2022, 12, 31)),
}
@dataclass(frozen=True, slots=True)
class ExposureSplit:
    fit_start_year: int
    fit_end_year: int
    validation_start_year: int
    validation_end_year: int

    @property
    def split_id(self) -> str:
        return (
            f"fit-{self.fit_start_year}-{self.fit_end_year}"
            f"_eval-{self.validation_start_year}-{self.validation_end_year}"
        )


EXPOSURE_SPLITS = (
    ExposureSplit(2002, 2006, 2007, 2009),
    ExposureSplit(2002, 2008, 2009, 2012),
    ExposureSplit(2002, 2010, 2011, 2015),
    ExposureSplit(2002, 2014, 2015, 2020),
    ExposureSplit(2002, 2018, 2019, 2023),
)


@dataclass(frozen=True, slots=True)
class DualScoreSnapshot:
    decision_date: date
    fill_date: date
    eligible_symbols: tuple[str, ...]
    long_logits: Mapping[str, float]
    inverse_logits: Mapping[str, float]
    long_selection: Selection
    inverse_selection: Selection
    features: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class PortfolioPath:
    dates: tuple[date, ...]
    values: np.ndarray
    decisions: tuple[dict[str, Any], ...]
    execution_failures: int
    price_fallbacks: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class ExposureCheckpoint:
    run_id: str
    seed: int
    epoch: int


def read_checkpoint_catalog(path: str | Path) -> tuple[ExposureCheckpoint, ...]:
    """Read selected run/seed/epoch rows from a three-column CSV catalog."""
    catalog_path = Path(path).expanduser()
    with catalog_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or set(reader.fieldnames) != {
            "run_id", "seed", "epoch"
        }:
            raise MarketDataError(
                f"checkpoint catalog must have run_id,seed,epoch columns: {catalog_path}"
            )
        checkpoints: list[ExposureCheckpoint] = []
        seen: set[tuple[str, int, int]] = set()
        for line_number, row in enumerate(reader, start=2):
            try:
                run_id = str(row["run_id"]).strip()
                seed = int(str(row["seed"]).strip())
                epoch = int(str(row["epoch"]).strip())
            except (TypeError, ValueError) as exc:
                raise MarketDataError(
                    f"invalid checkpoint catalog row {line_number}: {catalog_path}"
                ) from exc
            if (
                len(run_id) != 16
                or any(character not in "0123456789abcdef" for character in run_id)
                or Path(run_id).name != run_id
                or seed < 0
                or epoch < 1
            ):
                raise MarketDataError(
                    f"invalid checkpoint catalog row {line_number}: {catalog_path}"
                )
            key = (run_id, seed, epoch)
            if key in seen:
                raise MarketDataError(
                    f"duplicate checkpoint catalog row {line_number}: {catalog_path}"
                )
            seen.add(key)
            checkpoints.append(ExposureCheckpoint(*key))
    if not checkpoints:
        raise MarketDataError(f"checkpoint catalog is empty: {catalog_path}")
    return tuple(checkpoints)


def _truncate_panel(panel: MarketPanel, end_year: int) -> MarketPanel:
    stop = next(
        (
            index for index, value in enumerate(panel.dates)
            if value.year > end_year
        ),
        len(panel.dates),
    )
    if stop == 0:
        raise MarketDataError(f"panel has no observations through {end_year}")
    dates = panel.dates[:stop]
    prices = np.ascontiguousarray(panel.adjusted_close[:stop])
    digest = sha256()
    for value in dates:
        digest.update(value.isoformat().encode("ascii"))
        digest.update(b"\0")
    digest.update(prices.tobytes())
    return MarketPanel(
        dates=dates,
        symbols=panel.symbols,
        adjusted_close=prices,
        source_path=panel.source_path,
        data_hash=digest.hexdigest(),
        hdf5_key=panel.hdf5_key,
        configured_symbols=panel.configured_symbols,
    )


def _load_frozen_model(
    run_dir: Path,
    expected_run_id: str,
    seed: int,
    epoch: int,
) -> tuple[ExperimentConfig, Any, dict[str, Any], str]:
    manifest = load_manifest(run_dir)
    if manifest.run_id != expected_run_id:
        raise MarketDataError(
            f"expected frozen run {expected_run_id}, found {manifest.run_id}"
        )
    trainer, payload = load_trainer_checkpoint(
        run_dir, manifest, seed=seed, epoch=epoch
    )
    checkpoint_records = [
        item for item in manifest.checkpoints
        if int(item.get("seed", -1)) == seed
        and int(item.get("epoch", -1)) == epoch
    ]
    if len(checkpoint_records) != 1:
        raise MarketDataError(
            f"run {expected_run_id} does not have one exact checkpoint "
            f"for seed {seed}, epoch {epoch}"
        )
    checkpoint_path = run_dir / str(checkpoint_records[0]["path"])
    checkpoint_hash = file_sha256(checkpoint_path)
    if checkpoint_hash != checkpoint_records[0]["sha256"]:
        raise MarketDataError(f"checkpoint hash mismatch for {checkpoint_path}")
    config = config_from_dict(manifest.resolved_config)
    return config, trainer, payload, checkpoint_hash


def _validate_model_pair(
    long_config: ExperimentConfig,
    inverse_config: ExperimentConfig,
) -> None:
    if long_config.strategy.price_mode != "raw":
        raise MarketDataError("the frozen long checkpoint must use raw prices")
    if inverse_config.strategy.price_mode != "inverse_daily_returns":
        raise MarketDataError("the frozen inverse checkpoint must use reciprocal returns")
    for name in ("hdf5_path", "symbols_path", "hdf5_key"):
        if getattr(long_config.data, name) != getattr(inverse_config.data, name):
            raise MarketDataError(f"frozen model data settings differ: {name}")
    for name in (
        "horizon_sessions",
        "number_stocks",
        "maximum_repeated_sessions_per_month",
        "repeat_return_atol",
    ):
        if getattr(long_config.strategy, name) != getattr(inverse_config.strategy, name):
            raise MarketDataError(f"frozen model strategy settings differ: {name}")
    if long_config.strategy.number_stocks != 11:
        raise MarketDataError("the approved exposure mapping requires 11 stock slots")
    if (
        long_config.costs.commission_bps != inverse_config.costs.commission_bps
        or long_config.costs.slippage_bps != inverse_config.costs.slippage_bps
        or long_config.costs.impact_bps != inverse_config.costs.impact_bps
    ):
        raise MarketDataError("frozen model transaction-cost settings differ")


def _catalog_checkpoint_details(
    artifact_root: Path,
    checkpoint: ExposureCheckpoint,
    *,
    require_cached_report: bool,
) -> tuple[Any, ExperimentConfig, Path]:
    if (
        len(checkpoint.run_id) != 16
        or any(
            character not in "0123456789abcdef"
            for character in checkpoint.run_id
        )
        or checkpoint.seed < 0
        or checkpoint.epoch < 1
    ):
        raise MarketDataError(f"invalid checkpoint catalog entry: {checkpoint}")
    run_dir = artifact_root / checkpoint.run_id
    manifest = load_manifest(run_dir)
    if manifest.run_id != checkpoint.run_id:
        raise MarketDataError(
            f"checkpoint catalog run {checkpoint.run_id} points to "
            f"manifest {manifest.run_id}"
        )
    records = [
        item for item in manifest.checkpoints
        if int(item.get("seed", -1)) == checkpoint.seed
        and int(item.get("epoch", -1)) == checkpoint.epoch
    ]
    if len(records) != 1:
        raise MarketDataError(
            f"run {checkpoint.run_id} does not have one exact checkpoint "
            f"for seed {checkpoint.seed}, epoch {checkpoint.epoch}"
        )
    checkpoint_path = run_dir / str(records[0]["path"])
    if (
        checkpoint_path.suffix != ".pt"
        or not checkpoint_path.is_file()
        or file_sha256(checkpoint_path) != records[0]["sha256"]
    ):
        raise MarketDataError(f"checkpoint missing or hash mismatch: {checkpoint_path}")
    if require_cached_report:
        report_path = run_dir / (
            f"full-history-seed-{checkpoint.seed}-epoch-{checkpoint.epoch:05d}.json"
        )
        if not report_path.is_file():
            raise MarketDataError(
                f"missing cached main full-history report: {report_path}"
            )
        cached_report = json.loads(report_path.read_text(encoding="utf-8"))
        if (
            cached_report.get("status") != "completed"
            or cached_report.get("seed") != checkpoint.seed
            or cached_report.get("selected_epoch") != checkpoint.epoch
        ):
            raise MarketDataError(
                f"cached main full-history report does not match checkpoint: "
                f"{report_path}"
            )
    return manifest, config_from_dict(manifest.resolved_config), checkpoint_path


def _price_engine(
    panel: MarketPanel,
    config: ExperimentConfig,
    decisions: tuple[tuple[int, int], ...],
    portfolio: str,
    mark_prices: np.ndarray | None = None,
) -> _FullHistoryPrices:
    if mark_prices is not None and mark_prices.shape != panel.shape:
        raise MarketDataError("mark-price matrix does not match the market panel")
    calendar = _price_calendar(panel, decisions)
    inputs = _FullHistoryInputs(
        panel=panel,
        lookback=config.strategy.lookback_sessions,
        tolerance=config.strategy.repeat_return_atol,
        maximum_repeated_sessions=config.strategy.maximum_repeated_sessions_per_month,
        preprocessing_enabled=config.data.preprocess_backtest_prices,
        eligible_by_fill={},
        prices=panel.adjusted_close if mark_prices is None else mark_prices,
        preprocessing={
            "enabled": config.data.preprocess_backtest_prices,
            "retrospective_marks": config.data.preprocess_backtest_prices,
        },
        calendar=calendar,
        features=np.empty((0, 0, len(EXPOSURE_FEATURE_NAMES))),
    )
    engine = _FullHistoryPrices(panel, inputs)
    engine.pending[portfolio] = set()
    engine.holding_starts[portfolio] = {}
    return engine


def _model_selections(
    panel: MarketPanel,
    long_config: ExperimentConfig,
    inverse_config: ExperimentConfig,
    long_trainer: Any,
    inverse_trainer: Any,
    inverse_prices: np.ndarray,
    decision_index: int,
    eligible: tuple[str, ...],
    reference_state: PortfolioState,
    prior_turnover: float,
) -> tuple[Selection, Selection]:
    long_decision = _vectorized_monthly_decision(
        panel,
        decision_index,
        long_config.strategy.lookback_sessions,
        eligible,
    )
    inverse_decision = _vectorized_monthly_decision(
        panel,
        decision_index,
        inverse_config.strategy.lookback_sessions,
        eligible,
        feature_prices=inverse_prices,
    )
    long_selection = _predict_selection(
        long_trainer,
        panel,
        long_config,
        panel.dates[decision_index],
        panel.dates[decision_index + 1],
        eligible,
        portfolio_state=reference_state,
        prior_turnover=prior_turnover,
        prepared_decision=long_decision,
        universe_size=len(panel.universe_symbols),
    )
    inverse_selection = _predict_selection(
        inverse_trainer,
        panel,
        inverse_config,
        panel.dates[decision_index],
        panel.dates[decision_index + 1],
        eligible,
        portfolio_state=reference_state,
        prior_turnover=prior_turnover,
        prepared_decision=inverse_decision,
        universe_size=len(panel.universe_symbols),
    )
    if (
        long_selection.eligible_logits is None
        or inverse_selection.eligible_logits is None
    ):
        raise MarketDataError("frozen model inference did not return raw logits")
    return long_selection, inverse_selection


def _score_history(
    panel: MarketPanel,
    long_config: ExperimentConfig,
    inverse_config: ExperimentConfig,
    long_trainer: Any,
    inverse_trainer: Any,
    *,
    last_decision_year: int = LAST_DEVELOPMENT_YEAR,
    mark_prices: np.ndarray | None = None,
) -> tuple[
    tuple[DualScoreSnapshot, ...],
    dict[date, dict[str, float | str]],
    dict[int, float],
    int,
    tuple[dict[str, Any], ...],
]:
    permitted = np.ones(len(panel.dates), dtype=bool)
    decisions = tuple(
        (decision, fill)
        for decision, fill in monthly_decision_indexes(panel, permitted)
        if FIRST_CONTROLLER_YEAR <= panel.dates[decision].year <= last_decision_year
        and contiguous_history_eligible(
            panel,
            decision,
            long_config.strategy.lookback_sessions,
            permitted_sessions=permitted,
        )
    )
    inverse = PseudoPricePanel.from_inverse_returns(panel, permitted)
    price_engine = _price_engine(
        panel, long_config, decisions, "reference_long", mark_prices
    )
    state = PortfolioState(
        long_config.costs.initial_account_value,
        {},
        long_config.costs.initial_account_value,
    )
    prior_turnover = 0.0
    snapshots: list[DualScoreSnapshot] = []
    outcomes: dict[date, dict[str, float | str]] = {}
    daily_values: dict[int, float] = {}
    execution_failures = 0
    fallback_events: list[dict[str, Any]] = []
    last_index: int | None = None
    prior_fill_index: int | None = None
    prior_pretrade_value: float | None = None
    prior_decision_date: date | None = None
    initial_decision_index = decisions[0][0] if decisions else None
    if initial_decision_index is None:
        raise MarketDataError("no controller score dates have complete feature history")
    daily_values[initial_decision_index] = state.account_value
    universe_size = len(panel.universe_symbols)

    for decision_index, fill_index in decisions:
        if last_index is not None:
            for index in range(last_index + 1, decision_index + 1):
                marks = price_engine.resolve(
                    index,
                    state.shares,
                    portfolio="reference_long",
                    purpose="mark",
                    allow_bridge=True,
                )
                daily_values[index] = mark_to_market(state, marks)
        eligible = eligibility_at_decision(
            panel,
            decision_index,
            long_config.strategy.lookback_sessions,
            permitted_sessions=permitted,
            maximum_repeated_sessions_per_month=(
                long_config.strategy.maximum_repeated_sessions_per_month
            ),
            repeat_return_atol=long_config.strategy.repeat_return_atol,
        )
        if not eligible:
            raise MarketDataError(
                f"no eligible symbols on {panel.dates[decision_index]}"
            )
        long_selection, inverse_selection = _model_selections(
            panel,
            long_config,
            inverse_config,
            long_trainer,
            inverse_trainer,
            inverse.prices,
            decision_index,
            eligible,
            state,
            prior_turnover,
        )
        long_logits = dict(long_selection.eligible_logits or {})
        inverse_logits = dict(inverse_selection.eligible_logits or {})
        features = aggregate_dual_scores(
            long_logits,
            inverse_logits,
            long_selection.ordered_symbols,
            inverse_selection.ordered_symbols,
            universe_size=universe_size,
        )
        snapshot = DualScoreSnapshot(
            panel.dates[decision_index],
            panel.dates[fill_index],
            eligible,
            long_logits,
            inverse_logits,
            long_selection,
            inverse_selection,
            features.values,
        )

        execution_prices = price_engine.resolve(
            fill_index,
            state.shares,
            portfolio="reference_long",
            purpose="execution",
        )
        raw_prices = dict(zip(panel.symbols, panel.adjusted_close[fill_index], strict=True))
        result = rebalance(
            state,
            long_selection,
            execution_prices,
            commission_bps=long_config.costs.commission_bps,
            slippage_bps=long_config.costs.slippage_bps,
            impact_bps=long_config.costs.impact_bps,
        )
        price_engine.record_rebalance(
            fill_index,
            state.shares,
            result.state.shares,
            raw_prices,
            portfolio="reference_long",
            fractional=False,
        )
        if result.status == "EXECUTION_DATA_UNAVAILABLE":
            execution_failures += 1

        if (
            prior_fill_index is not None
            and prior_pretrade_value is not None
            and prior_decision_date is not None
        ):
            interval = [
                prior_pretrade_value,
                *(
                    daily_values[index]
                    for index in range(prior_fill_index, fill_index)
                    if index in daily_values
                ),
                result.account_value_before,
            ]
            outcome_metrics = _risk_metrics(np.asarray(interval, dtype=np.float64))
            outcomes[prior_decision_date] = {
                "next_fill_date": panel.dates[fill_index].isoformat(),
                "next_month_return": float(outcome_metrics["profit"]),
                "mean_daily_drawdown": float(outcome_metrics["average_drawdown"]),
            }

        state = result.state
        prior_turnover = result.turnover
        marks = price_engine.resolve(
            fill_index,
            state.shares,
            portfolio="reference_long",
            purpose="mark",
            allow_bridge=False,
        )
        daily_values[fill_index] = mark_to_market(state, marks)
        prior_fill_index = fill_index
        prior_pretrade_value = result.account_value_before
        prior_decision_date = panel.dates[decision_index]
        last_index = fill_index
        snapshots.append(snapshot)

    if last_index is not None:
        for index in range(last_index + 1, len(panel.dates)):
            marks = price_engine.resolve(
                index,
                state.shares,
                portfolio="reference_long",
                purpose="mark",
                allow_bridge=True,
            )
            daily_values[index] = mark_to_market(state, marks)
    fallback_events.extend(price_engine.events.values())
    return (
        tuple(snapshots),
        outcomes,
        daily_values,
        execution_failures,
        tuple(fallback_events),
    )


def _simulate_portfolio(
    panel: MarketPanel,
    config: ExperimentConfig,
    snapshots: Sequence[DualScoreSnapshot],
    split: ExposureSplit,
    selector: Callable[[DualScoreSnapshot], tuple[Selection, int | None, np.ndarray | None]],
    portfolio_name: str,
    mark_prices: np.ndarray | None = None,
) -> PortfolioPath:
    selected_snapshots = tuple(
        item for item in snapshots
        if split.validation_start_year <= item.decision_date.year <= split.validation_end_year
    )
    if not selected_snapshots:
        raise MarketDataError(f"{split.split_id} has no evaluation snapshots")
    all_pairs = monthly_decision_indexes(panel)
    price_engine = _price_engine(
        panel, config, all_pairs, portfolio_name, mark_prices
    )
    initial = config.costs.initial_account_value
    state = PortfolioState(initial, {}, initial)
    first_decision_index = panel.dates.index(selected_snapshots[0].decision_date)
    end_index = max(
        index for index, value in enumerate(panel.dates)
        if value.year <= split.validation_end_year
    )
    dates = [panel.dates[first_decision_index]]
    values = [initial]
    daily_index = first_decision_index
    decision_rows: list[dict[str, Any]] = []
    execution_failures = 0

    for snapshot in selected_snapshots:
        fill_index = panel.dates.index(snapshot.fill_date)
        for index in range(daily_index + 1, fill_index):
            marks = price_engine.resolve(
                index,
                state.shares,
                portfolio=portfolio_name,
                purpose="mark",
                allow_bridge=True,
            )
            dates.append(panel.dates[index])
            values.append(mark_to_market(state, marks))
        selection, held_slots, probabilities = selector(snapshot)
        execution_prices = price_engine.resolve(
            fill_index,
            state.shares,
            portfolio=portfolio_name,
            purpose="execution",
        )
        raw_prices = dict(zip(panel.symbols, panel.adjusted_close[fill_index], strict=True))
        result = rebalance(
            state,
            selection,
            execution_prices,
            commission_bps=config.costs.commission_bps,
            slippage_bps=config.costs.slippage_bps,
            impact_bps=config.costs.impact_bps,
        )
        price_engine.record_rebalance(
            fill_index,
            state.shares,
            result.state.shares,
            raw_prices,
            portfolio=portfolio_name,
            fractional=False,
        )
        if result.status == "EXECUTION_DATA_UNAVAILABLE":
            execution_failures += 1
        state = result.state
        marks = price_engine.resolve(
            fill_index,
            state.shares,
            portfolio=portfolio_name,
            purpose="mark",
            allow_bridge=False,
        )
        account_value = mark_to_market(state, marks)
        stock_value = sum(
            quantity * marks[symbol] for symbol, quantity in state.shares.items()
        )
        actual_exposure = stock_value / account_value if account_value else 0.0
        dates.append(panel.dates[fill_index])
        values.append(account_value)
        decision_row: dict[str, Any] = {
            "decision_date": snapshot.decision_date.isoformat(),
            "fill_date": snapshot.fill_date.isoformat(),
            "target_slots": held_slots,
            "target_exposure": (
                held_slots / selection.number_stocks if held_slots is not None else None
            ),
            "actual_exposure": actual_exposure,
            "cash_slots": config.strategy.number_stocks - len(state.shares),
            "cash_slot_fraction": (
                (config.strategy.number_stocks - len(state.shares))
                / config.strategy.number_stocks
            ),
            "pre_trade_value": result.account_value_before,
            "post_trade_value": account_value,
            "cash": state.cash,
            "costs": result.costs,
            "turnover": result.turnover,
            "status": result.status,
            "held_symbols": json.dumps(list(state.shares), separators=(",", ":")),
            "selected_symbols": json.dumps(
                list(selection.ordered_symbols), separators=(",", ":")
            ),
            "execution_unavailable": result.status == "EXECUTION_DATA_UNAVAILABLE",
        }
        if probabilities is not None:
            decision_row["controller_probabilities"] = json.dumps(
                probabilities.tolist(), separators=(",", ":")
            )
        decision_row.update(
            dict(zip(EXPOSURE_FEATURE_NAMES, snapshot.features, strict=True))
        )
        decision_rows.append(decision_row)
        daily_index = fill_index

    for index in range(daily_index + 1, end_index + 1):
        marks = price_engine.resolve(
            index,
            state.shares,
            portfolio=portfolio_name,
            purpose="mark",
            allow_bridge=True,
        )
        dates.append(panel.dates[index])
        values.append(mark_to_market(state, marks))

    return PortfolioPath(
        tuple(dates),
        np.asarray(values, dtype=np.float64),
        tuple(decision_rows),
        execution_failures,
        tuple(price_engine.events.values()),
    )


def _metrics_for_period(
    path: PortfolioPath,
    start: date,
    end: date,
) -> dict[str, float | None] | None:
    indexes = [
        index for index, value in enumerate(path.dates)
        if start <= value <= end
    ]
    if not indexes:
        return None
    first = max(0, indexes[0] - 1)
    last = indexes[-1]
    values = path.values[first : last + 1]
    if len(values) < 2:
        return None
    metrics = _risk_metrics(values)
    drawdown = values / np.maximum.accumulate(values) - 1.0
    return {
        "return": float(metrics["profit"]),
        "sharpe": metrics["sharpe"],
        "sortino": metrics["sortino"],
        "average_drawdown": float(metrics["average_drawdown"]),
        "maximum_drawdown": float(drawdown.min()),
    }


def _drawdown_reduction(
    candidate: float | None, reference: float | None
) -> float | None:
    if candidate is None or reference is None or abs(reference) <= 1e-15:
        return None
    return (abs(reference) - abs(candidate)) / abs(reference)


def _year_end_rows(
    split: ExposureSplit,
    paths: Mapping[str, PortfolioPath],
) -> list[dict[str, Any]]:
    reports = {
        name: rolling_year_end_metrics(
            path.dates,
            path.values,
            start_date=path.dates[0],
            end_date=path.dates[-1],
            window_sessions=ROLLING_WINDOW_SESSIONS,
        )
        for name, path in paths.items()
    }
    by_name = {
        name: {int(row["end_year"]): row for row in rows}
        for name, rows in reports.items()
    }
    years = sorted(set.intersection(*(set(values) for values in by_name.values())))
    rows: list[dict[str, Any]] = []
    for year in years:
        for portfolio in reports:
            metric_row = dict(by_name[portfolio][year])
            rows.append({
                "split_id": split.split_id,
                "fit_end_year": split.fit_end_year,
                "validation_start_year": split.validation_start_year,
                "validation_end_year": split.validation_end_year,
                "portfolio": portfolio,
                **metric_row,
            })
    return rows


def _summarize_split(
    split: ExposureSplit,
    paths: Mapping[str, PortfolioPath],
    controller: OrdinalExposureController,
    class_counts: Sequence[int],
    reference_failures: int,
    inverse_rule_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rolling_rows = _year_end_rows(split, paths)
    per_portfolio = {
        name: tuple(
            row for row in rolling_rows if row["portfolio"] == name
        )
        for name in ("dynamic", "fixed_long", "bh")
    }
    summary: dict[str, Any] = {
        "split_id": split.split_id,
        "controller_type": "cumulative_logit",
        "controller_seed": 0,
        "controller_train_start_year": split.fit_start_year,
        "controller_train_end_year": split.fit_end_year,
        "controller_val_start_year": split.validation_start_year,
        "controller_val_end_year": split.validation_end_year,
        "holdout_approved": False,
        "controller_class_counts": json.dumps(list(class_counts), separators=(",", ":")),
        "reference_execution_failures": reference_failures,
        "inverse_rule_threshold": inverse_rule_threshold,
    }
    for name, path in paths.items():
        metrics = _risk_metrics(path.values)
        drawdown = path.values / np.maximum.accumulate(path.values) - 1.0
        summary.update({
            f"{name}_start_value": float(path.values[0]),
            f"{name}_final_value": float(path.values[-1]),
            f"{name}_total_return": float(metrics["profit"]),
            f"{name}_sharpe": metrics["sharpe"],
            f"{name}_sortino": metrics["sortino"],
            f"{name}_average_drawdown": float(metrics["average_drawdown"]),
            f"{name}_maximum_drawdown": float(drawdown.min()),
            f"{name}_execution_failures": path.execution_failures,
            f"{name}_price_fallbacks": len(path.price_fallbacks),
        })
    metric_pairs = (
        ("sharpe", "bh", "sharpe_vs_bh"),
        ("sharpe", "fixed_long", "sharpe_vs_fixed_long"),
        ("sortino", "bh", "sortino_vs_bh"),
        ("sortino", "fixed_long", "sortino_vs_fixed_long"),
    )
    for metric, reference, suffix in metric_pairs:
        ratio, denominator = comparison_ratio(
            per_portfolio["dynamic"],
            per_portfolio[reference],
            metric=metric,
        )
        summary[f"rolling_{suffix}_ratio"] = ratio
        summary[f"rolling_{suffix}_window_count"] = denominator

    for period, (start, end) in STRESS_PERIODS.items():
        if (
            start.year < split.validation_start_year
            or end.year > split.validation_end_year
        ):
            for portfolio in paths:
                for metric in (
                    "return", "sharpe", "sortino",
                    "average_drawdown", "maximum_drawdown",
                ):
                    summary[f"{portfolio}_{period}_{metric}"] = None
            summary[f"dynamic_{period}_average_drawdown_reduction_vs_fixed_long"] = None
            continue
        period_metrics = {
            name: _metrics_for_period(path, start, end)
            for name, path in paths.items()
        }
        for portfolio, metrics in period_metrics.items():
            for metric in (
                "return", "sharpe", "sortino",
                "average_drawdown", "maximum_drawdown",
            ):
                summary[f"{portfolio}_{period}_{metric}"] = (
                    None if metrics is None else metrics[metric]
                )
        dynamic_metrics = period_metrics["dynamic"]
        fixed_metrics = period_metrics["fixed_long"]
        summary[f"dynamic_{period}_average_drawdown_reduction_vs_fixed_long"] = (
            None if dynamic_metrics is None or fixed_metrics is None
            else _drawdown_reduction(
                dynamic_metrics["average_drawdown"],
                fixed_metrics["average_drawdown"],
            )
        )

    for level in range(controller.levels):
        summary[f"dynamic_action_{level}_count"] = sum(
            int(row.get("target_slots") == level)
            for row in paths["dynamic"].decisions
        )
    actual_exposures = [
        float(row["actual_exposure"]) for row in paths["dynamic"].decisions
    ]
    target_exposures = [
        float(row["target_exposure"])
        for row in paths["dynamic"].decisions
        if row.get("target_exposure") is not None
    ]
    summary["dynamic_mean_actual_exposure"] = (
        float(np.mean(actual_exposures)) if actual_exposures else None
    )
    summary["dynamic_mean_target_exposure"] = (
        float(np.mean(target_exposures)) if target_exposures else None
    )
    summary["dynamic_transition_count"] = sum(
        current.get("target_slots") != previous.get("target_slots")
        for previous, current in zip(
            paths["dynamic"].decisions,
            paths["dynamic"].decisions[1:],
            strict=False,
        )
    )
    summary["dynamic_mean_turnover"] = (
        float(np.mean([row["turnover"] for row in paths["dynamic"].decisions]))
        if paths["dynamic"].decisions else None
    )
    summary["dynamic_total_costs"] = float(
        sum(float(row["costs"]) for row in paths["dynamic"].decisions)
    )
    return summary, rolling_rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise MarketDataError(f"refusing to write an empty CSV: {path.name}")
    fields = list(rows[0])
    if any(set(row) != set(fields) for row in rows):
        raise MarketDataError(f"CSV rows do not share one schema: {path.name}")
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_bytes(path, output.getvalue().encode("utf-8"))


def _snapshot_rows(
    snapshots: Sequence[DualScoreSnapshot],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for snapshot in snapshots:
        long_selected = set(snapshot.long_selection.ordered_symbols)
        inverse_selected = set(snapshot.inverse_selection.ordered_symbols)
        for symbol in sorted(snapshot.eligible_symbols):
            rows.append({
                "decision_date": snapshot.decision_date.isoformat(),
                "fill_date": snapshot.fill_date.isoformat(),
                "symbol": symbol,
                "long_logit": snapshot.long_logits[symbol],
                "inverse_logit": snapshot.inverse_logits[symbol],
                "long_selected": symbol in long_selected,
                "inverse_selected": symbol in inverse_selected,
            })
    return rows


def _fit_controller(
    snapshots: Sequence[DualScoreSnapshot],
    outcomes: Mapping[date, Mapping[str, float | str]],
    split: ExposureSplit,
) -> tuple[
    OrdinalExposureController,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
]:
    fit_snapshots: list[DualScoreSnapshot] = []
    returns: list[float] = []
    drawdowns: list[float] = []
    cutoff = date(split.fit_end_year, 12, 31)
    for snapshot in snapshots:
        if not split.fit_start_year <= snapshot.decision_date.year <= split.fit_end_year:
            continue
        outcome = outcomes.get(snapshot.decision_date)
        if outcome is None or date.fromisoformat(str(outcome["next_fill_date"])) > cutoff:
            continue
        fit_snapshots.append(snapshot)
        returns.append(float(outcome["next_month_return"]))
        drawdowns.append(float(outcome["mean_daily_drawdown"]))
    if not fit_snapshots:
        raise MarketDataError(f"{split.split_id} has no complete fit outcomes")
    targets = fit_ordinal_targets(returns, drawdowns, levels=12)
    features = np.asarray([item.features for item in fit_snapshots], dtype=np.float64)
    controller = OrdinalExposureController.fit(
        features,
        targets.labels,
        levels=12,
    )
    inverse_index = EXPOSURE_FEATURE_NAMES.index(
        "inverse_beats_long_fraction"
    )
    inverse_rule_threshold = float(np.median(features[:, inverse_index]))
    return (
        controller,
        targets.labels,
        targets.cut_points,
        np.asarray(returns, dtype=np.float64),
        np.asarray(drawdowns, dtype=np.float64),
        inverse_rule_threshold,
    )


def _exploratory_dynamic_path(
    panel: MarketPanel,
    long_config: ExperimentConfig,
    inverse_config: ExperimentConfig,
    long_trainer: Any,
    inverse_trainer: Any,
    mark_prices: np.ndarray,
) -> PortfolioPath:
    snapshots, outcomes, _, _, _ = _score_history(
        panel,
        long_config,
        inverse_config,
        long_trainer,
        inverse_trainer,
        last_decision_year=panel.dates[-1].year,
        mark_prices=mark_prices,
    )
    fit_split = EXPOSURE_SPLITS[-1]
    controller, *_ = _fit_controller(snapshots, outcomes, fit_split)
    full_history_split = ExposureSplit(
        FIRST_CONTROLLER_YEAR,
        fit_split.fit_end_year,
        FIRST_CONTROLLER_YEAR,
        panel.dates[-1].year,
    )
    path = _simulate_portfolio(
        panel,
        long_config,
        snapshots,
        full_history_split,
        lambda snapshot: _controller_selector(snapshot, controller),
        "dynamic_exploratory",
        mark_prices,
    )
    if not path.dates:
        raise MarketDataError("dynamic exposure backtest produced no daily values")
    return path


def _cash_slot_history(path: PortfolioPath) -> dict[date, float]:
    fills = {
        date.fromisoformat(str(row["fill_date"])): float(row["cash_slot_fraction"])
        for row in path.decisions
    }
    cash_fraction = 1.0
    history = {}
    for value in path.dates:
        cash_fraction = fills.get(value, cash_fraction)
        history[value] = cash_fraction
    return history


def _full_history_split_overlay(
    panel: MarketPanel, config: ExperimentConfig,
) -> tuple[Sequence[date], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    split = resolve_year_split(panel, config)
    train_mask, validation_mask, _holdout_mask = _split_masks(
        panel, split=split, horizon=config.strategy.horizon_sessions,
    )
    training_feature_mask, validation_feature_mask = split_feature_masks(panel, split)
    return (
        panel.dates,
        split_overlay_masks(
            train_mask, validation_mask, training_feature_mask, validation_feature_mask,
            config.strategy.lookback_sessions,
        ),
    )


def _evaluate_controller_targets(
    snapshots: Sequence[DualScoreSnapshot],
    outcomes: Mapping[date, Mapping[str, float | str]],
    split: ExposureSplit,
    controller: OrdinalExposureController,
    fit_returns: np.ndarray,
    fit_drawdowns: np.ndarray,
    cut_points: np.ndarray,
) -> tuple[dict[date, int], dict[str, int | float | None]]:
    cutoff = date(split.validation_end_year, 12, 31)
    evaluation: list[DualScoreSnapshot] = []
    returns: list[float] = []
    drawdowns: list[float] = []
    for snapshot in snapshots:
        if not (
            split.validation_start_year
            <= snapshot.decision_date.year
            <= split.validation_end_year
        ):
            continue
        outcome = outcomes.get(snapshot.decision_date)
        if (
            outcome is None
            or date.fromisoformat(str(outcome["next_fill_date"])) > cutoff
        ):
            continue
        evaluation.append(snapshot)
        returns.append(float(outcome["next_month_return"]))
        drawdowns.append(float(outcome["mean_daily_drawdown"]))
    if not evaluation:
        return {}, {
            "controller_eval_month_count": 0,
            "controller_eval_accuracy": None,
            "controller_eval_mean_absolute_class_error": None,
        }

    labels = apply_ordinal_cut_points(
        returns,
        drawdowns,
        fit_returns,
        fit_drawdowns,
        cut_points,
    )
    features = np.asarray([item.features for item in evaluation], dtype=np.float64)
    predictions, _ = controller.decide(features)
    correct = predictions == labels
    return (
        {
            item.decision_date: int(label)
            for item, label in zip(evaluation, labels, strict=True)
        },
        {
            "controller_eval_month_count": len(evaluation),
            "controller_eval_accuracy": float(np.mean(correct)),
            "controller_eval_mean_absolute_class_error": float(
                np.mean(np.abs(predictions - labels))
            ),
        },
    )


def _controller_selector(
    snapshot: DualScoreSnapshot,
    controller: OrdinalExposureController,
) -> tuple[Selection, int, np.ndarray]:
    held, probabilities = controller.decide(
        np.asarray(snapshot.features, dtype=np.float64)
    )
    held_slots = int(held[0])
    return (
        selection_for_held_slots(snapshot.long_selection, held_slots),
        held_slots,
        probabilities[0],
    )


def _fixed_selector(
    snapshot: DualScoreSnapshot,
    held_slots: int,
) -> tuple[Selection, int, None]:
    return (
        selection_for_held_slots(snapshot.long_selection, held_slots),
        held_slots,
        None,
    )


def _benchmark_selector(
    snapshot: DualScoreSnapshot,
) -> tuple[Selection, None, None]:
    return (
        eligible_universe_equal_weight(
            snapshot.eligible_symbols,
            decision_date=snapshot.decision_date,
            fill_date=snapshot.fill_date,
        ),
        None,
        None,
    )


def _inverse_rule_selector(
    snapshot: DualScoreSnapshot,
    threshold: float,
) -> tuple[Selection, int, None]:
    inverse_beats_long = snapshot.features[
        EXPOSURE_FEATURE_NAMES.index("inverse_beats_long_fraction")
    ]
    return _fixed_selector(snapshot, 3 if inverse_beats_long > threshold else 11)


def _controller_state(controller: OrdinalExposureController) -> dict[str, Any]:
    return {
        "levels": controller.levels,
        "regularization": controller.regularization,
        "feature_names": list(EXPOSURE_FEATURE_NAMES),
        "feature_mean": controller.feature_mean.tolist(),
        "feature_scale": controller.feature_scale.tolist(),
        "threshold_models": [
            {
                "classes": model.classes_.tolist(),
                "coefficient": model.coef_.tolist(),
                "intercept": model.intercept_.tolist(),
            }
            for model in controller.threshold_models
        ],
    }


def run_dual_exposure_feasibility(
    long_run: str | Path,
    inverse_run: str | Path,
    *,
    output_root: str | Path | None = None,
    long_seed: int = LONG_SEED,
    long_epoch: int = LONG_EPOCH,
    inverse_seed: int = INVERSE_SEED,
    inverse_epoch: int = INVERSE_EPOCH,
    plot_all_long_epochs: bool = True,
    report_stem_prefix: str | None = None,
) -> dict[str, Any]:
    """Score, fit, and compare the preregistered retrospective split matrix."""
    long_dir = Path(long_run).expanduser().resolve()
    inverse_dir = Path(inverse_run).expanduser().resolve()
    long_manifest = load_manifest(long_dir)
    inverse_manifest = load_manifest(inverse_dir)
    if long_dir.name != long_manifest.run_id:
        raise MarketDataError(
            f"long run directory must be named for its manifest run id: {long_dir}"
        )
    if inverse_dir.name != inverse_manifest.run_id:
        raise MarketDataError(
            f"inverse run directory must be named for its manifest run id: {inverse_dir}"
        )
    long_config, long_trainer, _, long_checkpoint_hash = _load_frozen_model(
        long_dir, long_manifest.run_id, long_seed, long_epoch
    )
    inverse_config, inverse_trainer, _, inverse_checkpoint_hash = _load_frozen_model(
        inverse_dir, inverse_manifest.run_id, inverse_seed, inverse_epoch
    )
    _validate_model_pair(long_config, inverse_config)
    full_panel = load_market_panel(
        long_config.data.hdf5_path,
        key=long_config.data.hdf5_key,
        symbols_path=long_config.data.symbols_path,
    )
    panel = _truncate_panel(full_panel, LAST_DEVELOPMENT_YEAR)
    if panel.dates[-1].year != LAST_DEVELOPMENT_YEAR:
        raise MarketDataError("development panel does not reach the registered 2023 cutoff")
    all_long_epoch_records = sorted(
        (
            record for record in long_manifest.checkpoints
            if int(record.get("seed", -1)) == long_seed
        ),
        key=lambda item: int(item["epoch"]),
    )
    if not all_long_epoch_records:
        raise MarketDataError(
            f"run {long_manifest.run_id} has no checkpoints for seed {long_seed}"
        )
    training_epoch_numbers = [
        int(record["epoch"]) for record in all_long_epoch_records
    ]
    if len(set(training_epoch_numbers)) != len(training_epoch_numbers):
        raise MarketDataError("long run manifest contains duplicate epoch checkpoints")
    long_epoch_records = []
    unavailable_epoch_numbers = []
    for record in all_long_epoch_records:
        checkpoint_path = long_dir / str(record["path"])
        if not checkpoint_path.is_file():
            unavailable_epoch_numbers.append(int(record["epoch"]))
            continue
        if file_sha256(checkpoint_path) != record["sha256"]:
            raise MarketDataError(
                f"checkpoint hash mismatch for seed {long_seed} epoch {record['epoch']}"
            )
        long_epoch_records.append(record)
    if not plot_all_long_epochs:
        long_epoch_records = [
            record for record in long_epoch_records
            if int(record["epoch"]) == long_epoch
        ]
    if not long_epoch_records:
        raise MarketDataError(
            f"no retained long checkpoints are available to plot for "
            f"seed {long_seed}, epoch {long_epoch}"
        )
    epoch_numbers = [int(record["epoch"]) for record in long_epoch_records]
    epoch_checkpoint_hashes = {
        str(record["epoch"]): str(record["sha256"])
        for record in long_epoch_records
    }
    cached_report_paths: dict[int, Path] = {}
    cached_report_hashes: dict[str, str] = {}
    for epoch in epoch_numbers:
        report_path = long_dir / (
            f"full-history-seed-{long_seed}-epoch-{epoch:05d}.json"
        )
        if not report_path.is_file():
            raise MarketDataError(
                f"missing cached main full-history report for epoch {epoch}"
            )
        cached_report_paths[epoch] = report_path
        cached_report_hashes[str(epoch)] = file_sha256(report_path)
    snapshots, outcomes, _reference_values, reference_failures, reference_fallbacks = (
        _score_history(
            panel,
            long_config,
            inverse_config,
            long_trainer,
            inverse_trainer,
        )
    )
    if len({item.decision_date for item in snapshots}) != len(snapshots):
        raise MarketDataError("duplicate monthly score snapshots")

    output_base = (
        Path(output_root).expanduser().resolve()
        if output_root is not None
        else long_config.artifacts.root.parent / "dual-long-inverse-exposure"
    )
    input_hashes = {
        "long_checkpoint": long_checkpoint_hash,
        "inverse_checkpoint": inverse_checkpoint_hash,
        "long_config": file_sha256(long_dir / "config.toml"),
        "inverse_config": file_sha256(inverse_dir / "config.toml"),
        "hdf5_source": file_sha256(long_config.data.hdf5_path),
        "symbols_source": file_sha256(long_config.data.symbols_path),
        "development_panel_through_2023": panel.data_hash,
        "full_history_panel": full_panel.data_hash,
    }
    source_commit, source_dirty = git_identity(Path(__file__).resolve().parents[1])
    source_hash = source_tree_hash(Path(__file__).resolve().parents[1])
    long_checkpoint_record = next(
        record for record in long_manifest.checkpoints
        if int(record.get("seed", -1)) == long_seed
        and int(record.get("epoch", -1)) == long_epoch
    )
    inverse_checkpoint_record = next(
        record for record in inverse_manifest.checkpoints
        if int(record.get("seed", -1)) == inverse_seed
        and int(record.get("epoch", -1)) == inverse_epoch
    )
    run_identity = {
        "schema_version": 2,
        "input_hashes": input_hashes,
        "source_tree_hash": source_hash,
        "long_model": {
            "run_id": long_manifest.run_id,
            "seed": long_seed,
            "epoch": long_epoch,
            "checkpoint_filename": Path(long_checkpoint_record["path"]).name,
        },
        "inverse_model": {
            "run_id": inverse_manifest.run_id,
            "seed": inverse_seed,
            "epoch": inverse_epoch,
            "checkpoint_filename": Path(inverse_checkpoint_record["path"]).name,
        },
        "full_history_epoch_plots": {
            "long_seed": long_seed,
            "epochs": epoch_numbers,
            "training_epochs": training_epoch_numbers,
            "unavailable_epochs": unavailable_epoch_numbers,
            "checkpoint_sha256": epoch_checkpoint_hashes,
            "main_report_sha256": cached_report_hashes,
            "dynamic_exposure_fit_start_year": FIRST_CONTROLLER_YEAR,
            "dynamic_exposure_fit_end_year": EXPOSURE_SPLITS[-1].fit_end_year,
            "dynamic_exposure_applied_through_year": full_panel.dates[-1].year,
            "exploratory_full_history": True,
            "locked_holdout_evaluation": False,
        },
        "splits": [split.__dict__ if hasattr(split, "__dict__") else {
            "fit_start_year": split.fit_start_year,
            "fit_end_year": split.fit_end_year,
            "validation_start_year": split.validation_start_year,
            "validation_end_year": split.validation_end_year,
        } for split in EXPOSURE_SPLITS],
        "feature_names": list(EXPOSURE_FEATURE_NAMES),
        "label": "equal_weight_fit_only_return_and_mean_daily_drawdown_percentiles",
        "rolling_window_sessions": ROLLING_WINDOW_SESSIONS,
        "controller": {
            "type": "cumulative_logit",
            "levels": 12,
            "regularization": 1.0,
            "target_classes": 12,
        },
        "constant_held_slot_controls": list(CONSTANT_HELD_SLOTS),
        "inverse_rule": {
            "threshold": "fit_split_median_inverse_beats_long_fraction",
            "held_slots_above_threshold": 3,
            "held_slots_at_or_below_threshold": 11,
        },
    }
    run_id = sha256(canonical_json(run_identity)).hexdigest()[:16]
    summary_rows: list[dict[str, Any]] = []
    rolling_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    model_records: list[dict[str, Any]] = []
    for split in EXPOSURE_SPLITS:
        (
            controller,
            class_labels,
            cut_points,
            fit_returns,
            fit_drawdowns,
            inverse_rule_threshold,
        ) = _fit_controller(snapshots, outcomes, split)
        evaluation_labels, evaluation_metrics = _evaluate_controller_targets(
            snapshots,
            outcomes,
            split,
            controller,
            fit_returns,
            fit_drawdowns,
            cut_points,
        )
        dynamic_path = _simulate_portfolio(
            panel,
            long_config,
            snapshots,
            split,
            lambda snapshot, model=controller: _controller_selector(snapshot, model),
            "dynamic",
        )
        fixed_path = _simulate_portfolio(
            panel,
            long_config,
            snapshots,
            split,
            lambda snapshot: _fixed_selector(snapshot, 11),
            "fixed_long",
        )
        bh_path = _simulate_portfolio(
            panel,
            long_config,
            snapshots,
            split,
            _benchmark_selector,
            "bh",
        )
        paths = {
            "dynamic": dynamic_path,
            "fixed_long": fixed_path,
            "bh": bh_path,
        }
        for held_slots in CONSTANT_HELD_SLOTS:
            if held_slots == 11:
                continue
            paths[f"constant_{held_slots}_slots"] = _simulate_portfolio(
                panel,
                long_config,
                snapshots,
                split,
                lambda snapshot, level=held_slots: _fixed_selector(snapshot, level),
                f"constant_{held_slots}_slots",
            )
        paths["long_inverse_rule"] = _simulate_portfolio(
            panel,
            long_config,
            snapshots,
            split,
            lambda snapshot, threshold=inverse_rule_threshold: (
                _inverse_rule_selector(snapshot, threshold)
            ),
            "long_inverse_rule",
        )
        class_counts = np.bincount(class_labels, minlength=12).tolist()
        summary, rolling = _summarize_split(
            split,
            paths,
            controller,
            class_counts,
            reference_failures,
            inverse_rule_threshold,
        )
        summary["run_id"] = run_id
        summary["long_run_id"] = long_manifest.run_id
        summary["long_seed"] = long_seed
        summary["long_epoch"] = long_epoch
        summary["long_checkpoint_sha256"] = long_checkpoint_hash
        summary["inverse_run_id"] = inverse_manifest.run_id
        summary["inverse_seed"] = inverse_seed
        summary["inverse_epoch"] = inverse_epoch
        summary["inverse_checkpoint_sha256"] = inverse_checkpoint_hash
        summary["controller_type"] = "cumulative_logit"
        summary["signal_feature_set"] = "paired_dual_score_aggregates_v1"
        summary["exposure_levels"] = json.dumps(list(range(12)), separators=(",", ":"))
        summary["calibration_method"] = "fit_only_equal_frequency_ordinal_targets"
        summary.update(evaluation_metrics)
        summary["controller_cut_points"] = json.dumps(
            cut_points.tolist(), separators=(",", ":")
        )
        summary_rows.append(summary)
        rolling_rows.extend(rolling)
        for row in dynamic_path.decisions:
            decision_date = date.fromisoformat(str(row["decision_date"]))
            outcome = outcomes.get(decision_date)
            cutoff = date(split.validation_end_year, 12, 31)
            target_class = evaluation_labels.get(decision_date)
            outcome_is_in_split = (
                outcome is not None
                and date.fromisoformat(str(outcome["next_fill_date"])) <= cutoff
            )
            decision_rows.append({
                **row,
                "run_id": run_id,
                "split_id": split.split_id,
                "evaluation_outcome_fill_date": (
                    outcome["next_fill_date"] if outcome_is_in_split else None
                ),
                "evaluation_next_month_return": (
                    outcome["next_month_return"] if outcome_is_in_split else None
                ),
                "evaluation_mean_daily_drawdown": (
                    outcome["mean_daily_drawdown"] if outcome_is_in_split else None
                ),
                "evaluation_target_class": target_class,
                "evaluation_prediction_correct": (
                    row["target_slots"] == target_class
                    if target_class is not None else None
                ),
                "evaluation_ordinal_absolute_error": (
                    abs(row["target_slots"] - target_class)
                    if target_class is not None else None
                ),
            })
        model_records.append({
            "split_id": split.split_id,
            "fit_month_count": int(sum(class_counts)),
            "target_class_counts": class_counts,
            "target_cut_points": cut_points.tolist(),
            "inverse_rule_threshold": inverse_rule_threshold,
            "controller": _controller_state(controller),
        })

    run_dir = output_base / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(run_dir / "dual-score-snapshots.csv", _snapshot_rows(snapshots))
    _write_csv(run_dir / "exposure-split-summary.csv", summary_rows)
    _write_csv(run_dir / "rolling-year-end-metrics.csv", rolling_rows)
    _write_csv(run_dir / "dynamic-monthly-decisions.csv", decision_rows)
    atomic_write_json(run_dir / "controllers.json", {"models": model_records})
    mark_prices, _price_metadata = _report_price_matrix(
        full_panel, long_config.data.preprocess_backtest_prices
    )
    full_history_split = resolve_year_split(full_panel, long_config)
    split_overlay = _full_history_split_overlay(full_panel, long_config)
    epoch_plot_files: list[str] = []
    pair_report_stem = None
    if not plot_all_long_epochs:
        pair_report_stem = (
            f"full-history__long-{long_manifest.run_id}__"
            f"{Path(long_checkpoint_record['path']).name}__"
            f"inverse-{inverse_manifest.run_id}__"
            f"{Path(inverse_checkpoint_record['path']).name}"
        )
    for record in long_epoch_records:
        epoch = int(record["epoch"])
        checkpoint_path = long_dir / str(record["path"])
        long_trainer.load_checkpoint(
            _load_checkpoint(checkpoint_path),
            inference_only=True,
        )
        dynamic_path = _exploratory_dynamic_path(
            full_panel,
            long_config,
            inverse_config,
            long_trainer,
            inverse_trainer,
            mark_prices,
        )
        report = report_full_history(
            full_panel,
            long_config,
            long_trainer,
            run_dir,
            long_manifest.run_id,
            long_seed,
            epoch,
            render_plot=True,
            report_stem=pair_report_stem,
            precomputed_result=json.loads(
                cached_report_paths[epoch].read_text(encoding="utf-8")
            ),
            split_overlay=split_overlay,
            dynamic_exposure_values=dict(zip(
                dynamic_path.dates, dynamic_path.values, strict=True,
            )),
            dynamic_cash_slot_fractions=_cash_slot_history(dynamic_path),
            dynamic_exposure_label=(
                "Dynamic exposure (fit 2002-2018; exploratory full history)"
            ),
            dynamic_exposure_fit_end_year=EXPOSURE_SPLITS[-1].fit_end_year,
        )
        if report["status"] != "completed" or not report["plot_created"]:
            reason = report.get("reason", "plot was not created")
            raise MarketDataError(
                f"full-history exposure plot unavailable for epoch {epoch}: {reason}"
            )
        decisions_name = f"{Path(report['data']).stem}-monthly-decisions.csv"
        _write_csv(run_dir / decisions_name, dynamic_path.decisions)
        epoch_plot_files.extend((report["plot"], report["data"], decisions_name))

    atomic_write_json(run_dir / "run-manifest.json", {
        **run_identity,
        "status": "completed",
        "run_id": run_id,
        "source_commit": source_commit,
        "source_dirty": source_dirty,
        "environment": environment_metadata(),
        "created_at": local_timestamp(),
        "controller_output_end_date": panel.dates[-1].isoformat(),
        "locked_holdout_evaluated": False,
        "exploratory_full_history_dynamic_exposure": {
            "fit_start_year": FIRST_CONTROLLER_YEAR,
            "fit_end_year": EXPOSURE_SPLITS[-1].fit_end_year,
            "applied_start_year": FIRST_CONTROLLER_YEAR,
            "applied_end_year": full_panel.dates[-1].year,
            "locked_holdout_included_in_plots": (
                full_panel.dates[-1].year
                >= min(full_history_split.locked_years)
            ),
            "locked_holdout_evaluated": False,
            "controller_refit_for_each_long_epoch": plot_all_long_epochs,
            "controller_refit_for_selected_pair": not plot_all_long_epochs,
        },
        "unavailable_long_checkpoint_epochs": unavailable_epoch_numbers,
        "retrospective_checkpoint_caveat": (
            "The frozen stock checkpoints were trained or selected using later "
            "development dates; these controller results are retrospective."
        ),
        "reference_execution_failures": reference_failures,
        "reference_price_fallback_count": len(reference_fallbacks),
        "split_count": len(EXPOSURE_SPLITS),
        "split_ids": [split.split_id for split in EXPOSURE_SPLITS],
        "snapshot_count": len(snapshots),
        "matched_score_pair_count": sum(len(item.eligible_symbols) for item in snapshots),
        "files": [
            "dual-score-snapshots.csv",
            "exposure-split-summary.csv",
            "rolling-year-end-metrics.csv",
            "dynamic-monthly-decisions.csv",
            "controllers.json",
            *epoch_plot_files,
        ],
    })
    return {
        "run_id": run_id,
        "output_directory": str(run_dir),
        "epoch_plot_count": sum(value.endswith(".png") for value in epoch_plot_files),
        "training_epoch_count": len(training_epoch_numbers),
        "unavailable_epoch_numbers": unavailable_epoch_numbers,
        "epoch_plot_files": [
            str(run_dir / value)
            for value in epoch_plot_files
            if value.endswith(".png")
        ],
        "split_count": len(EXPOSURE_SPLITS),
        "snapshot_count": len(snapshots),
        "matched_score_pair_count": sum(len(item.eligible_symbols) for item in snapshots),
        "holdout_evaluated": False,
    }


def _result_from_pair_manifest(
    manifest_path: Path,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise MarketDataError(f"incomplete pair output manifest: {manifest_path}")
    files = manifest.get("files", [])
    run_dir = manifest_path.parent
    missing_files = [value for value in files if not (run_dir / value).is_file()]
    if missing_files:
        raise MarketDataError(
            f"pair output is missing files from its manifest: {manifest_path}"
        )
    plot_files = [str(run_dir / value) for value in files if value.endswith(".png")]
    return {
        "run_id": manifest["run_id"],
        "output_directory": str(run_dir),
        "epoch_plot_count": len(plot_files),
        "epoch_plot_files": plot_files,
        "split_count": manifest["split_count"],
        "snapshot_count": manifest["snapshot_count"],
        "matched_score_pair_count": manifest["matched_score_pair_count"],
        "holdout_evaluated": manifest["locked_holdout_evaluated"],
        "long_model": manifest["long_model"],
        "inverse_model": manifest["inverse_model"],
    }


def run_dual_exposure_sweep(
    long_root: str | Path,
    inverse_root: str | Path,
    long_checkpoints: Sequence[ExposureCheckpoint],
    inverse_checkpoints: Sequence[ExposureCheckpoint],
    *,
    output_root: str | Path,
) -> dict[str, Any]:
    """Run each compatible long/inverse checkpoint pair and retain pair-named plots."""
    long_base = Path(long_root).expanduser().resolve()
    inverse_base = Path(inverse_root).expanduser().resolve()
    output_base = Path(output_root).expanduser().resolve()
    long_models = tuple(long_checkpoints)
    inverse_models = tuple(inverse_checkpoints)
    if not long_models or not inverse_models:
        raise MarketDataError("both checkpoint catalogs must contain models")
    for label, models in (("long", long_models), ("inverse", inverse_models)):
        if len(set(models)) != len(models):
            raise MarketDataError(f"{label} checkpoint catalog contains duplicates")

    long_details = {
        checkpoint: _catalog_checkpoint_details(
            long_base, checkpoint, require_cached_report=True
        )
        for checkpoint in long_models
    }
    inverse_details = {
        checkpoint: _catalog_checkpoint_details(
            inverse_base, checkpoint, require_cached_report=False
        )
        for checkpoint in inverse_models
    }
    for long_checkpoint in long_models:
        for inverse_checkpoint in inverse_models:
            _validate_model_pair(
                long_details[long_checkpoint][1],
                inverse_details[inverse_checkpoint][1],
            )

    output_base.mkdir(parents=True, exist_ok=True)
    current_source_hash = source_tree_hash(Path(__file__).resolve().parents[1])
    pair_results: list[dict[str, Any]] = []
    for long_checkpoint in long_models:
        for inverse_checkpoint in inverse_models:
            long_manifest, _long_config, long_path = long_details[long_checkpoint]
            inverse_manifest, _inverse_config, inverse_path = inverse_details[
                inverse_checkpoint
            ]
            pair_name = (
                f"long-{long_checkpoint.run_id}-seed-{long_checkpoint.seed}"
                f"-epoch-{long_checkpoint.epoch:05d}__"
                f"inverse-{inverse_checkpoint.run_id}-seed-{inverse_checkpoint.seed}"
                f"-epoch-{inverse_checkpoint.epoch:05d}"
            )
            pair_dir = output_base / pair_name
            expected_long_model = {
                "run_id": long_manifest.run_id,
                "seed": long_checkpoint.seed,
                "epoch": long_checkpoint.epoch,
                "checkpoint_filename": long_path.name,
            }
            expected_inverse_model = {
                "run_id": inverse_manifest.run_id,
                "seed": inverse_checkpoint.seed,
                "epoch": inverse_checkpoint.epoch,
                "checkpoint_filename": inverse_path.name,
            }
            if pair_dir.exists():
                manifests = tuple(pair_dir.glob("*/run-manifest.json"))
                if len(manifests) != 1:
                    raise MarketDataError(
                        f"pair output is incomplete; inspect before rerunning: {pair_dir}"
                    )
                existing = json.loads(manifests[0].read_text(encoding="utf-8"))
                if (
                    existing.get("long_model") != expected_long_model
                    or existing.get("inverse_model") != expected_inverse_model
                ):
                    raise MarketDataError(
                        f"existing pair output does not match the catalog: {pair_dir}"
                    )
                if existing.get("source_tree_hash") != current_source_hash:
                    raise MarketDataError(
                        f"existing pair output was generated by different code: {pair_dir}"
                    )
                pair_result = _result_from_pair_manifest(manifests[0])
            else:
                pair_result = run_dual_exposure_feasibility(
                    long_base / long_checkpoint.run_id,
                    inverse_base / inverse_checkpoint.run_id,
                    output_root=pair_dir,
                    long_seed=long_checkpoint.seed,
                    long_epoch=long_checkpoint.epoch,
                    inverse_seed=inverse_checkpoint.seed,
                    inverse_epoch=inverse_checkpoint.epoch,
                    plot_all_long_epochs=False,
                )
                pair_result["long_model"] = expected_long_model
                pair_result["inverse_model"] = expected_inverse_model
            pair_results.append(pair_result)

    sweep_manifest = {
        "status": "completed",
        "long_models": [
            {"run_id": item.run_id, "seed": item.seed, "epoch": item.epoch}
            for item in long_models
        ],
        "inverse_models": [
            {"run_id": item.run_id, "seed": item.seed, "epoch": item.epoch}
            for item in inverse_models
        ],
        "pair_count": len(pair_results),
        "plot_count": sum(item["epoch_plot_count"] for item in pair_results),
        "pairs": pair_results,
        "locked_holdout_evaluated": False,
    }
    atomic_write_json(output_base / "sweep-manifest.json", sweep_manifest)
    return {"output_directory": str(output_base), **sweep_manifest}


def replot_dual_exposure_sweep(
    output_root: str | Path,
    long_root: str | Path,
    inverse_root: str | Path,
) -> dict[str, Any]:
    """Refresh completed pair plots, verifying reconstructed decisions before use."""
    output_base = Path(output_root).expanduser().resolve()
    sweep_path = output_base / "sweep-manifest.json"
    sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
    if sweep.get("status") != "completed":
        raise MarketDataError("only a completed exposure sweep can be replotted")
    rendering = {
        "version": 2,
        "source_tree_hash": source_tree_hash(Path(__file__).resolve().parents[1]),
        "cash_slot_definition": "unfilled post-fill stock slots / number_stocks",
        "cash_remainders_included": False,
        "table_comparison": "black traded / blue dynamic; BH unchanged",
    }
    panel: MarketPanel | None = None
    mark_matrices: dict[bool, np.ndarray] = {}
    for pair in sweep["pairs"]:
        run_dir = Path(pair["output_directory"])
        if not run_dir.is_relative_to(output_base):
            raise MarketDataError(f"pair output is outside the sweep: {run_dir}")
        manifest_path = run_dir / "run-manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "completed":
            raise MarketDataError(f"pair output is incomplete: {run_dir}")
        report_paths = [
            run_dir / Path(value).with_suffix(".json").name
            for value in pair["epoch_plot_files"]
        ]
        if len(report_paths) != 1:
            raise MarketDataError("pair replot requires exactly one full-history report")
        report_path = report_paths[0]
        result = json.loads(report_path.read_text(encoding="utf-8"))
        long_model = ExposureCheckpoint(**{
            key: pair["long_model"][key] for key in ("run_id", "seed", "epoch")
        })
        inverse_model = ExposureCheckpoint(**{
            key: pair["inverse_model"][key] for key in ("run_id", "seed", "epoch")
        })
        long_dir = Path(long_root).expanduser().resolve() / long_model.run_id
        inverse_dir = Path(inverse_root).expanduser().resolve() / inverse_model.run_id
        long_config, long_trainer, _, long_hash = _load_frozen_model(
            long_dir, long_model.run_id, long_model.seed, long_model.epoch,
        )
        inverse_config, inverse_trainer, _, inverse_hash = _load_frozen_model(
            inverse_dir, inverse_model.run_id, inverse_model.seed, inverse_model.epoch,
        )
        _validate_model_pair(long_config, inverse_config)
        if (
            long_hash != manifest["input_hashes"]["long_checkpoint"]
            or inverse_hash != manifest["input_hashes"]["inverse_checkpoint"]
        ):
            raise MarketDataError(f"pair checkpoint inputs have changed: {run_dir}")
        if panel is None:
            panel = load_market_panel(
                long_config.data.hdf5_path, key=long_config.data.hdf5_key,
                symbols_path=long_config.data.symbols_path,
            )
        if panel.data_hash != manifest["input_hashes"]["full_history_panel"]:
            raise MarketDataError(f"pair market panel has changed: {run_dir}")
        if "dynamic_cash_slot_fractions" not in result:
            preprocessing = long_config.data.preprocess_backtest_prices
            if preprocessing not in mark_matrices:
                mark_matrices[preprocessing], _metadata = _report_price_matrix(
                    panel, preprocessing,
                )
            path = _exploratory_dynamic_path(
                panel, long_config, inverse_config, long_trainer, inverse_trainer,
                mark_matrices[preprocessing],
            )
            reconstructed = dict(zip(path.dates, path.values, strict=True))
            report_dates = [date.fromisoformat(value) for value in result["dates"]]
            if any(value not in reconstructed for value in report_dates) or not np.allclose(
                [reconstructed[value] for value in report_dates],
                result["dynamic_exposure_values"],
                rtol=1e-12, atol=1e-8,
            ):
                raise MarketDataError(
                    f"reconstructed dynamic values differ from the original: {report_path}"
                )
            cash_history = _cash_slot_history(path)
            decisions_name = f"{report_path.stem}-monthly-decisions.csv"
            _write_csv(run_dir / decisions_name, path.decisions)
            if decisions_name not in manifest["files"]:
                manifest["files"].append(decisions_name)
        else:
            cash_history = {
                date.fromisoformat(value): float(fraction)
                for value, fraction in zip(
                    result["dates"], result["dynamic_cash_slot_fractions"], strict=True,
                )
            }
        report_full_history(
            panel, long_config, long_trainer, run_dir, long_model.run_id,
            long_model.seed, long_model.epoch,
            precomputed_result=result, report_stem=report_path.stem,
            dynamic_cash_slot_fractions=cash_history,
            split_overlay=_full_history_split_overlay(panel, long_config),
        )
        manifest["plot_rendering"] = {**rendering, "updated_at": local_timestamp()}
        atomic_write_json(manifest_path, manifest)
    sweep["plot_rendering"] = {**rendering, "updated_at": local_timestamp()}
    atomic_write_json(sweep_path, sweep)
    return {
        "output_directory": str(output_base),
        "plot_count": sum(pair["epoch_plot_count"] for pair in sweep["pairs"]),
        "status": "completed",
    }
