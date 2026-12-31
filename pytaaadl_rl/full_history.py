"""Exploratory full-history reporting for a selected training checkpoint."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime
import csv
import io
import json
from pathlib import Path
import textwrap
from typing import Any, Mapping, Sequence, TypedDict

import numpy as np

from .artifacts import atomic_write_bytes, atomic_write_json, local_timestamp
from .baselines import no_trade
from .config import ExperimentConfig
from .data import MarketDataError, MarketPanel
from .environment import AccountingError, PortfolioState, mark_to_market, rebalance
from .evaluation import _predict_selection
from .features import (
    FEATURE_NAMES, MonthlyDecision, contiguous_history_eligible, monthly_decision_indexes,
)
from .training import ReinforceTrainer


SPLIT_COLORS = {
    "training": "#FBE58B",
    "training_context": "#E7BE35",
    "validation": "#B9E2F5",
    "validation_context": "#63B3D7",
}
DYNAMIC_EXPOSURE_COLOR = "#0072B2"


def _repair_price_history(prices: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    values = np.array(prices, dtype=np.float64, copy=True)
    if values.ndim != 1:
        raise MarketDataError("report price history must be one-dimensional")
    if np.any(np.isinf(values)) or np.any(np.isfinite(values) & (values <= 0)):
        raise MarketDataError("report price history must be positive or missing")
    counts = {"spikes": 0, "interpolated": 0, "leading_filled": 0}
    if not values.size or not np.isfinite(values).any():
        return values, counts

    forward = values[1:] / values[:-1]
    reverse = values[:-1] / values[1:]
    score = np.zeros(values.size)
    # Finite medians preserve reference scoring without letting a gap poison it.
    for ratios, positions in ((forward, slice(1, None)), (reverse, slice(None, -1))):
        finite = ratios[np.isfinite(ratios)]
        if not finite.size:
            continue
        changing = finite[finite != 1.0]
        deviation = (float(np.std(changing)) if changing.size else 0.0) + 1e-5
        score[positions] += ratios / deviation - np.median(finite / deviation)
    spikes = np.isfinite(score) & (score > 5.0)
    values[spikes] = np.nan
    counts["spikes"] = int(spikes.sum())
    valid = np.flatnonzero(np.isfinite(values))
    if not valid.size:
        return values, counts
    first, last = int(valid[0]), int(valid[-1])
    interior = np.flatnonzero(np.isnan(values[first : last + 1])) + first
    values[interior] = np.interp(interior, valid, values[valid])
    values[:first] = values[first]
    counts["interpolated"] = len(interior)
    counts["leading_filled"] = first
    return values, counts


@dataclass(frozen=True)
class _PriceCalendar:
    month_starts: tuple[int, ...]
    month_ends: frozenset[int]
    bridges: dict[int, tuple[int, int, int]]


def _price_calendar(
    panel: MarketPanel, decisions: tuple[tuple[int, int], ...],
) -> _PriceCalendar:
    ranges: dict[tuple[int, int], tuple[int, int]] = {}
    starts: list[int] = []
    ends: set[int] = set()
    for index, value in enumerate(panel.dates):
        key = (value.year, value.month)
        start = ranges.get(key, (index, index))[0]
        ranges[key] = (start, index + 1)
        starts.append(start)
        if index + 1 == len(panel.dates) or (
            panel.dates[index + 1].year, panel.dates[index + 1].month
        ) != key:
            ends.add(index)
    bridges: dict[int, tuple[int, int, int]] = {}
    for decision, fill in decisions:
        value = panel.dates[decision]
        prior = (value.year - 1, 12) if value.month == 1 else (value.year, value.month - 1)
        if prior in ranges:
            start, stop = ranges[prior]
            # A sparse month's fill can also be the next month's decision.
            bridges.setdefault(decision, (start, stop, fill))
            bridges.setdefault(fill, (start, stop, fill))
    return _PriceCalendar(tuple(starts), frozenset(ends), bridges)


class _FallbackEvent(TypedDict):
    portfolio: str
    purpose: str
    valuation_date: str
    symbol: str
    source_date: str
    price: float
    reason: str


@dataclass(frozen=True)
class _ResolvedPrices:
    prices: dict[str, float]
    fallbacks: list[_FallbackEvent]
    bridged: frozenset[str]


def _resolve_prices(
    panel: MarketPanel, matrix: np.ndarray, index: int,
    holdings: Mapping[str, float], calendar: _PriceCalendar,
    *, portfolio: str, purpose: str, allow_bridge: bool = True,
    holding_starts: Mapping[str, int] | None = None,
) -> _ResolvedPrices:
    prices = dict(zip(panel.symbols, matrix[index], strict=True))
    columns = {symbol: column for column, symbol in enumerate(panel.symbols)}
    events: list[_FallbackEvent] = []
    bridged: set[str] = set()
    for symbol in holdings:
        column = columns[symbol]
        raw = panel.adjusted_close[index, column]
        missing_raw_month_end = index in calendar.month_ends and (
            not np.isfinite(raw) or raw <= 0
        )
        if np.isfinite(prices[symbol]) and prices[symbol] > 0 and not missing_raw_month_end:
            continue
        start, stop = calendar.month_starts[index], index + 1
        history = panel.adjusted_close[start:stop, column]
        valid = np.flatnonzero(np.isfinite(history) & (history > 0))
        reason = "same_month"
        if not valid.size and allow_bridge and index in calendar.bridges:
            start, stop, _ = calendar.bridges[index]
            history = panel.adjusted_close[start:stop, column]
            valid = np.flatnonzero(np.isfinite(history) & (history > 0))
            reason = "month_boundary_liquidation"
        if not valid.size and holding_starts is not None:
            start = holding_starts[symbol]
            history = panel.adjusted_close[start:index + 1, column]
            valid = np.flatnonzero(np.isfinite(history) & (history > 0))
            reason = "holding_period_liquidation"
        if not valid.size:
            raise MarketDataError(
                f"unavailable {portfolio} holding price: {symbol} on {panel.dates[index]} "
                f"({purpose}; no permitted observed quote)"
            )
        source = start + int(valid[-1])
        price = float(panel.adjusted_close[source, column])
        prices[symbol] = price
        if reason in {"month_boundary_liquidation", "holding_period_liquidation"}:
            bridged.add(symbol)
        events.append({
            "portfolio": portfolio, "purpose": purpose,
            "valuation_date": panel.dates[index].isoformat(), "symbol": symbol,
            "source_date": panel.dates[source].isoformat(), "price": price, "reason": reason,
        })
    return _ResolvedPrices(prices, events, frozenset(bridged))


def _validate_report_quantities(
    old: Mapping[str, float], new: Mapping[str, float], raw_prices: Mapping[str, float],
    bridged: set[str], *, portfolio: str, fill_date: date, fractional: bool,
) -> None:
    for symbol in bridged:
        if new.get(symbol, 0) > 0:
            raise MarketDataError(
                f"unavailable {portfolio} liquidation: {symbol} retained on {fill_date}"
            )
    for symbol, quantity in new.items():
        previous = old.get(symbol, 0)
        tolerance = 1e-12 * max(1.0, abs(previous)) if fractional else 0.0
        if previous == 0 or quantity > previous + tolerance:
            price = raw_prices.get(symbol, float("nan"))
            if not np.isfinite(price) or price <= 0:
                raise MarketDataError(
                    f"unavailable {portfolio} buy price: {symbol} on {fill_date}"
                )


def _report_price_matrix(
    panel: MarketPanel, enabled: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    matrix = panel.adjusted_close
    counts: dict[str, dict[str, int]] = {}
    if enabled:
        matrix = np.empty(panel.shape, dtype=np.float64)
        for column, symbol in enumerate(panel.symbols):
            matrix[:, column], counts[symbol] = _repair_price_history(
                panel.adjusted_close[:, column]
            )
        matrix.setflags(write=False)
    metadata = {
        "enabled": enabled,
        "algorithm": "finite-median-cleanspikes-interpolate-cleantobeginning-v1",
        "reference": "DonaldPG/PyTAAA@cb76faf1f238e6a42056bdcc940b2a5b8a9e9fd0",
        "retrospective_marks": enabled,
        "quote_histories_persisted": False,
        "execution_policy": "raw_same_session_with_held_position_fallback",
        "fallback_source": "raw_observed_quotes",
        "repair_counts": counts,
    }
    return matrix, metadata


def _eligible_symbols(
    panel: MarketPanel, decision_index: int, lookback: int, tolerance: float,
    maximum_repeated_sessions: int = 5,
) -> tuple[str, ...]:
    start = decision_index - ((lookback - 1) + 252)
    if start < 0:
        return ()
    history = panel.adjusted_close[start : decision_index + 1]
    valid = np.all(np.isfinite(history) & (history > 0), axis=0)
    excluded = panel.repeated_price_month_exclusions(
        maximum_repeated_sessions=maximum_repeated_sessions,
        atol=tolerance, through_date=panel.dates[decision_index],
    )
    decision_date = panel.dates[decision_index]
    month = (decision_date.year, decision_date.month)
    prior_month = (
        (decision_date.year - 1, 12) if decision_date.month == 1
        else (decision_date.year, decision_date.month - 1)
    )
    return tuple(
        symbol for symbol, usable in zip(panel.symbols, valid, strict=True)
        if usable and (*month, symbol) not in excluded
        and (*prior_month, symbol) not in excluded
    )


def _vectorized_monthly_decision(
    panel: MarketPanel, decision_index: int, lookback: int,
    eligible: tuple[str, ...],
    *, feature_prices: np.ndarray | None = None,
) -> MonthlyDecision:
    price_matrix = panel.adjusted_close if feature_prices is None else np.asarray(
        feature_prices, dtype=np.float64
    )
    start = decision_index - (lookback - 1 + 252)
    if (
        lookback < 1 or decision_index + 1 >= len(panel.dates)
        or len(set(eligible)) != len(eligible)
        or any(symbol not in panel.symbols for symbol in eligible)
        or not contiguous_history_eligible(panel, decision_index, lookback)
        or price_matrix.shape != panel.shape
    ):
        raise MarketDataError("invalid explicit eligibility for monthly decision")
    columns = [panel.symbols.index(symbol) for symbol in eligible]
    history_matrix = price_matrix[start : decision_index + 1]
    if np.any(np.isinf(history_matrix)) or np.any(
        np.isfinite(history_matrix) & (history_matrix <= 0)
    ):
        raise MarketDataError("invalid feature prices for monthly decision")
    history = np.ascontiguousarray(
        history_matrix[:, columns].T
    )
    invalid = ~np.all(np.isfinite(history) & (history > 0), axis=1)
    if invalid.any():
        raise MarketDataError(f"invalid feature history for {eligible[int(np.flatnonzero(invalid)[0])]}")
    windows = np.lib.stride_tricks.sliding_window_view(history, 253, axis=1)
    tensor = np.empty((len(eligible), lookback, len(FEATURE_NAMES)), dtype=np.float64)
    for channel, period in enumerate((1, 5, 21, 63, 252)):
        tensor[:, :, channel] = windows[:, :, -1] / windows[:, :, -period - 1] - 1.0
    for channel, period in enumerate((21, 63, 252), 5):
        tensor[:, :, channel] = windows[:, :, -1] / windows[:, :, -period:].mean(axis=-1) - 1.0
    returns = history[:, 1:] / history[:, :-1] - 1.0
    volatility = np.lib.stride_tricks.sliding_window_view(returns, 21, axis=1)[:, 231:]
    tensor[:, :, 8] = volatility.std(axis=-1, ddof=0) * np.sqrt(252.0)
    if not np.isfinite(tensor).all():
        raise MarketDataError("non-finite feature generated")
    return MonthlyDecision(panel.dates[decision_index], panel.dates[decision_index + 1], eligible, tensor)


@dataclass
class _FullHistoryInputs:
    panel: MarketPanel
    lookback: int
    tolerance: float
    maximum_repeated_sessions: int
    preprocessing_enabled: bool
    eligible_by_fill: dict[int, tuple[int, tuple[str, ...]]]
    prices: np.ndarray
    preprocessing: dict[str, Any]
    calendar: _PriceCalendar
    features: np.ndarray

    def decision(self, decision_index: int, eligible: tuple[str, ...]) -> MonthlyDecision:
        start = decision_index - self.lookback + 1
        columns = [self.panel.symbols.index(symbol) for symbol in eligible]
        cached = self.features[start : decision_index + 1][:, columns].transpose(1, 0, 2)
        if np.isfinite(cached).all():
            return MonthlyDecision(
                self.panel.dates[decision_index], self.panel.dates[decision_index + 1],
                eligible, cached,
            )
        decision = _vectorized_monthly_decision(
            self.panel, decision_index, self.lookback, eligible,
        )
        self.features[start : decision_index + 1, columns, :] = decision.feature_tensor.transpose(1, 0, 2)
        return decision


def prepare_full_history_inputs(panel: MarketPanel, config: ExperimentConfig) -> _FullHistoryInputs:
    decisions = monthly_decision_indexes(panel)
    eligible = {
        fill: (decision, _eligible_symbols(
            panel, decision, config.strategy.lookback_sessions, config.strategy.repeat_return_atol,
            config.strategy.maximum_repeated_sessions_per_month,
        ))
        for decision, fill in decisions
    }
    prices, metadata = _report_price_matrix(panel, config.data.preprocess_backtest_prices)
    return _FullHistoryInputs(
        panel, config.strategy.lookback_sessions, config.strategy.repeat_return_atol,
        config.strategy.maximum_repeated_sessions_per_month,
        config.data.preprocess_backtest_prices, eligible, prices, metadata,
        _price_calendar(panel, decisions),
        np.full((*panel.shape, len(FEATURE_NAMES)), np.nan, dtype=np.float64),
    )


class RiskMetrics(TypedDict):
    profit: float
    sharpe: float | None
    sortino: float
    average_drawdown: float


REPORT_YEARS = (20, 15, 10, 5, 3, 2, 1)
PROBABILITY_BIN_EDGES = np.asarray((
    0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85,
    0.90, 0.95, 1.00,
))


def _bin_probabilities(probabilities: Mapping[str, float] | Sequence[float]) -> np.ndarray:
    values = (
        probabilities.values()
        if isinstance(probabilities, Mapping)
        else probabilities
    )
    return np.histogram(
        np.fromiter(values, dtype=float), bins=PROBABILITY_BIN_EDGES,
    )[0]


def _risk_metrics(values: np.ndarray) -> RiskMetrics:
    returns = values[1:] / values[:-1] - 1.0
    if not returns.size:
        raise MarketDataError("full-history metric requires at least two daily values")
    mean = float(returns.mean())
    std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    downside = returns[returns < 0]
    deviation = float(np.sqrt(np.mean(downside ** 2))) if downside.size else 0.0
    drawdown = values / np.maximum.accumulate(values) - 1.0
    return {
        "profit": float(values[-1] / values[0] - 1.0),
        "sharpe": float(mean / std * np.sqrt(252.0)) if std else None,
        "sortino": float(mean / deviation * np.sqrt(252.0)) if deviation else 0.0,
        "average_drawdown": float(drawdown.mean()),
    }


def _period_metrics(values: np.ndarray, years: int) -> tuple[float | None, float | None, float | None]:
    periods = years * 252
    if len(values) <= periods or not np.isfinite(values[-periods - 1:]).all():
        return None, None, None
    metrics = _risk_metrics(values[-periods - 1:])
    annual = (1.0 + metrics["profit"]) ** (1.0 / years) - 1.0
    return metrics["sharpe"], annual, metrics["average_drawdown"]


def _beat_bh_period_percent(traded: np.ndarray, bh: np.ndarray) -> float:
    if traded.shape != bh.shape:
        raise MarketDataError("full-history value shapes differ")
    points = 0
    for years in REPORT_YEARS:
        points += sum(
            model_value is not None
            and bh_value is not None
            and model_value > bh_value
            for model_value, bh_value in zip(
                _period_metrics(traded, years),
                _period_metrics(bh, years),
                strict=True,
            )
        )
    return 100.0 * points / (3 * len(REPORT_YEARS))


def _train_score(traded: np.ndarray, thresholds: Sequence[float]) -> float:
    """Return the fraction of model Sharpe, gain, and drawdown periods above thresholds."""
    points = sum(
        value is not None and value > threshold
        for years in REPORT_YEARS
        for value, threshold in zip(
            _period_metrics(traded, years), thresholds, strict=True,
        )
    )
    return points / (3 * len(REPORT_YEARS))


def _best_train_score_key(
    epoch: int, data: Mapping[str, Any], thresholds: Sequence[float],
) -> tuple[float, float, int]:
    values = np.asarray(data["traded_values"], dtype=float)
    return _train_score(values, thresholds), float(values[-1]), -epoch


def _best_beat_bh_key(epoch: int, report: Mapping[str, Any]) -> tuple[float, float, int]:
    return float(report["beat_BH_pct"]), float(report["traded"]["final_value"]), -epoch


def _fractional_value(cash: float, shares: dict[str, float], prices: dict[str, float]) -> float:
    value = cash
    for symbol, quantity in shares.items():
        price = prices[symbol]
        if not np.isfinite(price) or price <= 0:
            raise AccountingError(f"INVALID_HOLDING_PRICE: {symbol}")
        value += quantity * price
    return value


def _rebalance_fractional_bh(
    cash: float, shares: dict[str, float], symbols: tuple[str, ...],
    prices: dict[str, float], cost_rate: float,
) -> tuple[float, dict[str, float]]:
    if not 0 <= cost_rate < 1:
        raise AccountingError("BH transaction cost rate must be below 100%")
    for symbol in symbols:
        if not np.isfinite(prices[symbol]) or prices[symbol] <= 0:
            raise MarketDataError(f"unavailable BH execution price: {symbol}")
    value = _fractional_value(cash, shares, prices)
    held = {symbol: quantity * prices[symbol] for symbol, quantity in shares.items()}
    if not symbols:
        return value - cost_rate * sum(held.values()), {}
    target = set(symbols)
    universe = sorted(set(held) | target)

    def transaction_cost(remaining: float) -> float:
        allocation = remaining / len(symbols)
        return cost_rate * sum(
            abs((allocation if symbol in target else 0.0) - held.get(symbol, 0.0))
            for symbol in universe
        )

    low, high = 0.0, value
    for _ in range(64):
        middle = (low + high) / 2.0
        if middle + transaction_cost(middle) > value:
            high = middle
        else:
            low = middle
    allocation = low / len(symbols)
    return 0.0, {symbol: allocation / prices[symbol] for symbol in symbols}


def _executable_bh_symbols(
    eligible: Sequence[str], raw_prices: Mapping[str, float],
) -> tuple[str, ...]:
    executable = tuple(
        symbol
        for symbol in eligible
        if np.isfinite(raw_prices.get(symbol, float("nan")))
        and raw_prices[symbol] > 0
    )
    return executable if len(executable) >= 15 else ()


def _full_history_summary_values(
    label: str, seed: int, epoch: int, report: Mapping[str, Any],
) -> tuple[str, ...]:
    traded = report["traded"]
    bh = report["bh"]
    traded_sharpe = "-" if traded["sharpe"] is None else f"{traded['sharpe']:.3f}"
    bh_sharpe = "-" if bh["sharpe"] is None else f"{bh['sharpe']:.3f}"
    score = report["beat_bh_percent"]
    beat_bh = f"{score:.1f}%" if score is not None else "unavailable"
    train_score = report.get("train_score")
    return (
        label, str(seed), str(epoch), f"{int(float(traded['final_value'])):,}",
        traded_sharpe, f"{int(float(bh['final_value'])):,}", bh_sharpe,
        beat_bh, f"{float(report['beat_BH_pct']):.2f}%",
        "-" if train_score is None else f"{float(train_score):.3f}",
    )


def format_full_history_summary(label: str, seed: int, epoch: int, report: Mapping[str, Any]) -> str:
    (
        _, seed_value, epoch_value, traded, traded_sharpe, bh, bh_sharpe,
        beat_bh, beat_bh2, train_score,
    ) = _full_history_summary_values(label, seed, epoch, report)
    return (
        f"{label}: seed={seed_value} epoch={epoch_value} "
        f"traded={traded} sharpe={traded_sharpe} BH={bh} sharpe={bh_sharpe} "
        f"beat_BH={beat_bh} beat_BH2={beat_bh2} train_score={train_score}"
    )


def format_full_history_summary_table(
    scenarios: Sequence[tuple[str, int, int, Mapping[str, Any]]],
) -> list[str]:
    header = (
        "which best", "seed", "epoch", "final traded", "sharpe", "final BH",
        "sharpe", "beat_BH", "beat_BH2", "train_score",
    )
    rows = [header, *(_full_history_summary_values(*scenario) for scenario in scenarios)]
    widths = [max(len(row[index]) for row in rows) for index in range(len(header))]
    return [
        "  ".join(
            value.ljust(widths[index]) if index == 0 else value.rjust(widths[index])
            for index, value in enumerate(row)
        )
        for row in rows
    ]


def split_overlay_masks(
    training: np.ndarray, validation: np.ndarray,
    training_features: np.ndarray, validation_features: np.ndarray,
    lookback_sessions: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    def context(mask: np.ndarray, features: np.ndarray) -> np.ndarray:
        result = np.zeros(len(mask), dtype=bool)
        starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
        for start in starts:
            first = max(0, int(start) - lookback_sessions)
            result[first:start] |= features[first:start]
        return result

    training_context = context(training, training_features)
    validation_context = context(validation, validation_features)
    return training, training_context, validation, validation_context


def _add_split_overlay(
    axes: Any, dates: Sequence[date],
    overlay: tuple[Sequence[date], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    import matplotlib.dates as mdates
    import matplotlib.patches as mpatches

    source_dates, source_masks = overlay
    date_indexes = {value: index for index, value in enumerate(source_dates)}
    try:
        indexes = [date_indexes[value] for value in dates]
    except KeyError as exc:
        raise MarketDataError(f"plot date missing from split panel: {exc.args[0]}") from exc
    masks = tuple(mask[indexes] for mask in source_masks)
    labels = {
        "training": "Training dates",
        "training_context": "Training context",
        "validation": "Validation dates",
        "validation_context": "Validation context",
    }
    for mask, name in zip(
        masks,
        ("training", "training_context", "validation", "validation_context"),
        strict=True,
    ):
        indexes = np.flatnonzero(mask)
        if not indexes.size:
            continue
        segments: list[tuple[int, int]] = []
        start = previous = int(indexes[0])
        for raw_index in indexes[1:]:
            index = int(raw_index)
            if index != previous + 1:
                segments.append((start, previous + 1))
                start = index
            previous = index
        segments.append((start, previous + 1))
        for segment_number, (first, stop) in enumerate(segments):
            end = min(stop, len(dates) - 1)
            axes.add_patch(
                mpatches.Rectangle(
                    (float(mdates.date2num(dates[first])), 0.0),
                    max(
                        1.0,
                        float(mdates.date2num(dates[end]))
                        - float(mdates.date2num(dates[first])),
                    ),
                    0.065,
                    transform=axes.get_xaxis_transform(),
                    facecolor=SPLIT_COLORS[name],
                    edgecolor="none",
                    alpha=0.6 if name in ("training", "training_context") else 0.7,
                    label=labels[name] if segment_number == 0 else "_nolegend_",
                    zorder=1,
                )
            )


def _plot(
    path: Path, dates: list[date], traded: np.ndarray, bh: np.ndarray,
    config: ExperimentConfig, run_id: str, seed: int, epoch: int, score: float | None,
    *, development: np.ndarray | None = None, development_epoch: int | None = None,
    best_beat_bh: np.ndarray | None = None, best_beat_bh_epoch: int | None = None,
    best_train_score: np.ndarray | None = None,
    best_train_score_epoch: int | None = None,
    best_train_score_value: float | None = None,
    summary: Sequence[str] | None = None, other_histories: Sequence[np.ndarray] = (),
    probability_history: Sequence[tuple[date, Mapping[str, float]]] = (),
    target_horizon_sessions: int | None = None,
    target_threshold_percent: float | None = None,
    dynamic_exposure_values: Sequence[float | None] | None = None,
    dynamic_exposure_label: str | None = None,
    dynamic_cash_slot_fractions: Sequence[float | None] | None = None,
    json_path: Path | None = None,
    beat_bh_period_percent: float | None = None,
    train_score: float | None = None,
    holdings: tuple[date, Sequence[str]] | None = None,
    split_overlay: tuple[
        Sequence[date], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] | None = None,
) -> None:
    from matplotlib import colormaps, ticker
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import matplotlib.colors as mcolors
    import matplotlib.dates as mdates
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
    from matplotlib.transforms import Bbox, blended_transform_factory

    fig = Figure(figsize=(16, 12))
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0.08, 0.47, 0.84, 0.49))
    plot_dates = np.asarray(dates, dtype="datetime64[D]")
    scale = 10_000.0 / config.costs.initial_account_value
    plot_bh = bh * scale
    plot_traded = traded * scale
    for history in other_histories:
        ax.plot(plot_dates, history * scale, color="gray", linewidth=0.5, alpha=0.4,
                label="_nolegend_")
    ax.plot(plot_dates, plot_bh, color="red", label="BH")
    ax.plot(
        plot_dates, plot_traded, color="black",
        label=f"Best calibration (epoch {epoch})" if development is not None else "Traded",
    )
    plot_dynamic_exposure: np.ndarray | None = None
    if dynamic_exposure_values is not None:
        if len(dynamic_exposure_values) != len(dates):
            raise MarketDataError("dynamic exposure values do not match report dates")
        plot_dynamic_exposure = np.asarray(
            [
                np.nan if value is None else float(value) * scale
                for value in dynamic_exposure_values
            ],
            dtype=np.float64,
        )
        observed_dynamic = plot_dynamic_exposure[np.isfinite(plot_dynamic_exposure)]
        if (
            observed_dynamic.size == 0
            or not np.isfinite(observed_dynamic).all()
            or np.any(observed_dynamic <= 0)
        ):
            raise MarketDataError("dynamic exposure values must be finite and positive")
        ax.plot(
            plot_dates,
            plot_dynamic_exposure,
            color=DYNAMIC_EXPOSURE_COLOR,
            linestyle="-.",
            linewidth=1.8,
            label=dynamic_exposure_label or "Dynamic exposure",
        )
    if development is not None:
        ax.plot(
            plot_dates, development * scale, color="blue", linestyle="--",
            label=f"Best development (epoch {development_epoch})",
        )
    if best_beat_bh is not None:
        ax.plot(
            plot_dates, best_beat_bh * scale, color="green", linestyle=":",
            linewidth=2,
            label=f"Best beat_BH2 (epoch {best_beat_bh_epoch})",
        )
    if best_train_score is not None:
        ax.plot(
            plot_dates, best_train_score * scale, color="red", linestyle="-.",
            linewidth=2.5, zorder=5,
            label=(
                f"Best train_score (epoch {best_train_score_epoch}, "
                f"{best_train_score_value:.3f})"
            ),
        )
    ax.set_yscale("log")
    ax.set_ylim(7000, 1e10)
    ax.set_ylabel("Account value (normalized to $10,000)")
    if split_overlay is not None:
        _add_split_overlay(ax, dates, split_overlay)
    else:
        ax.text(0.01, 0.02, "Split overlay unavailable",
                transform=ax.transAxes, fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    ax.grid(True, axis="x", which="major", linewidth=1.0, alpha=0.65)
    ax.grid(True, axis="x", which="minor", linewidth=0.4, alpha=0.3)
    ax.legend(loc="upper left")
    score_label = f"{score:.1f}%" if score is not None else "unavailable"
    period_score_label = (
        f"{beat_bh_period_percent:.1f}%"
        if beat_bh_period_percent is not None else "unavailable"
    )
    train_score_label = f" | train_score {train_score:.3f}" if train_score is not None else ""
    ax.set_title(
        f"Exploratory full-history backtest | run {run_id} | seed {seed} | epoch {epoch}"
        f" | beat_BH {score_label} | beat_BH2 {period_score_label}"
        f"{train_score_label}"
        f" | final ${plot_traded[-1]:,.0f}"
    )
    note = (
        "Retrospective repaired marks (memory only)"
        if config.data.preprocess_backtest_prices else "Raw price marks"
    )
    ax.text(
        0.99, 0.98, f"{note}; raw trade quotes; bounded observed holding-price fallback",
        transform=ax.transAxes, va="top", ha="right", fontsize=8,
    )
    if holdings is not None:
        holdings_date, symbols = holdings
        symbols_label = ", ".join(symbols) if symbols else "(cash)"
        ax.text(
            0.015,
            1e8,
            f"stock holdings {holdings_date.isoformat()}:\n{symbols_label}",
            transform=blended_transform_factory(ax.transAxes, ax.transData),
            va="top",
            fontsize=ax.title.get_fontsize(),
        )
    plotted = [plot_traded, plot_bh, *(history * scale for history in other_histories)]
    if plot_dynamic_exposure is not None:
        plotted.append(plot_dynamic_exposure[np.isfinite(plot_dynamic_exposure)])
    if development is not None:
        plotted.append(development * scale)
    if best_beat_bh is not None:
        plotted.append(best_beat_bh * scale)
    if best_train_score is not None:
        plotted.append(best_train_score * scale)
    if min(values.min() for values in plotted) < 7000 or max(values.max() for values in plotted) > 1e10:
        ax.text(0.99, 0.02, "Values outside fixed axis are clipped",
                transform=ax.transAxes, ha="right", fontsize=8)
    def format_table_number(value: float | None, *, percent: bool = False) -> str:
        if value is None:
            return "-"
        scaled = value * 100 if percent else value
        if abs(scaled) >= 100_000:
            return f"{scaled:.2e}{'%' if percent else ''}"
        return f"{scaled:.1f}%" if percent else f"{scaled:.2f}"

    rows = []
    dynamic_table_pairs: list[tuple[int, int, str, str]] = []
    for years in REPORT_YEARS:
        def display(values: np.ndarray) -> list[str]:
            sharpe, annual, drawdown = _period_metrics(values, years)
            return [
                format_table_number(sharpe),
                format_table_number(annual, percent=True),
                format_table_number(drawdown, percent=True),
            ]

        row = [f"{years}y", *display(traded)]
        if plot_dynamic_exposure is not None:
            for column, dynamic_text in enumerate(display(plot_dynamic_exposure), start=1):
                dynamic_table_pairs.append((len(rows) + 1, column, row[column], dynamic_text))
        if development is not None:
            row.extend(display(development))
        if best_beat_bh is not None:
            row.extend(display(best_beat_bh))
        row.extend(display(bh))
        rows.append(row)
    table_ax = fig.add_axes((0.08, 0.115, 0.84, 0.19))
    table_ax.axis("off")
    if plot_dynamic_exposure is not None:
        table_ax.text(
            0, 1.04, "Traded / ", transform=table_ax.transAxes, fontsize=9,
        )
        table_ax.text(
            0.065, 1.04, "Dynamic exposure (blue); BH unchanged",
            transform=table_ax.transAxes, fontsize=9, color=DYNAMIC_EXPOSURE_COLOR,
        )
    table = table_ax.table(
        cellText=rows,
        colLabels=(
            ["Period"] + (
                ["Cal\nSharpe", "Cal\nannual", "Cal\navg DD"]
                if development is not None
                else ["Traded\nSharpe", "Traded\nannual", "Traded\navg DD"]
            )
            + (["Dev\nSharpe", "Dev\nannual", "Dev\navg DD"] if development is not None else [])
            + (["BH2\nSharpe", "BH2\nannual", "BH2\navg DD"] if best_beat_bh is not None else [])
            + ["BH\nSharpe", "BH\nannual", "BH\navg DD"]
        ),
        bbox=(0, 0, 1, 1),
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row_index, _), cell in table.get_celld().items():
        cell.get_text().set_color("black")
        cell.set_linewidth(0.35)
        if row_index == 0:
            cell.set_height(cell.get_height() * 1.3)
            cell.set_facecolor("#e0e0e0")
        elif row_index % 2 == 0:
            cell.set_facecolor("#f2f2f2")
    group_count = 2 + int(development is not None) + int(best_beat_bh is not None)
    column_count = 1 + 3 * group_count
    for boundary in range(1, column_count, 3):
        x = boundary / column_count
        table_ax.add_line(Line2D(
            (x, x), (0, 1), transform=table_ax.transAxes,
            color="black", linewidth=1.5, zorder=10,
        ))
    for points in (
        ((0, 0), (1, 0)),
        ((1, 0), (1, 1)),
        ((1, 1), (0, 1)),
        ((0, 1), (0, 0)),
    ):
        table_ax.add_line(Line2D(
            (points[0][0], points[1][0]),
            (points[0][1], points[1][1]),
            transform=table_ax.transAxes,
            color="black", linewidth=2.0, zorder=11,
        ))

    histogram_ax = fig.add_axes((0.08, 0.36, 0.84, 0.11), sharex=ax)
    histogram_ax.xaxis.set_major_locator(mdates.YearLocator(4))
    histogram_ax.xaxis.set_minor_locator(mdates.YearLocator())
    histogram_ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    histogram_dates = [value for value, _ in probability_history]
    histogram_values = np.zeros((
        len(PROBABILITY_BIN_EDGES) - 1, len(histogram_dates),
    ), dtype=int)
    for column, (_, probabilities) in enumerate(probability_history):
        histogram_values[:, column] = _bin_probabilities(probabilities)
    if histogram_dates:
        x_values = np.asarray(histogram_dates, dtype="datetime64[D]")
        gaps = np.diff(x_values).astype(float)
        typical_gap = float(np.median(gaps)) if gaps.size else 28.0
        x_edges = np.empty(len(x_values) + 1, dtype=float)
        x_numeric = np.asarray(x_values, dtype=float)
        x_edges[1:-1] = (x_numeric[:-1] + x_numeric[1:]) / 2.0
        if len(x_values) > 1:
            x_edges[0] = x_numeric[0] - (x_numeric[1] - x_numeric[0]) / 2
            x_edges[-1] = x_numeric[-1] + (x_numeric[-1] - x_numeric[-2]) / 2
        else:
            x_edges[0] = x_numeric[0] - typical_gap / 2
            x_edges[-1] = x_numeric[-1] + typical_gap / 2
        maximum = 3 * config.strategy.number_stocks
        histogram_display = np.minimum(histogram_values, maximum)
        colors = colormaps["viridis"].resampled(maximum + 1)
        band_colors = [(1.0, 1.0, 1.0, 1.0), *colors(np.arange(1, maximum + 1))]
        cmap = mcolors.ListedColormap(band_colors)
        norm = mcolors.BoundaryNorm(
            np.arange(-0.5, maximum + 1.5, 1.0), cmap.N,
        )
        mesh = histogram_ax.pcolormesh(
            x_edges, PROBABILITY_BIN_EDGES, histogram_display,
            cmap=cmap, norm=norm, shading="flat",
        )
        colorbar_ax = fig.add_axes((0.93, 0.37, 0.015, 0.09))
        colorbar = fig.colorbar(mesh, cax=colorbar_ax)
        colorbar.set_label(
            f"Eligible symbol count (capped at {maximum})"
        )
        colorbar.ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=8))
        histogram_ax.set_xlim(plot_dates[0], plot_dates[-1])
    histogram_ax.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
    histogram_ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.05))
    histogram_ax.tick_params(axis="y", labelsize=6)
    if target_horizon_sessions is not None and target_threshold_percent is not None:
        histogram_ax.set_ylabel(
            "Clipped raw-logit bins\n"
            f"Target: >= {target_threshold_percent:g}% / "
            f"{target_horizon_sessions} sessions",
            fontsize=7,
        )
    else:
        histogram_ax.set_ylabel("Clipped raw-logit bins")
    histogram_ax.grid(
        True, which="major", color="gray", linewidth=0.7, alpha=0.5,
    )
    histogram_ax.grid(True, which="minor", color="gray", linewidth=0.4, alpha=0.35)
    histogram_ax.grid(
        True, axis="x", which="major", color="gray", linewidth=1.0, alpha=0.65,
    )
    histogram_ax.axhline(
        config.strategy.minimum_selection_probability,
        color="red",
        linewidth=1.5,
        linestyle="--",
        zorder=3,
        label=(
            "Minimum selection probability: "
            f"{config.strategy.minimum_selection_probability:g}"
        ),
    )
    if dynamic_cash_slot_fractions is not None:
        if plot_dynamic_exposure is None:
            raise MarketDataError("cash-slot history requires dynamic exposure values")
        if len(dynamic_cash_slot_fractions) != len(dates):
            raise MarketDataError("cash-slot fractions do not match report dates")
        cash_fractions = np.asarray([
            np.nan if value is None else float(value)
            for value in dynamic_cash_slot_fractions
        ])
        observed_cash = cash_fractions[~np.isnan(cash_fractions)]
        if (
            not observed_cash.size or not np.isfinite(observed_cash).all()
            or np.any((observed_cash < 0) | (observed_cash > 1))
        ):
            raise MarketDataError("cash-slot fractions must be finite and in [0, 1]")
        histogram_ax.plot(
            plot_dates, cash_fractions, color=DYNAMIC_EXPOSURE_COLOR,
            drawstyle="steps-post", linewidth=1.5, zorder=4, clip_on=False,
            label="Cash slots (0 = 0%, 1 = 100%)",
        )
    histogram_ax.set_ylim(-0.015, 1.015)
    histogram_ax.legend(loc="upper left", fontsize=5, framealpha=0.7)
    ax.tick_params(axis="x", labelbottom=False)

    created = local_timestamp()
    json_path = (json_path or path.with_suffix(".json")).resolve()
    footer_lines = []
    if summary is not None:
        footer_lines.extend(("full-history exploratory:", *summary))
    footer_lines.extend(textwrap.wrap(f"Created (local): {created} | JSON: {json_path}", width=170))
    footer = fig.text(
        0.08, 0.105,
        "\n".join(footer_lines), fontsize=8, va="top", fontfamily="monospace",
    )
    canvas.draw()
    for row_index, column, black_text, blue_text in dynamic_table_pairs:
        cell = table[row_index, column]
        cell.get_text().set_text("")
        pair = HPacker(
            children=[
                TextArea(black_text, textprops={"color": "black", "size": 9}),
                TextArea(" / ", textprops={"color": "black", "size": 9}),
                TextArea(blue_text, textprops={"color": DYNAMIC_EXPOSURE_COLOR, "size": 9}),
            ],
            align="center", pad=0, sep=0,
        )
        table_ax.add_artist(AnnotationBbox(
            pair,
            (cell.get_x() + cell.get_width() / 2, cell.get_y() + cell.get_height() / 2),
            xycoords=table_ax.transAxes, frameon=False, pad=0,
        ))
    footer_box = footer.get_window_extent(canvas.get_renderer())
    available_width = 0.84 * fig.bbox.width
    available_height = 0.09 * fig.bbox.height
    footer.set_fontsize(8 * min(
        1.0, available_width / footer_box.width, available_height / footer_box.height,
    ))
    fig.savefig(path, dpi=150, bbox_inches=Bbox.from_extents(
        0, 0, fig.get_figwidth(), fig.get_figheight(),
    ))


def combine_full_history_reports(
    run_dir: Path, calibration: dict[str, Any], development: dict[str, Any],
    config: ExperimentConfig, run_id: str, seed: int,
    calibration_epoch: int, development_epoch: int,
    *, other_reports: Sequence[dict[str, Any]] = (),
    render_plot: bool = True,
    plot_path: Path | None = None,
    split_overlay: tuple[
        Sequence[date], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] | None = None,
) -> None:
    calibration_path = run_dir / calibration["data"]
    calibration_data = json.loads(calibration_path.read_text(encoding="utf-8"))
    development_data = (
        calibration_data if development["data"] == calibration["data"]
        else json.loads((run_dir / development["data"]).read_text(encoding="utf-8"))
    )
    if (
        calibration_data["dates"] != development_data["dates"]
        or calibration_data["bh_values"] != development_data["bh_values"]
    ):
        raise MarketDataError("full-history comparison dates or BH values differ")
    values = np.asarray(calibration_data["traded_values"], dtype=float)
    dev_values = np.asarray(development_data["traded_values"], dtype=float)
    bh = np.asarray(calibration_data["bh_values"], dtype=float)
    if values.shape != dev_values.shape or values.shape != bh.shape:
        raise MarketDataError("full-history comparison value shapes differ")
    candidates = [
        (calibration_epoch, calibration_data, calibration),
        (development_epoch, development_data, development),
    ]
    for report in other_reports:
        data = json.loads((run_dir / report["data"]).read_text(encoding="utf-8"))
        history = np.asarray(data["traded_values"], dtype=float)
        if (data["dates"] != calibration_data["dates"]
                or data["bh_values"] != calibration_data["bh_values"]
                or history.shape != values.shape):
            raise MarketDataError("full-history comparison dates, BH values or value shapes differ")
        candidates.append((int(data["selected_epoch"]), data, report))
    best_epoch, best_data, best_report = max(
        candidates, key=lambda item: _best_beat_bh_key(item[0], item[1])
    )
    thresholds = config.artifacts.score_threshold_sharpe_gain_dd
    train_epoch, train_data, train_report = max(
        candidates, key=lambda item: _best_train_score_key(item[0], item[1], thresholds)
    )
    train_values = np.asarray(train_data["traded_values"], dtype=float)
    best_train_score = _train_score(train_values, thresholds)
    other_histories = [
        np.asarray(data["traded_values"], dtype=float)
        for epoch, data, _ in candidates
        if epoch not in {calibration_epoch, development_epoch, best_epoch, train_epoch}
    ]
    if render_plot:
        _plot(
            plot_path or run_dir / calibration["plot"],
            [date.fromisoformat(item) for item in calibration_data["dates"]],
            values, bh, config, run_id, seed, calibration_epoch,
            calibration_data["beat_bh_percent"], development=dev_values,
            development_epoch=development_epoch,
            best_beat_bh=np.asarray(best_data["traded_values"], dtype=float),
            best_beat_bh_epoch=best_epoch,
            best_train_score=train_values,
            best_train_score_epoch=train_epoch,
            best_train_score_value=best_train_score,
            summary=format_full_history_summary_table(tuple(
                (
                    label, seed, epoch,
                    {
                        **data,
                        "train_score": _train_score(
                            np.asarray(data["traded_values"], dtype=float), thresholds,
                        ),
                    },
                )
                for label, epoch, data in (
                    ("devel score", development_epoch, development_data),
                    ("cali score", calibration_epoch, calibration_data),
                    ("beat_BH2", best_epoch, best_data),
                    ("train_score", train_epoch, train_data),
                )
            )),
            other_histories=other_histories,
            probability_history=[
                (
                    date.fromisoformat(month["fill_date"]),
                    month.get("eligible_probabilities", {}),
                )
                for month in calibration_data.get("months", ())
            ],
            target_horizon_sessions=calibration_data.get("target_horizon_sessions"),
            target_threshold_percent=calibration_data.get("target_threshold_percent"),
            json_path=calibration_path,
            beat_bh_period_percent=float(calibration_data["beat_BH_pct"]),
            holdings=(
                (
                    date.fromisoformat(calibration_data["months"][-1]["fill_date"]),
                    calibration_data["months"][-1].get("traded_symbols", ()),
                )
                if calibration_data.get("months") else None
            ),
            split_overlay=split_overlay,
        )
    calibration_data["development_comparison"] = {
        "epoch": development_epoch,
        "traded_values": development_data["traded_values"],
        "traded": development_data["traded"],
        "beat_bh_percent": development_data["beat_bh_percent"],
        "source_data": development["data"],
    }
    calibration_data["beat_BH2_comparison"] = {
        "epoch": best_epoch,
        "beat_BH_pct": best_data["beat_BH_pct"],
        "traded_values": best_data["traded_values"],
        "source_data": best_report["data"],
    }
    calibration_data["best_train_score_comparison"] = {
        "epoch": train_epoch,
        "train_score": best_train_score,
        "traded_values": train_data["traded_values"],
        "source_data": train_report["data"],
    }
    atomic_write_json(calibration_path, calibration_data)


def _csv_train_score(row: Mapping[str, str], thresholds: Sequence[float]) -> float:
    points = 0
    for years in REPORT_YEARS:
        for metric, threshold in zip(
            ("sharpe", "annualized_gain", "average_drawdown"),
            thresholds,
            strict=True,
        ):
            try:
                value = float(row.get(f"model_{metric}_{years}y") or "nan")
            except ValueError:
                continue
            points += value > threshold
    return points / (3 * len(REPORT_YEARS))


def write_full_history_csv(
    run_dir: Path, run_id: str, seed: int, reports: Sequence[dict[str, Any]],
    calibration_epoch: int, development_epoch: int,
    *, config: ExperimentConfig, combined_plot: Path | None = None,
) -> None:
    seed_label = (
        f"w_{seed}"
        if config.training.fixed_withheld_symbols_path is not None
        else str(seed)
    )
    config_fields = (
        "lookback_sessions", "horizon_sessions", "threshold_percent",
        "minimum_selection_probability", "number_stocks",
        "withheld_stock_fraction", "fixed_withheld_symbols_path", "train_start_year",
        "train_end_year", "val_start_year", "val_end_year",
        "adaptive_threshold_enabled", "adaptive_threshold_increase",
        "adaptive_threshold_decrease", "adaptive_threshold_patience",
        "adaptive_threshold_minimum",
    )
    fields = [
        "datetime_local", "run_id", "json_file", "backtest_plot_path", *config_fields,
        "seed", "epoch", "best_calibration",
        "best_development", "final_value", "bh_final_value", "beat_bh_percent",
        "beat_BH_pct", "train_score",
    ]
    fields.extend(
        f"{portfolio}_{metric}_{years}y"
        for portfolio in ("model", "bh") for years in REPORT_YEARS
        for metric in ("sharpe", "annualized_gain", "average_drawdown")
    )
    added_fields = ("withheld_stock_fraction", "fixed_withheld_symbols_path", "train_score")
    pre_train_score_fields = [field for field in fields if field not in added_fields]
    previous_fields = [
        field for field in pre_train_score_fields
        if field not in ("val_start_year", "val_end_year")
    ]
    legacy_fields = [
        "datetime_local", "run_id", "json_file", "seed", "epoch", "best_calibration",
        "best_development", "final_value", "bh_final_value", "beat_bh_percent",
        "beat_BH_pct",
    ] + [
        f"{portfolio}_{metric}_{years}y"
        for years in REPORT_YEARS for portfolio in ("model", "bh")
        for metric in ("sharpe", "annualized_gain", "average_drawdown")
    ]
    path = run_dir.parent / "full-history-epochs.csv"
    epoch_rows = {}
    for report in reports:
        data = json.loads((run_dir / report["data"]).read_text(encoding="utf-8"))
        epoch_rows[int(data["selected_epoch"])] = (report, data)
    existing: list[dict[str, Any]] = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames not in (
                fields, pre_train_score_fields, previous_fields, legacy_fields,
            ):
                raise MarketDataError("full-history CSV schema does not match")
            existing = [
                row for row in reader
                if not (
                    row["run_id"] == run_id
                    and row["seed"] == seed_label
                    and int(row["epoch"]) in epoch_rows
                )
            ]
            if reader.fieldnames != fields:
                for row in existing:
                    row["train_score"] = _csv_train_score(
                        row, config.artifacts.score_threshold_sharpe_gain_dd,
                    )
    fixed_path = config.training.fixed_withheld_symbols_path
    if fixed_path is None:
        fixed_path_label = ""
    else:
        try:
            fixed_path_label = fixed_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            fixed_path_label = str(fixed_path)
    rows = []
    for epoch, (report, data) in epoch_rows.items():
        plot_created = report.get("plot_created", config.artifacts.epoch_backtest_plots is True)
        row: dict[str, Any] = {
            "datetime_local": local_timestamp(),
            "run_id": run_id, "json_file": report["data"],
            "backtest_plot_path": (
                str((run_dir / report["plot"]).resolve())
                if plot_created
                else str(combined_plot.resolve()) if combined_plot is not None else ""
            ),
            "seed": seed_label, "epoch": epoch, "best_calibration": epoch == calibration_epoch,
            "best_development": epoch == development_epoch,
            "final_value": data["traded"]["final_value"],
            "bh_final_value": data["bh"]["final_value"], "beat_bh_percent": data["beat_bh_percent"],
        }
        row.update({
            name: getattr(config.strategy if hasattr(config.strategy, name) else config.training, name)
            for name in config_fields
        })
        row["fixed_withheld_symbols_path"] = fixed_path_label
        period_metrics = {}
        for years in REPORT_YEARS:
            for portfolio, key in (("model", "traded_values"), ("bh", "bh_values")):
                period_metrics[(portfolio, years)] = _period_metrics(
                    np.asarray(data[key], dtype=float), years,
                )
                for metric, value in zip(
                    ("sharpe", "annualized_gain", "average_drawdown"),
                    period_metrics[(portfolio, years)], strict=True,
                ):
                    row[f"{portfolio}_{metric}_{years}y"] = value
        row["beat_BH_pct"] = data["beat_BH_pct"]
        row["train_score"] = _train_score(
            np.asarray(data["traded_values"], dtype=float),
            config.artifacts.score_threshold_sharpe_gain_dd,
        )
        rows.append(row)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(existing + rows)
    atomic_write_bytes(path, output.getvalue().encode("utf-8"))


class _FullHistoryPrices:
    def __init__(self, panel: MarketPanel, inputs: _FullHistoryInputs) -> None:
        self.panel = panel
        self.inputs = inputs
        self.events: dict[tuple[str, str, str, str], _FallbackEvent] = {}
        self.pending: dict[str, set[str]] = {"traded": set(), "bh": set()}
        self.holding_starts: dict[str, dict[str, int]] = {"traded": {}, "bh": {}}

    def resolve(
        self, index: int, holdings: Mapping[str, float], *,
        portfolio: str, purpose: str, allow_bridge: bool = True,
    ) -> dict[str, float]:
        matrix = self.inputs.prices if purpose == "mark" else self.panel.adjusted_close
        resolved = _resolve_prices(
            self.panel, matrix, index, holdings, self.inputs.calendar,
            portfolio=portfolio, purpose=purpose, allow_bridge=allow_bridge,
            holding_starts=self.holding_starts[portfolio],
        )
        self.pending[portfolio].update(resolved.bridged)
        for event in resolved.fallbacks:
            key = (portfolio, event["purpose"], event["valuation_date"], event["symbol"])
            self.events[key] = event
        return resolved.prices

    def record_rebalance(
        self, index: int, old: Mapping[str, float], new: Mapping[str, float],
        raw_prices: Mapping[str, float], *, portfolio: str, fractional: bool,
    ) -> None:
        _validate_report_quantities(
            old, new, raw_prices, self.pending[portfolio], portfolio=portfolio,
            fill_date=self.panel.dates[index], fractional=fractional,
        )
        previous_starts = self.holding_starts[portfolio]
        self.holding_starts[portfolio] = {
            symbol: previous_starts[symbol] if symbol in old else index
            for symbol in new
        }
        self.pending[portfolio].clear()


def _simulate_full_history(
    panel: MarketPanel, config: ExperimentConfig, trainer: ReinforceTrainer,
    seed: int, epoch: int, *, prepared_inputs: _FullHistoryInputs | None = None,
    target_threshold_percent: float | None = None,
) -> dict[str, Any]:
    inputs = prepared_inputs or prepare_full_history_inputs(panel, config)
    if (
        inputs.panel is not panel or inputs.lookback != config.strategy.lookback_sessions
        or inputs.tolerance != config.strategy.repeat_return_atol
        or inputs.maximum_repeated_sessions != config.strategy.maximum_repeated_sessions_per_month
        or inputs.preprocessing_enabled != config.data.preprocess_backtest_prices
    ):
        raise MarketDataError("shared full-history inputs do not match panel/configuration")
    eligible_by_fill = inputs.eligible_by_fill
    valid_fills = [fill for fill, (_, eligible) in eligible_by_fill.items() if len(eligible) >= 15]
    if not valid_fills:
        return {"status": "unavailable", "reason": "no month has 15 eligible stocks"}

    start = valid_fills[0]
    prices = _FullHistoryPrices(panel, inputs)
    traded = PortfolioState(config.costs.initial_account_value, {}, config.costs.initial_account_value)
    bh_cash = config.costs.initial_account_value
    bh_shares: dict[str, float] = {}
    prior_turnover = 0.0
    dates = [panel.dates[start - 1]]
    traded_values = [config.costs.initial_account_value]
    bh_values = [config.costs.initial_account_value]
    months: list[dict[str, Any]] = []
    for index in range(start, len(panel.dates)):
        raw_prices = dict(zip(panel.symbols, panel.adjusted_close[index], strict=True))
        if index in eligible_by_fill:
            decision_index, eligible = eligible_by_fill[index]
            decision_date = panel.dates[decision_index]
            fill_date = panel.dates[index]
            if len(eligible) >= 15:
                decision = inputs.decision(decision_index, eligible)
                selection = _predict_selection(
                    trainer,
                    panel,
                    config,
                    decision_date,
                    fill_date,
                    eligible,
                    portfolio_state=traded, prior_turnover=prior_turnover,
                    prepared_decision=decision, universe_size=len(panel.symbols),
                )
            else:
                selection = no_trade(
                    (), config.strategy.number_stocks,
                    decision_date=decision_date, fill_date=fill_date,
                )
            t_prices = prices.resolve(
                index, traded.shares,
                portfolio="traded", purpose="execution",
            )
            b_prices = prices.resolve(
                index, bh_shares,
                portfolio="bh", purpose="execution",
            )
            t_result = rebalance(
                traded, selection, t_prices,
                commission_bps=config.costs.commission_bps,
                slippage_bps=config.costs.slippage_bps,
                impact_bps=config.costs.impact_bps,
            )
            if t_result.status == "EXECUTION_DATA_UNAVAILABLE":
                raise MarketDataError(f"unavailable execution prices on {fill_date}")
            bh_target = _executable_bh_symbols(eligible, raw_prices)
            next_bh_cash, next_bh_shares = _rebalance_fractional_bh(
                bh_cash,
                bh_shares,
                bh_target,
                b_prices,
                (config.costs.commission_bps + config.costs.slippage_bps
                 + config.costs.impact_bps) / 10000.0,
            )
            prices.record_rebalance(
                index, traded.shares, t_result.state.shares, raw_prices,
                portfolio="traded", fractional=False,
            )
            prices.record_rebalance(
                index, bh_shares, next_bh_shares, raw_prices,
                portfolio="bh", fractional=True,
            )
            traded = t_result.state
            bh_cash, bh_shares = next_bh_cash, next_bh_shares
            prior_turnover = t_result.turnover
            months.append({
                "decision_date": decision_date.isoformat(), "fill_date": fill_date.isoformat(),
                "bh_candidates": len(eligible), "bh_holdings": len(bh_shares),
                "traded_symbols": list(traded.shares),
                "eligible_probabilities": (
                    dict(selection.eligible_probabilities)
                    if selection.eligible_probabilities is not None else {}
                ),
                "eligible_logits": (
                    dict(selection.eligible_logits)
                    if selection.eligible_logits is not None else {}
                ),
                "start_index": len(dates) - 1,
            })
        t_marks = prices.resolve(
            index, traded.shares,
            portfolio="traded", purpose="mark", allow_bridge=index not in eligible_by_fill,
        )
        b_marks = prices.resolve(
            index, bh_shares,
            portfolio="bh", purpose="mark", allow_bridge=index not in eligible_by_fill,
        )
        dates.append(panel.dates[index])
        traded_values.append(mark_to_market(traded, t_marks))
        bh_values.append(_fractional_value(bh_cash, bh_shares, b_marks))
    if len(dates) < 2:
        return {"status": "unavailable", "reason": "fewer than two daily observations"}
    traded_array = np.asarray(traded_values)
    bh_array = np.asarray(bh_values)
    total_points = 0
    compared = 0
    for i, month in enumerate(months):
        begin = month.pop("start_index")
        end = months[i + 1]["start_index"] if i + 1 < len(months) else len(dates) - 1
        if end <= begin:
            month["comparison"] = None
            continue
        t = _risk_metrics(traded_array[begin : end + 1])
        b = _risk_metrics(bh_array[begin : end + 1])
        points = (
            int(t["profit"] > b["profit"])
            + int(t["sortino"] > b["sortino"])
            + int(t["average_drawdown"] > b["average_drawdown"])
        )
        total_points += points
        compared += 1
        month["comparison"] = {"traded": t, "bh": b, "points": points}
    score = 100.0 * total_points / (3 * compared) if compared else None
    beat_bh_period_percent = _beat_bh_period_percent(traded_array, bh_array)
    train_score = _train_score(traded_array, config.artifacts.score_threshold_sharpe_gain_dd)
    return {
        "status": "completed", "exploratory_full_history": True,
        "seed": seed, "selected_epoch": epoch,
        "dates": [value.isoformat() for value in dates],
        "traded_values": traded_values, "bh_values": bh_values,
        "traded": {**_risk_metrics(traded_array), "final_value": float(traded_array[-1])},
        "bh": {**_risk_metrics(bh_array), "final_value": float(bh_array[-1])},
        "beat_bh_points": total_points, "beat_bh_months": compared,
        "beat_bh_percent": score, "beat_BH_pct": beat_bh_period_percent,
        "train_score": train_score,
        "months": months,
        "target_horizon_sessions": config.strategy.horizon_sessions,
        "target_threshold_percent": target_threshold_percent,
        "price_preprocessing": inputs.preprocessing, "price_fallbacks": list(prices.events.values()),
    }


def report_full_history(
    panel: MarketPanel, config: ExperimentConfig, trainer: ReinforceTrainer,
    run_dir: Path, run_id: str, seed: int, epoch: int,
    *, prepared_inputs: _FullHistoryInputs | None = None, render_plot: bool | str = True,
    report_stem: str | None = None,
    precomputed_result: Mapping[str, Any] | None = None,
    split_overlay: tuple[
        Sequence[date], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] | None = None,
    target_threshold_percent: float | None = None,
    dynamic_exposure_values: Mapping[date, float] | None = None,
    dynamic_exposure_label: str | None = None,
    dynamic_exposure_fit_end_year: int | None = None,
    dynamic_cash_slot_fractions: Mapping[date, float] | None = None,
) -> dict[str, Any]:
    if precomputed_result is None:
        result = _simulate_full_history(
            panel, config, trainer, seed, epoch, prepared_inputs=prepared_inputs,
            target_threshold_percent=target_threshold_percent,
        )
    else:
        result = dict(precomputed_result)
        if result.get("status") != "completed":
            raise MarketDataError("precomputed full-history report is not completed")
        if result.get("seed") != seed or result.get("selected_epoch") != epoch:
            raise MarketDataError("precomputed full-history report has the wrong checkpoint")
        report_dates = result.get("dates")
        if (
            not isinstance(report_dates, list)
            or not report_dates
            or report_dates[-1] != panel.dates[-1].isoformat()
            or len(result.get("traded_values", ())) != len(report_dates)
            or len(result.get("bh_values", ())) != len(report_dates)
        ):
            raise MarketDataError(
                "precomputed full-history report does not match the panel date range"
            )
    if result["status"] != "completed":
        return result
    if dynamic_exposure_values is not None:
        if dynamic_exposure_fit_end_year is None:
            raise MarketDataError("dynamic exposure fit end year is required")
        report_dates = [date.fromisoformat(value) for value in result["dates"]]
        aligned_values = [
            (
                float(dynamic_exposure_values[value])
                if value in dynamic_exposure_values else None
            )
            for value in report_dates
        ]
        if any(value is not None and (not np.isfinite(value) or value <= 0)
               for value in aligned_values):
            raise MarketDataError("dynamic exposure values must be finite and positive")
        result["dynamic_exposure_values"] = aligned_values
        result["dynamic_exposure_label"] = dynamic_exposure_label or "Dynamic exposure"
        result["dynamic_exposure_fit_end_year"] = dynamic_exposure_fit_end_year
        result["dynamic_exposure_exploratory_full_history"] = True
    if dynamic_cash_slot_fractions is not None:
        if "dynamic_exposure_values" not in result:
            raise MarketDataError("cash-slot history requires dynamic exposure values")
        cash_values = [
            (
                float(dynamic_cash_slot_fractions[date.fromisoformat(value)])
                if date.fromisoformat(value) in dynamic_cash_slot_fractions else None
            )
            for value in result["dates"]
        ]
        if any(
            value is not None and (not np.isfinite(value) or not 0 <= value <= 1)
            for value in cash_values
        ):
            raise MarketDataError("cash-slot fractions must be finite and in [0, 1]")
        result["dynamic_cash_slot_fractions"] = cash_values
    train_score = result["train_score"]
    score = result["beat_bh_percent"]
    beat_bh_period_percent = result["beat_BH_pct"]
    months = result["months"]
    dates = [date.fromisoformat(value) for value in result["dates"]]
    traded_array = np.asarray(result["traded_values"])
    bh_array = np.asarray(result["bh_values"])
    plot_created = (
        train_score > config.artifacts.score_min_train_score
        if render_plot == "score" else render_plot is True
    )
    if report_stem is not None and (
        not report_stem
        or any(
            not (character.isascii() and (character.isalnum() or character in "-_."))
            for character in report_stem
        )
    ):
        raise MarketDataError("full-history report stem must be a safe filename stem")
    stem = report_stem or f"full-history-seed-{seed}-epoch-{epoch:05d}"
    if plot_created:
        _plot(
            run_dir / f"{stem}.png", dates, traded_array, bh_array,
            config, run_id, seed, epoch, score,
            probability_history=[
                (
                    date.fromisoformat(month["fill_date"]),
                    month["eligible_probabilities"],
                )
                for month in months
            ],
            target_horizon_sessions=config.strategy.horizon_sessions,
            target_threshold_percent=target_threshold_percent,
            dynamic_exposure_values=(
                result.get("dynamic_exposure_values")
            ),
            dynamic_exposure_label=result.get("dynamic_exposure_label"),
            dynamic_cash_slot_fractions=result.get("dynamic_cash_slot_fractions"),
            beat_bh_period_percent=beat_bh_period_percent,
            train_score=train_score,
            holdings=(
                (
                    date.fromisoformat(months[-1]["fill_date"]),
                    months[-1]["traded_symbols"],
                )
                if months else None
            ),
            split_overlay=split_overlay,
        )
    atomic_write_json(run_dir / f"{stem}.json", result)
    return {
        "status": "completed", "plot": f"{stem}.png", "data": f"{stem}.json",
        "traded": result["traded"], "bh": result["bh"], "beat_bh_percent": score,
        "beat_BH_pct": beat_bh_period_percent, "train_score": train_score,
        "plot_created": plot_created,
    }
