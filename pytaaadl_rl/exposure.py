"""Ordinal dual-score exposure decisions and reporting helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from .data import canonical_symbol
from .full_history import _risk_metrics
from .selection import Selection

MetricValue = float | int | str | None

EXPOSURE_FEATURE_NAMES = (
    "long_raw_median",
    "inverse_raw_median",
    "long_z_q10",
    "long_z_median",
    "long_z_q90",
    "inverse_z_q10",
    "inverse_z_median",
    "inverse_z_q90",
    "paired_z_diff_q10",
    "paired_z_diff_median",
    "paired_z_diff_q90",
    "inverse_beats_long_fraction",
    "long_selected_mean_z",
    "inverse_selected_mean_z",
    "long_selected_fraction",
    "inverse_selected_fraction",
    "selected_top_k_jaccard",
    "eligible_universe_fraction",
)


@dataclass(frozen=True, slots=True)
class AggregateFeatures:
    names: tuple[str, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.names) != len(self.values):
            raise ValueError("feature names and values must have equal lengths")
        if not all(isfinite(value) for value in self.values):
            raise ValueError("aggregate features must be finite")


@dataclass(frozen=True, slots=True)
class OrdinalTargets:
    labels: np.ndarray
    utility: np.ndarray
    cut_points: np.ndarray


def _normalized_scores(scores: Mapping[str, float]) -> dict[str, float]:
    normalized: dict[str, float] = {}
    for raw_symbol, raw_score in scores.items():
        symbol = canonical_symbol(raw_symbol)
        score = float(raw_score)
        if symbol in normalized:
            raise ValueError(f"duplicate normalized score for {symbol}")
        if not isfinite(score):
            raise ValueError(f"score for {symbol} must be finite")
        normalized[symbol] = score
    if not normalized:
        raise ValueError("score maps cannot be empty")
    return normalized


def _standardize(values: np.ndarray) -> np.ndarray:
    scale = float(values.std())
    if scale <= np.finfo(np.float64).eps:
        return np.zeros_like(values)
    return (values - float(values.mean())) / scale


def _quantiles(values: np.ndarray) -> tuple[float, float, float]:
    result = np.quantile(values, (0.10, 0.50, 0.90))
    return tuple(float(value) for value in result)


def aggregate_dual_scores(
    long_logits: Mapping[str, float],
    inverse_logits: Mapping[str, float],
    long_selected: Sequence[str],
    inverse_selected: Sequence[str],
    *,
    universe_size: int,
) -> AggregateFeatures:
    """Create same-date matched-score aggregates without using future data."""
    long = _normalized_scores(long_logits)
    inverse = _normalized_scores(inverse_logits)
    if long.keys() != inverse.keys():
        raise ValueError("long and inverse score maps must contain identical symbols")
    if universe_size < len(long) or universe_size < 1:
        raise ValueError("universe_size must cover the matched score set")

    symbols = tuple(sorted(long))
    long_values = np.asarray([long[symbol] for symbol in symbols])
    inverse_values = np.asarray([inverse[symbol] for symbol in symbols])
    long_z = _standardize(long_values)
    inverse_z = _standardize(inverse_values)
    long_z_by_symbol = dict(zip(symbols, long_z, strict=True))
    inverse_z_by_symbol = dict(zip(symbols, inverse_z, strict=True))
    difference = inverse_z - long_z

    selected_long = tuple(canonical_symbol(symbol) for symbol in long_selected)
    selected_inverse = tuple(canonical_symbol(symbol) for symbol in inverse_selected)
    if (
        len(set(selected_long)) != len(selected_long)
        or len(set(selected_inverse)) != len(selected_inverse)
        or any(symbol not in long for symbol in (*selected_long, *selected_inverse))
    ):
        raise ValueError("selected symbols must be unique members of the matched set")

    union = set(selected_long) | set(selected_inverse)
    jaccard = (
        len(set(selected_long) & set(selected_inverse)) / len(union)
        if union else 0.0
    )
    long_selected_mean = (
        float(np.mean([long_z_by_symbol[symbol] for symbol in selected_long]))
        if selected_long else 0.0
    )
    inverse_selected_mean = (
        float(np.mean([inverse_z_by_symbol[symbol] for symbol in selected_inverse]))
        if selected_inverse else 0.0
    )
    long_q = _quantiles(long_z)
    inverse_q = _quantiles(inverse_z)
    diff_q = _quantiles(difference)
    values = (
        float(np.median(long_values)),
        float(np.median(inverse_values)),
        *long_q,
        *inverse_q,
        *diff_q,
        float(np.mean(inverse_z > long_z)),
        long_selected_mean,
        inverse_selected_mean,
        len(selected_long) / max(1, len(long)),
        len(selected_inverse) / max(1, len(inverse)),
        jaccard,
        len(long) / universe_size,
    )
    return AggregateFeatures(EXPOSURE_FEATURE_NAMES, tuple(values))


def _percentile_ranks(values: np.ndarray) -> np.ndarray:
    ordered = np.sort(values, kind="stable")
    left = np.searchsorted(ordered, values, side="left")
    right = np.searchsorted(ordered, values, side="right")
    ranks = (left + right - 1) / 2.0
    return ranks / (len(values) - 1) if len(values) > 1 else np.full(1, 0.5)


def _reference_percentile_ranks(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    ordered = np.sort(reference, kind="stable")
    left = np.searchsorted(ordered, values, side="left")
    right = np.searchsorted(ordered, values, side="right")
    ranks = (left + right - 1) / 2.0
    if len(reference) == 1:
        return np.full(len(values), 0.5)
    return np.clip(ranks / (len(reference) - 1), 0.0, 1.0)


def fit_ordinal_targets(
    next_month_returns: Sequence[float],
    mean_daily_drawdowns: Sequence[float],
    *,
    levels: int,
) -> OrdinalTargets:
    """Build fit-only equal-weight return / inverse-drawdown ordinal labels."""
    returns = np.asarray(next_month_returns, dtype=np.float64)
    drawdowns = np.asarray(mean_daily_drawdowns, dtype=np.float64)
    if returns.ndim != 1 or drawdowns.shape != returns.shape or not returns.size:
        raise ValueError("returns and drawdowns must be nonempty matching vectors")
    if levels < 2:
        raise ValueError("levels must be at least two")
    if not np.isfinite(returns).all() or not np.isfinite(drawdowns).all():
        raise ValueError("fit outcomes must be finite")
    if np.any(drawdowns > 1e-12):
        raise ValueError("mean daily drawdowns cannot be positive")

    utility = 0.5 * (
        _percentile_ranks(returns) + _percentile_ranks(drawdowns)
    )
    cut_points = np.quantile(
        utility,
        np.arange(1, levels, dtype=np.float64) / levels,
        method="linear",
    )
    labels = np.searchsorted(cut_points, utility, side="right").astype(np.int64)
    labels.setflags(write=False)
    utility.setflags(write=False)
    cut_points.setflags(write=False)
    return OrdinalTargets(labels, utility, cut_points)


def apply_ordinal_cut_points(
    next_month_returns: Sequence[float],
    mean_daily_drawdowns: Sequence[float],
    fit_returns: np.ndarray,
    fit_mean_daily_drawdowns: np.ndarray,
    cut_points: Sequence[float],
) -> np.ndarray:
    """Map evaluation outcomes using only percentiles and cut points from fit."""
    returns = np.asarray(next_month_returns, dtype=np.float64)
    drawdowns = np.asarray(mean_daily_drawdowns, dtype=np.float64)
    fit_return_values = np.asarray(fit_returns, dtype=np.float64)
    fit_drawdown_values = np.asarray(fit_mean_daily_drawdowns, dtype=np.float64)
    cuts = np.asarray(cut_points, dtype=np.float64)
    if (
        returns.ndim != 1
        or drawdowns.shape != returns.shape
        or fit_return_values.ndim != 1
        or fit_drawdown_values.shape != fit_return_values.shape
        or fit_return_values.size == 0
        or cuts.ndim != 1
        or not cuts.size
    ):
        raise ValueError("evaluation outcomes and fit references have invalid shapes")
    if not all(
        np.isfinite(values).all()
        for values in (
            returns, drawdowns, fit_return_values, fit_drawdown_values, cuts
        )
    ):
        raise ValueError("ordinal outcomes and cut points must be finite")
    if (
        np.any(drawdowns > 1e-12)
        or np.any(fit_drawdown_values > 1e-12)
        or np.any(np.diff(cuts) < 0)
    ):
        raise ValueError("drawdowns or ordinal cut points are invalid")
    utility = 0.5 * (
        _reference_percentile_ranks(returns, fit_return_values)
        + _reference_percentile_ranks(
            drawdowns, fit_drawdown_values
        )
    )
    return np.searchsorted(cuts, utility, side="right").astype(np.int64)


@dataclass(slots=True)
class OrdinalExposureController:
    """Low-capacity cumulative-logit controller with fit-only normalization."""

    levels: int
    regularization: float
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    threshold_models: tuple[LogisticRegression, ...]

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        labels: Sequence[int],
        *,
        levels: int,
        regularization: float = 1.0,
    ) -> OrdinalExposureController:
        values = np.asarray(features, dtype=np.float64)
        targets = np.asarray(labels, dtype=np.int64)
        if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
            raise ValueError("controller features must be a nonempty matrix")
        if targets.shape != (values.shape[0],):
            raise ValueError("controller labels must match the feature rows")
        if not np.isfinite(values).all():
            raise ValueError("controller features must be finite")
        if levels < 2 or not np.isfinite(regularization) or regularization <= 0:
            raise ValueError("levels and regularization are invalid")
        if np.any(targets < 0) or np.any(targets >= levels):
            raise ValueError("controller labels are outside the exposure levels")

        mean = values.mean(axis=0)
        scale = values.std(axis=0)
        scale = np.where(scale > np.finfo(np.float64).eps, scale, 1.0)
        normalized = (values - mean) / scale
        models: list[LogisticRegression] = []
        for boundary in range(levels - 1):
            binary_targets = (targets > boundary).astype(np.int8)
            if np.unique(binary_targets).size != 2:
                raise ValueError(
                    f"fit labels do not span ordinal boundary {boundary}"
                )
            model = LogisticRegression(
                C=regularization,
                class_weight="balanced",
                max_iter=1000,
                random_state=0,
                solver="lbfgs",
            )
            model.fit(normalized, binary_targets)
            models.append(model)
        mean.setflags(write=False)
        scale.setflags(write=False)
        return cls(levels, regularization, mean, scale, tuple(models))

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[1] != self.feature_mean.size:
            raise ValueError("prediction features have the wrong shape")
        if not np.isfinite(values).all():
            raise ValueError("prediction features must be finite")
        normalized = (values - self.feature_mean) / self.feature_scale
        survival = np.column_stack(
            [model.predict_proba(normalized)[:, 1] for model in self.threshold_models]
        )
        survival = np.minimum.accumulate(np.clip(survival, 0.0, 1.0), axis=1)
        probabilities = np.empty((len(values), self.levels), dtype=np.float64)
        probabilities[:, 0] = 1.0 - survival[:, 0]
        probabilities[:, 1:-1] = survival[:, :-1] - survival[:, 1:]
        probabilities[:, -1] = survival[:, -1]
        probabilities = np.maximum(probabilities, 0.0)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        return probabilities

    def decide(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        probabilities = self.predict_proba(features)
        return np.argmax(probabilities, axis=1), probabilities


def selection_for_held_slots(selection: Selection, held_slots: int) -> Selection:
    """Keep the original top-K order and fill only the requested 1/11 slots."""
    if held_slots < 0 or held_slots > selection.number_stocks:
        raise ValueError("held_slots must be between zero and number_stocks")
    selected = min(held_slots, selection.selected_count)
    symbols = selection.ordered_symbols[:selected]
    probabilities = selection.probabilities[:selected]
    return Selection(
        ordered_symbols=symbols,
        selected_count=selected,
        probabilities=probabilities,
        conceptual_slot_weights=tuple(1.0 / selection.number_stocks for _ in symbols),
        cash_slots=selection.number_stocks - selected,
        cash_weight=(selection.number_stocks - selected) / selection.number_stocks,
        desired_integer_shares=None,
        decision_date=selection.decision_date,
        fill_date=selection.fill_date,
        status="ALL_CASH" if not selected else "SELECTED",
        number_stocks=selection.number_stocks,
        eligible_probabilities=selection.eligible_probabilities,
        eligible_logits=selection.eligible_logits,
    )


def rolling_year_end_metrics(
    dates: Sequence[date],
    values: Sequence[float],
    *,
    start_date: date,
    end_date: date,
    window_sessions: int = 3 * 252,
) -> tuple[dict[str, MetricValue], ...]:
    """Compute one daily-risk snapshot per year-end with a full trailing window."""
    dates_tuple = tuple(dates)
    series = np.asarray(values, dtype=np.float64)
    if len(dates_tuple) != len(series) or len(series) < 2:
        raise ValueError("dates and values must have matching daily observations")
    if window_sessions < 1:
        raise ValueError("window_sessions must be positive")
    if any(left >= right for left, right in zip(dates_tuple, dates_tuple[1:])):
        raise ValueError("daily metric dates must be strictly increasing")
    if not np.isfinite(series).all() or np.any(series <= 0):
        raise ValueError("daily account values must be finite and positive")
    if end_date < start_date:
        raise ValueError("end_date must not precede start_date")

    reports: list[dict[str, MetricValue]] = []
    for year in range(start_date.year, end_date.year + 1):
        year_indexes = [
            index for index, value in enumerate(dates_tuple)
            if value.year == year and value <= end_date
        ]
        if not year_indexes:
            continue
        end_index = year_indexes[-1]
        start_index = end_index - window_sessions
        if start_index < 0 or dates_tuple[start_index] < start_date:
            continue
        metrics = _risk_metrics(series[start_index : end_index + 1])
        reports.append({
            "end_year": year,
            "window_start": dates_tuple[start_index].isoformat(),
            "window_end": dates_tuple[end_index].isoformat(),
            "maximum_drawdown": float(
                np.min(
                    series[start_index : end_index + 1]
                    / np.maximum.accumulate(series[start_index : end_index + 1])
                    - 1.0
                )
            ),
            **metrics,
        })
    return tuple(reports)


def comparison_ratio(
    candidate: Sequence[Mapping[str, MetricValue]],
    reference: Sequence[Mapping[str, MetricValue]],
    *,
    metric: str,
) -> tuple[float | None, int]:
    """Return the strict win fraction and its valid year-end denominator."""
    reference_by_year = {int(row["end_year"]): row for row in reference}
    comparisons: list[tuple[float, float]] = []
    for row in candidate:
        other = reference_by_year.get(int(row["end_year"]))
        if other is None:
            continue
        left, right = row.get(metric), other.get(metric)
        if (
            isinstance(left, (int, float))
            and isinstance(right, (int, float))
            and isfinite(float(left))
            and isfinite(float(right))
        ):
            comparisons.append((float(left), float(right)))
    if not comparisons:
        return None, 0
    return sum(left > right for left, right in comparisons) / len(comparisons), len(comparisons)
