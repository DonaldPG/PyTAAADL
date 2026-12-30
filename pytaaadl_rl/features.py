"""Point-in-time features, eligibility, and exact session-index labels."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np
from torch import Tensor

from .data import MarketDataError, MarketPanel, canonical_symbol
from .splits import _permission_array, _segment_permission_array

FEATURE_NAMES = (
    "return_1",
    "return_5",
    "return_21",
    "return_63",
    "return_252",
    "distance_ma_21",
    "distance_ma_63",
    "distance_ma_252",
    "volatility_21",
)


@dataclass(frozen=True, slots=True)
class MonthlyDecision:
    decision_date: date
    fill_date: date
    eligible_symbols: tuple[str, ...]
    feature_tensor: np.ndarray

    @property
    def date(self) -> date:
        return self.decision_date


@dataclass(frozen=True, slots=True)
class LabelSample:
    decision_date: date
    fill_date: date
    endpoint_date: date
    values: tuple[tuple[str, float], ...]

    @property
    def labels(self) -> dict[str, float]:
        return dict(self.values)


@dataclass(frozen=True, slots=True)
class FeatureNormalizer:
    """Channel-wise statistics fitted only from the caller's training tensors."""

    mean: np.ndarray
    scale: np.ndarray

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float32)
        scale = np.asarray(self.scale, dtype=np.float32)
        if mean.shape != (len(FEATURE_NAMES),) or scale.shape != mean.shape:
            raise ValueError(f"normalizer statistics must have shape ({len(FEATURE_NAMES)},)")
        if not np.all(np.isfinite(mean)):
            raise ValueError("normalizer means must be finite")
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError("normalizer scales must be finite and positive")
        mean.setflags(write=False)
        scale.setflags(write=False)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "scale", scale)

    @classmethod
    def fit(
        cls,
        tensors: Sequence[np.ndarray | Tensor] | np.ndarray | Tensor,
    ) -> FeatureNormalizer:
        """Fit over all symbol/session observations in the training folds."""
        if hasattr(tensors, "detach"):
            arrays = [np.asarray(tensors.detach().cpu().numpy())]
        elif isinstance(tensors, np.ndarray):
            arrays = [np.asarray(tensors)]
        else:
            arrays = [
                np.asarray(value.detach().cpu().numpy())
                if hasattr(value, "detach")
                else np.asarray(value)
                for value in tensors
            ]
        if not arrays:
            raise ValueError("at least one training feature tensor is required")
        flattened: list[np.ndarray] = []
        for tensor in arrays:
            if tensor.ndim != 3 or tensor.shape[-1] != len(FEATURE_NAMES):
                raise ValueError(
                    "feature tensors must have shape (symbols, sessions, 9)"
                )
            if tensor.shape[0] == 0 or tensor.shape[1] == 0:
                continue
            if not np.all(np.isfinite(tensor)):
                raise ValueError("training feature tensors must be finite")
            flattened.append(np.asarray(tensor, dtype=np.float64).reshape(-1, 9))
        if not flattened:
            raise ValueError("training feature tensors contain no observations")
        observations = np.concatenate(flattened, axis=0)
        mean = observations.mean(axis=0)
        scale = observations.std(axis=0)
        scale = np.where(scale > np.finfo(np.float64).eps, scale, 1.0)
        return cls(mean=mean, scale=scale)

    def transform(self, tensor: np.ndarray | Tensor) -> np.ndarray | Tensor:
        """Normalize a feature tensor without mutating it or its fitted state."""
        if hasattr(tensor, "detach"):
            if tensor.ndim != 3 or tensor.shape[-1] != len(FEATURE_NAMES):
                raise ValueError("feature tensor must have shape (symbols, sessions, 9)")
            return (
                tensor
                - tensor.new_tensor(self.mean, device=tensor.device)
            ) / tensor.new_tensor(self.scale, device=tensor.device)
        array = np.asarray(tensor)
        if array.ndim != 3 or array.shape[-1] != len(FEATURE_NAMES):
            raise ValueError("feature tensor must have shape (symbols, sessions, 9)")
        if not np.all(np.isfinite(array)):
            raise ValueError("feature tensor must be finite")
        return (array - self.mean) / self.scale

    def __call__(self, tensor: np.ndarray | Tensor) -> np.ndarray | Tensor:
        return self.transform(tensor)

    def state_dict(self) -> dict[str, list[float]]:
        return {
            "mean": self.mean.astype(float).tolist(),
            "scale": self.scale.astype(float).tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Sequence[float]]) -> FeatureNormalizer:
        if set(state) != {"mean", "scale"}:
            raise ValueError("normalizer state must contain mean and scale")
        return cls(np.asarray(state["mean"]), np.asarray(state["scale"]))


FeatureNormalizationStats = FeatureNormalizer


def fit_feature_normalizer(
    training_tensors: Sequence[np.ndarray | Tensor] | np.ndarray | Tensor,
) -> FeatureNormalizer:
    """Fit feature statistics from training-fold observations only."""
    return FeatureNormalizer.fit(training_tensors)


def monthly_decision_indexes(
    panel: MarketPanel, permitted_sessions: Sequence[bool] | None = None
) -> tuple[tuple[int, int], ...]:
    """Return first-session decision and immediately following fill indexes."""
    permitted = _permission_array(len(panel.dates), permitted_sessions)
    result: list[tuple[int, int]] = []
    previous_month: tuple[int, int] | None = None
    for index, value in enumerate(panel.dates):
        month = (value.year, value.month)
        if previous_month != month:
            if (
                index + 1 < len(panel.dates)
                and permitted[index]
                and permitted[index + 1]
            ):
                result.append((index, index + 1))
            previous_month = month
    return tuple(result)


def monthly_decisions_and_fills(
    panel: MarketPanel, permitted_sessions: Sequence[bool] | None = None
) -> tuple[tuple[date, date], ...]:
    return tuple(
        (panel.dates[decision], panel.dates[fill])
        for decision, fill in monthly_decision_indexes(panel, permitted_sessions)
    )


def contiguous_history_eligible(
    panel: MarketPanel,
    decision_index: int,
    lookback_sessions: int,
    *,
    permitted_sessions: Sequence[bool] | None = None,
) -> bool:
    if decision_index < 0 or decision_index >= len(panel.dates):
        raise IndexError("decision_index outside panel")
    if lookback_sessions < 1:
        raise ValueError("lookback_sessions must be positive")
    required = (lookback_sessions - 1) + 252
    start = decision_index - required
    if start < 0:
        return False
    permitted = _permission_array(len(panel.dates), permitted_sessions)
    return bool(permitted[start : decision_index + 1].all())


def eligibility_at_decision(
    panel: MarketPanel,
    decision_index: int,
    lookback_sessions: int,
    *,
    permitted_sessions: Sequence[bool] | None = None,
    withheld_symbols: Sequence[str] = (),
    maximum_repeated_sessions_per_month: int = 5,
    repeat_return_atol: float = 1e-12,
) -> tuple[str, ...]:
    """Apply actual-history, decision-price, and withholding rules."""
    if not contiguous_history_eligible(
        panel, decision_index, lookback_sessions, permitted_sessions=permitted_sessions
    ):
        return ()
    required = (lookback_sessions - 1) + 252
    start = decision_index - required
    withheld = {canonical_symbol(symbol) for symbol in withheld_symbols}
    universe = set(panel.universe_symbols)
    excluded_months = panel.repeated_price_month_exclusions(
        maximum_repeated_sessions=maximum_repeated_sessions_per_month,
        atol=repeat_return_atol,
        through_date=panel.dates[decision_index],
        permitted_sessions=_segment_permission_array(
            len(panel.dates), permitted_sessions, decision_index,
        ),
    )
    decision_date = panel.dates[decision_index]
    if decision_date.month == 1:
        prior_month = (decision_date.year - 1, 12)
    else:
        prior_month = (decision_date.year, decision_date.month - 1)
    eligible: list[str] = []
    for column, symbol in enumerate(panel.symbols):
        if symbol not in universe or symbol in withheld:
            continue
        if (decision_date.year, decision_date.month, symbol) in excluded_months:
            continue
        if (*prior_month, symbol) in excluded_months:
            continue
        history = panel.adjusted_close[start : decision_index + 1, column]
        if np.all(np.isfinite(history)) and np.all(history > 0):
            eligible.append(symbol)
    return tuple(eligible)


def _feature_window(prices: np.ndarray) -> np.ndarray:
    result = np.empty((1, len(FEATURE_NAMES)), dtype=np.float64)
    result[0, :5] = [prices[-1] / prices[-period - 1] - 1.0 for period in (1, 5, 21, 63, 252)]
    result[0, 5] = prices[-1] / prices[-21:].mean() - 1.0
    result[0, 6] = prices[-1] / prices[-63:].mean() - 1.0
    result[0, 7] = prices[-1] / prices[-252:].mean() - 1.0
    daily = prices[1:] / prices[:-1] - 1.0
    result[0, 8] = daily[-21:].std(ddof=0) * np.sqrt(252.0)
    return result


def build_monthly_decision(
    panel: MarketPanel,
    decision_index: int,
    lookback_sessions: int,
    *,
    permitted_sessions: Sequence[bool] | None = None,
    withheld_symbols: Sequence[str] = (),
    maximum_repeated_sessions_per_month: int = 5,
    repeat_return_atol: float = 1e-12,
    eligible_symbols: Sequence[str] | None = None,
    feature_prices: np.ndarray | None = None,
) -> MonthlyDecision:
    if decision_index + 1 >= len(panel.dates):
        raise MarketDataError("decision has no next-session fill")
    prices = panel.adjusted_close if feature_prices is None else np.asarray(
        feature_prices, dtype=np.float64
    )
    if prices.shape != panel.shape:
        raise MarketDataError("feature_prices must have the same shape as the market panel")
    if np.any(np.isinf(prices)) or np.any(np.isfinite(prices) & (prices <= 0)):
        raise MarketDataError("feature_prices must be positive or missing")
    permitted = _permission_array(len(panel.dates), permitted_sessions)
    if not permitted[decision_index : decision_index + 2].all():
        raise MarketDataError("decision and fill must be in the same permitted segment")
    if eligible_symbols is None:
        eligible = eligibility_at_decision(
            panel,
            decision_index,
            lookback_sessions,
            permitted_sessions=permitted_sessions,
            withheld_symbols=withheld_symbols,
            maximum_repeated_sessions_per_month=maximum_repeated_sessions_per_month,
            repeat_return_atol=repeat_return_atol,
        )
    else:
        eligible = tuple(eligible_symbols)
        if (
            len(set(eligible)) != len(eligible)
            or any(symbol not in panel.symbols for symbol in eligible)
            or not contiguous_history_eligible(
                panel, decision_index, lookback_sessions,
                permitted_sessions=permitted_sessions,
            )
        ):
            raise MarketDataError("invalid explicit eligibility for monthly decision")
    tensor = np.empty((len(eligible), lookback_sessions, len(FEATURE_NAMES)))
    earliest = decision_index - ((lookback_sessions - 1) + 252)
    column_by_symbol = {symbol: index for index, symbol in enumerate(panel.symbols)}
    for row, symbol in enumerate(eligible):
        history = prices[:, column_by_symbol[symbol]]
        if not np.all(np.isfinite(history[earliest : decision_index + 1])) or np.any(
            history[earliest : decision_index + 1] <= 0
        ):
            raise MarketDataError(f"invalid feature history for {symbol}")
        for local_index, session_index in enumerate(
            range(decision_index - lookback_sessions + 1, decision_index + 1)
        ):
            feature_start = session_index - 252
            if feature_start < earliest:
                raise MarketDataError("feature window crosses the required warmup")
            tensor[row, local_index] = _feature_window(
                history[feature_start : session_index + 1]
            )[0]
    if not np.all(np.isfinite(tensor)):
        raise MarketDataError("non-finite feature generated")
    return MonthlyDecision(
        decision_date=panel.dates[decision_index],
        fill_date=panel.dates[decision_index + 1],
        eligible_symbols=eligible,
        feature_tensor=tensor,
    )


def threshold_labels(
    panel: MarketPanel,
    horizon_sessions: int,
    threshold: float,
    *,
    permitted_sessions: Sequence[bool] | None = None,
    symbols: Sequence[str] | None = None,
    maximum_repeated_sessions_per_month: int = 5,
    repeat_return_atol: float = 1e-12,
) -> tuple[LabelSample, ...]:
    """Create fill-to-exact-endpoint labels, excluding every incomplete month."""
    if horizon_sessions < 1:
        raise ValueError("horizon_sessions must be positive")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    permitted = _permission_array(len(panel.dates), permitted_sessions)
    chosen = (
        panel.universe_symbols
        if symbols is None
        else tuple(sorted(canonical_symbol(symbol) for symbol in symbols))
    )
    if len(chosen) != len(set(chosen)):
        raise MarketDataError("label symbols contain duplicates")
    unknown = sorted(set(chosen) - set(panel.symbols))
    if unknown:
        raise MarketDataError(f"label symbols absent from panel: {', '.join(unknown)}")
    positions = {symbol: panel.symbols.index(symbol) for symbol in chosen}
    samples: list[LabelSample] = []
    for decision, fill in monthly_decision_indexes(panel):
        endpoint = fill + horizon_sessions
        if endpoint >= len(panel.dates):
            continue
        if not permitted[decision : endpoint + 1].all():
            continue
        excluded_months = panel.repeated_price_month_exclusions(
            maximum_repeated_sessions=maximum_repeated_sessions_per_month,
            atol=repeat_return_atol,
            permitted_sessions=_segment_permission_array(len(panel.dates), permitted, decision),
        )
        values: list[tuple[str, float]] = []
        for symbol in chosen:
            if any(
                (session_date.year, session_date.month, symbol) in excluded_months
                for session_date in panel.dates[fill : endpoint + 1]
            ):
                continue
            column = positions[symbol]
            initial = panel.adjusted_close[fill, column]
            final = panel.adjusted_close[endpoint, column]
            if (
                np.isfinite(initial)
                and initial > 0
                and np.isfinite(final)
                and final > 0
            ):
                values.append((symbol, float((final / initial - 1.0) >= threshold)))
        samples.append(
            LabelSample(
                panel.dates[decision],
                panel.dates[fill],
                panel.dates[endpoint],
                tuple(values),
            )
        )
    return tuple(samples)
