"""Normative strict-threshold probability selection."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from operator import index
from types import MappingProxyType
from typing import Mapping, Sequence

from .data import MarketDataError, canonical_symbol


@dataclass(frozen=True, slots=True)
class ProbabilityPrediction:
    probabilities: Mapping[str, float]
    model_version: str
    run_version: str = ""
    logits: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        normalized: dict[str, float] = {}
        for raw_symbol, raw_probability in self.probabilities.items():
            symbol = canonical_symbol(raw_symbol)
            if symbol in normalized:
                raise MarketDataError(f"duplicate predicted symbol {symbol}")
            probability = float(raw_probability)
            if not isfinite(probability) or probability < 0 or probability > 1:
                raise MarketDataError(f"invalid probability for {symbol}: {probability}")
            normalized[symbol] = probability
        object.__setattr__(
            self, "probabilities", MappingProxyType(dict(sorted(normalized.items())))
        )
        if self.logits is not None:
            normalized_logits: dict[str, float] = {}
            for raw_symbol, raw_logit in self.logits.items():
                symbol = canonical_symbol(raw_symbol)
                if symbol in normalized_logits:
                    raise MarketDataError(f"duplicate logit symbol {symbol}")
                logit = float(raw_logit)
                if not isfinite(logit):
                    raise MarketDataError(f"invalid logit for {symbol}: {logit}")
                normalized_logits[symbol] = logit
            if normalized_logits.keys() != normalized.keys():
                raise MarketDataError("logit symbols must match probability symbols")
            object.__setattr__(
                self, "logits", MappingProxyType(dict(sorted(normalized_logits.items())))
            )
        if not self.model_version:
            raise ValueError("model_version cannot be empty")


@dataclass(frozen=True, slots=True)
class Selection:
    ordered_symbols: tuple[str, ...]
    selected_count: int
    probabilities: tuple[float, ...]
    conceptual_slot_weights: tuple[float, ...]
    cash_slots: int
    cash_weight: float
    desired_integer_shares: Mapping[str, int] | None
    decision_date: date | None
    fill_date: date | None
    status: str
    number_stocks: int
    eligible_probabilities: Mapping[str, float] | None = None
    eligible_logits: Mapping[str, float] | None = None
    exposure_probability: float | None = None
    exposure_entropy: float | None = None

    def __post_init__(self) -> None:
        if self.number_stocks < 1:
            raise ValueError("number_stocks must be positive")
        normalized = tuple(canonical_symbol(symbol) for symbol in self.ordered_symbols)
        if normalized != self.ordered_symbols or len(set(normalized)) != len(normalized):
            raise MarketDataError("selected symbols must be canonical and unique")
        if self.selected_count != len(self.ordered_symbols):
            raise ValueError("selected_count does not match ordered symbols")
        if self.selected_count > self.number_stocks:
            raise ValueError("selected_count exceeds number_stocks")
        if len(self.probabilities) != self.selected_count:
            raise ValueError("one probability is required per selected symbol")
        if len(self.conceptual_slot_weights) != self.selected_count:
            raise ValueError("one conceptual slot weight is required per selection")
        if any(
            not isfinite(probability) or probability < 0 or probability > 1
            for probability in self.probabilities
        ):
            raise MarketDataError("selected probabilities must be finite and in [0, 1]")
        if any(not isfinite(weight) or weight < 0 for weight in self.conceptual_slot_weights):
            raise MarketDataError("conceptual slot weights must be finite and nonnegative")
        if self.cash_slots < 0:
            raise ValueError("cash_slots cannot be negative")
        if self.cash_slots + self.selected_count != self.number_stocks:
            raise ValueError("selected and cash slots must sum to number_stocks")
        if not isfinite(self.cash_weight) or abs(
            self.cash_weight - self.cash_slots / self.number_stocks
        ) > 1e-12:
            raise ValueError("cash_weight does not match cash_slots")
        if self.eligible_probabilities is not None:
            normalized_probabilities: dict[str, float] = {}
            for raw_symbol, raw_probability in self.eligible_probabilities.items():
                symbol = canonical_symbol(raw_symbol)
                probability = float(raw_probability)
                if symbol in normalized_probabilities:
                    raise MarketDataError(f"duplicate eligible probability for {symbol}")
                if not isfinite(probability) or probability < 0 or probability > 1:
                    raise MarketDataError(
                        f"eligible probability for {symbol} must be finite and in [0, 1]"
                    )
                normalized_probabilities[symbol] = probability
            object.__setattr__(
                self,
                "eligible_probabilities",
                MappingProxyType(dict(sorted(normalized_probabilities.items()))),
            )
        if self.eligible_logits is not None:
            normalized_logits: dict[str, float] = {}
            for raw_symbol, raw_logit in self.eligible_logits.items():
                symbol = canonical_symbol(raw_symbol)
                logit = float(raw_logit)
                if symbol in normalized_logits:
                    raise MarketDataError(f"duplicate eligible logit for {symbol}")
                if not isfinite(logit):
                    raise MarketDataError(
                        f"eligible logit for {symbol} must be finite"
                    )
                normalized_logits[symbol] = logit
            if self.eligible_probabilities is None:
                raise ValueError("eligible logits require eligible probabilities")
            if normalized_logits.keys() != self.eligible_probabilities.keys():
                raise ValueError("eligible logit symbols must match probabilities")
            object.__setattr__(
                self,
                "eligible_logits",
                MappingProxyType(dict(sorted(normalized_logits.items()))),
            )
        if self.desired_integer_shares is not None:
            desired: dict[str, int] = {}
            for symbol, quantity in self.desired_integer_shares.items():
                normalized_symbol = canonical_symbol(symbol)
                try:
                    normalized_quantity = index(quantity)
                except TypeError as exc:
                    raise MarketDataError(
                        "desired shares must be nonnegative integers"
                    ) from exc
                if normalized_quantity < 0:
                    raise MarketDataError("desired shares must be nonnegative integers")
                desired[normalized_symbol] = normalized_quantity
            object.__setattr__(self, "desired_integer_shares", MappingProxyType(desired))
        for name in ("exposure_probability", "exposure_entropy"):
            value = getattr(self, name)
            if value is not None and (not isfinite(value) or value < 0):
                raise MarketDataError(
                    f"{name} must be finite and nonnegative"
                )
        if (
            self.exposure_probability is not None
            and self.exposure_probability > 1
        ):
            raise MarketDataError("exposure_probability must be in [0, 1]")

    @property
    def symbols(self) -> tuple[str, ...]:
        return self.ordered_symbols

    @property
    def all_cash(self) -> bool:
        return self.status == "ALL_CASH"


def select_probabilities(
    prediction: ProbabilityPrediction,
    eligible_symbols: Sequence[str],
    *,
    minimum_selection_probability: float = 0.5,
    number_stocks: int = 7,
    decision_date: date | None = None,
    fill_date: date | None = None,
) -> Selection:
    """Apply the stable, strict-threshold top-K rule from the plan."""
    if number_stocks < 1:
        raise ValueError("number_stocks must be positive")
    if not isfinite(minimum_selection_probability):
        raise ValueError("minimum_selection_probability must be finite")
    eligible = tuple(sorted(canonical_symbol(symbol) for symbol in eligible_symbols))
    if len(eligible) != len(set(eligible)):
        raise MarketDataError("eligible symbols contain duplicates")
    missing = sorted(set(eligible) - set(prediction.probabilities))
    if missing:
        raise MarketDataError(f"missing probability predictions for {', '.join(missing)}")
    extra = sorted(set(prediction.probabilities) - set(eligible))
    if extra:
        raise MarketDataError(f"probabilities include ineligible symbols: {', '.join(extra)}")

    candidates = [
        (symbol, prediction.probabilities[symbol])
        for symbol in eligible
        if prediction.probabilities[symbol] > minimum_selection_probability
    ]
    candidates.sort(key=lambda item: (-item[1], item[0]))
    chosen = candidates[: min(number_stocks, len(candidates))]
    symbols = tuple(symbol for symbol, _ in chosen)
    probabilities = tuple(probability for _, probability in chosen)
    selected_count = len(symbols)
    cash_slots = number_stocks - selected_count
    return Selection(
        ordered_symbols=symbols,
        selected_count=selected_count,
        probabilities=probabilities,
        conceptual_slot_weights=tuple(1.0 / number_stocks for _ in symbols),
        cash_slots=cash_slots,
        cash_weight=cash_slots / number_stocks,
        desired_integer_shares=None,
        decision_date=decision_date,
        fill_date=fill_date,
        status="ALL_CASH" if selected_count == 0 else "SELECTED",
        number_stocks=number_stocks,
        eligible_probabilities=prediction.probabilities,
        eligible_logits=prediction.logits,
    )


def select_exposure(
    prediction: ProbabilityPrediction,
    eligible_symbols: Sequence[str],
    *,
    exposure_slots: int,
    number_stocks: int = 7,
    decision_date: date | None = None,
    fill_date: date | None = None,
    exposure_probability: float | None = None,
    exposure_entropy: float | None = None,
) -> Selection:
    """Decode a fixed exposure count and rank eligible stocks by raw logit."""
    if prediction.logits is None:
        raise MarketDataError("learned exposure selection requires raw logits")
    if number_stocks < 1:
        raise ValueError("number_stocks must be positive")
    if exposure_slots < 0 or exposure_slots > number_stocks:
        raise ValueError("exposure_slots must be between zero and number_stocks")
    eligible = tuple(sorted(canonical_symbol(symbol) for symbol in eligible_symbols))
    if len(eligible) != len(set(eligible)):
        raise MarketDataError("eligible symbols contain duplicates")
    missing = sorted(set(eligible) - set(prediction.probabilities))
    extra = sorted(set(prediction.probabilities) - set(eligible))
    if missing:
        raise MarketDataError(f"missing probability predictions for {', '.join(missing)}")
    if extra:
        raise MarketDataError(f"probabilities include ineligible symbols: {', '.join(extra)}")
    selected_count = min(exposure_slots, len(eligible))
    if selected_count != exposure_slots:
        raise MarketDataError(
            "learned exposure slots exceed executable stock support"
        )
    ranked = sorted(eligible, key=lambda symbol: (-prediction.logits[symbol], symbol))
    symbols = tuple(ranked[:selected_count])
    return Selection(
        ordered_symbols=symbols,
        selected_count=selected_count,
        probabilities=tuple(prediction.probabilities[symbol] for symbol in symbols),
        conceptual_slot_weights=tuple(1.0 / number_stocks for _ in symbols),
        cash_slots=number_stocks - selected_count,
        cash_weight=(number_stocks - selected_count) / number_stocks,
        desired_integer_shares=None,
        decision_date=decision_date,
        fill_date=fill_date,
        status="ALL_CASH" if selected_count == 0 else "SELECTED",
        number_stocks=number_stocks,
        eligible_probabilities=prediction.probabilities,
        eligible_logits=prediction.logits,
        exposure_probability=exposure_probability,
        exposure_entropy=exposure_entropy,
    )
