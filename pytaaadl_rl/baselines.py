"""Small deterministic portfolio-selection baselines."""

from __future__ import annotations

from datetime import date
from random import Random
from types import MappingProxyType
from typing import Sequence

import numpy as np

from .data import MarketPanel, canonical_symbol
from .selection import Selection


def _selection(
    symbols: Sequence[str],
    number_stocks: int,
    *,
    decision_date: date | None = None,
    fill_date: date | None = None,
) -> Selection:
    ordered = tuple(canonical_symbol(symbol) for symbol in symbols)
    if number_stocks < 1:
        raise ValueError("number_stocks must be positive")
    if len(ordered) > number_stocks:
        raise ValueError("baseline cannot select more than number_stocks")
    count = len(ordered)
    selected_probabilities = (1.0,) * count
    cash_slots = number_stocks - count
    return Selection(
        ordered_symbols=ordered,
        selected_count=count,
        probabilities=selected_probabilities,
        conceptual_slot_weights=tuple(1.0 / number_stocks for _ in ordered),
        cash_slots=cash_slots,
        cash_weight=cash_slots / number_stocks,
        desired_integer_shares=MappingProxyType({}),
        decision_date=decision_date,
        fill_date=fill_date,
        status="ALL_CASH" if count == 0 else "SELECTED",
        number_stocks=number_stocks,
    )


def lexicographic_top_k(
    eligible_symbols: Sequence[str],
    number_stocks: int,
    *,
    decision_date: date | None = None,
    fill_date: date | None = None,
) -> Selection:
    return _selection(
        sorted(canonical_symbol(symbol) for symbol in eligible_symbols)[:number_stocks],
        number_stocks,
        decision_date=decision_date,
        fill_date=fill_date,
    )


def random_top_k(
    eligible_symbols: Sequence[str],
    number_stocks: int,
    seed: int,
    *,
    decision_date: date | None = None,
    fill_date: date | None = None,
) -> Selection:
    eligible = sorted(canonical_symbol(symbol) for symbol in eligible_symbols)
    rng = Random(seed)
    sampled = tuple(rng.sample(eligible, min(number_stocks, len(eligible))))
    return _selection(
        sampled,
        number_stocks,
        decision_date=decision_date,
        fill_date=fill_date,
    )


def no_trade(
    eligible_symbols: Sequence[str],
    number_stocks: int,
    *,
    decision_date: date | None = None,
    fill_date: date | None = None,
) -> Selection:
    del eligible_symbols
    return _selection(
        (),
        number_stocks,
        decision_date=decision_date,
        fill_date=fill_date,
    )


def momentum_12_1(
    panel: MarketPanel,
    decision_index: int,
    number_stocks: int,
    eligible_symbols: Sequence[str] | None = None,
) -> Selection:
    """Select positive 12-month momentum excluding the latest 21 sessions."""
    eligible = (
        set(canonical_symbol(symbol) for symbol in eligible_symbols)
        if eligible_symbols is not None
        else set(panel.universe_symbols)
    )
    if decision_index < 252:
        return no_trade(tuple(sorted(eligible)), number_stocks)
    ranked: list[tuple[float, str]] = []
    for column, symbol in enumerate(panel.symbols):
        if symbol not in eligible:
            continue
        start = panel.adjusted_close[decision_index - 252, column]
        end = panel.adjusted_close[decision_index - 21, column]
        if np.isfinite(start) and np.isfinite(end) and start > 0 and end > 0:
            momentum = end / start - 1.0
            if momentum > 0:
                ranked.append((momentum, symbol))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    chosen = ranked[:number_stocks]
    return _selection(
        [symbol for _, symbol in chosen],
        number_stocks,
        decision_date=panel.dates[decision_index],
        fill_date=panel.dates[decision_index + 1]
        if decision_index + 1 < len(panel.dates)
        else None,
    )


def eligible_universe_equal_weight(
    eligible_symbols: Sequence[str],
    *,
    decision_date: date | None = None,
    fill_date: date | None = None,
) -> Selection:
    symbols = tuple(sorted(canonical_symbol(symbol) for symbol in eligible_symbols))
    return _selection(
        symbols,
        max(1, len(symbols)),
        decision_date=decision_date,
        fill_date=fill_date,
    )
