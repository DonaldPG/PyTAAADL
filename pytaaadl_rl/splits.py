"""Session permission, interval, and pseudo-price contracts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from .data import MarketDataError, MarketPanel


@dataclass(frozen=True, slots=True)
class SessionSegment:
    """Inclusive, maximal consecutive range in the original session index."""

    start: int
    stop: int

    @property
    def as_slice(self) -> slice:
        return slice(self.start, self.stop + 1)


def _permission_array(size: int, permitted_sessions: Sequence[bool] | None) -> np.ndarray:
    if permitted_sessions is None:
        return np.ones(size, dtype=bool)
    permitted = np.asarray(permitted_sessions, dtype=bool)
    if permitted.ndim != 1 or permitted.size != size:
        raise ValueError("permitted_sessions must be one boolean per source session")
    return permitted


def contiguous_segments(
    session_count: int, permitted_sessions: Sequence[bool] | None = None
) -> tuple[SessionSegment, ...]:
    """Partition permitted sessions without ever crossing an omitted index."""
    if session_count < 0:
        raise ValueError("session_count cannot be negative")
    permitted = _permission_array(session_count, permitted_sessions)
    segments: list[SessionSegment] = []
    start: int | None = None
    for index, allowed in enumerate(permitted):
        if allowed and start is None:
            start = index
        if start is not None and (not allowed or index == session_count - 1):
            stop = index if allowed else index - 1
            segments.append(SessionSegment(start, stop))
            start = None
    return tuple(segments)


def _segment_permission_array(
    size: int, permitted_sessions: Sequence[bool] | None, index: int,
) -> np.ndarray:
    permitted = _permission_array(size, permitted_sessions)
    if index < 0 or index >= size or not permitted[index]:
        raise ValueError("index must identify a permitted session")
    start = index
    while start > 0 and permitted[start - 1]:
        start -= 1
    stop = index + 1
    while stop < size and permitted[stop]:
        stop += 1
    result = np.zeros(size, dtype=bool)
    result[start:stop] = True
    return result


@dataclass(frozen=True, slots=True)
class PseudoPricePanel:
    """Return-preserving development prices with independent segment resets."""

    dates: tuple[date, ...]
    symbols: tuple[str, ...]
    prices: np.ndarray
    permitted_sessions: np.ndarray
    segments: tuple[SessionSegment, ...]

    def __post_init__(self) -> None:
        if self.prices.shape != (len(self.dates), len(self.symbols)):
            raise MarketDataError("pseudo-price shape does not match dates and symbols")
        if self.permitted_sessions.shape != (len(self.dates),):
            raise MarketDataError("session permission mask does not match dates")

    @classmethod
    def from_market_panel(
        cls,
        panel: MarketPanel,
        permitted_sessions: Sequence[bool] | None = None,
    ) -> PseudoPricePanel:
        permitted = _permission_array(len(panel.dates), permitted_sessions)
        segments = contiguous_segments(len(panel.dates), permitted)
        pseudo = np.full(panel.adjusted_close.shape, np.nan, dtype=np.float64)
        source = panel.adjusted_close
        for symbol_index in range(len(panel.symbols)):
            for segment in segments:
                previous: float | None = None
                original_previous: float | None = None
                invalid_tail = False
                for session_index in range(segment.start, segment.stop + 1):
                    original = source[session_index, symbol_index]
                    if not np.isfinite(original) or original <= 0:
                        if previous is not None:
                            invalid_tail = True
                        continue
                    if invalid_tail:
                        continue
                    if original_previous is None or previous is None:
                        pseudo[session_index, symbol_index] = 100.0
                    else:
                        pseudo[session_index, symbol_index] = previous * (
                            original / original_previous
                        )
                    previous = pseudo[session_index, symbol_index]
                    original_previous = original
        permitted_copy = permitted.copy()
        permitted_copy.setflags(write=False)
        pseudo.setflags(write=False)
        return cls(
            dates=panel.dates,
            symbols=panel.symbols,
            prices=pseudo,
            permitted_sessions=permitted_copy,
            segments=segments,
        )

    @classmethod
    def from_inverse_returns(
        cls,
        panel: MarketPanel,
        permitted_sessions: Sequence[bool] | None = None,
    ) -> PseudoPricePanel:
        """Build a non-tradable series by compounding reciprocal raw returns."""
        permitted = _permission_array(len(panel.dates), permitted_sessions)
        segments = contiguous_segments(len(panel.dates), permitted)
        pseudo = np.full(panel.adjusted_close.shape, np.nan, dtype=np.float64)
        source = panel.adjusted_close
        for symbol_index in range(len(panel.symbols)):
            for segment in segments:
                previous_raw: float | None = None
                previous_pseudo: float | None = None
                for session_index in range(segment.start, segment.stop + 1):
                    raw = source[session_index, symbol_index]
                    if not np.isfinite(raw) or raw <= 0:
                        previous_raw = None
                        previous_pseudo = None
                        continue
                    if previous_raw is None or previous_pseudo is None:
                        value = 100.0
                    else:
                        inverse_factor = previous_raw / raw
                        value = previous_pseudo * inverse_factor
                        if not np.isfinite(value) or value <= 0:
                            raise MarketDataError(
                                "reciprocal daily return series is not finite and positive for "
                                f"{panel.symbols[symbol_index]} on "
                                f"{panel.dates[session_index]}"
                            )
                    pseudo[session_index, symbol_index] = value
                    previous_raw = float(raw)
                    previous_pseudo = float(value)
        permitted_copy = permitted.copy()
        permitted_copy.setflags(write=False)
        pseudo.setflags(write=False)
        return cls(
            dates=panel.dates,
            symbols=panel.symbols,
            prices=pseudo,
            permitted_sessions=permitted_copy,
            segments=segments,
        )

    def session_eligible(self, session_index: int) -> bool:
        return bool(self.permitted_sessions[session_index])


@dataclass(frozen=True, slots=True)
class SplitDefinition:
    """Typed description of a split and its disjoint session roles."""

    train: tuple[int, ...]
    calibration: tuple[int, ...]
    validation: tuple[int, ...]
    locked_holdout: tuple[int, ...] = ()
    withheld_symbols: tuple[str, ...] = ()
    embargo_sessions: int = 0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.embargo_sessions < 0:
            raise ValueError("embargo_sessions cannot be negative")
        roles = (self.train, self.calibration, self.validation, self.locked_holdout)
        occupied: set[int] = set()
        for role in roles:
            role_set = set(role)
            if occupied & role_set:
                raise ValueError("a session cannot occur in more than one split role")
            if tuple(sorted(role_set)) != role:
                raise ValueError("split indexes must be unique and sorted")
            occupied.update(role_set)


def required_history_indexes(
    decision_index: int,
    lookback_sessions: int,
    *,
    permitted_sessions: Sequence[bool] | None = None,
) -> tuple[int, ...]:
    """Return the original, contiguous warmup needed at one decision."""
    if lookback_sessions < 1:
        raise ValueError("lookback_sessions must be positive")
    prior_count = (lookback_sessions - 1) + 252
    start = decision_index - prior_count
    if start < 0:
        return ()
    result = tuple(range(start, decision_index + 1))
    if permitted_sessions is not None and not all(
        _permission_array(decision_index + 1, permitted_sessions[: decision_index + 1])[start:]
    ):
        return ()
    return result
