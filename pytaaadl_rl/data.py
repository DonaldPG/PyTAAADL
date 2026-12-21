"""Strict, read-only access to the market's adjusted-close panel."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


class MarketDataError(ValueError):
    """The supplied market data does not satisfy the panel contract."""


def canonical_symbol(value: object) -> str:
    """Normalize a ticker without applying any market-data translation."""
    if not isinstance(value, str):
        raise MarketDataError(f"symbol must be a string, got {type(value).__name__}")
    symbol = value.strip().upper()
    if not symbol or not symbol.isascii():
        raise MarketDataError(f"invalid symbol {value!r}")
    return symbol


def read_symbol_list(path: str | Path) -> tuple[str, ...]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"symbol list not found: {source}")
    symbols = tuple(
        canonical_symbol(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if len(symbols) != len(set(symbols)):
        raise MarketDataError(f"duplicate canonical symbols in {source}")
    return tuple(sorted(symbols))


def _file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_dates(index: pd.Index) -> tuple[date, ...]:
    values: list[date] = []
    for raw in index:
        try:
            # Existing data uses exact ISO date strings. Requiring the form
            # avoids locale-dependent or silently partial parsing.
            if isinstance(raw, str) and len(raw) == 10:
                parsed = pd.to_datetime(raw, format="%Y-%m-%d", errors="raise")
            elif isinstance(raw, (pd.Timestamp, date)):
                parsed = pd.Timestamp(raw)
            else:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise MarketDataError(f"invalid HDF5 date index value {raw!r}") from exc
        values.append(parsed.date())
    if len(values) != len(set(values)):
        raise MarketDataError("duplicate dates in HDF5 index")
    if values != sorted(values):
        raise MarketDataError("HDF5 date index is not sorted")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class MarketPanel:
    """Canonical date-by-symbol adjusted-close matrix."""

    dates: tuple[date, ...]
    symbols: tuple[str, ...]
    adjusted_close: np.ndarray
    source_path: Path
    data_hash: str
    hdf5_key: str = "SP500_Symbols"
    configured_symbols: tuple[str, ...] = ()
    price_mode: str = "raw"
    _repeat_cache: dict[
        tuple[int, float, date | None, bytes | None], dict[tuple[int, int, str], int]
    ] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self.validate()
        matrix = np.array(self.adjusted_close, dtype=np.float64, copy=True)
        matrix.setflags(write=False)
        object.__setattr__(self, "adjusted_close", matrix)
        object.__setattr__(self, "source_path", Path(self.source_path))

    @property
    def shape(self) -> tuple[int, int]:
        return self.adjusted_close.shape

    @property
    def universe_symbols(self) -> tuple[str, ...]:
        if not self.configured_symbols:
            return self.symbols
        available = set(self.symbols)
        return tuple(symbol for symbol in self.configured_symbols if symbol in available)

    @property
    def missing_from_hdf5(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.configured_symbols) - set(self.symbols)))

    @property
    def absent_from_symbol_list(self) -> tuple[str, ...]:
        if not self.configured_symbols:
            return ()
        return tuple(sorted(set(self.symbols) - set(self.configured_symbols)))

    def repeated_price_month_exclusions(
        self,
        *,
        maximum_repeated_sessions: int = 5,
        atol: float = 1e-12,
        through_date: date | None = None,
        permitted_sessions: Sequence[bool] | None = None,
    ) -> dict[tuple[int, int, str], int]:
        """Return stock-month counts of flat or repeated price-change sessions."""
        if maximum_repeated_sessions < 0:
            raise ValueError("maximum_repeated_sessions cannot be negative")
        if not np.isfinite(atol) or atol < 0:
            raise ValueError("repeat return tolerance must be finite and nonnegative")
        permitted = None
        if permitted_sessions is not None:
            permitted = np.asarray(permitted_sessions, dtype=bool)
            if permitted.shape != (len(self.dates),):
                raise ValueError("permitted_sessions must be one boolean per source session")
        cache_key = (
            maximum_repeated_sessions, float(atol), through_date,
            None if permitted is None else permitted.tobytes(),
        )
        cached = self._repeat_cache.get(cache_key)
        if cached is not None:
            return dict(cached)
        end = len(self.dates)
        if through_date is not None:
            end = next(
                (index for index, value in enumerate(self.dates) if value > through_date),
                end,
            )
        previous = self.adjusted_close[: max(0, end - 1)]
        current = self.adjusted_close[1:end]
        valid = (
            np.isfinite(previous) & np.isfinite(current)
            & (previous > 0) & (current > 0)
        )
        if permitted is not None:
            valid &= (permitted[: max(0, end - 1)] & permitted[1:end])[:, None]
        returns = np.zeros_like(current)
        np.divide(current, previous, out=returns, where=valid)
        repeated = valid & np.isclose(returns - 1.0, 0.0, atol=atol, rtol=0.0)
        changes = current - previous
        scale = np.maximum(np.abs(previous[1:]), np.abs(current[1:]))
        same_change = (
            valid[:-1] & valid[1:]
            & (np.abs(changes[1:] - changes[:-1]) <= atol * scale)
        )
        repeated[:-1] |= same_change
        repeated[1:] |= same_change
        result: dict[tuple[int, int, str], int] = {}
        start = 1
        while start < end:
            month = (self.dates[start].year, self.dates[start].month)
            stop = start + 1
            while stop < end and (self.dates[stop].year, self.dates[stop].month) == month:
                stop += 1
            counts = repeated[start - 1 : stop - 1].sum(axis=0)
            for column in np.flatnonzero(counts > maximum_repeated_sessions):
                result[(*month, self.symbols[column])] = int(counts[column])
            start = stop
        self._repeat_cache[cache_key] = dict(result)
        return dict(result)

    def available_in_month(
        self,
        symbol: str,
        session_date: date,
        *,
        maximum_repeated_sessions: int = 5,
        atol: float = 1e-12,
        through_date: date | None = None,
    ) -> bool:
        canonical = canonical_symbol(symbol)
        return (
            (session_date.year, session_date.month, canonical)
            not in self.repeated_price_month_exclusions(
                maximum_repeated_sessions=maximum_repeated_sessions,
                atol=atol,
                through_date=through_date,
            )
        )

    def frame(self, symbols: Sequence[str] | None = None) -> pd.DataFrame:
        selected = self.symbols if symbols is None else tuple(
            canonical_symbol(symbol) for symbol in symbols
        )
        positions = [self.symbols.index(symbol) for symbol in selected]
        return pd.DataFrame(
            self.adjusted_close[:, positions],
            index=pd.Index(self.dates, name="date"),
            columns=pd.Index(selected, name="symbol"),
            copy=True,
        )

    def validate(self) -> None:
        if self.adjusted_close.ndim != 2:
            raise MarketDataError("adjusted_close must be a two-dimensional matrix")
        if self.adjusted_close.shape != (len(self.dates), len(self.symbols)):
            raise MarketDataError(
                "adjusted_close shape must equal (number of dates, number of symbols)"
            )
        if not self.dates or not self.symbols:
            raise MarketDataError("market panel cannot be empty")
        if tuple(sorted(self.dates)) != self.dates or len(set(self.dates)) != len(self.dates):
            raise MarketDataError("market dates must be unique and sorted")
        normalized = tuple(canonical_symbol(symbol) for symbol in self.symbols)
        if normalized != self.symbols:
            raise MarketDataError("market symbols must be canonical")
        if tuple(sorted(normalized)) != normalized or len(set(normalized)) != len(normalized):
            raise MarketDataError("market symbols must be unique and sorted")
        if not np.issubdtype(self.adjusted_close.dtype, np.number):
            raise MarketDataError("adjusted_close must contain numeric values")
        values = self.adjusted_close
        finite = np.isfinite(values)
        if np.any(~finite & ~np.isnan(values)):
            raise MarketDataError("adjusted_close contains infinite values")
        if np.any(finite & (values <= 0)):
            raise MarketDataError("adjusted-close values must be positive or missing")
        configured = tuple(canonical_symbol(symbol) for symbol in self.configured_symbols)
        if configured != self.configured_symbols or tuple(sorted(configured)) != configured:
            raise MarketDataError("configured symbols must be canonical and sorted")
        if len(set(configured)) != len(configured):
            raise MarketDataError("duplicate configured symbols")
        if not self.hdf5_key:
            raise MarketDataError("HDF5 key cannot be empty")
        if self.price_mode not in {"raw", "inverse_daily_returns"}:
            raise MarketDataError(
                "price_mode must be raw or inverse_daily_returns"
            )

    @classmethod
    def from_hdf5(
        cls,
        path: str | Path,
        *,
        key: str = "SP500_Symbols",
        symbols_path: str | Path | None = None,
    ) -> MarketPanel:
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"HDF5 market data not found: {source}")
        if not key:
            raise MarketDataError("HDF5 key cannot be empty")

        try:
            with pd.HDFStore(source, mode="r") as store:
                stored_keys = store.keys()
                expected = f"/{key.lstrip('/')}"
                if expected not in stored_keys:
                    available = ", ".join(stored_keys) or "<none>"
                    raise MarketDataError(
                        f"HDF5 key {key!r} not found; available keys: {available}"
                    )
                frame = store.get(expected)
        except MarketDataError:
            raise
        except Exception as exc:
            raise MarketDataError(f"cannot read HDF5 market data {source}: {exc}") from exc

        if not isinstance(frame, pd.DataFrame):
            raise MarketDataError(f"HDF5 key {key!r} is not a pandas DataFrame")
        dates = _parse_dates(frame.index)
        try:
            symbols = tuple(sorted(canonical_symbol(column) for column in frame.columns))
        except MarketDataError:
            raise
        if len(symbols) != len(set(symbols)):
            raise MarketDataError("duplicate symbols after canonical normalization")

        original_to_canonical = {
            column: canonical_symbol(column) for column in frame.columns
        }
        normalized_frame = frame.rename(columns=original_to_canonical)
        normalized_frame = normalized_frame.loc[:, list(symbols)]
        try:
            numeric = normalized_frame.apply(pd.to_numeric, errors="raise")
        except (TypeError, ValueError) as exc:
            raise MarketDataError(
                f"HDF5 key {key!r} contains non-numeric adjusted-close values"
            ) from exc
        matrix = np.array(numeric.to_numpy(dtype=np.float64), copy=True)
        configured = (
            read_symbol_list(symbols_path) if symbols_path is not None else ()
        )
        return cls(
            dates=dates,
            symbols=symbols,
            adjusted_close=matrix,
            source_path=source,
            data_hash=_file_hash(source),
            hdf5_key=key.lstrip("/"),
            configured_symbols=configured,
        )


def load_market_panel(
    hdf5_path: str | Path,
    *,
    key: str = "SP500_Symbols",
    symbols_path: str | Path | None = None,
    price_mode: str = "raw",
) -> MarketPanel:
    """Load a panel read-only; this function never opens the source for writing."""
    panel = MarketPanel.from_hdf5(hdf5_path, key=key, symbols_path=symbols_path)
    return panel_with_price_mode(panel, price_mode)


def panel_with_price_mode(panel: MarketPanel, price_mode: str) -> MarketPanel:
    """Return a panel whose daily returns follow the configured research mode."""
    if price_mode == panel.price_mode:
        return panel
    if price_mode != "inverse_daily_returns":
        if price_mode == "raw":
            raise MarketDataError("cannot recover raw prices from a transformed panel")
        raise MarketDataError("price_mode must be raw or inverse_daily_returns")
    if panel.price_mode != "raw":
        raise MarketDataError(
            f"cannot apply {price_mode} to panel mode {panel.price_mode}"
        )
    transformed = np.full(panel.shape, np.nan, dtype=np.float64)
    source = panel.adjusted_close
    for column, symbol in enumerate(panel.symbols):
        previous_raw: float | None = None
        previous_transformed: float | None = None
        for session_index in range(len(panel.dates)):
            raw = float(source[session_index, column])
            if not np.isfinite(raw) or raw <= 0:
                previous_raw = None
                previous_transformed = None
                continue
            if previous_raw is None or previous_transformed is None:
                transformed[session_index, column] = 100.0
            else:
                raw_factor = raw / previous_raw
                inverse_factor = 1.0 / raw_factor
                if not np.isfinite(inverse_factor) or inverse_factor <= 0:
                    raise MarketDataError(
                        "reciprocal daily return factor is not positive for "
                        f"{symbol} on {panel.dates[session_index]} "
                        f"(raw daily return={raw_factor - 1.0})"
                    )
                value = previous_transformed * inverse_factor
                if not np.isfinite(value) or value <= 0:
                    raise MarketDataError(
                        "reciprocal daily return series is not finite and positive for "
                        f"{symbol} on {panel.dates[session_index]}"
                    )
                transformed[session_index, column] = value
            previous_raw = raw
            previous_transformed = float(transformed[session_index, column])
    transformed.setflags(write=False)
    return MarketPanel(
        dates=panel.dates,
        symbols=panel.symbols,
        adjusted_close=transformed,
        source_path=panel.source_path,
        data_hash=panel.data_hash,
        hdf5_key=panel.hdf5_key,
        configured_symbols=panel.configured_symbols,
        price_mode=price_mode,
    )


def audit_market_panel(
    panel: MarketPanel,
    symbols_path: str | Path,
    *,
    maximum_repeated_sessions: int = 5,
    repeat_return_atol: float = 1e-12,
) -> dict[str, Any]:
    """Return a deterministic, JSON-safe audit of an already validated panel."""
    date_index = pd.DatetimeIndex(panel.dates)
    gaps = [
        {
            "after": panel.dates[index - 1].isoformat(),
            "before": panel.dates[index].isoformat(),
            "calendar_days": delta.days,
        }
        for index in range(1, len(panel.dates))
        if (delta := panel.dates[index] - panel.dates[index - 1]).days > 3
    ]
    coverage = {}
    for column, symbol in enumerate(panel.symbols):
        values = panel.adjusted_close[:, column]
        valid = np.isfinite(values) & (values > 0)
        coverage[symbol] = {
            "valid_sessions": int(valid.sum()),
            "missing_sessions": int((~valid).sum()),
            "coverage": float(valid.mean()),
            "nan_values": int(np.isnan(values).sum()),
            "zero_values": int((values == 0).sum()),
            "negative_values": int((values < 0).sum()),
        }
    values = panel.adjusted_close
    finite = np.isfinite(values)
    exclusions = panel.repeated_price_month_exclusions(
        maximum_repeated_sessions=maximum_repeated_sessions,
        atol=repeat_return_atol,
    )
    repeat_months: dict[str, int] = {}
    repeat_symbols: dict[str, int] = {}
    max_repeat_count = 0
    for (year, month, symbol), count in exclusions.items():
        key = f"{year:04d}-{month:02d}"
        repeat_months[key] = repeat_months.get(key, 0) + 1
        repeat_symbols[symbol] = repeat_symbols.get(symbol, 0) + 1
        max_repeat_count = max(max_repeat_count, count)
    return {
        "schema_version": 1,
        "price_mode": panel.price_mode,
        "hdf5_path": str(panel.source_path),
        "hdf5_sha256": panel.data_hash,
        "symbols_path": str(Path(symbols_path).expanduser().resolve()),
        "symbols_sha256": _file_hash(Path(symbols_path)),
        "hdf5_key": panel.hdf5_key,
        "shape": list(panel.shape),
        "dtype": str(values.dtype),
        "date_start": panel.dates[0].isoformat(),
        "date_end": panel.dates[-1].isoformat(),
        "session_count": len(panel.dates),
        "duplicate_dates": len(panel.dates) - len(set(panel.dates)),
        "duplicate_symbols": len(panel.symbols) - len(set(panel.symbols)),
        "calendar_gaps": gaps,
        "nan_values": int(np.isnan(values).sum()),
        "zero_values": int(np.sum(values == 0)),
        "negative_values": int(np.sum(finite & (values < 0))),
        "infinite_values": int(np.sum(np.isinf(values))),
        "symbol_count": len(panel.symbols),
        "configured_symbol_count": len(panel.configured_symbols),
        "missing_from_hdf5": list(panel.missing_from_hdf5),
        "absent_from_symbol_list": list(panel.absent_from_symbol_list),
        "coverage_summary": {
            "minimum_coverage": min(item["coverage"] for item in coverage.values()),
            "median_coverage": float(
                np.median([item["coverage"] for item in coverage.values()])
            ),
            "symbols_below_50_percent": sum(
                item["coverage"] < 0.5 for item in coverage.values()
            ),
        },
        "repeated_price_exclusions_summary": {
            "stock_month_count": len(exclusions),
            "unique_symbols": len(repeat_symbols),
            "unique_months": len(repeat_months),
            "maximum_repeat_sessions": max_repeat_count,
            "maximum_allowed": maximum_repeated_sessions,
            "top_symbols": sorted(
                repeat_symbols.items(), key=lambda item: (-item[1], item[0])
            )[:20],
            "top_months": sorted(
                repeat_months.items(), key=lambda item: (-item[1], item[0])
            )[:20],
        },
        "adjusted_for_dividends_and_splits": "assumed_adjusted_close_unverified",
        "research_price_semantics": (
            "inverse_daily_return_proxy_not_tradable_short_accounting"
            if panel.price_mode == "inverse_daily_returns"
            else "raw_adjusted_close"
        ),
        "universe_label": "CURRENT_SYMBOL_LIST_UNIVERSE",
        "limitation": (
            "Current symbol list cannot reconstruct historical index membership; "
            "results may have survivorship bias."
        ),
        "fill_semantics": (
            "next_session_inverse_daily_return_proxy"
            if panel.price_mode == "inverse_daily_returns"
            else "next_available_adjusted_close"
        ),
    }
