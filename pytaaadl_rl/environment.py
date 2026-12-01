"""Whole-share, cost-aware portfolio accounting."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from math import floor, isfinite, log
from operator import index
from types import MappingProxyType
from typing import Callable, Mapping, Sequence

import numpy as np

from .data import MarketDataError, MarketPanel, canonical_symbol
from .features import eligibility_at_decision, monthly_decision_indexes
from .selection import Selection
from .splits import contiguous_segments


class AccountingError(RuntimeError):
    """The requested portfolio cannot be executed atomically."""


@dataclass(frozen=True, slots=True)
class PortfolioState:
    cash: float
    shares: Mapping[str, int]
    account_value: float
    pending_orders: Mapping[str, int] | None = None
    cumulative_turnover: float = 0.0
    cumulative_costs: float = 0.0

    def __post_init__(self) -> None:
        normalized: dict[str, int] = {}
        for raw_symbol, raw_quantity in self.shares.items():
            symbol = canonical_symbol(raw_symbol)
            if symbol in normalized:
                raise AccountingError(f"duplicate share count for {symbol}")
            try:
                quantity = index(raw_quantity)
            except TypeError as exc:
                raise AccountingError(f"share count for {symbol} must be an integer") from exc
            normalized[symbol] = quantity
        if any(quantity < 0 for quantity in normalized.values()):
            raise AccountingError("negative shares are forbidden")
        if normalized and any(quantity == 0 for quantity in normalized.values()):
            normalized = {
                symbol: quantity for symbol, quantity in normalized.items() if quantity
            }
        if not isfinite(self.cash) or self.cash < 0:
            raise AccountingError("cash must be finite and nonnegative")
        if not isfinite(self.account_value) or self.account_value < 0:
            raise AccountingError("account value must be finite and nonnegative")
        if not isfinite(self.cumulative_turnover) or self.cumulative_turnover < 0:
            raise AccountingError("cumulative turnover must be finite and nonnegative")
        if not isfinite(self.cumulative_costs) or self.cumulative_costs < 0:
            raise AccountingError("cumulative costs must be finite and nonnegative")
        object.__setattr__(self, "shares", MappingProxyType(dict(sorted(normalized.items()))))
        pending = {} if self.pending_orders is None else dict(self.pending_orders)
        pending_normalized: dict[str, int] = {}
        for raw_symbol, raw_quantity in pending.items():
            symbol = canonical_symbol(raw_symbol)
            if symbol in pending_normalized:
                raise AccountingError(f"duplicate pending order for {symbol}")
            try:
                pending_normalized[symbol] = index(raw_quantity)
            except TypeError as exc:
                raise AccountingError(
                    f"pending order for {symbol} must be an integer"
                ) from exc
        object.__setattr__(
            self,
            "pending_orders",
            MappingProxyType(pending_normalized),
        )


@dataclass(frozen=True, slots=True)
class StepResult:
    account_value_before: float
    account_value_after: float
    fills: Mapping[str, float]
    gross_traded_notional: float
    costs: float
    residual_cash: float
    turnover: float
    reward: float | None
    status: str
    state: PortfolioState
    selection: Selection
    order_quantities: Mapping[str, int]
    audit: Mapping[str, float | int | str]


def _normalized_prices(prices: Mapping[str, float]) -> dict[str, float]:
    result: dict[str, float] = {}
    for raw_symbol, raw_price in prices.items():
        symbol = canonical_symbol(raw_symbol)
        if symbol in result:
            raise MarketDataError(f"duplicate price for {symbol}")
        result[symbol] = float(raw_price)
    return result


def mark_to_market(state: PortfolioState, prices: Mapping[str, float]) -> float:
    valid = _normalized_prices(prices)
    total = state.cash
    for symbol, quantity in state.shares.items():
        price = valid.get(symbol)
        if price is None or not isfinite(price) or price <= 0:
            raise AccountingError(f"INVALID_HOLDING_PRICE: {symbol}")
        total += quantity * price
    if not isfinite(total) or total < 0:
        raise AccountingError("invalid marked account value")
    return total


def rebalance(
    state: PortfolioState,
    selection: Selection,
    prices: Mapping[str, float],
    *,
    commission_bps: float = 10.0,
    slippage_bps: float = 5.0,
    impact_bps: float = 0.0,
    fractional_shares: bool = False,
) -> StepResult:
    """Execute all sells and buys atomically at one active-price fill."""
    if fractional_shares:
        raise AccountingError("fractional_shares=true is not supported")
    cost_bps = commission_bps + slippage_bps + impact_bps
    if not all(isfinite(value) and value >= 0 for value in (
        commission_bps, slippage_bps, impact_bps
    )):
        raise AccountingError("transaction-cost basis points must be finite and nonnegative")
    valid_prices = _normalized_prices(prices)
    for symbol, price in valid_prices.items():
        if (symbol in state.shares) and (not isfinite(price) or price <= 0):
            raise AccountingError(f"INVALID_HOLDING_PRICE: {symbol}")
    unavailable_selection = [
        symbol
        for symbol in selection.ordered_symbols
        if symbol not in state.shares
        and (
            symbol not in valid_prices
            or not isfinite(valid_prices[symbol])
            or valid_prices[symbol] <= 0
        )
    ]
    required = set(state.shares) | set(selection.ordered_symbols)
    missing = sorted(set(state.shares) - set(valid_prices))
    if missing:
        raise AccountingError(f"INVALID_HOLDING_PRICE: {', '.join(missing)}")

    v_pre = mark_to_market(state, valid_prices)
    if unavailable_selection:
        retained = replace(
            state,
            account_value=v_pre,
            pending_orders={},
        )
        cancelled = replace(
            selection,
            desired_integer_shares=MappingProxyType(dict(state.shares)),
            status="EXECUTION_DATA_UNAVAILABLE",
        )
        return StepResult(
            account_value_before=v_pre,
            account_value_after=v_pre,
            fills=MappingProxyType(
                {
                    symbol: valid_prices[symbol]
                    for symbol in sorted(set(state.shares) & set(valid_prices))
                }
            ),
            gross_traded_notional=0.0,
            costs=0.0,
            residual_cash=state.cash,
            turnover=0.0,
            reward=None,
            status="EXECUTION_DATA_UNAVAILABLE",
            state=retained,
            selection=cancelled,
            order_quantities=MappingProxyType({}),
            audit=MappingProxyType(
                {
                    "slot_budget": v_pre / selection.number_stocks,
                    "cost_bps": cost_bps,
                    "unavailable_symbols": len(unavailable_selection),
                }
            ),
        )
    for symbol in required:
        price = valid_prices[symbol]
        if not isfinite(price) or price <= 0:
            raise AccountingError(f"invalid active price for {symbol}: {price}")
    slot_budget = v_pre / selection.number_stocks
    target = {symbol: 0 for symbol in state.shares}
    for symbol in selection.ordered_symbols:
        target[symbol] = int(floor(slot_budget / valid_prices[symbol]))

    def accounting(quantities: Mapping[str, int]) -> tuple[float, float, float]:
        symbols = set(state.shares) | set(quantities)
        gross = sum(
            abs(quantities.get(symbol, 0) - state.shares.get(symbol, 0))
            * valid_prices[symbol]
            for symbol in symbols
        )
        cost = gross * cost_bps / 10000.0
        desired_notional = sum(
            quantity * valid_prices[symbol] for symbol, quantity in quantities.items()
        )
        residual = v_pre - desired_notional - cost
        return gross, cost, residual

    gross, costs, residual = accounting(target)
    while residual < -1e-10:
        reducible = [symbol for symbol in selection.ordered_symbols if target[symbol] > 0]
        if not reducible:
            raise AccountingError("portfolio is unaffordable after whole-share reductions")
        max_shortfall = max(
            slot_budget - target[name] * valid_prices[name] for name in reducible
        )
        tied = [
            name
            for name in reducible
            if abs(slot_budget - target[name] * valid_prices[name] - max_shortfall)
            <= 1e-12
        ]
        symbol = max(tied)
        target[symbol] -= 1
        gross, costs, residual = accounting(target)

    if residual < 0:
        residual = 0.0
    desired_notional = sum(
        quantity * valid_prices[symbol] for symbol, quantity in target.items()
    )
    account_after = residual + desired_notional
    if abs(account_after - (v_pre - costs)) > 1e-8:
        raise AccountingError("cash/share accounting did not conserve value")
    order_quantities = {
        symbol: target.get(symbol, 0) - state.shares.get(symbol, 0)
        for symbol in sorted(set(state.shares) | set(target))
        if target.get(symbol, 0) != state.shares.get(symbol, 0)
    }
    actual_target = {symbol: quantity for symbol, quantity in target.items() if quantity}
    final_selection = replace(
        selection,
        desired_integer_shares=MappingProxyType(dict(actual_target)),
        status="ALL_CASH" if not actual_target else selection.status,
    )
    final_state = PortfolioState(
        cash=residual,
        shares=actual_target,
        pending_orders={},
        account_value=account_after,
        cumulative_turnover=state.cumulative_turnover
        + (gross / v_pre if v_pre else 0.0),
        cumulative_costs=state.cumulative_costs + costs,
    )
    return StepResult(
        account_value_before=v_pre,
        account_value_after=account_after,
        fills=MappingProxyType({symbol: valid_prices[symbol] for symbol in sorted(required)}),
        gross_traded_notional=gross,
        costs=costs,
        residual_cash=residual,
        turnover=gross / v_pre if v_pre else 0.0,
        reward=None,
        status=final_selection.status,
        state=final_state,
        selection=final_selection,
        order_quantities=MappingProxyType(order_quantities),
        audit=MappingProxyType(
            {
                "slot_budget": slot_budget,
                "cost_bps": cost_bps,
                "selected_count": selection.selected_count,
                "filled_count": len(actual_target),
            }
        ),
    )


def realized_reward(account_value_after: float, next_pre_trade_value: float) -> float:
    if (
        not isfinite(account_value_after)
        or not isfinite(next_pre_trade_value)
        or account_value_after <= 0
        or next_pre_trade_value <= 0
    ):
        raise AccountingError("reward account values must be finite and positive")
    return log(next_pre_trade_value / account_value_after)


SelectionFunction = Callable[[date, date, tuple[str, ...]], Selection]
StatefulSelectionFunction = Callable[
    [date, date, tuple[str, ...], PortfolioState, float], Selection
]


def run_monthly_backtest(
    panel: MarketPanel,
    selection_function: SelectionFunction,
    *,
    initial_account_value: float = 100_000.0,
    number_stocks: int = 7,
    commission_bps: float = 10.0,
    slippage_bps: float = 5.0,
    impact_bps: float = 0.0,
    permitted_sessions: Sequence[bool] | None = None,
    active_prices: np.ndarray | None = None,
    maximum_repeated_sessions_per_month: int = 5,
    repeat_return_atol: float = 1e-12,
    stateful_selection_function: StatefulSelectionFunction | None = None,
    lookback_sessions: int = 252,
) -> tuple[StepResult, ...]:
    """Run one deterministic monthly episode per contiguous permitted segment.

    ``active_prices`` is normally a :class:`PseudoPricePanel` price matrix for
    development runs; omitting it uses the original adjusted closes.
    """
    if not isfinite(initial_account_value) or initial_account_value <= 0:
        raise ValueError("initial_account_value must be finite and positive")
    if number_stocks < 1:
        raise ValueError("number_stocks must be positive")
    price_matrix = panel.adjusted_close if active_prices is None else np.asarray(
        active_prices, dtype=float
    )
    if price_matrix.shape != panel.adjusted_close.shape:
        raise ValueError("active_prices must have the same shape as the market panel")
    decisions = monthly_decision_indexes(panel, permitted_sessions)
    segments = contiguous_segments(len(panel.dates), permitted_sessions)
    segment_by_index = {
        index: segment_number
        for segment_number, segment in enumerate(segments)
        for index in range(segment.start, segment.stop + 1)
    }
    state = PortfolioState(initial_account_value, {}, initial_account_value)
    prior_turnover = 0.0
    results: list[StepResult] = []
    previous_segment: int | None = None
    for pair_index, (decision_index, fill_index) in enumerate(decisions):
        segment = segment_by_index[fill_index]
        if segment != previous_segment:
            state = PortfolioState(initial_account_value, {}, initial_account_value)
            previous_segment = segment
        positions = {symbol: index for index, symbol in enumerate(panel.symbols)}
        known_exclusions = panel.repeated_price_month_exclusions(
            maximum_repeated_sessions=maximum_repeated_sessions_per_month,
            atol=repeat_return_atol,
            through_date=panel.dates[decision_index],
        )
        decision_date = panel.dates[decision_index]
        prior_month = (
            (decision_date.year - 1, 12)
            if decision_date.month == 1
            else (decision_date.year, decision_date.month - 1)
        )
        eligible = tuple(
            eligibility_at_decision(
                panel,
                decision_index,
                lookback_sessions=lookback_sessions,
                permitted_sessions=permitted_sessions,
                maximum_repeated_sessions_per_month=maximum_repeated_sessions_per_month,
                repeat_return_atol=repeat_return_atol,
            )
        )
        prices = {
            symbol: price_matrix[fill_index, column]
            for column, symbol in enumerate(panel.symbols)
        }
        if stateful_selection_function is None:
            selection = selection_function(
                panel.dates[decision_index], panel.dates[fill_index], eligible
            )
        else:
            state_at_fill = replace(
                state,
                account_value=mark_to_market(state, prices),
            )
            selection = stateful_selection_function(
                panel.dates[decision_index],
                panel.dates[fill_index],
                eligible,
                state_at_fill,
                prior_turnover,
            )
        invalid_selection = sorted(set(selection.ordered_symbols) - set(eligible))
        if invalid_selection:
            raise AccountingError(
                "selection contains repeat-excluded or ineligible symbols: "
                + ", ".join(invalid_selection)
            )
        result = rebalance(
            state,
            selection,
            prices,
            commission_bps=commission_bps,
            slippage_bps=slippage_bps,
            impact_bps=impact_bps,
        )
        next_result = decisions[pair_index + 1] if pair_index + 1 < len(decisions) else None
        if next_result is not None and segment_by_index[next_result[1]] == segment:
            next_decision_index, next_fill_index = next_result
            completed_invalid = {
                symbol
                for symbol in result.state.shares
                if any(
                    (
                        value.year,
                        value.month,
                        symbol,
                    )
                    in panel.repeated_price_month_exclusions(
                        maximum_repeated_sessions=maximum_repeated_sessions_per_month,
                        atol=repeat_return_atol,
                        through_date=panel.dates[next_decision_index],
                    )
                    for value in panel.dates[fill_index : next_fill_index]
                )
            }
            next_prices = {
                symbol: price_matrix[next_fill_index, column]
                for column, symbol in enumerate(panel.symbols)
            }
            for symbol in completed_invalid:
                next_prices[symbol] = price_matrix[fill_index, positions[symbol]]
            next_pre = mark_to_market(
                result.state,
                next_prices,
            )
            result = replace(
                result,
                reward=realized_reward(result.account_value_after, next_pre),
            )
        results.append(result)
        state = result.state
        prior_turnover = result.turnover
    return tuple(results)
