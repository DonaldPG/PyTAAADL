from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from pytaaadl_rl.baselines import lexicographic_top_k, no_trade
from pytaaadl_rl.data import MarketPanel
from pytaaadl_rl.environment import run_monthly_backtest
from pytaaadl_rl.features import (
    build_monthly_decision,
    eligibility_at_decision,
    monthly_decision_indexes,
    threshold_labels,
)


def _repeat_excluded_panel(panel):
    matrix = panel.adjusted_close.copy()
    for column, rate in enumerate((0.001, 0.002, -0.001, 0.003)):
        matrix[:, column] = 100.0 * np.power(1.0 + rate, np.arange(len(panel.dates)))
    decision = None
    original_exclusions = panel.repeated_price_month_exclusions()
    for candidate, _fill in monthly_decision_indexes(panel):
        if candidate < 280:
            continue
        month = (panel.dates[candidate].year, panel.dates[candidate].month)
        previous = (
            (month[0] - 1, 12) if month[1] == 1 else (month[0], month[1] - 1)
        )
        if (*previous, "AAPL") in original_exclusions:
            continue
        indexes = [
            index
            for index, value in enumerate(panel.dates)
            if (value.year, value.month) == month
        ]
        if len(indexes) >= 8:
            decision = candidate
            break
    assert decision is not None
    month_indexes = [
        index
        for index, value in enumerate(panel.dates)
        if value.year == panel.dates[decision].year
        and value.month == panel.dates[decision].month
    ]
    first = month_indexes[1]
    matrix[first : first + 6, panel.symbols.index("AAPL")] = matrix[first - 1, panel.symbols.index("AAPL")]
    return replace(panel, adjusted_close=matrix), decision


def test_repeat_counts_match_scalar_reference_with_cutoffs(synthetic_panel) -> None:
    repeated_panel, _ = _repeat_excluded_panel(synthetic_panel)
    for panel in (synthetic_panel, repeated_panel):
        for cutoff in (
            panel.dates[0] - timedelta(days=1), panel.dates[0],
            panel.dates[300], panel.dates[-1], None,
        ):
            _check_repeat_counts_against_reference(panel, cutoff)


@pytest.mark.parametrize("change", [0.0, 0.25, -0.25])
def test_flat_and_linear_runs_respect_monthly_cap_and_cutoff(synthetic_panel, change):
    month_indexes = [
        index for index, value in enumerate(synthetic_panel.dates)
        if value.year == 2020 and value.month == 3
    ]
    first = month_indexes[2]
    matrix = synthetic_panel.adjusted_close.copy()
    column = synthetic_panel.symbols.index("AAPL")
    matrix[:, column] = 100.0 * np.power(1.001, np.arange(len(synthetic_panel.dates)))
    start = matrix[first - 1, column]
    matrix[first : first + 6, column] = start + change * np.arange(1, 7)
    panel = replace(synthetic_panel, adjusted_close=matrix)
    key = (2020, 3, "AAPL")

    at_cap = panel.repeated_price_month_exclusions(
        maximum_repeated_sessions=5, through_date=panel.dates[first + 4],
    )
    over_cap = panel.repeated_price_month_exclusions(
        maximum_repeated_sessions=5, through_date=panel.dates[first + 5],
    )
    assert key not in at_cap
    assert over_cap[key] == 6


@pytest.mark.parametrize(
    ("prices", "expected"),
    [
        ([10, 10, 10, 10], 3),
        ([10, 11, 12, 13], 3),
        ([10, 10, 10, 11, 12, 13], 5),
        ([10, 11, 12, 13, 13, 13], 5),
        ([10, 11, 12, 13, 15, 17, 19], 6),
        ([10, 11, 12, np.nan, 14, 16, 18], 4),
    ],
    ids=["flat", "ramp", "flat-then-ramp", "ramp-then-flat", "different-slopes", "gap"],
)
def test_repeated_price_change_patterns(tmp_path, prices, expected):
    dates = tuple(value.date() for value in pd.bdate_range(
        "2020-03-02", periods=len(prices),
    ))
    panel = MarketPanel(
        dates=dates, symbols=("A",), adjusted_close=np.asarray(prices)[:, None],
        source_path=tmp_path / "synthetic", data_hash="synthetic",
    )
    assert panel.repeated_price_month_exclusions(maximum_repeated_sessions=0) == {
        (2020, 3, "A"): expected,
    }


def test_training_labels_ignore_ramp_continuation_in_omitted_sessions(tmp_path):
    dates = tuple(value.date() for value in pd.bdate_range("2020-03-02", periods=10))
    panel = MarketPanel(
        dates=dates, symbols=("A",), adjusted_close=np.arange(10.0, 20.0)[:, None],
        source_path=tmp_path / "synthetic", data_hash="synthetic",
    )
    permitted = np.array([True] * 4 + [False] * 6)
    labels = threshold_labels(
        panel, 1, 0.0, permitted_sessions=permitted,
        maximum_repeated_sessions_per_month=3,
    )
    assert labels[0].labels == {"A": 1.0}
    changed = panel.adjusted_close.copy()
    changed[4:, 0] = [40, 35, 38, 39, 43, 41]
    assert threshold_labels(
        replace(panel, adjusted_close=changed), 1, 0.0,
        permitted_sessions=permitted, maximum_repeated_sessions_per_month=3,
    ) == labels


def test_ramp_sessions_are_counted_in_their_own_month_without_looking_ahead(tmp_path):
    dates = tuple(value.date() for value in pd.bdate_range("2020-03-30", periods=5))
    panel = MarketPanel(
        dates=dates, symbols=("A",), adjusted_close=np.arange(10.0, 15.0)[:, None],
        source_path=tmp_path / "synthetic", data_hash="synthetic",
    )
    assert panel.repeated_price_month_exclusions(
        maximum_repeated_sessions=0, through_date=dates[1],
    ) == {}
    assert panel.repeated_price_month_exclusions(
        maximum_repeated_sessions=0,
    ) == {(2020, 3, "A"): 1, (2020, 4, "A"): 3}


def _check_repeat_counts_against_reference(panel, cutoff) -> None:
    counts = {}
    for column, symbol in enumerate(panel.symbols):
        for index in range(1, len(panel.dates)):
            if cutoff is not None and panel.dates[index] > cutoff:
                break
            previous = panel.adjusted_close[index - 1, column]
            current = panel.adjusted_close[index, column]
            if (
                np.isfinite(previous) and np.isfinite(current)
                and previous > 0 and current > 0
                and np.isclose(current / previous - 1.0, 0.0, atol=1e-12, rtol=0.0)
            ):
                date = panel.dates[index]
                key = (date.year, date.month, symbol)
                counts[key] = counts.get(key, 0) + 1
    expected = {key: count for key, count in counts.items() if count > 5}
    assert panel.repeated_price_month_exclusions(through_date=cutoff) == expected


def test_six_repeat_sessions_exclude_stock_from_decision_and_labels(
    synthetic_panel,
) -> None:
    panel, decision_index = _repeat_excluded_panel(synthetic_panel)
    exclusions = panel.repeated_price_month_exclusions()

    assert (
        panel.dates[decision_index].year,
        panel.dates[decision_index].month,
        "AAPL",
    ) in exclusions
    monthly = build_monthly_decision(panel, decision_index, 20)
    assert panel.repeated_price_month_exclusions(
        through_date=panel.dates[decision_index]
    ) == {}
    # Six repeats lie after the first-day action signal, so action eligibility
    # is intentionally causal and still includes the stock.
    assert "AAPL" in eligibility_at_decision(panel, decision_index, 20)
    label = next(
        sample
        for sample in threshold_labels(panel, 21, 0.0)
        if sample.decision_date == panel.dates[decision_index]
    )
    assert "AAPL" not in label.labels


def test_repeat_exclusion_liquidates_existing_holding_next_fill(
    synthetic_panel,
) -> None:
    panel, decision_index = _repeat_excluded_panel(synthetic_panel)
    excluded_month = (
        panel.dates[decision_index].year,
        panel.dates[decision_index].month,
    )

    def choose(decision_date, fill_date, eligible):
        if (decision_date.year, decision_date.month) == excluded_month:
            return no_trade(
                eligible, 1, decision_date=decision_date, fill_date=fill_date
            )
        if "AAPL" in eligible:
            return lexicographic_top_k(
                ("AAPL",), 1, decision_date=decision_date, fill_date=fill_date
            )
        return no_trade(
            eligible, 1, decision_date=decision_date, fill_date=fill_date
        )

    results = run_monthly_backtest(panel, choose, number_stocks=1)
    result = next(
        item
        for item in results
        if item.selection.decision_date == panel.dates[decision_index]
    )
    # This monthly fill occurs before the six-repeat condition is known.
    assert result.selection.status == "ALL_CASH"
    assert result.reward is not None
