from __future__ import annotations

import math

import pytest

from pytaaadl_rl.data import MarketDataError
from pytaaadl_rl.baselines import lexicographic_top_k, no_trade, random_top_k
from pytaaadl_rl.selection import ProbabilityPrediction, select_probabilities


def test_strict_threshold_top_k_and_unfilled_cash_slots() -> None:
    prediction = ProbabilityPrediction(
        {"A": 0.5, "B": 0.5000001, "C": 0.9, "D": 0.7},
        model_version="fixture-v1",
    )
    selection = select_probabilities(prediction, ["A", "B", "C", "D"], number_stocks=3)
    assert selection.ordered_symbols == ("C", "D", "B")
    assert selection.probabilities == (0.9, 0.7, 0.5000001)
    assert selection.cash_slots == 0
    assert selection.cash_weight == 0.0


def test_probability_ties_are_broken_by_symbol() -> None:
    prediction = ProbabilityPrediction(
        {"ZZZ": 0.8, "AAA": 0.8, "MID": 0.79}, model_version="fixture"
    )
    selection = select_probabilities(prediction, ["ZZZ", "AAA", "MID"], number_stocks=2)
    assert selection.symbols == ("AAA", "ZZZ")


def test_no_candidate_is_successful_all_cash() -> None:
    prediction = ProbabilityPrediction(
        {"A": 0.1, "B": 0.5}, model_version="fixture"
    )
    selection = select_probabilities(prediction, ["A", "B"], number_stocks=5)
    assert selection.status == "ALL_CASH"
    assert selection.selected_count == 0
    assert selection.cash_slots == 5
    assert selection.cash_weight == 1.0


@pytest.mark.parametrize("value", [math.nan, math.inf, -0.1, 1.1])
def test_invalid_probabilities_are_run_errors(value: float) -> None:
    with pytest.raises(MarketDataError, match="invalid probability"):
        ProbabilityPrediction({"A": value}, model_version="fixture")


def test_deterministic_baselines_are_reproducible() -> None:
    eligible = ["C", "A", "B"]
    assert lexicographic_top_k(eligible, 2).symbols == ("A", "B")
    assert random_top_k(eligible, 2, seed=17).symbols == random_top_k(
        eligible, 2, seed=17
    ).symbols
    assert no_trade(eligible, 2).all_cash
