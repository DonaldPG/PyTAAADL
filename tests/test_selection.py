from __future__ import annotations

import math

import pytest

from pytaaadl_rl.data import MarketDataError
from pytaaadl_rl.baselines import lexicographic_top_k, no_trade, random_top_k
from pytaaadl_rl.selection import (
    ProbabilityPrediction,
    select_exposure,
    select_probabilities,
)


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


def test_clipped_scores_rank_directly_without_raw_logit_tiebreaking() -> None:
    prediction = ProbabilityPrediction(
        {"AAA": 1.0, "BBB": 1.0, "CCC": 1.0, "DDD": 1.0, "LOW": 0.5},
        model_version="fixture",
        logits={"AAA": 20.0, "BBB": 28.0, "CCC": 24.0, "DDD": 28.0, "LOW": 99.0},
    )
    selection = select_probabilities(prediction, list(prediction.probabilities), number_stocks=3)
    assert selection.symbols == ("AAA", "BBB", "CCC")
    assert selection.probabilities == (1.0, 1.0, 1.0)


def test_logits_do_not_reorder_clipped_scores() -> None:
    prediction = ProbabilityPrediction(
        {"A": 0.6, "B": 0.8, "C": 0.7},
        model_version="fixture",
        logits={"A": math.log(1.5), "B": math.log(4.0), "C": math.log(7 / 3)},
    )
    assert select_probabilities(prediction, ["A", "B", "C"], number_stocks=2).symbols == (
        "B", "C"
    )


@pytest.mark.parametrize("logits", [{"A": math.inf}, {"B": 2.0}, {"a": 1.0, " A ": 2.0}])
def test_invalid_or_misaligned_logits_are_run_errors(logits: dict[str, float]) -> None:
    with pytest.raises(MarketDataError):
        ProbabilityPrediction({"A": 0.9}, model_version="fixture", logits=logits)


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


@pytest.mark.parametrize("exposure_slots", [0, 1, 3])
def test_learned_exposure_decoder_selects_exact_slot_count(exposure_slots: int) -> None:
    prediction = ProbabilityPrediction(
        {"AAA": 0.2, "BBB": 0.8, "CCC": 0.4, "DDD": 0.1},
        model_version="fixture",
        logits={"AAA": 2.0, "BBB": 1.0, "CCC": 3.0, "DDD": 2.0},
    )

    selection = select_exposure(
        prediction,
        list(prediction.probabilities),
        exposure_slots=exposure_slots,
        number_stocks=3,
    )

    assert selection.selected_count == exposure_slots
    assert selection.cash_slots == 3 - exposure_slots
    assert selection.cash_weight == pytest.approx((3 - exposure_slots) / 3)
    assert sum(selection.conceptual_slot_weights) == pytest.approx(exposure_slots / 3)


def test_learned_exposure_decoder_ranks_raw_logits_then_symbol() -> None:
    prediction = ProbabilityPrediction(
        {"AAA": 1.0, "BBB": 1.0, "CCC": 1.0},
        model_version="fixture",
        logits={"AAA": 4.0, "BBB": 5.0, "CCC": 4.0},
    )

    selection = select_exposure(
        prediction, ["AAA", "BBB", "CCC"], exposure_slots=2, number_stocks=2
    )

    assert selection.symbols == ("BBB", "AAA")


def test_learned_exposure_decoder_rejects_insufficient_support() -> None:
    prediction = ProbabilityPrediction(
        {"AAA": 1.0},
        model_version="fixture",
        logits={"AAA": 1.0},
    )

    with pytest.raises(MarketDataError, match="exceed executable stock support"):
        select_exposure(prediction, ["AAA"], exposure_slots=2, number_stocks=2)
