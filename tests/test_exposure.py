from datetime import date

import numpy as np
import pytest

from pytaaadl_rl.exposure import (
    EXPOSURE_FEATURE_NAMES,
    OrdinalExposureController,
    aggregate_dual_scores,
    apply_ordinal_cut_points,
    comparison_ratio,
    fit_ordinal_targets,
    rolling_year_end_metrics,
    selection_for_held_slots,
)
from pytaaadl_rl.selection import ProbabilityPrediction, select_probabilities


def test_fit_only_ordinal_targets_order_return_and_drawdown_outcomes():
    returns = np.arange(12, dtype=float)
    drawdowns = np.zeros(12, dtype=float)

    targets = fit_ordinal_targets(returns, drawdowns, levels=12)

    assert targets.labels.tolist() == list(range(12))
    validation = apply_ordinal_cut_points(
        [-1.0, 20.0],
        [-0.2, 0.0],
        returns,
        drawdowns,
        targets.cut_points,
    )
    assert validation.tolist() == [0, 11]


def test_ordinal_controller_emits_finite_normalized_probabilities():
    labels = np.repeat(np.arange(12), 3)
    features = labels[:, None].astype(float)
    controller = OrdinalExposureController.fit(
        features, labels, levels=12, regularization=2.0
    )

    decisions, probabilities = controller.decide(
        np.asarray([[0.0], [5.0], [11.0]])
    )

    assert probabilities.shape == (3, 12)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    assert probabilities.sum(axis=1) == pytest.approx(np.ones(3))
    assert decisions[0] < decisions[-1]


def test_aggregate_dual_scores_uses_matched_symbols_and_stable_feature_order():
    features = aggregate_dual_scores(
        {"A": 1.0, "B": 2.0, "C": 4.0},
        {"A": 4.0, "B": 2.0, "C": 1.0},
        ("A", "B"),
        ("A", "C"),
        universe_size=6,
    )

    assert features.names == EXPOSURE_FEATURE_NAMES
    assert len(features.values) == len(EXPOSURE_FEATURE_NAMES)
    assert features.values[-2] == pytest.approx(1 / 3)
    assert features.values[-1] == pytest.approx(0.5)
    assert features.values[11] == pytest.approx(1 / 3)


def test_aggregate_dual_scores_rejects_mismatched_pairs():
    with pytest.raises(ValueError, match="identical symbols"):
        aggregate_dual_scores(
            {"A": 1.0},
            {"B": 1.0},
            (),
            (),
            universe_size=2,
        )


def test_selection_for_held_slots_preserves_slot_budget_and_long_rank_order():
    prediction = ProbabilityPrediction(
        {symbol: 0.9 - index * 0.01 for index, symbol in enumerate("ABCDEFGHIJK")},
        "test",
    )
    full = select_probabilities(
        prediction,
        tuple("ABCDEFGHIJK"),
        minimum_selection_probability=0.0,
        number_stocks=11,
    )

    partial = selection_for_held_slots(full, 4)
    cash = selection_for_held_slots(full, 0)

    assert partial.ordered_symbols == ("A", "B", "C", "D")
    assert partial.conceptual_slot_weights == pytest.approx((1 / 11,) * 4)
    assert partial.cash_slots == 7
    assert partial.cash_weight == pytest.approx(7 / 11)
    assert cash.ordered_symbols == ()
    assert cash.cash_weight == 1.0


def test_rolling_year_end_metrics_uses_full_trailing_session_windows():
    dates = (
        date(2020, 12, 29), date(2020, 12, 30), date(2020, 12, 31),
        date(2021, 12, 29), date(2021, 12, 30), date(2021, 12, 31),
        date(2022, 12, 29), date(2022, 12, 30), date(2022, 12, 31),
    )
    values = np.asarray([100, 101, 100, 100, 102, 101, 101, 103, 102], dtype=float)

    reports = rolling_year_end_metrics(
        dates,
        values,
        start_date=dates[0],
        end_date=dates[-1],
        window_sessions=2,
    )

    assert [row["end_year"] for row in reports] == [2020, 2021, 2022]
    assert reports[0]["window_start"] == dates[0].isoformat()
    assert reports[0]["window_end"] == dates[2].isoformat()
    assert all("average_drawdown" in row and "sortino" in row for row in reports)


def test_comparison_ratio_uses_matching_years_and_reports_denominator():
    candidate = (
        {"end_year": 2020, "sharpe": 1.0},
        {"end_year": 2021, "sharpe": 0.5},
        {"end_year": 2022, "sharpe": None},
    )
    reference = (
        {"end_year": 2020, "sharpe": 0.8},
        {"end_year": 2021, "sharpe": 0.6},
        {"end_year": 2022, "sharpe": 0.7},
    )

    ratio, count = comparison_ratio(candidate, reference, metric="sharpe")

    assert ratio == pytest.approx(0.5)
    assert count == 2
