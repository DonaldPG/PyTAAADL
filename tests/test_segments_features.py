from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from pytaaadl_rl.features import (
    build_monthly_decision,
    contiguous_history_eligible,
    monthly_decision_indexes,
    threshold_labels,
)
from pytaaadl_rl.data import panel_with_price_mode
from pytaaadl_rl.splits import PseudoPricePanel, contiguous_segments


def test_omitted_session_creates_two_segments_and_resets_pseudo(
    synthetic_panel,
) -> None:
    short = replace(
        synthetic_panel,
        dates=synthetic_panel.dates[:5],
        adjusted_close=synthetic_panel.adjusted_close[:5, :2].copy(),
        symbols=synthetic_panel.symbols[:2],
    )
    pseudo = PseudoPricePanel.from_market_panel(
        short, permitted_sessions=(True, True, False, True, True)
    )

    assert [(part.start, part.stop) for part in pseudo.segments] == [
        (0, 1),
        (3, 4),
    ]
    assert pseudo.prices[0].tolist() == [100.0, 100.0]
    assert np.isnan(pseudo.prices[2]).all()
    assert pseudo.prices[3].tolist() == [100.0, 100.0]
    assert pseudo.prices[4, 0] == pytest.approx(
        100.0 * (short.adjusted_close[4, 0] / short.adjusted_close[3, 0])
    )
    assert pseudo.prices[4, 1] != pseudo.prices[1, 1] * (
        short.adjusted_close[4, 1] / short.adjusted_close[2, 1]
    )


def test_contiguous_segments_reject_empty_cross_boundary_chaining() -> None:
    assert [(x.start, x.stop) for x in contiguous_segments(6, [1, 1, 0, 0, 1, 1])] == [
        (0, 1),
        (4, 5),
    ]


def test_original_history_warmup_and_no_gap_crossing(synthetic_panel) -> None:
    permitted = np.ones(len(synthetic_panel.dates), dtype=bool)
    omission = 300
    permitted[omission] = False

    before = omission - 1
    immediately_after = omission + 1
    after_warmup = omission + 254
    assert contiguous_history_eligible(
        synthetic_panel, before, 2, permitted_sessions=permitted
    )
    assert not contiguous_history_eligible(
        synthetic_panel, immediately_after, 2, permitted_sessions=permitted
    )
    assert not contiguous_history_eligible(
        synthetic_panel, after_warmup - 1, 2, permitted_sessions=permitted
    )
    assert contiguous_history_eligible(
        synthetic_panel, after_warmup, 2, permitted_sessions=permitted
    )

    resumed = build_monthly_decision(
        synthetic_panel, after_warmup, 2, permitted_sessions=permitted
    )
    assert resumed.feature_tensor.shape[1:] == (2, 9)
    assert 0 < resumed.feature_tensor.shape[0] <= 4
    assert np.isfinite(resumed.feature_tensor).all()


def test_monthly_indexes_labels_use_exact_next_sessions(synthetic_panel) -> None:
    decision, fill = monthly_decision_indexes(synthetic_panel)[1]
    horizon = 21
    samples = threshold_labels(synthetic_panel, horizon, threshold=0.0)
    sample = next(item for item in samples if item.decision_date == synthetic_panel.dates[decision])

    assert sample.fill_date == synthetic_panel.dates[fill]
    assert sample.endpoint_date == synthetic_panel.dates[fill + horizon]
    expected = synthetic_panel.adjusted_close[fill + horizon, 0] / (
        synthetic_panel.adjusted_close[fill, 0]
    ) - 1.0
    assert sample.labels["AAPL"] == float(expected >= 0.0)


def test_inverse_panel_drives_features_and_horizon_targets(synthetic_panel) -> None:
    inverse = panel_with_price_mode(synthetic_panel, "inverse_daily_returns")
    decision, fill = next(
        pair for pair in monthly_decision_indexes(inverse) if pair[0] >= 252
    )
    column = inverse.symbols.index("AAPL")
    raw_daily = (
        synthetic_panel.adjusted_close[decision, column]
        / synthetic_panel.adjusted_close[decision - 1, column]
        - 1.0
    )
    proxy_daily = 1.0 / (1.0 + raw_daily) - 1.0

    features = build_monthly_decision(
        inverse, decision, 1, eligible_symbols=("AAPL",)
    )
    labels = threshold_labels(
        inverse, 21, threshold=proxy_daily, symbols=("AAPL",)
    )
    sample = next(
        item for item in labels if item.decision_date == inverse.dates[decision]
    )
    horizon_gain = (
        inverse.adjusted_close[fill + 21, column]
        / inverse.adjusted_close[fill, column]
        - 1.0
    )

    assert features.feature_tensor[0, 0, 0] == pytest.approx(proxy_daily)
    assert sample.labels["AAPL"] == float(horizon_gain >= proxy_daily)


def test_label_interval_cannot_cross_omission(synthetic_panel) -> None:
    permitted = np.ones(len(synthetic_panel.dates), dtype=bool)
    permitted[320] = False
    regular = threshold_labels(synthetic_panel, 21, 0.0)
    purged = threshold_labels(
        synthetic_panel, 21, 0.0, permitted_sessions=permitted
    )
    regular_dates = {sample.decision_date for sample in regular}
    purged_dates = {sample.decision_date for sample in purged}
    assert purged_dates < regular_dates


def test_feature_values_are_invariant_to_raw_price_scale(synthetic_panel) -> None:
    decision_index, _ = monthly_decision_indexes(synthetic_panel)[-2]
    first = build_monthly_decision(synthetic_panel, decision_index, 2)
    symbol = first.eligible_symbols[0]
    symbol_index = synthetic_panel.symbols.index(symbol)
    scaled_matrix = synthetic_panel.adjusted_close.copy()
    scaled_matrix[:, symbol_index] *= 1000.0
    scaled = replace(
        synthetic_panel,
        adjusted_close=scaled_matrix,
    )
    second = build_monthly_decision(scaled, decision_index, 2)

    first_row = first.eligible_symbols.index(symbol)
    second_row = second.eligible_symbols.index(symbol)
    np.testing.assert_allclose(
        first.feature_tensor[first_row],
        second.feature_tensor[second_row],
        rtol=1e-12,
        atol=1e-12,
    )
