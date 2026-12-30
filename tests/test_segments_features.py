from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from pytaaadl_rl.features import (
    build_monthly_decision,
    contiguous_history_eligible,
    eligibility_at_decision,
    monthly_decision_indexes,
    threshold_labels,
)
from pytaaadl_rl.splits import PseudoPricePanel, contiguous_segments
from pytaaadl_rl.data import MarketDataError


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


def test_inverse_pseudo_prices_use_reciprocal_returns_and_reset_after_gaps(
    synthetic_panel,
) -> None:
    prices = synthetic_panel.adjusted_close[:5, :2].copy()
    prices[2, 1] = np.nan
    short = replace(
        synthetic_panel,
        dates=synthetic_panel.dates[:5],
        adjusted_close=prices,
        symbols=synthetic_panel.symbols[:2],
    )
    raw_before = short.adjusted_close.copy()
    pseudo = PseudoPricePanel.from_inverse_returns(short)

    assert pseudo.prices[0].tolist() == [100.0, 100.0]
    assert pseudo.prices[1, 0] == pytest.approx(
        100.0 * short.adjusted_close[0, 0] / short.adjusted_close[1, 0]
    )
    assert pseudo.prices[2, 0] == pytest.approx(
        pseudo.prices[1, 0] * short.adjusted_close[1, 0] / short.adjusted_close[2, 0]
    )
    assert np.isnan(pseudo.prices[2, 1])
    assert pseudo.prices[3, 1] == 100.0
    assert pseudo.prices[4, 1] == pytest.approx(
        100.0 * short.adjusted_close[3, 1] / short.adjusted_close[4, 1]
    )
    np.testing.assert_array_equal(short.adjusted_close, raw_before)


def test_inverse_pseudo_prices_reset_across_omitted_sessions(synthetic_panel) -> None:
    short = replace(
        synthetic_panel,
        dates=synthetic_panel.dates[:5],
        adjusted_close=synthetic_panel.adjusted_close[:5, :2].copy(),
        symbols=synthetic_panel.symbols[:2],
    )
    pseudo = PseudoPricePanel.from_inverse_returns(
        short, permitted_sessions=(True, True, False, True, True)
    )

    assert [(part.start, part.stop) for part in pseudo.segments] == [(0, 1), (3, 4)]
    assert np.isnan(pseudo.prices[2]).all()
    assert pseudo.prices[3].tolist() == [100.0, 100.0]
    assert pseudo.prices[4, 0] == pytest.approx(
        100.0 * short.adjusted_close[3, 0] / short.adjusted_close[4, 0]
    )


def test_monthly_features_can_use_inverse_prices_with_raw_eligibility(
    synthetic_panel,
) -> None:
    decision_index, _ = monthly_decision_indexes(synthetic_panel)[-2]
    eligible = eligibility_at_decision(synthetic_panel, decision_index, 2)
    inverse_prices = PseudoPricePanel.from_inverse_returns(synthetic_panel).prices

    raw_decision = build_monthly_decision(
        synthetic_panel,
        decision_index,
        2,
        eligible_symbols=eligible,
    )
    inverse_decision = build_monthly_decision(
        synthetic_panel,
        decision_index,
        2,
        eligible_symbols=eligible,
        feature_prices=inverse_prices,
    )

    assert inverse_decision.eligible_symbols == raw_decision.eligible_symbols
    assert raw_decision.eligible_symbols
    symbol = raw_decision.eligible_symbols[0]
    row = raw_decision.eligible_symbols.index(symbol)
    column = synthetic_panel.symbols.index(symbol)
    raw_return = (
        synthetic_panel.adjusted_close[decision_index, column]
        / synthetic_panel.adjusted_close[decision_index - 1, column]
        - 1.0
    )
    inverse_return = (
        inverse_prices[decision_index, column]
        / inverse_prices[decision_index - 1, column]
        - 1.0
    )
    assert raw_decision.feature_tensor[row, -1, 0] == pytest.approx(raw_return)
    assert inverse_decision.feature_tensor[row, -1, 0] == pytest.approx(
        inverse_return
    )
    assert inverse_return == pytest.approx(1.0 / (1.0 + raw_return) - 1.0)

    with pytest.raises(MarketDataError, match="feature_prices"):
        build_monthly_decision(
            synthetic_panel,
            decision_index,
            2,
            eligible_symbols=eligible,
            feature_prices=np.empty((1, 1)),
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
