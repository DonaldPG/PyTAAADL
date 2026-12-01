from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from pytaaadl_rl.data import MarketPanel


@pytest.fixture
def synthetic_panel() -> MarketPanel:
    business_dates = pd.bdate_range("2019-12-24", periods=570)
    holidays = {date(2019, 12, 25), date(2020, 1, 1)}
    dates = tuple(
        value.date() for value in business_dates if value.date() not in holidays
    )[:560]
    symbols = ("AAPL", "MSFT", "NVDA", "TSLA")
    # Deliberately simple returns make monthly and pseudo-price fixtures
    # independently hand-checkable.
    returns = np.array(
        [
            [0.01, -0.005, 0.02, 0.0],
            [-0.005, 0.01, 0.0, 0.015],
            [0.02, 0.0, -0.01, -0.005],
            [0.0, 0.015, 0.005, 0.02],
        ]
    )
    closes = np.empty((len(dates), len(symbols)), dtype=float)
    closes[0] = [100.0, 50.0, 20.0, 10.0]
    for index in range(1, len(dates)):
        closes[index] = closes[index - 1] * (1.0 + returns[(index - 1) % 4])
    # One missing endpoint makes the fixture exercise the no-fill case without
    # permitting any forward/backward filling.
    closes[20, 3] = np.nan
    closes.setflags(write=False)
    return MarketPanel(
        dates=dates,
        symbols=symbols,
        adjusted_close=closes,
        source_path=__file__,
        data_hash="synthetic",
    )


@pytest.fixture
def four_dates() -> tuple[date, ...]:
    return (
        date(2020, 1, 2),
        date(2020, 1, 3),
        date(2020, 1, 6),
        date(2020, 1, 7),
    )
