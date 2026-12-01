from __future__ import annotations

import pandas as pd
import pytest

from pytaaadl_rl.data import MarketDataError, MarketPanel, load_market_panel


def test_hdf_adapter_preserves_dates_symbols_shape_key_hash(tmp_path) -> None:
    source = tmp_path / "market.h5"
    frame = pd.DataFrame(
        [[10.0, 4.0], [11.0, 5.0]],
        index=["2024-01-03", "2024-01-04"],
        columns=[" msft ", "aapl"],
    )
    frame.to_hdf(source, key="SP500_Symbols", mode="w")
    symbol_file = tmp_path / "symbols.txt"
    symbol_file.write_text("msft\naapl\nmissing\n", encoding="utf-8")

    panel = load_market_panel(
        source, key="SP500_Symbols", symbols_path=symbol_file
    )

    assert panel.shape == (2, 2)
    assert panel.symbols == ("AAPL", "MSFT")
    assert panel.universe_symbols == ("AAPL", "MSFT")
    assert panel.missing_from_hdf5 == ("MISSING",)
    assert panel.dates == tuple(pd.to_datetime(frame.index).date)
    assert panel.hdf5_key == "SP500_Symbols"
    assert len(panel.data_hash) == 64
    assert not panel.adjusted_close.flags.writeable
    with pytest.raises(ValueError):
        panel.adjusted_close[0, 0] = 999.0
    assert panel.frame().columns.tolist() == ["AAPL", "MSFT"]
    assert panel.frame().iloc[0].tolist() == [4.0, 10.0]


def test_hdf_adapter_fails_explicitly_for_missing_file_and_key(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        load_market_panel(tmp_path / "absent.h5")

    source = tmp_path / "market.h5"
    pd.DataFrame({"A": [1.0]}, index=["2024-01-02"]).to_hdf(
        source, key="wrong", mode="w"
    )
    with pytest.raises(MarketDataError, match="available keys"):
        load_market_panel(source, key="SP500_Symbols")


def test_hdf_adapter_rejects_normalized_duplicate_symbols(tmp_path) -> None:
    source = tmp_path / "market.h5"
    pd.DataFrame(
        [[1.0, 2.0]], index=["2024-01-02"], columns=["AAPL", " aapl "]
    ).to_hdf(source, key="SP500_Symbols", mode="w")
    with pytest.raises(MarketDataError, match="duplicate symbols"):
        MarketPanel.from_hdf5(source)
