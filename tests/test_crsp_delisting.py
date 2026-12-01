"""Delisting returns are part of the CRSP return stream, not a price event.

CIZ puts the delisting return on a ``TradingStatusFlg == 'D'`` pseudo row dated
the session after the last trade (``SecurityType='N/A'``, ``DlyPrc=0``).  The
loader has to keep it in ``returns`` while keeping it out of ``prices`` --
dropping it values every delisting at 0% and silently inflates performance.
"""

from __future__ import annotations

import pandas as pd
import pytest

from mf.data.crsp import load_crsp

PANEL_COLUMNS = [
    "PERMNO", "DlyCalDt", "DlyRet", "DlyPrc", "DlyVol", "DlyCap", "ShrOut",
    "DlyClose", "PrimaryExch", "ExchangeTier", "SecurityType", "ShareType",
    "TradingStatusFlg", "SICCD", "Ticker", "CUSIP", "DelActionType",
    "DelStatusType", "DelPaymentType", "vwretd", "ewretd", "sprtrn",
]


def _row(permno: int, dt: str, *, status: str, ret, price, sec="EQTY", share="NS"):
    return {
        "PERMNO": permno, "DlyCalDt": pd.Timestamp(dt), "DlyRet": ret,
        "DlyPrc": price, "DlyVol": 1_000.0, "DlyCap": 10_000.0,
        "ShrOut": 1_000.0, "DlyClose": price, "PrimaryExch": "Q",
        "ExchangeTier": "Q", "SecurityType": sec, "ShareType": share,
        "TradingStatusFlg": status, "SICCD": 3_571, "Ticker": "TEST",
        "CUSIP": "00000000", "DelActionType": "N/A", "DelStatusType": "N/A",
        "DelPaymentType": "N/A", "vwretd": 0.0, "ewretd": 0.0, "sprtrn": 0.0,
    }


@pytest.fixture()
def parquet(tmp_path):
    rows = [
        _row(10001, "2020-01-02", status="A", ret=0.010, price=10.0),
        _row(10001, "2020-01-03", status="A", ret=-0.020, price=9.8),
        # delisting pseudo row: no price, but a -100% return
        _row(10001, "2020-01-06", status="D", ret=-1.0, price=0.0, sec="N/A"),
        # a second, still-listed name so the panel is not degenerate
        _row(10002, "2020-01-02", status="A", ret=0.005, price=20.0),
        _row(10002, "2020-01-03", status="A", ret=0.005, price=20.1),
        _row(10002, "2020-01-06", status="A", ret=0.005, price=20.2),
    ]
    df = pd.DataFrame(rows, columns=PANEL_COLUMNS)
    path = tmp_path / "crsp.parquet"
    df.to_parquet(path, index=False)
    return path


def test_delisting_return_survives_into_returns(parquet):
    panel = load_crsp(parquet, start="2020-01-01", end="2020-12-31",
                      min_price=0.0, min_adv_usd=0.0, adv_window=2)

    assert panel.returns.loc["2020-01-06", 10001] == pytest.approx(-1.0)
    # the -100% must not leak into the price / market-cap panels
    assert pd.isna(panel.prices.loc["2020-01-06", 10001])
    assert pd.isna(panel.market_cap.loc["2020-01-06", 10001])
    # and the delisting session must never be flagged tradable
    assert not bool(panel.tradable.loc["2020-01-06", 10001])


def test_normal_returns_and_prices_are_untouched(parquet):
    panel = load_crsp(parquet, start="2020-01-01", end="2020-12-31",
                      min_price=0.0, min_adv_usd=0.0, adv_window=2)

    assert panel.returns.loc["2020-01-02", 10001] == pytest.approx(0.010, rel=1e-6)
    assert panel.prices.loc["2020-01-03", 10001] == pytest.approx(9.8, rel=1e-6)
    assert panel.returns.loc["2020-01-06", 10002] == pytest.approx(0.005, rel=1e-6)


def test_delisting_date_joins_the_calendar(parquet):
    panel = load_crsp(parquet, start="2020-01-01", end="2020-12-31",
                      min_price=0.0, min_adv_usd=0.0, adv_window=2)
    assert pd.Timestamp("2020-01-06") in panel.dates
