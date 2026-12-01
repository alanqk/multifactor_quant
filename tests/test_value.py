"""Tests for the value factor: PIT alignment, ratio construction, rank averaging.

Panel: 4 names, 3 research dates, 2 filing dates. CCC is loss-making (negative
earnings) and DDD files later than the others, so both edge cases show up in the
numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mf.data.loader import asof_fundamental_panel
from mf.factors.utils import cs_rank, safe_div
from mf.factors.value import value_factor

DATES = pd.to_datetime(["2026-01-02", "2026-02-02", "2026-04-20"])
TICKERS = ["AAA", "BBB", "CCC", "DDD"]

FIELDS = [
    "netinc",
    "equity",
    "revenue",
    "ebitda",
    "ev",
    "marketcap",
    "pe",
    "pb",
    "ps",
    "evebitda",
]


def fundamentals() -> pd.DataFrame:
    rows = [
        # ticker, filed on, dimension, netinc, equity, revenue, ebitda, ev, mcap, pe, pb, ps, evebitda
        ("AAA", "2026-01-15", "ART", 100, 500, 1000, 200, 2000, 1000, 10, 2.0, 1.0, 10),
        ("BBB", "2026-01-15", "ART", 50, 600, 500, 100, 3000, 2000, 40, 3.33, 4.0, 30),
        ("CCC", "2026-01-10", "ART", -50, 100, 300, -20, 800, 400, -8, 4.0, 1.33, -40),
        ("DDD", "2026-02-20", "ART", 30, 450, 600, 60, 900, 600, 20, 1.33, 1.0, 15),
        # quarterly duplicate must be ignored by the dimension filter
        ("AAA", "2026-01-15", "ARQ", 999, 999, 999, 999, 999, 999, 999, 999, 999, 999),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "ticker", "date", "dimension", "netinc", "equity", "revenue",
            "ebitda", "ev", "marketcap", "pe", "pb", "ps", "evebitda",
        ],
    )
    df["date"] = pd.to_datetime(df["date"])
    return df


def close_panel(columns: list[str] | None = None) -> pd.DataFrame:
    return pd.DataFrame(1.0, index=DATES, columns=columns or TICKERS)


def panels(fund: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    return asof_fundamental_panel(
        fund if fund is not None else fundamentals(), DATES, TICKERS, FIELDS, dimension="ART"
    )


def test_pit_panel_uses_the_filing_date():
    ni = panels()["netinc"]

    assert ni.loc["2026-01-02"].isna().all()          # nothing filed yet
    assert ni.loc["2026-02-02", "AAA"] == 100.0       # filed 01-15, forward-filled
    assert ni.loc["2026-02-02", "CCC"] == -50.0
    assert np.isnan(ni.loc["2026-02-02", "DDD"])      # filed 02-20, not visible yet
    assert ni.loc["2026-04-20", "DDD"] == 30.0
    assert ni.loc["2026-04-20", "AAA"] == 100.0       # the ARQ 999 row is filtered out


def test_ratios_come_from_statements_and_market_values():
    p = panels()
    ep = safe_div(p["netinc"], p["marketcap"])
    bp = safe_div(p["equity"], p["marketcap"])
    sp = safe_div(p["revenue"], p["marketcap"])
    ebitda_ev = safe_div(p["ebitda"], p["ev"])

    day = "2026-04-20"
    assert ep.loc[day].to_dict() == pytest.approx(
        {"AAA": 0.10, "BBB": 0.025, "CCC": -0.125, "DDD": 0.05}
    )
    assert bp.loc[day].to_dict() == pytest.approx(
        {"AAA": 0.50, "BBB": 0.30, "CCC": 0.25, "DDD": 0.75}
    )
    assert sp.loc[day].to_dict() == pytest.approx(
        {"AAA": 1.0, "BBB": 0.25, "CCC": 0.75, "DDD": 1.0}
    )
    assert ebitda_ev.loc[day].to_dict() == pytest.approx(
        {"AAA": 0.10, "BBB": 1 / 30, "CCC": -0.025, "DDD": 1 / 15}
    )


def test_factor_is_the_equal_weight_average_of_four_ranks():
    fac = value_factor(close_panel(), fundamentals())

    # 2026-01-02: no fundamentals filed → no score
    assert fac.loc["2026-01-02"].isna().all()

    # 2026-02-02: only AAA/BBB/CCC have data, so ranks are over 3 names
    feb = fac.loc["2026-02-02"]
    assert feb["AAA"] == pytest.approx(1.0)
    assert feb["BBB"] == pytest.approx((2 / 3 + 2 / 3 + 1 / 3 + 2 / 3) / 4)
    assert feb["CCC"] == pytest.approx((1 / 3 + 1 / 3 + 2 / 3 + 1 / 3) / 4)
    assert np.isnan(feb["DDD"])

    # 2026-04-20: 4 names → quartiles, averaged over 4 metrics
    apr = fac.loc["2026-04-20"]
    assert apr["AAA"] == pytest.approx((1.0 + 0.75 + 0.875 + 1.0) / 4)
    assert apr["BBB"] == pytest.approx((0.5 + 0.5 + 0.25 + 0.5) / 4)
    assert apr["CCC"] == pytest.approx((0.25 + 0.25 + 0.5 + 0.25) / 4)
    assert apr["DDD"] == pytest.approx((0.75 + 1.0 + 0.875 + 0.75) / 4)

    # cheap beats expensive: AAA (high EP, high EBITDA/EV) > DDD > BBB > CCC
    assert apr["AAA"] > apr["DDD"] > apr["BBB"] > apr["CCC"]


def test_falls_back_to_inverse_multiples_when_statements_are_absent():
    only_multiples = fundamentals().drop(
        columns=["netinc", "equity", "revenue", "ebitda", "ev", "marketcap"]
    )
    assert only_multiples["pe"].notna().any()

    pd.testing.assert_frame_equal(
        value_factor(close_panel(), only_multiples),
        value_factor(close_panel(), fundamentals()),
    )


def test_no_fallback_when_only_some_names_are_missing_components():
    fund = pd.DataFrame(
        [
            ("AAA", "2026-01-15", 100, 1000, 500, 1000, 200, 2000, 10),
            ("BBB", "2026-01-15", 50, np.nan, 600, 500, 100, 3000, 40),
        ],
        columns=["ticker", "date", "netinc", "marketcap", "equity", "revenue",
                 "ebitda", "ev", "pe"],
    )
    fund["date"] = pd.to_datetime(fund["date"])

    fac = value_factor(close_panel(["AAA", "BBB"]), fund)

    # BBB has no marketcap, so EP/BP/SP stay NaN — no fallback to 1/PE.
    # Only EBITDA/EV survives, and a single metric means its rank is the score.
    assert fac.loc["2026-02-02", "AAA"] == pytest.approx(1.0)
    assert fac.loc["2026-02-02", "BBB"] == pytest.approx(0.5)


def test_missing_metric_shrinks_the_average_for_every_member():
    fund = fundamentals()
    # statements win over multiples, so blanking ebitda (not evebitda) is what
    # removes the metric; the fallback stays off because other names still have it.
    fund.loc[fund["ticker"] == "DDD", "ebitda"] = np.nan

    fac = value_factor(close_panel(), fund)
    apr = fac.loc["2026-04-20"]

    # DDD averages 3 metrics instead of 4
    assert apr["DDD"] == pytest.approx((0.75 + 1.0 + 0.875) / 3)
    # and the other names' EBITDA/EV ranks are re-computed over 3 names only
    assert apr["BBB"] == pytest.approx((0.5 + 0.5 + 0.25 + 2 / 3) / 4)


def test_duplicate_filing_dates_raise():
    dup = pd.concat([fundamentals(), fundamentals().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        value_factor(close_panel(), dup)
