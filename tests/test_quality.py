"""Tests for the quality factor: GP/Assets, its CAGR, and interest coverage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mf.factors.quality import _cagr_from_level, quality_factor

DATES = pd.date_range("2020-01-01", periods=1300, freq="B")
QUARTERS = pd.date_range("2014-12-31", "2025-03-31", freq="QE")
TICKERS = ["AAA", "BBB", "CCC", "DDD"]


def stepped_level() -> pd.DataFrame:
    """Deliberately stepped panel: 100 → 200 (2x) → 800 (4x)."""
    return pd.DataFrame(
        {
            "AAA": np.r_[np.full(756, 100.0), np.full(504, 200.0), np.full(40, 800.0)],
            "BBB": np.full(1300, 100.0),  # flat → CAGR 0
            "CCC": np.r_[np.full(756, 100.0), np.full(544, -50.0)],  # flips negative
        },
        index=DATES,
    )


def test_cagr_uses_5y_and_falls_back_to_3y():
    out = _cagr_from_level(stepped_level(), years=5, min_years=3)

    # lag = 252*5 = 1260, min_lag = 252*3 = 756
    assert out.iloc[:756].isna().all().all()          # nothing available yet
    assert out.iloc[756]["AAA"] == pytest.approx(2 ** (1 / 3) - 1)   # 3y fallback
    assert out.iloc[1259]["AAA"] == pytest.approx(2 ** (1 / 3) - 1)
    assert out.iloc[1260]["AAA"] == pytest.approx(8 ** (1 / 5) - 1)  # now 5y
    assert out.iloc[-1]["AAA"] == pytest.approx(8 ** (1 / 5) - 1)

    # flat level → zero growth
    assert out.iloc[-1]["BBB"] == pytest.approx(0.0)


def test_cagr_is_nan_when_levels_change_sign():
    out = _cagr_from_level(stepped_level(), years=5, min_years=3)
    # ratio = -50 / 100 = -0.5, and (-0.5) ** 0.2 is not real
    assert np.isnan(out.iloc[-1]["CCC"])


def test_cagr_is_nan_when_past_level_is_zero():
    level = pd.DataFrame(
        {"AAA": np.r_[np.zeros(1300 - 300), np.full(300, 100.0)]}, index=DATES
    )
    out = _cagr_from_level(level, years=5, min_years=3)
    assert out["AAA"].isna().all()  # divide by zero → NaN everywhere


def panel_fundamentals() -> pd.DataFrame:
    """gp compounds 10%/quarter (AAA), -5%/quarter (BBB), flat (CCC), turns negative (DDD)."""
    n = len(QUARTERS)
    gp = {
        "AAA": 100 * 1.1 ** np.arange(n),
        "BBB": 100 * 0.95 ** np.arange(n),
        "CCC": np.full(n, 150.0),
        "DDD": np.r_[np.full(30, 100.0), np.full(n - 30, -50.0)],
    }
    intexp = {"AAA": 10.0, "BBB": 50.0, "CCC": 0.0, "DDD": 200.0}
    rows = [
        (t, d, "ART", gp[t][i], 1000.0, 100.0, intexp[t], np.nan)
        for t in gp
        for i, d in enumerate(QUARTERS)
    ]
    return pd.DataFrame(
        rows,
        columns=["ticker", "date", "dimension", "gp", "assets", "ebit", "intexp", "interestcoverage"],
    )


def close_panel() -> pd.DataFrame:
    return pd.DataFrame(1.0, index=DATES, columns=TICKERS)


def test_quality_factor_is_the_mean_of_three_ranks():
    fac = quality_factor(close_panel(), panel_fundamentals())
    last = fac.iloc[-1]

    # gpa rank: AAA 1.0 / CCC 0.75 / BBB 0.5 / DDD 0.25
    # growth rank: AAA 1.0 / CCC 2/3 / BBB 1/3 / DDD NaN
    # coverage rank: AAA 1.0 / BBB 2/3 / DDD 1/3 / CCC NaN
    assert last["AAA"] == pytest.approx((1.0 + 1.0 + 1.0) / 3)
    assert last["BBB"] == pytest.approx((0.5 + 1 / 3 + 2 / 3) / 3)
    # CCC has no coverage (zero interest expense) → averaged over 2 metrics
    assert last["CCC"] == pytest.approx((0.75 + 2 / 3) / 2)
    # DDD has no growth (negative GP) → averaged over 2 metrics
    assert last["DDD"] == pytest.approx((0.25 + 1 / 3) / 2)


def test_coverage_falls_back_to_ebit_over_abs_interest_expense():
    fund = panel_fundamentals()
    assert fund["interestcoverage"].isna().all()

    fac = quality_factor(close_panel(), fund)
    # ebit=100 → AAA 10, BBB 2, DDD 0.5, CCC NaN (intexp=0)
    assert not fac["AAA"].isna().all()
    assert not fac["DDD"].isna().all()


def test_coverage_is_clipped_to_the_range():
    """Raw coverage 1e6 / 150 / 50: clipping makes the first two tie at 100."""
    rows = []
    for t, ebit in (("AAA", 1_000_000.0), ("BBB", 150.0), ("CCC", 50.0)):
        rows += [
            (t, d, "ART", 100.0, 1000.0, ebit, 1.0, np.nan) for d in QUARTERS
        ]
    fund = pd.DataFrame(
        rows,
        columns=["ticker", "date", "dimension", "gp", "assets", "ebit", "intexp", "interestcoverage"],
    )
    close = pd.DataFrame(1.0, index=DATES, columns=["AAA", "BBB", "CCC"])

    fac = quality_factor(close, fund).iloc[-1]

    # identical gpa → all tie at avg rank 2/3; identical growth (0) → 2/3
    # coverage after clip: AAA=BBB=100 (tie, avg rank 2.5/3), CCC=50 (rank 1/3)
    assert fac["AAA"] == pytest.approx(fac["BBB"])
    assert fac["AAA"] == pytest.approx((2 / 3 + 2 / 3 + 2.5 / 3) / 3)
    assert fac["CCC"] == pytest.approx((2 / 3 + 2 / 3 + 1 / 3) / 3)
    assert fac["AAA"] > fac["CCC"]


def test_zero_interest_expense_yields_nan_coverage():
    n = len(QUARTERS)
    fund = pd.DataFrame(
        [("AAA", d, "ART", 100.0, 1000.0, 100.0, 0.0, np.nan) for d in QUARTERS],
        columns=["ticker", "date", "dimension", "gp", "assets", "ebit", "intexp", "interestcoverage"],
    )
    fac = quality_factor(pd.DataFrame(1.0, index=DATES, columns=["AAA"]), fund)
    # gpa still ranks (1 name → 1.0), coverage is NaN → averaged over 1 metric
    assert fac.iloc[-1]["AAA"] == pytest.approx(1.0)
