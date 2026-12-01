"""Tests for the classic 12-1 momentum factor.

The toy panel is small enough to verify by hand. With ``lookback=4`` and
``skip=2`` the raw signal on date ``t`` is ``P[t-2] / P[t-4] - 1``, i.e. the
window ``[t-lookback, t-skip]``, ranked across tickers on that date.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mf.factors.momentum import momentum_12_1

DATES = pd.date_range("2026-01-01", periods=8, freq="D")
NAN4 = [np.nan] * 4


def toy_close() -> pd.DataFrame:
    """8 sessions, 4 tickers, plus one single-day jump to move the ranking."""
    return pd.DataFrame(
        {
            "AAA": [100, 102, 104, 106, 108, 110, 112, 114],  # steady uptrend
            "BBB": [100, 100, 100, 100, 100, 100, 100, 100],  # flat
            "CCC": [100, 98, 96, 94, 92, 90, 88, 86],  # steady downtrend
            "DDD": [100, 100, 100, 100, 100, 130, 130, 130],  # jumps on 01-06
        },
        index=DATES,
    )


def test_momentum_rank_matches_hand_computed_percentiles():
    """Cross-sectional percentile of the skip-adjusted return, date by date."""
    got = momentum_12_1(toy_close(), lookback=4, skip=2)

    # 01-05 raw: AAA +4.00%, BBB 0%, CCC -4.00%, DDD 0%
    #   → CCC 1/4=0.25, BBB & DDD tie at (2+3)/2=2.5 → 0.625, AAA 4/4=1.0
    # 01-06 raw: AAA 106/102-1, CCC 94/98-1, DDD 100/100-1=0 → same order
    # 01-07 raw: AAA 108/104-1, CCC 92/96-1, DDD 100/100-1=0 → same order
    # 01-08 raw: DDD 130/100-1=+30% takes rank 1, AAA 110/106-1 is rank 3
    expected = pd.DataFrame(
        {
            "AAA": NAN4 + [1.0, 1.0, 1.0, 0.75],
            "BBB": NAN4 + [0.625, 0.625, 0.625, 0.5],
            "CCC": NAN4 + [0.25, 0.25, 0.25, 0.25],
            "DDD": NAN4 + [0.625, 0.625, 0.625, 1.0],
        },
        index=DATES,
    )
    pd.testing.assert_frame_equal(got, expected)

    # No full lookback window yet → warm-up rows are entirely NaN.
    assert got.iloc[:4].isna().all().all()
    assert got.iloc[4:].notna().all().all()


def test_trailing_skip_days_never_enter_the_last_signal():
    """The last `skip` observations sit outside the window, so they cannot move it."""
    close = toy_close()
    base = momentum_12_1(close, lookback=4, skip=2)

    spiked = close.copy()
    spiked.loc[DATES[6]:, :] *= 100.0  # 最近 2 天暴涨，正好落在 skip 区间

    after = momentum_12_1(spiked, lookback=4, skip=2)

    # 01-08 window is [01-04, 01-06] → 01-07 / 01-08 不参与
    pd.testing.assert_series_equal(base.loc[DATES[7]], after.loc[DATES[7]])


def test_shifting_inside_the_skip_window_leaves_prior_dates_untouched():
    """A price shock at t changes the signal from t+skip on, not before."""
    close = toy_close()
    shocked = close.copy()
    shocked.loc[DATES[5], "DDD"] = 500.0  # shocks 01-06 only

    base = momentum_12_1(close, lookback=4, skip=2)
    after = momentum_12_1(shocked, lookback=4, skip=2)

    # 01-07 window is [01-03, 01-05] → it cannot see the 01-06 shock.
    pd.testing.assert_series_equal(base.loc[DATES[6]], after.loc[DATES[6]])
    # 01-08 window is [01-04, 01-06] → it does see the shock.
    assert after.loc[DATES[7], "DDD"] == pytest.approx(1.0)
    assert after.loc[DATES[7], "AAA"] == pytest.approx(0.75)


def test_default_12_1_window_with_deterministic_growth():
    """Default lookback=252 / skip=21 ranks a monotone 5-name panel."""
    n = 300
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    growth = {"AAA": 0.002, "BBB": 0.001, "CCC": 0.0, "DDD": -0.001, "EEE": -0.002}
    close = pd.DataFrame(
        {t: 100.0 * (1 + g) ** np.arange(n) for t, g in growth.items()}, index=idx
    )

    fac = momentum_12_1(close)  # 252-21 = 231 trading days of window

    assert fac.iloc[:252].isna().all().all()
    assert fac.iloc[252:].notna().all().all()

    # Interval return is (1+g)**231 - 1 → strictly ordered by g, so the
    # percentile is just average-rank / 5 for every valid date.
    expected = pd.Series({"AAA": 1.0, "BBB": 0.8, "CCC": 0.6, "DDD": 0.4, "EEE": 0.2})
    pd.testing.assert_series_equal(
        fac.iloc[252], expected, check_names=False, check_index_type=False
    )
    pd.testing.assert_series_equal(
        fac.iloc[-1], expected, check_names=False, check_index_type=False
    )


def test_zero_lookback_window_degrades_to_daily_return():
    """lookback=1 / skip=0 must rank the one-day return."""
    close = pd.DataFrame(
        {"AAA": [100.0, 110.0], "BBB": [100.0, 100.0], "CCC": [100.0, 90.0]},
        index=DATES[:2],
    )
    fac = momentum_12_1(close, lookback=1, skip=0)
    assert fac.iloc[0].isna().all()
    assert fac.iloc[1].to_dict() == {"AAA": 1.0, "BBB": 2 / 3, "CCC": 1 / 3}
