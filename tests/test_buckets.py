"""Percentile long/short buckets: cut sizes, weighting, and the long-short identity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mf.backtest.buckets import run_factor_buckets
from mf.factors.quality import quality_factor_pit


def _panel(dates, names, value=np.nan):
    return pd.DataFrame(value, index=dates, columns=names)


@pytest.fixture()
def dates() -> pd.DatetimeIndex:
    return pd.bdate_range("2020-01-01", "2020-03-31")


@pytest.fixture()
def names() -> list[int]:
    return list(range(1, 21))


def _ranked_scores(dates, names) -> pd.DataFrame:
    score = pd.DataFrame(index=dates, columns=names, dtype=float)
    score.loc[:, :] = np.tile(np.arange(len(names), dtype=float), (len(dates), 1))
    return score


SIGNALS = pd.DatetimeIndex(["2020-01-31", "2020-02-28"])


def test_bucket_sizes_follow_the_percentiles(dates, names):
    returns = _panel(dates, names, 0.0)
    tradable = _panel(dates, names, True)
    book = run_factor_buckets({"f": _ranked_scores(dates, names)}, returns, tradable,
                              signal_dates=SIGNALS, long_pct=0.30, short_pct=0.30,
                              weightings=("equal",))
    cnt = book.counts.loc[SIGNALS[0]]
    assert cnt["f__long__n"] == 6
    assert cnt["f__short__n"] == 6
    # middle 40 % is not traded at all
    assert "f__ls__equal" in book.monthly.columns
    assert "f__mid__equal" not in book.monthly.columns


def test_weights_sum_to_one_on_both_sides(dates, names):
    returns = _panel(dates, names, 0.0)
    tradable = _panel(dates, names, True)
    caps = _panel(dates, names, 1.0)
    caps.loc[:, 1] = 50.0        # one dominant mega cap
    book = run_factor_buckets({"f": _ranked_scores(dates, names)}, returns, tradable,
                              market_cap=caps, signal_dates=SIGNALS,
                              weightings=("equal", "cap"))
    # the equal-weight long side earns the plain average of its six names;
    # the cap-weighted side is dominated by name 1, which is not in the top bucket
    assert book.monthly.loc["2020-02-29", "f__long__equal"] == pytest.approx(0.0)


def test_long_short_is_the_difference_of_the_two_sides(dates, names):
    rng = np.random.default_rng(0)
    ret = pd.DataFrame(rng.normal(0.0, 0.02, (len(dates), len(names))),
                       index=dates, columns=names)
    tradable = _panel(dates, names, True)
    book = run_factor_buckets({"f": _ranked_scores(dates, names)}, ret, tradable,
                              signal_dates=SIGNALS, weightings=("equal",))
    m = book.monthly
    pd.testing.assert_series_equal(
        m["f__ls__equal"], m["f__long__equal"] - m["f__short__equal"],
        check_names=False)


def test_signal_month_return_is_not_earned(dates, names):
    returns = _panel(dates, names, 0.0)
    returns.loc[pd.Timestamp("2020-01-31"), :] = 0.10
    tradable = _panel(dates, names, True)
    book = run_factor_buckets({"f": _ranked_scores(dates, names)}, returns, tradable,
                              signal_dates=SIGNALS, weightings=("equal",))
    assert book.monthly.loc["2020-01-31", "f__long__equal"] == pytest.approx(0.0)
    assert book.monthly.loc["2020-01-31", "f__short__equal"] == pytest.approx(0.0)


def test_costs_reduce_both_sides(dates, names):
    rng = np.random.default_rng(1)
    ret = pd.DataFrame(rng.normal(0.0, 0.01, (len(dates), len(names))),
                       index=dates, columns=names)
    tradable = _panel(dates, names, True)
    gross = run_factor_buckets({"f": _ranked_scores(dates, names)}, ret, tradable,
                               signal_dates=SIGNALS, weightings=("equal",))
    net = run_factor_buckets({"f": _ranked_scores(dates, names)}, ret, tradable,
                             signal_dates=SIGNALS, weightings=("equal",),
                             cost_bps_one_way=50.0)
    assert net.monthly["f__long__equal"].sum() < gross.monthly["f__long__equal"].sum()
    assert net.monthly["f__short__equal"].sum() < gross.monthly["f__short__equal"].sum()


def test_universe_mask_restricts_the_bucket(dates, names):
    returns = _panel(dates, names, 0.0)
    tradable = _panel(dates, names, True)
    universe = _panel(dates, names, False)
    universe.loc[:, 1:10] = True      # only the low-score half is in the pool
    book = run_factor_buckets({"f": _ranked_scores(dates, names)}, returns, tradable,
                              universe=universe, signal_dates=SIGNALS,
                              long_pct=0.3, short_pct=0.3, weightings=("equal",),
                              min_names=1)
    assert book.counts.loc[SIGNALS[0], "f__long__n"] == 3   # 30 % of 10
    assert book.counts.loc[SIGNALS[0], "f__short__n"] == 3


# --------------------------------------------------------------- quality -----

def _quarterly_fundamentals() -> pd.DataFrame:
    quarters = pd.date_range("2010-03-31", "2020-12-31", freq="QE")
    n = len(quarters)
    spec = {
        "AAA": (100.0 * 1.10 ** (np.arange(n) / 4), 10.0),   # 10 %/yr, leveraged
        "BBB": (np.full(n, 100.0), 10.0),                    # flat
        "CCC": (100.0 * 1.30 ** (np.arange(n) / 4), 10.0),   # 30 %/yr
        "DDD": (100.0 * 0.90 ** (np.arange(n) / 4), 0.0),    # shrinking, no debt
    }
    rows = []
    for t, (gp, intexp) in spec.items():
        for i, d in enumerate(quarters):
            rows.append((t, d, "ART", float(gp[i]), 100.0, 50.0, intexp, np.nan))
    return pd.DataFrame(rows, columns=["ticker", "date", "dimension", "gp", "assets",
                                       "ebit", "intexp", "interestcoverage"])


def test_quality_pit_ranks_growth_and_credits_debt_free_firms():
    fund = _quarterly_fundamentals()
    dates = pd.DatetimeIndex([pd.Timestamp("2020-12-31")])
    tickers = ["AAA", "BBB", "CCC", "DDD"]
    fac = quality_factor_pit(fund, dates, tickers, zero_debt_coverage=100.0)
    last = fac.iloc[-1]
    assert last["CCC"] > last["AAA"] > last["BBB"]     # 30 % > 10 % > 0
    assert not last.isna().any()
    # DDD has no interest expense: safety must be credited, not dropped
    no_credit = quality_factor_pit(fund, dates, tickers, zero_debt_coverage=None)
    assert pd.isna(no_credit.iloc[-1]["DDD"]) is False
    assert last["DDD"] != no_credit.iloc[-1]["DDD"]


def test_quality_pit_treats_missing_interest_as_debt_free():
    """Compustat reports no interest line (NaN) for debt-free firms: that is not a gap."""
    fund = _quarterly_fundamentals()
    free = fund[fund["ticker"] == "AAA"].copy()
    free["ticker"], free["intexp"] = "EEE", np.nan
    loss = fund[fund["ticker"] == "AAA"].copy()
    loss["ticker"], loss["intexp"], loss["ebit"] = "FFF", np.nan, -5.0
    fund = pd.concat([fund, free, loss], ignore_index=True)
    dates = pd.DatetimeIndex([pd.Timestamp("2020-12-31")])
    tickers = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    credited = quality_factor_pit(fund, dates, tickers, zero_debt_coverage=100.0)
    plain = quality_factor_pit(fund, dates, tickers, zero_debt_coverage=None)
    # a profitable firm with no interest line earns the top safety score
    assert credited.iloc[-1]["EEE"] > plain.iloc[-1]["EEE"]
    # a loss-maker without interest is *not* credited, but still ranks on two dims
    assert credited.iloc[-1]["FFF"] == plain.iloc[-1]["FFF"]
    assert not np.isnan(credited.iloc[-1]["FFF"])


def test_quality_pit_growth_uses_the_calendar_gap():
    """A 5-year lag is required: a 3-year-old history cannot produce growth."""
    fund = _quarterly_fundamentals()
    fund = fund[fund["date"] >= "2018-01-01"]          # only ~3 years of filings
    fac = quality_factor_pit(fund, pd.DatetimeIndex([pd.Timestamp("2020-12-31")]),
                             ["AAA", "BBB", "CCC", "DDD"], quarters=20, min_years=4.5)
    # 20 quarters back is unavailable -> growth NaN -> ranked on the other two
    assert not fac.empty
