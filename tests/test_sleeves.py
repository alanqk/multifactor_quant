"""Per-factor Top-N sleeves: selection, overlap, and the signal/hold separation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mf.backtest.sleeves import run_sleeve_book, select_top, summarize_monthly


def _panel(dates, names, value=np.nan):
    return pd.DataFrame(value, index=dates, columns=names)


@pytest.fixture()
def dates() -> pd.DatetimeIndex:
    return pd.bdate_range("2020-01-01", "2020-03-31")


@pytest.fixture()
def names() -> list[int]:
    return [101, 102, 103, 104, 105, 106]


def _scores(dates, names, ranking: dict[str, list[int]]) -> dict[str, pd.DataFrame]:
    """One panel per factor; ``ranking`` lists names best-first."""
    out = {}
    for i, (factor, order) in enumerate(ranking.items()):
        panel = _panel(dates, names)
        for rank, name in enumerate(order):
            panel[name] = 1.0 - 0.1 * rank
        out[factor] = panel
    return out


def test_each_sleeve_holds_its_own_top_n(dates, names):
    returns = _panel(dates, names, 0.001)
    tradable = _panel(dates, names, True)
    signal_dates = pd.DatetimeIndex(["2020-01-31", "2020-02-28"])
    scores = _scores(dates, names, {
        "f1": [101, 102], "f2": [103, 104], "f3": [105, 106]})

    book = run_sleeve_book(scores, returns, tradable, signal_dates=signal_dates,
                           n_per_factor=2)

    first = book.holdings[book.holdings["signal_date"] == signal_dates[0]]
    assert len(first) == 6
    assert set(first["permno"]) == set(names)
    assert first["weight"].sum() == pytest.approx(1.0)
    assert np.allclose(first["weight"].to_numpy(), 1.0 / 6.0, rtol=1e-5)

    sel = book.selections[book.selections["signal_date"] == signal_dates[0]]
    assert sel.groupby("sleeve")["weight"].sum().to_dict() == pytest.approx(
        {"f1": 1.0, "f2": 1.0, "f3": 1.0})


def test_a_name_in_two_lists_carries_two_slices(dates, names):
    returns = _panel(dates, names, 0.0)
    tradable = _panel(dates, names, True)
    signal_dates = pd.DatetimeIndex(["2020-01-31", "2020-02-28"])
    # 101 tops both f1 and f2, so the union is five names but 101 gets 2/6
    scores = _scores(dates, names, {
        "f1": [101, 102], "f2": [101, 103], "f3": [104, 105]})

    book = run_sleeve_book(scores, returns, tradable, signal_dates=signal_dates,
                           n_per_factor=2)
    first = book.holdings[book.holdings["signal_date"] == signal_dates[0]].set_index("permno")
    assert len(first) == 5
    assert first.loc[101, "weight"] == pytest.approx(1.0 / 3.0)
    assert first.loc[101, "selected_by"] == "f1+f2"
    assert first["weight"].sum() == pytest.approx(1.0)


def test_signal_month_return_is_not_earned(dates, names):
    """Weights are struck at the signal close, so that session's return is skipped."""
    returns = _panel(dates, names, 0.0)
    returns.loc[pd.Timestamp("2020-01-31"), :] = 0.10
    tradable = _panel(dates, names, True)
    signal_dates = pd.DatetimeIndex(["2020-01-31", "2020-02-28"])
    scores = _scores(dates, names, {"f1": [101, 102], "f2": [103, 104], "f3": [105, 106]})

    book = run_sleeve_book(scores, returns, tradable, signal_dates=signal_dates,
                           n_per_factor=2)
    assert book.monthly.loc["2020-01-31", "portfolio"] == pytest.approx(0.0)
    assert book.daily.loc["2020-01-31"] .abs().max() == pytest.approx(0.0)


def test_holdings_do_not_depend_on_future_returns(dates, names):
    tradable = _panel(dates, names, True)
    signal_dates = pd.DatetimeIndex(["2020-01-31", "2020-02-28"])
    scores = _scores(dates, names, {"f1": [101, 102], "f2": [103, 104], "f3": [105, 106]})

    flat = _panel(dates, names, 0.0)
    spike = flat.copy()
    spike.loc[spike.index >= pd.Timestamp("2020-01-31"), :] = 0.20

    a = run_sleeve_book(scores, flat, tradable, signal_dates=signal_dates, n_per_factor=2)
    b = run_sleeve_book(scores, spike, tradable, signal_dates=signal_dates, n_per_factor=2)

    first = a.holdings[a.holdings["signal_date"] == signal_dates[0]].set_index("permno")
    second = b.holdings[b.holdings["signal_date"] == signal_dates[0]].set_index("permno")
    pd.testing.assert_series_equal(first["weight"], second["weight"])
    # but the second book must actually earn the spike
    assert b.monthly.loc["2020-02-29", "portfolio"] > 0.0


def test_unfilled_sleeve_keeps_its_cash(dates, names):
    """A sleeve with no eligible name holds cash rather than borrowing weight."""
    returns = _panel(dates, names, 0.0)
    tradable = _panel(dates, names, False)
    tradable.loc[:, 101] = True          # only one tradable name
    signal_dates = pd.DatetimeIndex(["2020-01-31", "2020-02-28"])
    scores = _scores(dates, names, {"f1": [101, 102], "f2": [103, 104], "f3": [105, 106]})

    book = run_sleeve_book(scores, returns, tradable, signal_dates=signal_dates,
                           n_per_factor=2)
    first = book.holdings[book.holdings["signal_date"] == signal_dates[0]]
    assert len(first) == 1
    assert first["weight"].sum() == pytest.approx(1.0 / 3.0)
    sel = book.selections[book.selections["signal_date"] == signal_dates[0]]
    assert sel["weight"].sum() == pytest.approx(1.0)      # that sleeve is fully invested


def test_select_top_respects_pool_and_liquidity():
    names = [1, 2, 3, 4]
    score = pd.Series([0.9, 0.8, 0.7, 0.6], index=names)
    tradable = pd.Series([True, True, False, True], index=names)
    universe = pd.Series([True, True, True, False], index=names)
    assert list(select_top(score, tradable, universe, 2).index) == [1, 2]
    assert list(select_top(score, tradable, None, 2).index) == [1, 2]
    assert list(select_top(score, None, universe, 3).index) == [1, 2, 3]


def test_summarize_monthly_uses_risk_free_for_sharpe():
    idx = pd.date_range("2020-01-31", periods=24, freq="ME")
    ret = pd.Series([0.02, -0.01] * 12, index=idx)
    rf = pd.Series(0.0, index=idx)
    rich = summarize_monthly(ret, rf=rf)
    poor = summarize_monthly(ret - 0.02, rf=rf)
    assert rich["cagr"] > poor["cagr"]
    assert rich["sharpe"] > poor["sharpe"]
    # a down month must show up as a drawdown
    assert rich["max_drawdown"] < 0.0
    # the CAGR of a two-state series is the geometric mean
    assert rich["cagr"] == pytest.approx((1.02 * 0.99) ** 6 - 1, rel=1e-3)
