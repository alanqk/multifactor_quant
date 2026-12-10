"""Book-level limits: single name, sector, MCTR, and the union book end to end."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mf.backtest.sleeves import run_sleeve_book
from mf.risk.limits import (
    DEFAULT_BOOK_LIMITS,
    BookLimits,
    apply_book_limits,
    mctr_shares,
    trailing_cov,
)


def _book(n: int = 30, one: float = 0.31) -> pd.Series:
    """``n`` names with the first one holding ``one`` of the capital."""
    rest = (1.0 - one) / (n - 1)
    w = pd.Series(rest, index=range(200, 200 + n), dtype=float)
    w.iloc[0] = one
    return w


def test_single_name_cap_binds_and_preserves_capital():
    w = _book()
    out = apply_book_limits(w)
    assert out.max() <= DEFAULT_BOOK_LIMITS.single + 1e-6
    assert out.sum() == pytest.approx(w.sum())
    assert (out.index == w.index).all()
    # nobody else is pushed over the cap by the redistribution
    assert out.max() <= DEFAULT_BOOK_LIMITS.single + 1e-6


def test_caps_redistribute_inside_the_invested_part_only():
    """A book with an unfilled sleeve keeps its cash instead of being levered up."""
    w = _book() * 0.75
    out = apply_book_limits(w)
    assert out.sum() == pytest.approx(0.75)
    assert out.max() <= DEFAULT_BOOK_LIMITS.single + 1e-6


def test_small_book_is_returned_untouched():
    w = pd.Series([1 / 3, 1 / 3, 1 / 3], index=[1, 2, 3])
    pd.testing.assert_series_equal(apply_book_limits(w), w)


def test_sector_cap_binds():
    """Four sectors, one of them over the cap: only that one is shrunk."""
    names = list(range(100, 130))
    labels = (["tech"] * 12 + ["fin"] * 6 + ["ind"] * 6 + ["hlth"] * 6)
    sector = pd.Series(labels, index=names)
    w = pd.Series(1 / 30, index=names)
    out = apply_book_limits(w, sector=sector)
    by_sector = out.groupby(sector.reindex(out.index)).sum()
    assert by_sector.max() <= 0.30 + 1e-6
    assert by_sector["tech"] == pytest.approx(0.30, abs=1e-3)
    assert out.sum() == pytest.approx(1.0)
    assert out.max() <= DEFAULT_BOOK_LIMITS.single + 1e-6


def test_mctr_cap_binds():
    names = list(range(300, 330))
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2020-01-01", periods=300)
    rets = pd.DataFrame(rng.normal(0.0, 0.01, size=(300, 30)), index=dates, columns=names)
    rets.iloc[:, 0] *= 6.0                     # one name carries six times the vol
    cov = trailing_cov(rets, dates[-1], names)
    assert cov is not None

    w = pd.Series(1 / 30, index=names)
    assert mctr_shares(w, cov).max() > 0.45
    out = apply_book_limits(w, cov=cov)
    assert mctr_shares(out, cov).max() <= 0.45 + 1e-3
    assert out.sum() == pytest.approx(1.0)


def test_limits_off_restores_the_old_weights():
    w = _book()
    pd.testing.assert_series_equal(apply_book_limits(w, limits=None), w)


def _sleeve_inputs(n_days: int = 320):
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    names = list(range(100, 140))
    rng = np.random.default_rng(7)
    returns = pd.DataFrame(rng.normal(0.0005, 0.01, size=(n_days, 40)),
                           index=dates, columns=names)
    # name 100 is a mega cap, everyone else is a rounding error
    cap = pd.Series(1e9, index=names, dtype=float)
    cap.loc[100] = 1e12
    market_cap = pd.DataFrame([cap] * n_days, index=dates)
    tradable = pd.DataFrame(True, index=dates, columns=names)
    signal_dates = pd.DatetimeIndex([dates[260], dates[300]])

    scores = {}
    for i, factor in enumerate(("f1", "f2", "f3")):
        panel = pd.DataFrame(np.nan, index=dates, columns=names)
        chosen = names[i * 10:(i + 1) * 10]
        if i == 0:
            chosen = [100, *names[1:10]]
        panel.loc[dates[260], chosen] = np.linspace(1.0, 0.1, len(chosen))
        panel.loc[dates[300], chosen] = np.linspace(1.0, 0.1, len(chosen))
        scores[factor] = panel
    return scores, returns, tradable, market_cap, signal_dates


def test_union_book_max_single_name_under_hard_cap():
    scores, returns, tradable, market_cap, signal_dates = _sleeve_inputs()
    book = run_sleeve_book(scores, returns, tradable, market_cap=market_cap,
                           signal_dates=signal_dates, n_per_factor=10, weighting="cap")
    held = book.holdings.groupby("signal_date")["weight"]
    assert held.max().max() <= DEFAULT_BOOK_LIMITS.single_hard + 1e-6
    assert held.sum().to_numpy() == pytest.approx([1.0, 1.0], abs=1e-6)
    # the mega cap still leads its own sleeve, it is just sized sanely
    assert book.holdings["permno"].eq(100).any()


def test_union_book_without_limits_still_concentrates():
    """Guard: the cap is what fixes the book, not a change elsewhere."""
    scores, returns, tradable, market_cap, signal_dates = _sleeve_inputs()
    book = run_sleeve_book(scores, returns, tradable, market_cap=market_cap,
                           signal_dates=signal_dates, n_per_factor=10, weighting="cap",
                           book_limits=None)
    assert book.holdings["weight"].max() > 0.30


def test_custom_limits_are_honoured():
    w = _book()
    lim = BookLimits(single=0.05, single_hard=0.06, sector=1.0, mctr=1.0)
    assert apply_book_limits(w, limits=lim).max() <= 0.05 + 1e-6
