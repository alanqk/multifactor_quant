"""Unit tests for the A-share rule implementation (V2, 2026-12-03)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ashare import engine, factors, multimarket, screen, universe, weights
from ashare.data import AshareData
from ashare.fundamentals import Fundamentals
from ashare.performance import stats
from ashare.schema import PARAMS, StrategyParams


# ------------------------------------------------------------------ helpers --
def financial_frame(periods=None) -> pd.DataFrame:
    periods = periods if periods is not None else pd.date_range("2012-03-31", "2014-12-31",
                                                               freq="QE")
    rows = []
    for i, p in enumerate(periods):
        rows.append(dict(
            code="000001", report_period=p,
            announce_date=p + pd.Timedelta(days=30 if p.month != 12 else 100),
            version=1, ni=100.0 * (i + 1), extra_item=1.0,
            revenue=1000.0 * (i + 1), total_revenue=1100.0 * (i + 1),
            cost=600.0 * (i + 1), ocf=200.0 * (i + 1),
            asset=5000.0 * (i + 1) / 4 + 5000.0, equity=3000.0 + 100.0 * (i + 1),
        ))
    return pd.DataFrame(rows)


def mini_data(close: np.ndarray, limit_up: np.ndarray, limit_down: np.ndarray,
              status: np.ndarray, codes=("000001", "000002", "000003", "000004")
              ) -> AshareData:
    dates = pd.bdate_range("2020-01-02", periods=close.shape[0])
    frame = lambda a: pd.DataFrame(a, index=dates, columns=list(codes))
    close_f = frame(close)
    pre = close_f.shift(1).fillna(close_f.iloc[0])
    zeros = frame(np.zeros_like(close))
    return AshareData(
        calendar=dates, close=close_f, preclose=pre,
        adj=frame(np.ones_like(close)), volume=frame(np.full_like(close, 1e6)),
        limit_up=frame(limit_up), limit_down=frame(limit_down),
        status=frame(status), total_mv=frame(close * 1e6),
        securities=pd.DataFrame({"code": list(codes),
                                 "list_date": pd.Timestamp("2015-01-05"),
                                 "delist_date": pd.NaT, "board": "main"}),
        industry=pd.DataFrame(columns=["code", "sw_l1", "in_date", "out_date"]),
        financials=pd.DataFrame(), dividends=pd.DataFrame(),
        returns=frame(np.zeros_like(close)), adj_price=close_f,
    )


# ----------------------------------------------------------------- rounding --
def test_size_cuts_follow_the_formula():
    p = StrategyParams()
    assert p.k_min(250) == 3            # floor((250 + 50) / 100)
    assert p.k_min(49) == 0
    assert p.k_half(61) == 30           # floor(61 / 2), not half-up
    assert p.k_half(60) == 30


def test_percentile_example():
    x = pd.Series([10.0, 20.0, 20.0, 40.0], index=list("abcd"))
    out = factors.percentile(x)
    assert np.allclose(out.to_numpy(), [0.25, 0.625, 0.625, 1.0])


# ------------------------------------------------------------- fundamentals --
def test_quarter_anchor_and_raw_metrics():
    f = Fundamentals(financial_frame())
    snap = f.snapshot("2014-06-30")
    assert snap.q.iloc[0] == pd.Timestamp("2014-03-31")
    m = snap.metrics.iloc[0]
    assert m["m1"] == pytest.approx(0.035556, rel=1e-4)
    assert m["m2"] == pytest.approx(0.0, abs=1e-9)
    assert m["m3"] == pytest.approx(0.102110, rel=1e-4)
    assert m["q1"] == pytest.approx(0.324054, rel=1e-4)
    assert m["q2"] == pytest.approx(0.349091, rel=1e-4)
    assert m["q3"] == pytest.approx(0.174545, rel=1e-4)
    assert m["g1"] == pytest.approx(0.035556, rel=1e-4)
    assert m["g2"] == pytest.approx(0.5, rel=1e-9)
    assert not bool(m["bad_sync"])


def test_signal_must_be_strictly_after_disclosure():
    f = Fundamentals(financial_frame())
    # 2014Q1 is announced on 2014-04-30; a 2014-04-30 signal may not use it.
    assert f.snapshot("2014-04-30").q.iloc[0] == pd.Timestamp("2013-12-31")


def test_earliest_version_conflict_makes_field_missing():
    base = financial_frame()
    dup = base[base["report_period"] == pd.Timestamp("2014-03-31")].copy()
    dup.loc[:, "revenue"] = 1234.0
    both = pd.concat([dup.assign(version=2), base], ignore_index=True)
    f = Fundamentals(both)
    snap = f.snapshot("2014-06-30")
    assert np.isnan(snap.metrics.iloc[0]["m2"])
    assert snap.metrics.iloc[0]["m1"] == pytest.approx(0.035556, rel=1e-4)


def test_latest_value_version_does_not_fall_back():
    base = financial_frame()
    late = base[base["report_period"] == pd.Timestamp("2014-03-31")].copy()
    late["announce_date"] = pd.Timestamp("2014-06-01")
    late["ni"] = np.nan
    both = pd.concat([base.assign(version=1), late.assign(version=2)], ignore_index=True)
    snap = Fundamentals(both).snapshot("2014-06-30")
    assert np.isnan(snap.value.loc["000001", "ni_ttm"])
    assert snap.value.loc["000001", "equity"] == pytest.approx(3900.0)


def test_dividend_rules():
    fin = financial_frame()
    dv = pd.DataFrame([
        {"code": "000001", "ex_date": "2014-05-10", "announce_date": "2014-05-01",
         "cash_total": 50.0},
        {"code": "000001", "ex_date": "2014-05-10", "announce_date": "2014-05-02",
         "cash_total": 50.0},
    ])
    assert Fundamentals(fin, dv).snapshot("2014-06-30").cash_dividend.iloc[0] == 50.0

    conflict = dv.copy()
    conflict.loc[1, "cash_total"] = 60.0
    assert np.isnan(Fundamentals(fin, conflict).snapshot("2014-06-30").cash_dividend.iloc[0])

    late = dv.assign(announce_date=pd.Timestamp("2014-06-30"))
    assert Fundamentals(fin, late).snapshot("2014-06-30").cash_dividend.iloc[0] == 50.0
    assert np.isnan(Fundamentals(fin, late).snapshot("2014-06-27").cash_dividend.iloc[0])


# ------------------------------------------------------------------ universe --
def _securities(n: int, **kwargs) -> pd.DataFrame:
    codes = [f"{i:06d}" for i in range(n)]
    return pd.DataFrame({"code": codes,
                         "list_date": pd.Timestamp("2010-01-04"),
                         "delist_date": pd.NaT, "board": "main", **kwargs})


def test_market_cap_groups():
    n = 250
    sec = _securities(n)
    codes = list(sec["code"])
    dates = pd.DatetimeIndex([pd.Timestamp("2020-01-31")])
    mv = pd.DataFrame([np.arange(1.0, n + 1)], index=dates, columns=codes)
    panel = universe.build(sec, mv, dates)
    groups = panel.group.iloc[0]
    assert (groups.iloc[:3] == universe.MICRO).all()
    assert groups.iloc[3] == universe.SMALL and groups.iloc[124] == universe.SMALL
    assert groups.iloc[125] == universe.LARGE and groups.iloc[-1] == universe.LARGE


def test_missing_market_cap_sorts_last():
    n = 4
    sec = _securities(n)
    codes = list(sec["code"])
    mv = pd.DataFrame([[1.0, 2.0, 3.0, np.nan]],
                      index=pd.DatetimeIndex([pd.Timestamp("2020-01-31")]), columns=codes)
    panel = universe.build(sec, mv, pd.DatetimeIndex([pd.Timestamp("2020-01-31")]))
    # k_min = floor((4 + 50) / 100) = 0, k_half = 2 -> ranks 1-2 small, 3-4 large
    groups = panel.group.iloc[0]
    assert groups[codes[0]] == universe.SMALL
    assert groups[codes[1]] == universe.SMALL
    assert groups[codes[2]] == universe.LARGE
    assert groups[codes[3]] == universe.LARGE


def test_delisted_names_stay_in_history_until_delisting():
    sec = _securities(4)
    sec.loc[3, "delist_date"] = pd.Timestamp("2020-02-15")
    dates = pd.DatetimeIndex([pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28")])
    codes = list(sec["code"])
    mv = pd.DataFrame(np.ones((2, 4)), index=dates, columns=codes)
    panel = universe.build(sec, mv, dates)
    assert panel.group.loc[dates[0], codes[3]] != 0
    assert panel.group.loc[dates[1], codes[3]] == 0


# ------------------------------------------------------------------ residual --
def test_window_j_matches_manual_ols():
    rng = np.random.default_rng(3)
    window = 36
    y = rng.normal(0.01, 0.05, window)
    mkt = rng.normal(0.005, 0.04, window)
    smb = rng.normal(0.0, 0.03, window)
    ind = rng.normal(0.0, 0.02, window)
    y_w = y[None, :]
    out = engine_j(y_w, mkt[None, :], smb[None, :], ind[None, :])
    x = np.column_stack([np.ones(window), mkt, smb, ind])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    eps = y - x @ beta
    assert out[0] == pytest.approx(float(eps[-6:].mean()), rel=1e-9)


def engine_j(y_w, mkt, smb, ind):
    from ashare.residual import _window_j
    return _window_j(y_w, mkt, smb, ind)


def test_window_j_falls_back_to_two_factors():
    rng = np.random.default_rng(4)
    window = 36
    y = rng.normal(0.01, 0.05, window)
    mkt = rng.normal(0.005, 0.04, window)
    smb = rng.normal(0.0, 0.03, window)
    ind = np.full((1, window), np.nan)
    out = engine_j(y[None, :], mkt[None, :], smb[None, :], ind)
    x = np.column_stack([np.ones(window), mkt, smb])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    eps = y - x @ beta
    assert out[0] == pytest.approx(float(eps[-6:].mean()), rel=1e-9)


# ------------------------------------------------------------------- weights --
def test_linear_programme_matches_bruteforce():
    rng = np.random.default_rng(11)
    mat = pd.DataFrame(rng.normal(0.02, 0.05, (12, 5)),
                       index=[f"m{i}" for i in range(12)],
                       columns=list(weights.FACTOR_COLUMNS))
    res = weights.optimise(mat)
    w = np.array(list(res.weights.values()))
    assert abs(w.sum() - 1.0) < 1e-9
    assert (w >= -1e-12).all() and (w <= 1.0 + 1e-12).all()
    best_grid = -np.inf
    step = 0.05
    for a in np.arange(0, 1 + 1e-9, step):
        for b in np.arange(0, 1 - a + 1e-9, step):
            for c in np.arange(0, 1 - a - b + 1e-9, step):
                for d in np.arange(0, 1 - a - b - c + 1e-9, step):
                    e = 1 - a - b - c - d
                    z = mat.to_numpy() @ np.array([a, b, c, d, e])
                    best_grid = max(best_grid, np.sort(z)[:3].mean())
    assert res.objective >= best_grid - 1e-6


def test_weights_fall_back_on_gap():
    hist = {weights.month_label("2020-01-31"): pd.Series(np.arange(5) / 10.0,
                                                         index=list(weights.FACTOR_COLUMNS))}
    res = weights.weights_at(hist, "2020-02-29")
    assert res.fallback
    assert res.weights["residual_momentum"] == pytest.approx(0.05)


# -------------------------------------------------------------- industry size --
def test_industry_size_ranks_smallest_highest():
    table = pd.DataFrame({"mc": [1.0, 2.0, 3.0, 4.0, 5.0], "bad_sync": False},
                         index=[f"00000{i}" for i in range(1, 6)])
    raw = factors.RawFactors(pd.Timestamp("2020-01-31"), table, table.index)
    ind = pd.Series("银行", index=table.index)
    score = screen.industry_size(table.index, raw, ind)
    assert score.iloc[0] == pytest.approx(1.0)
    assert score.iloc[-1] == pytest.approx(0.2)


def test_industry_size_defaults_to_half():
    table = pd.DataFrame({"mc": [1.0, 2.0, 3.0, 4.0], "bad_sync": False},
                         index=[f"00000{i}" for i in range(1, 5)])
    raw = factors.RawFactors(pd.Timestamp("2020-01-31"), table, table.index)
    ind = pd.Series(["银行", "银行", "医药", "医药"], index=table.index)
    score = screen.industry_size(table.index, raw, ind)
    assert (score == 0.5).all()


# -------------------------------------------------------------------- engine --
def test_exposure_formula():
    p = StrategyParams()
    ret = np.zeros(60)
    ret[::2] = 0.015
    ret[1::2] = -0.015
    hist = np.concatenate([np.full(10, np.nan), ret])
    cal = pd.DatetimeIndex(pd.bdate_range("2020-01-01", periods=len(hist)))
    q, vol, raw = engine._target_exposure(hist, 10, cal, cal[-1], p)
    manual_vol = float(ret.std(ddof=1)) * np.sqrt(252)
    manual_raw = min(max(0.15 / manual_vol, 0.2), 1.0)
    manual_q = np.floor(manual_raw * 10 + 0.5) / 10
    assert vol == pytest.approx(manual_vol)
    assert raw == pytest.approx(manual_raw)
    assert q == pytest.approx(manual_q)


def test_exposure_is_full_before_sixty_days():
    p = StrategyParams()
    hist = np.full(30, 0.01)
    cal = pd.DatetimeIndex(pd.bdate_range("2020-01-01", periods=30))
    q, vol, raw = engine._target_exposure(hist, 0, cal, cal[-1], p)
    assert q == 1.0 and np.isnan(vol) and np.isnan(raw)


def test_trade_flags_limit_and_status():
    close = np.array([[11.0, 9.0, 10.0, 10.0]])
    limit_up = np.array([[11.0, np.nan, 10.5, 10.5]])
    limit_down = np.array([[9.0, 9.0, 9.5, 9.5]])
    status = np.array([[0.0, 0.0, 2.0, 5.0]])
    md = mini_data(close, limit_up, limit_down, status)
    buy, sell = engine._trade_flags(md, 0, md.calendar[0], set())
    assert not buy[0] and sell[0]            # closed at the upper limit
    assert buy[1] and not sell[1]            # closed at the lower limit
    assert not buy[2] and sell[2]            # status 2 blocks buying
    assert buy[3] and not sell[3]            # status 5 blocks selling


def test_trade_flags_rounding_fallback():
    close = np.array([[10.0, 10.0, 10.0, 10.0], [11.0, 10.0, 10.0, 10.0]])
    limit_up = np.full((2, 4), np.nan)
    limit_down = np.full((2, 4), np.nan)
    status = np.full((2, 4), np.nan)         # unknown -> conservative fallback
    md = mini_data(close, limit_up, limit_down, status)
    buy, sell = engine._trade_flags(md, 1, md.calendar[1], set())
    assert not buy[0]                        # 10.00 * 1.10 = 11.00 -> blocked
    assert buy[1]


def test_halt_day_blocks_everything():
    close = np.array([[10.0, 10.0, 10.0, 10.0]])
    empty = np.full((1, 4), np.nan)
    md = mini_data(close, empty, empty, np.zeros((1, 4)))
    halt = {pd.Timestamp("2016-01-04")}
    buy, sell = engine._trade_flags(md, 0, pd.Timestamp("2016-01-04"), halt)
    assert not buy.any() and not sell.any()


def test_buy_requires_a_previous_valid_price():
    close = np.full((1, 4), 10.0)
    empty = np.full((1, 4), np.nan)
    md = mini_data(close, empty, empty, np.zeros((1, 4)))
    ret = np.array([np.nan, 0.0, 0.0, 0.0])
    buy, sell = engine._trade_flags(md, 0, md.calendar[0], set(), ret)
    assert not buy[0] and buy[1]


# ----------------------------------------------------------------- multimarket --
def test_multimarket_align_and_scan():
    idx = pd.bdate_range("2020-01-01", periods=300)
    a = pd.Series(np.full(300, 0.0005), index=idx)
    u = pd.Series(np.full(300, 0.0003), index=idx)
    frame = multimarket.align(a, u)
    assert len(frame) == 300
    table = multimarket.scan(frame, 0.1)
    assert table["w_ashare"].iloc[0] == 0.0
    assert table["w_ashare"].iloc[-1] == 1.0
    assert table.loc[table["w_ashare"] == 1.0, "cagr"].iloc[0] > \
        table.loc[table["w_ashare"] == 0.0, "cagr"].iloc[0]


def test_stats_sharpe_is_daily_based():
    idx = pd.bdate_range("2020-01-01", periods=252)
    ret = pd.Series(np.full(252, 0.001), index=idx)
    st = stats(ret)
    assert st["vol"] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(st["sharpe"])
