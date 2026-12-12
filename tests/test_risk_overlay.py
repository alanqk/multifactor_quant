"""Tests for the daily risk overlay (synthetic panels only, no CRSP files).

The overlay is a point-in-time rule, so the important properties to pin down
are: nothing reads the future, the gates really block L5/L6, leaving a level
needs the exit gap, the band stops churn, and the cost is charged on trades.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mf.risk.overlay import (
    CAPS,
    COST_BPS,
    ENTER,
    EXIT_GAP,
    GATES,
    WEIGHTS,
    apply_overlay,
    build_parts,
    composite,
    daily_metrics,
    exposure,
    interp,
    levels,
    market_drawdown,
    pct_rank,
)

N = 700
DATES = pd.date_range("2021-01-04", periods=N, freq="B")


def _index(crash_at: int = 400, crash_len: int = 40) -> pd.Series:
    """Quiet uptrend, one sharp selloff, then a slow recovery."""
    rng = np.random.default_rng(5)
    steps = rng.normal(0.0005, 0.006, size=N)
    steps[crash_at:crash_at + crash_len] -= 0.012
    steps[crash_at + crash_len:crash_at + crash_len + 20] += 0.008
    return pd.Series(100.0 * np.exp(np.cumsum(steps)), index=DATES, name="index")


def _features() -> pd.DataFrame:
    index = _index()
    breadth = pd.Series(0.6, index=DATES)
    breadth.iloc[395:455] = 0.12
    vix = pd.Series(np.nan, index=DATES)
    vix.iloc[300:] = 18.0
    vix.iloc[395:455] = 45.0
    return pd.DataFrame({"index": index, "breadth": breadth, "vix": vix,
                         "corr": pd.Series(0.6, index=DATES)})


def _flat_series(value: float, n: int = 40) -> pd.Series:
    return pd.Series(value, index=DATES[:n])


# ---------------------------------------------------------------- primitives --
def test_interp_is_flat_outside_the_knots_and_nan_safe():
    knots = [(0.0, 0.0), (1.0, 1.0)]
    assert interp(-5.0, knots) == 0.0
    assert interp(5.0, knots) == 1.0
    assert interp(0.5, knots) == pytest.approx(0.5)
    assert np.isnan(interp(np.nan, knots))


def test_pct_rank_needs_a_full_enough_window():
    series = pd.Series(np.arange(30, dtype=float), index=DATES[:30])
    ranked = pct_rank(series, window=252, min_periods=60)
    assert ranked.isna().all()
    ranked = pct_rank(pd.Series(np.arange(100, dtype=float), index=DATES[:100]),
                      window=252, min_periods=60)
    assert ranked.iloc[:59].isna().all()
    assert ranked.iloc[-1] == pytest.approx(1.0)


# ------------------------------------------------------------------- parts --
def test_parts_stay_in_unit_interval_and_react_to_the_selloff():
    features = _features()
    parts = build_parts(features)
    assert list(parts.columns) == ["realized_vol", "vix", "trend", "breadth", "spike", "drawdown"]
    warm = parts.iloc[260:]
    assert ((warm.drop(columns="vix").fillna(0.0) >= 0.0) & (warm.drop(columns="vix").fillna(0.0) <= 1.0)).all().all()
    assert parts["drawdown"].iloc[440] > parts["drawdown"].iloc[300]
    assert parts["trend"].iloc[440] > parts["trend"].iloc[300]


def test_composite_renormalises_over_missing_parts():
    parts = pd.DataFrame({
        "realized_vol": [0.5, 0.5],
        "vix": [np.nan, 1.0],
        "trend": [0.5, 0.5],
        "breadth": [0.5, 0.5],
        "spike": [0.5, 0.5],
        "drawdown": [0.5, 0.5],
    }, index=DATES[:2])
    score = composite(parts)
    assert score.iloc[0] == pytest.approx(0.5)
    # the second row carries a perfect VIX reading, so it must read higher
    assert score.iloc[1] > score.iloc[0]
    assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9


# ------------------------------------------------------------------ levels --
def test_levels_reads_no_future_information():
    features = _features()
    score = composite(build_parts(features))
    drawdown = market_drawdown(features["index"])
    full = levels(score, drawdown, features["vix"], features["corr"])
    for cut in (300, 450, 600):
        truncated = levels(score.iloc[:cut], drawdown.iloc[:cut],
                           features["vix"].iloc[:cut], features["corr"].iloc[:cut])
        assert (truncated == full.iloc[:cut]).all(), f"level path changed at cut {cut}"


def test_warning_levels_hold_full_exposure_and_five_is_the_first_cut():
    score = _flat_series(0.70)          # above ENTER[5]=0.60, below ENTER[6]
    drawdown = _flat_series(-0.05)
    vix = _flat_series(20.0)
    out = levels(score, drawdown, vix, None)
    assert out.iloc[-1] == 5
    exp, level = exposure(score, drawdown, _index().iloc[:40], vix, _flat_series(0.6, n=40))
    assert level.iloc[-1] == 5
    assert exp.iloc[-1] == CAPS[5] < 0.5

    # L1-L4 warn but never sell
    for score_value, expected in ((0.35, 2), (0.47, 3), (0.56, 4)):
        out = levels(_flat_series(score_value), drawdown, vix, None)
        assert out.iloc[-1] == expected
        exp, _ = exposure(_flat_series(score_value), drawdown, _index().iloc[:40], vix,
                          _flat_series(0.6, n=40))
        assert exp.iloc[-1] == 1.0


def test_clearing_out_needs_the_harshest_confirmation():
    score = _flat_series(0.95)
    drawdown = _flat_series(-0.26)
    assert levels(score, drawdown, _flat_series(50.0), None).iloc[-1] == 6
    # correlation can stand in for VIX, but only when it is extreme
    assert levels(score, drawdown, _flat_series(20.0), _flat_series(0.90)).iloc[-1] == 6
    # correlation 0.82 clears nothing at L6 (floor 0.85), so the book is only cut, not cleared
    assert levels(score, drawdown, _flat_series(20.0), _flat_series(0.82)).iloc[-1] == 5
    assert levels(score, drawdown, _flat_series(20.0), _flat_series(0.70)).iloc[-1] == 5


def test_add_back_is_slower_than_cutting_and_steps_one_rung_at_a_time():
    drawdown = _flat_series(-0.10)
    vix = _flat_series(20.0)

    # cutting is immediate: 0.95 is L5 the first session it happens
    cut = pd.Series([0.20] * 5 + [0.95] * 5, index=DATES[:10])
    out = levels(cut, drawdown.reindex(cut.index), vix.reindex(cut.index), None)
    assert out.iloc[4] == 1 and out.iloc[5] == 5

    # 0.50 is below ENTER[5] but still inside the exit gap (0.60 - 0.12 = 0.48),
    # so exposure is not added back at all
    inside = pd.Series([0.95] * 10 + [0.50] * 6, index=DATES[:16])
    out = levels(inside, drawdown.reindex(inside.index), vix.reindex(inside.index), None)
    assert (out.iloc[9:] == 5).all()

    # a full collapse walks down one rung per confirmation window, never jumps
    collapse = pd.Series([0.95] * 10 + [0.0] * 20, index=DATES[:30])
    out = levels(collapse, drawdown.reindex(collapse.index), vix.reindex(collapse.index), None)
    assert list(out.iloc[9:22]) == [5, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 1]

    # 0.66 still targets L5, so a cut position is not abandoned while the score stays high
    score2 = pd.Series([0.95] * 5 + [0.66] * 5, index=DATES[:10])
    out2 = levels(score2, drawdown.reindex(score2.index), vix.reindex(score2.index), None)
    assert out2.iloc[-1] == 5


def test_a_missing_score_holds_the_last_level():
    score = pd.Series([0.95, np.nan, 0.95], index=DATES[:3])
    drawdown = _flat_series(-0.10, n=3)
    out = levels(score, drawdown, _flat_series(20.0, n=3), None)
    assert out.iloc[1] == out.iloc[0]


# ---------------------------------------------------------------- exposure --
def test_exposure_maps_caps_and_applies_the_no_trade_band():
    score = pd.Series(0.95, index=DATES[:20])
    drawdown = _flat_series(-0.26, n=20)
    exp, lvl = exposure(score, drawdown, _index().iloc[:20], _flat_series(50.0, n=20),
                        _flat_series(0.6, n=20))
    assert lvl.iloc[-1] == 6
    assert exp.iloc[-1] == CAPS[6]

    # a 3pp wobble inside the band must not move the book
    score = pd.Series([0.62] * 10 + [0.58] * 10, index=DATES[:20])
    exp, _ = exposure(score, _flat_series(-0.05, n=20), _index().iloc[:20],
                      _flat_series(20.0, n=20), _flat_series(0.6, n=20))
    assert exp.nunique() == 1


def test_re_entry_floor_lifts_exposure_after_a_bounce():
    index = _index(crash_at=100, crash_len=30)
    window = index.iloc[:160]
    score = pd.Series(0.80, index=window.index)
    drawdown = market_drawdown(window)
    exp, _ = exposure(score, drawdown, window, pd.Series(20.0, index=window.index),
                      pd.Series(0.6, index=window.index))
    rebound = drawdown <= -0.15
    assert rebound.any()
    assert exp.max() >= 0.80


def test_apply_overlay_uses_yesterday_exposure_and_charges_the_trade():
    dates = DATES[:5]
    rets = pd.Series(0.01, index=dates)
    exp = pd.Series([1.0, 1.0, 0.5, 0.5, 0.5], index=dates)
    out = apply_overlay(rets, exp, cost_bps=10.0, lag=1)
    assert out.iloc[0] == pytest.approx(0.01)                     # day one: 100%
    assert out.iloc[2] == pytest.approx(0.01)                     # the cut is only known at this close
    assert out.iloc[3] == pytest.approx(0.005 - 0.5 * COST_BPS / 1e4)
    assert out.iloc[4] == pytest.approx(0.005)                    # no further trade


def test_overlay_is_causal():
    index = _index()
    rets = pd.Series(np.random.default_rng(1).normal(0.0, 0.01, N), index=index.index)
    feats = _features()
    score = composite(build_parts(feats))
    drawdown = market_drawdown(feats["index"])
    exp = exposure(score, drawdown, feats["index"], feats["vix"], feats["corr"])[0]
    full = apply_overlay(rets, exp)
    cut = 500
    partial = apply_overlay(rets.iloc[:cut], exp.iloc[:cut])
    assert (partial == full.iloc[:cut]).all()


# ----------------------------------------------------------------- metrics --
def test_daily_metrics_sanity():
    rets = pd.Series([0.0] * 252, index=DATES[:252])
    stats = daily_metrics(rets)
    assert stats["cagr"] == pytest.approx(0.0)
    assert stats["mdd"] == pytest.approx(0.0)
    assert stats["vol"] == pytest.approx(0.0)

    up = pd.Series(0.001, index=DATES[:252])
    stats = daily_metrics(up)
    assert stats["cagr"] > 0.2
    assert stats["mdd"] == pytest.approx(0.0)
    assert np.isnan(stats["calmar"])


def test_enter_and_gate_tables_are_consistent():
    assert sorted(ENTER) == [2, 3, 4, 5, 6]
    assert list(ENTER.values()) == sorted(ENTER.values())
    assert set(GATES) <= set(ENTER)
    assert set(CAPS) == {1, 2, 3, 4, 5, 6}
    # the policy: L1-L4 are warnings at full size, L5 is the first cut, L6 clears
    assert [CAPS[k] for k in (1, 2, 3, 4)] == [1.0] * 4
    assert CAPS[5] < 0.5 and CAPS[6] == 0.0
    assert EXIT_GAP > 0.0
