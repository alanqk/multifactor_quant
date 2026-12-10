"""Risk overlay: parts, hysteresis, gates, exposure chain and costs (no real data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mf.risk.overlay import (
    CAPS,
    ENTER,
    apply_overlay,
    build_parts,
    composite,
    daily_metrics,
    exposure,
    ladder,
    levels,
)


def _features(index: pd.Series, *, breadth=0.35, corr=0.60, vix=14.0, illiq=0.0) -> pd.DataFrame:
    return pd.DataFrame({
        "index": index,
        "breadth": breadth,
        "corr": corr,
        "vix": vix,
        "illiq": illiq,
    }, index=index.index)


def test_composite_renormalises_over_available_parts():
    parts = pd.DataFrame({"a": [0.5, 0.5], "b": [np.nan, np.nan], "c": [0.5, 0.5]},
                         index=pd.bdate_range("2020-01-01", periods=2))
    score = composite(parts, {"a": 0.5, "b": 0.25, "c": 0.25})
    assert np.allclose(score.to_numpy(), 0.5)
    # nothing available: not a number, the caller holds the previous level
    empty = pd.DataFrame({"a": [np.nan]}, index=parts.index[:1])
    assert composite(empty, {"a": 1.0}).isna().all()


def test_level_waits_for_dwell_then_climbs():
    idx = pd.bdate_range("2020-01-01", periods=4)
    score = pd.Series(0.62, index=idx)          # between the L3 and L4 thresholds
    lvl = levels(score, pd.Series(-0.02, index=idx))
    assert list(lvl) == [1, 4, 4, 4]


def test_exit_needs_the_score_to_fall_a_gap_below_the_threshold():
    idx = pd.bdate_range("2020-01-01", periods=5)
    score = pd.Series([0.62, 0.62, 0.62, 0.56, 0.50], index=idx)
    lvl = levels(score, pd.Series(-0.02, index=idx))
    # 0.56 is under the L4 threshold but inside the 0.06 gap, so the level holds
    assert list(lvl) == [1, 4, 4, 4, 3]


def test_l5_and_l6_require_a_matching_drawdown():
    idx = pd.bdate_range("2020-01-01", periods=6)
    score = pd.Series(0.95, index=idx)
    # a -12% air pocket with VIX 52 is not 2008: capped at L4
    shallow = levels(score, pd.Series(-0.12, index=idx), pd.Series(52.0, index=idx))
    assert shallow.max() == 4
    # same score with a 30% drawdown and VIX 50 does clear the gate
    deep = levels(score, pd.Series(-0.30, index=idx), pd.Series(50.0, index=idx))
    assert deep.max() == 6
    # the correlation gate substitutes for VIX
    corr = levels(score, pd.Series(-0.30, index=idx), pd.Series(np.nan, index=idx),
                  pd.Series(0.90, index=idx))
    assert corr.max() == 6


def test_missing_score_holds_the_level():
    idx = pd.bdate_range("2020-01-01", periods=4)
    score = pd.Series([0.62, 0.62, np.nan, np.nan], index=idx)
    lvl = levels(score, pd.Series(-0.02, index=idx))
    assert list(lvl) == [1, 4, 4, 4]


def test_ladder_steps_down_and_back_up_slowly():
    idx = pd.bdate_range("2020-01-01", periods=90)
    dd = pd.Series(-0.20, index=idx)          # between the -18% and -24% rungs
    lad = ladder(dd)
    assert lad.iloc[0] == 1.0                 # one session is not a confirmation
    assert lad.iloc[2] == 0.65                # third session adopts 0.65
    calm = pd.Series(0.0, index=idx)
    up = ladder(pd.concat([dd.iloc[:30], calm.iloc[30:]]))
    assert up.iloc[33] == 0.65                # rising needs five sessions
    assert up.iloc[34] == 1.0


def test_crash_path_raises_the_level_and_cuts_exposure():
    idx = pd.bdate_range("2019-01-01", periods=320)
    rng = np.random.default_rng(0)
    rets = np.concatenate([np.full(len(idx) - 20, 0.0003),
                           np.full(20, -0.02) + rng.normal(0.0, 0.012, 20)])
    index = pd.Series(1e6 * np.cumprod(1.0 + rets), index=idx)
    features = _features(index, breadth=0.30, corr=0.60, vix=14.0)
    before = idx[150]

    calm_exp, calm_lvl = exposure(composite(build_parts(features)),
                                  index / index.rolling(252, min_periods=60).max() - 1.0,
                                  index, features["vix"], features["corr"])
    assert calm_lvl.loc[before] == 1
    assert calm_exp.loc[before] == pytest.approx(1.0)

    features.loc[idx[-20:], "breadth"] = 0.92
    features.loc[idx[-20:], "corr"] = 0.88
    features.loc[idx[-20:], "vix"] = 55.0
    drawdown = index / index.rolling(252, min_periods=60).max() - 1.0
    exp, lvl = exposure(composite(build_parts(features)), drawdown, index,
                        features["vix"], features["corr"])
    tail = idx[-1]
    assert lvl.loc[tail] >= 4
    assert exp.loc[tail] <= CAPS[4]
    assert exp.loc[tail] < 0.8 * calm_exp.loc[before]


def test_exposure_respects_the_no_trade_band():
    idx = pd.bdate_range("2020-01-01", periods=10)
    score = pd.Series([0.31, 0.31, 0.31, 0.31, 0.31, 0.31, 0.31, 0.31, 0.31, 0.31], index=idx)
    exp, _ = exposure(score, pd.Series(-0.01, index=idx), pd.Series(1.0, index=idx))
    steps = exp.diff().abs().dropna()
    assert (steps[steps > 0] >= 0.05 - 1e-9).all()
    assert exp.is_monotonic_decreasing or exp.max() <= 1.0


def test_apply_overlay_lags_one_session_and_charges_the_change():
    idx = pd.bdate_range("2020-01-01", periods=5)
    ret = pd.Series(0.01, index=idx)
    exp = pd.Series([1.0, 1.0, 0.5, 0.5, 0.5], index=idx)
    ov = apply_overlay(ret, exp, cost_bps=10.0)
    assert ov.iloc[2] == pytest.approx(0.01)                    # cut struck at the close
    assert ov.iloc[3] == pytest.approx(0.01 * 0.5 - 0.5 * 10e-4)
    assert ov.iloc[4] == pytest.approx(0.005)


def test_daily_metrics_on_a_known_series():
    idx = pd.bdate_range("2020-01-01", periods=252)
    ret = pd.Series(0.0, index=idx)
    ret.iloc[:126] = 0.001
    ret.iloc[126:] = -0.001
    m = daily_metrics(ret)
    assert m["vol"] > 0
    assert m["mdd"] < 0
    assert m["cagr"] < 0.001
    assert m["sharpe"] == pytest.approx(0.0, abs=1e-9)


def test_thresholds_are_monotone():
    keys = sorted(ENTER)
    assert keys == [2, 3, 4, 5, 6]
    values = [ENTER[k] for k in keys]
    assert values == sorted(values)
    assert all(0 < v < 1 for v in values)
