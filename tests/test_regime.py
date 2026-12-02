"""Tests for the market-regime module (both the DJIA-30 and the CRSP paths).

Synthetic data only: a 600-session index is long enough for the 200-day MA,
RSI(14), and the 60-observation window inside the trailing-year percentile.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mf.regime import (
    DWELL_DAYS,
    ENTER,
    EXIT_GAP,
    LEVELS,
    _apply_hysteresis,
    _desired_level,
    attach_market_regime,
    attach_market_regime_from_crsp,
)

N = 600
IDX = pd.date_range("2023-01-02", periods=N, freq="B")
N_NAMES = 8


def _close_panel(near: float = 100.0, drift: float = 0.0004, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = rng.normal(drift, 0.008, size=(N, N_NAMES))
    paths = near * np.exp(np.cumsum(steps, axis=0))
    return pd.DataFrame(paths, index=IDX, columns=[f"P{i}" for i in range(N_NAMES)])


def _benchmark(close: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"sprtrn": close.mean(axis=1).pct_change().fillna(0.0)})


def _write_sep(path, close: pd.DataFrame) -> None:
    long = close.stack().rename("closeadj").reset_index()
    long.columns = ["date", "ticker", "closeadj"]
    long.to_csv(path, index=False)


def _write_vix(path) -> None:
    pd.DataFrame({"date": IDX, "close": np.linspace(13.0, 31.0, N)}).to_csv(path, index=False)


def test_crsp_path_uses_the_benchmark_and_reports_breadth():
    close = _close_panel()
    payload: dict = {}
    attach_market_regime_from_crsp(payload, _benchmark(close), close)
    regime = payload["market_regime"]

    assert regime["as_of"] == IDX[-1].strftime("%Y-%m-%d")
    assert regime["level"] in LEVELS
    assert regime["exposure_cap"] == LEVELS[regime["level"]]["exposure_cap"]
    assert "标普500" in regime["proxy"]
    assert regime["vix_source"] == "realized_vol_spike_proxy"
    dates = [row["date"] for row in regime["history"]]
    assert dates == sorted(dates)
    assert dates[-1] == regime["as_of"]
    breadth = next(d for d in regime["drivers"] if d["id"] == "breadth")
    assert breadth["value"] is not None and 0.0 <= breadth["value"] <= 1.0
    assert abs(sum(d["contribution"] for d in regime["drivers"]) - regime["score"]) < 1e-3


def test_crsp_path_caps_the_breadth_sample(tmp_path):
    close = _close_panel()
    payload: dict = {}
    attach_market_regime_from_crsp(payload, _benchmark(close), close, max_breadth_names=3)
    assert "3 只广度样本" in payload["market_regime"]["proxy"]


def test_crsp_path_trims_history_to_the_recent_years():
    close = _close_panel()
    payload: dict = {}
    attach_market_regime_from_crsp(payload, _benchmark(close), close, history_years=1)
    regime = payload["market_regime"]
    history = regime["history"]
    cutoff = pd.Timestamp(history[-1]["date"]) - pd.DateOffset(years=1)
    assert all(pd.Timestamp(row["date"]) >= cutoff for row in history)
    assert history[-1]["date"] == regime["as_of"]
    assert 0 < len(history) < N
    assert regime["history_years"] == 1

    full: dict = {}
    attach_market_regime_from_crsp(full, _benchmark(close), close, history_years=None)
    assert len(full["market_regime"]["history"]) > len(history)
    assert "history_years" not in full["market_regime"]

    default: dict = {}
    attach_market_regime_from_crsp(default, _benchmark(close), close)
    assert len(default["market_regime"]["history"]) == len(full["market_regime"]["history"])


def test_crsp_path_reads_the_vix_file(tmp_path):
    close = _close_panel()
    vix = tmp_path / "VIX.csv"
    _write_vix(vix)
    payload: dict = {}
    attach_market_regime_from_crsp(payload, _benchmark(close), close, vix)
    regime = payload["market_regime"]
    assert regime["vix_source"] == "cboe"
    vix_driver = next(d for d in regime["drivers"] if d["id"] == "vix")
    assert vix_driver["name"] == "VIX"


def test_crsp_path_rejects_bad_inputs():
    close = _close_panel()
    with pytest.raises(SystemExit, match="empty"):
        attach_market_regime_from_crsp({}, pd.DataFrame(), close)
    with pytest.raises(SystemExit, match="missing sprtrn"):
        attach_market_regime_from_crsp({}, pd.DataFrame({"vwretd": [0.01]}), close)
    with pytest.raises(SystemExit, match="no sprtrn observations"):
        attach_market_regime_from_crsp(
            {}, pd.DataFrame({"sprtrn": [np.nan] * 5}), close)
    with pytest.raises(SystemExit, match="price panel is empty"):
        attach_market_regime_from_crsp({}, _benchmark(close), pd.DataFrame())


def test_sharadar_path_needs_the_prices_file(tmp_path):
    with pytest.raises(SystemExit, match="missing prices"):
        attach_market_regime({}, tmp_path / "SEP.csv", None)


def test_sharadar_path_builds_a_regime(tmp_path):
    close = _close_panel()
    sep = tmp_path / "SEP.csv"
    vix = tmp_path / "VIX.csv"
    _write_sep(sep, close)
    _write_vix(vix)
    payload: dict = {}
    attach_market_regime(payload, sep, vix)
    regime = payload["market_regime"]
    assert regime["level"] in LEVELS
    assert regime["vix_source"] == "cboe"
    assert len(regime["history"]) > 300


def test_desired_level_respects_the_exit_gap():
    assert _desired_level(1, 0.0) == 1
    assert _desired_level(1, ENTER[2]) == 2
    # a level is only left once the score drops EXIT_GAP below its entry threshold
    assert _desired_level(3, ENTER[3] - EXIT_GAP / 2) == 3
    assert _desired_level(3, ENTER[3] - EXIT_GAP - 1e-9) == 2
    assert _desired_level(1, 1.0) == 6


def test_hysteresis_needs_two_sessions_to_promote():
    drivers = [{"id": "x"}]
    hot = ENTER[5]
    start = pd.Timestamp("2026-01-05")
    # the first observation has no prior level, so it adopts the score outright
    rows = [(start, 0.0, drivers), (start + pd.Timedelta(days=1), hot, drivers)]
    history, _ = _apply_hysteresis(rows)
    assert [row["level"] for row in history] == [1, 1]  # day 2 only queues the move

    rows.append((start + pd.Timedelta(days=2), hot, drivers))
    history, _ = _apply_hysteresis(rows)
    assert [row["level"] for row in history] == [1, 1, 5]
    assert DWELL_DAYS == 2
