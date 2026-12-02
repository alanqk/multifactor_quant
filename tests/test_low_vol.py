"""Tests for the low-volatility factor.

The panel is deterministic: every name alternates between ``+r`` and ``-r``
daily, so the sample std over ``n`` observations is exactly
``r * sqrt(n / (n - 1))`` and zero-return fraction is easy to reason about.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mf.factors.low_vol import low_vol_factor
from mf.factors.utils import industry_neutralize

N = 250
IDX = pd.date_range("2025-01-01", periods=N, freq="B")
SIGNS = np.where(np.arange(N) % 2 == 0, 1.0, -1.0)  # +1 / -1 → mean exactly 0
MINP = 125  # max(60, 250 // 2)


def toy_returns() -> pd.DataFrame:
    """AAA lowest vol … EEE highest; CCC is a zombie (flat price)."""
    return pd.DataFrame(
        {
            "AAA": SIGNS * 0.01,
            "BBB": SIGNS * 0.02,
            "CCC": np.zeros(N),
            "DDD": SIGNS * 0.05,
            "EEE": SIGNS * 0.06,
        },
        index=IDX,
    )


def toy_vol(r: pd.DataFrame) -> pd.DataFrame:
    """Same expression as inside low_vol_factor, zombie filter included."""
    vol = r.rolling(250, min_periods=MINP).std()
    zero_frac = r.eq(0).rolling(250, min_periods=MINP).mean()
    return vol.where(zero_frac <= 0.50)


def test_realized_vol_is_the_sample_std_of_the_window():
    r = toy_returns()
    vol = r.rolling(250, min_periods=MINP).std()

    # n=250 observations, mean 0, ddof=1 → r * sqrt(250 / 249)
    scale = np.sqrt(N / (N - 1))
    assert vol["AAA"].iloc[-1] == pytest.approx(0.01 * scale)
    assert vol["EEE"].iloc[-1] == pytest.approx(0.06 * scale)

    # min_periods=125: first valid row is the 125th observation (index 124)
    assert vol.iloc[:124].isna().all().all()
    assert vol.iloc[124:].notna().all().all()


def test_zero_return_fraction_is_a_rolling_share_of_flat_days():
    r = toy_returns()
    zero_frac = r.eq(0).rolling(250, min_periods=MINP).mean()

    assert zero_frac["CCC"].iloc[-1] == pytest.approx(1.0)  # never moves
    for t in ("AAA", "BBB", "DDD", "EEE"):
        assert zero_frac[t].iloc[-1] == pytest.approx(0.0)


def test_zombie_is_dropped_then_the_rest_is_ranked_low_vol_first():
    fac = low_vol_factor(toy_returns())
    row = fac.iloc[-1]

    assert np.isnan(row["CCC"])  # zero_frac 1.0 > 0.5 → excluded from ranking

    # 4 valid names left: lowest vol must get the highest percentile
    assert row["AAA"] == pytest.approx(1.0)
    assert row["BBB"] == pytest.approx(0.75)
    assert row["DDD"] == pytest.approx(0.50)
    assert row["EEE"] == pytest.approx(0.25)


def test_industry_neutralization_makes_each_sector_mean_zero():
    rng = np.random.default_rng(0)
    raw = pd.DataFrame(rng.normal(size=(30, 8)) * 0.01, columns=list("ABCDEFGH"))
    sector = pd.Series(
        {"A": "T1", "B": "T1", "C": "T1", "D": "T2", "E": "T2", "F": "T3", "G": "T3", "H": "T3"},
        dtype="object",
    )

    out = industry_neutralize(raw, sector)

    for name in sector.unique():
        cols = sector[sector == name].index
        assert out[cols].mean(axis=1).abs().max() < 1e-12

    # Shifted by the sector mean, spread inside the sector is preserved
    # (up to float round-off, so no exact `.equals` here)
    assert np.allclose(out["A"] - out["B"], raw["A"] - raw["B"])


def test_names_missing_from_sector_are_not_neutralized():
    raw = pd.DataFrame({"AAA": [0.1], "BBB": [0.3], "CCC": [0.5]})
    sector = pd.Series({"AAA": "TECH", "BBB": "TECH"}, dtype="object")

    out = industry_neutralize(raw, sector)

    assert out["AAA"].iloc[0] == pytest.approx(-0.1)
    assert out["BBB"].iloc[0] == pytest.approx(0.1)
    assert out["CCC"].iloc[0] == pytest.approx(0.5)  # no sector → untouched


def test_single_name_sector_collapses_to_zero():
    raw = pd.DataFrame({"AAA": [0.1], "BBB": [0.3], "CCC": [0.5]})
    sector = pd.Series({"AAA": "TECH", "BBB": "TECH", "CCC": "SOLO"}, dtype="object")

    out = industry_neutralize(raw, sector)

    assert out["CCC"].iloc[0] == pytest.approx(0.0)  # minus its own mean


def test_neutralization_removes_cross_sector_level_differences():
    """TECH vol 1–2%, FIN vol 5–6%; neutralized values become almost equal.

    They differ only by float round-off (≈1e-18), which is why the final rank
    can still split them — a real caveat, not a modelling signal.
    """
    r = toy_returns()
    sector = pd.Series(
        {"AAA": "TECH", "BBB": "TECH", "CCC": "TECH", "DDD": "FIN", "EEE": "FIN"},
        dtype="object",
    )
    vol = toy_vol(r)
    out = industry_neutralize(vol, sector)
    last = out.iloc[-1]

    # TECH: 0.01/0.02 → ±0.005; FIN: 0.05/0.06 → ±0.005
    assert last["AAA"] == pytest.approx(-0.005, abs=1e-4)
    assert last["BBB"] == pytest.approx(0.005, abs=1e-4)
    assert last["DDD"] == pytest.approx(-0.005, abs=1e-4)
    assert last["EEE"] == pytest.approx(0.005, abs=1e-4)

    # within-sector ordering still survives: low vol stays low
    assert last["AAA"] < last["BBB"]
    assert last["DDD"] < last["EEE"]

    # but the absolute gap between sectors is gone
    assert abs(last["AAA"] - last["DDD"]) < 1e-12


def test_short_lookback_is_rejected_by_min_periods():
    """min_periods=max(60, lookback//2) breaks for lookback < 120."""
    with pytest.raises(ValueError, match="min_periods"):
        low_vol_factor(toy_returns(), lookback=20)


def test_industry_neutralize_pit_panel_demeans_within_each_date():
    """A PIT sector panel must demean each date against that date's peers."""
    raw = pd.DataFrame(
        {"A": [1.0, 1.0, 1.0], "B": [3.0, 3.0, 3.0], "C": [10.0, 10.0, 10.0]},
        index=[0, 1, 2],
    )
    # day 0: A,B in T1; C in T2.  day 1+: A moves to T2.
    sector = pd.DataFrame(
        {"A": ["T1", "T2", "T2"], "B": ["T1", "T1", "T1"], "C": ["T2", "T2", "T2"]},
        index=[0, 1, 2],
    )
    out = industry_neutralize(raw, sector)

    # day 0: T1 mean (1+3)/2 = 2 -> A -1, B +1; T2 solo C -> 0
    assert out["A"].iloc[0] == pytest.approx(-1.0)
    assert out["B"].iloc[0] == pytest.approx(1.0)
    assert out["C"].iloc[0] == pytest.approx(0.0)

    # day 1: A joined T2. T1 solo B -> 0; T2 mean (1+10)/2 = 5.5 -> A -4.5, C +4.5
    assert out["A"].iloc[1] == pytest.approx(-4.5)
    assert out["B"].iloc[1] == pytest.approx(0.0)
    assert out["C"].iloc[1] == pytest.approx(4.5)


def test_industry_neutralize_pit_panel_leaves_unclassified_names_untouched():
    raw = pd.DataFrame({"A": [1.0], "B": [3.0], "C": [10.0]}, index=[0])
    sector = pd.DataFrame({"A": ["T1"], "B": ["T1"], "C": [np.nan]}, index=[0])
    out = industry_neutralize(raw, sector)
    assert out["A"].iloc[0] == pytest.approx(-1.0)
    assert out["B"].iloc[0] == pytest.approx(1.0)
    assert out["C"].iloc[0] == pytest.approx(10.0)
