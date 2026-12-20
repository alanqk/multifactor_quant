#!/usr/bin/env python3
"""Test FRED-downloaded indicators (credit / financial conditions / macro).

Uses the cached panel from exp_ext2.py.  Weekly series are shifted +7 days and
monthly +45 days to approximate publication lag; quarterly series are skipped.
FRED observations are latest revised vintages (not ALFRED real-time), so the
macro rows carry a mild look-ahead / revision caveat.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))

import exp_ext2 as e2  # noqa: E402
import run_risk_experiments as rx  # noqa: E402
from mf.risk.overlay import (  # noqa: E402
    CAPS, COST_BPS, WEIGHTS, apply_overlay, composite, daily_metrics, exposure,
    interp, levels, pct_rank,
)

CACHE = ROOT / ".tmp" / "exp_ext_cache.pkl"
FRED = ROOT / "data" / "market" / "fred"
M15_CAPS = {1: 1.0, 2: 1.0, 3: 1.0, 4: 0.70, 5: 0.40, 6: 0.0}


def load(sid: str, lag_days: int = 0) -> pd.Series:
    x = pd.read_csv(FRED / f"{sid}.csv", parse_dates=["date"])
    s = pd.to_numeric(x.set_index("date")["value"], errors="coerce").sort_index()
    if lag_days:
        s.index = s.index + pd.Timedelta(days=lag_days)
    return s[~s.index.duplicated(keep="last")]


def main() -> None:
    c = pickle.load(open(CACHE, "rb")) if CACHE.exists() else e2.prep()
    strategy, base_parts, index, vix, corr, dd = (c["strategy"], c["all_parts"], c["index"],
                                                 c["vix"], c["corr"], c["drawdown"])
    idx = strategy.index

    def aligned(s: pd.Series, limit: int) -> pd.Series:
        return s.reindex(s.index.union(idx)).sort_index().ffill(limit=limit).reindex(idx)

    def daily(sid, lag=0):
        return aligned(load(sid, lag), 5)

    raw = {}
    raw["baa_spread"] = daily("BAA10Y")
    raw["nfci"] = aligned(load("NFCI", 7), 7)
    raw["stlfsi"] = aligned(load("STLFSI4", 7), 7)
    icsa = load("ICSA", 7)
    r4 = icsa.rolling(4).mean()
    raw["claims"] = aligned(r4 / r4.shift(12) - 1.0, 7)
    raw["sahm"] = aligned(load("SAHMREALTIME", 45), 30)
    cfnai = load("CFNAI", 45).rolling(3).mean()
    raw["cfnai_3m"] = aligned(cfnai, 30)
    raw["usd_20d"] = daily("DTWEXBGS").pct_change(20) * 100.0
    raw["oil_20d"] = daily("DCOILWTICO").pct_change(20) * 100.0

    parts = pd.DataFrame(index=idx)
    parts["baa_spread"] = raw["baa_spread"].map(
        lambda x: interp(x, [(1.40, 0.0), (1.80, 0.20), (2.20, 0.45), (2.80, 0.75), (3.60, 1.0)]))
    parts["nfci"] = raw["nfci"].map(
        lambda x: interp(x, [(-0.60, 0.0), (-0.40, 0.20), (-0.20, 0.45), (0.00, 0.70), (0.30, 1.0)]))
    parts["stlfsi"] = raw["stlfsi"].map(
        lambda x: interp(x, [(-0.80, 0.0), (-0.30, 0.15), (0.00, 0.35), (0.40, 0.60), (1.00, 0.85), (2.50, 1.0)]))
    parts["claims"] = raw["claims"].map(
        lambda x: interp(x, [(-0.10, 0.0), (0.00, 0.25), (0.06, 0.50), (0.15, 0.75), (0.30, 1.0)]))
    parts["sahm"] = raw["sahm"].map(
        lambda x: interp(x, [(-0.10, 0.0), (0.10, 0.20), (0.30, 0.50), (0.50, 0.80), (0.80, 1.0)]))
    parts["cfnai_3m"] = raw["cfnai_3m"].map(
        lambda x: interp(x, [(-0.70, 1.0), (-0.30, 0.75), (0.00, 0.50), (0.30, 0.25), (0.70, 0.0)]))
    parts["usd_20d"] = raw["usd_20d"].map(
        lambda x: interp(x, [(0.0, 0.15), (1.0, 0.35), (2.0, 0.60), (3.0, 0.85), (4.5, 1.0)]))
    parts["oil_20d"] = raw["oil_20d"].map(
        lambda x: interp(x, [(0.0, 0.15), (10.0, 0.40), (20.0, 0.65), (30.0, 0.85), (45.0, 1.0)]))

    print("=== part stats ===")
    base_score = composite(base_parts, WEIGHTS)
    for k in parts.columns:
        s = parts[k]
        print(f"{k:12s} mean={s.mean():.3f} >0.5={(s>0.5).mean():.2%} na={s.isna().sum()} corr_comp={s.corr(base_score):.2f}")

    all_parts = base_parts.join(parts)

    def ov_of(weights, caps=CAPS):
        score = composite(all_parts, weights)
        lvl = levels(score, dd, vix, corr)
        exp = exposure(score, dd, index, vix, corr, level=lvl, caps=caps)[0]
        return apply_overlay(strategy, exp, cost_bps=COST_BPS), exp

    specs = [("M0", dict(WEIGHTS), CAPS),
             ("M15", e2.wadd(WEIGHTS, {"dvr": 0.15}), M15_CAPS)]
    for k in parts.columns:
        specs.append((f"M0+{k}", e2.wadd(WEIGHTS, {k: 0.15}), CAPS))
    for k in parts.columns:
        specs.append((f"M15+{k}", e2.wadd(WEIGHTS, {"dvr": 0.15, k: 0.15}), M15_CAPS))

    rows, segs = [], [("2016-01-01", "2018-12-31"), ("2019-01-01", "2021-12-31"), ("2022-01-01", "2025-12-31")]
    for name, w, caps in specs:
        ov, exp = ov_of(w, caps)
        m = daily_metrics(ov)
        ev = rx._episode_dd(ov)
        cells = []
        for a, b in segs:
            seg = daily_metrics(ov.loc[a:b])
            cells.append(f"{seg['cagr']*100:.1f}/{seg['mdd']*100:.1f}")
        rows.append(dict(name=name, cagr=round(m["cagr"]*100, 2), sharpe=round(m["sharpe"], 3),
                         mdd=round(m["mdd"]*100, 2), calmar=round(m["calmar"], 3),
                         exp=round(exp.mean()*100, 1),
                         chg=round((exp.diff().abs() > 1e-9).sum()/(len(exp)/252), 1),
                         seg=" | ".join(cells),
                         ep="/".join(f"{v*100:.0f}" for v in ev.values())))
    print("\n=== results (seg = cagr/mdd per 2016-18 | 2019-21 | 2022-25; ep = 4 episodes) ===")
    print(pd.DataFrame(rows).to_string(index=False))

    # sensitivity grid for any FRED indicator that beats M0 on calmar and mdd
    print("\n=== weight grid 0.10/0.15/0.20/0.25 on M0 for each candidate (calmar / mdd) ===")
    for k in parts.columns:
        cells = []
        for wgt in [0.10, 0.15, 0.20, 0.25]:
            ov, _ = ov_of(e2.wadd(WEIGHTS, {k: wgt}))
            mm = daily_metrics(ov)
            cells.append(f"{mm['calmar']:.3f}/{mm['mdd']*100:.1f}")
        print(f"{k:12s} " + " | ".join(cells))


if __name__ == "__main__":
    main()
