#!/usr/bin/env python3
"""Tier-2 test: Put/Call, OFR FSI, EPU, GPR, CFTC positioning, FINRA margin.

Same protocol as the other experiments (2015-warmed cache, 2016-2025, 10bp,
added to production WEIGHTS at 0.15, others scaled to 0.85).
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
MKT = ROOT / "data" / "market"
M15_CAPS = {1: 1.0, 2: 1.0, 3: 1.0, 4: 0.70, 5: 0.40, 6: 0.0}


def main() -> None:
    c = pickle.load(open(CACHE, "rb")) if CACHE.exists() else e2.prep()
    strategy, base_parts, index, vix, corr, dd = (c["strategy"], c["all_parts"], c["index"],
                                                 c["vix"], c["corr"], c["drawdown"])
    idx = strategy.index

    def aligned(s: pd.Series, limit: int) -> pd.Series:
        return s.reindex(s.index.union(idx)).sort_index().ffill(limit=limit).reindex(idx)

    raw, parts = {}, {}

    # 1) OFR FSI (daily, level)
    fsi = pd.read_csv(MKT / "OFR_FSI.csv", parse_dates=["date"]).set_index("date")["OFR FSI"]
    raw["ofr_fsi"] = aligned(pd.to_numeric(fsi, errors="coerce").sort_index(), 5)
    parts["ofr_fsi"] = raw["ofr_fsi"].map(lambda x: interp(x, [(-1.0, 0.05), (-0.5, 0.20), (0.0, 0.45), (0.5, 0.70), (1.5, 0.90), (3.0, 1.0)]))

    # 2) EPU (monthly, trailing 10y percentile, +45d publication lag)
    epu = pd.read_csv(MKT / "EPU_US.csv", parse_dates=["date"]).set_index("date")["value"]
    epu = pd.to_numeric(epu, errors="coerce").sort_index()
    epu_rank = ((pct_rank(epu, window=120, min_periods=24) - 0.5) / 0.45).clip(0.0, 1.0)
    epu_rank.index = epu_rank.index + pd.Timedelta(days=45)
    parts["epu"] = aligned(epu_rank, 30)
    raw["epu"] = aligned(epu, 30)

    # 3) GPR (daily, trailing 1y percentile)
    gpr = pd.read_csv(MKT / "GPR_daily.csv", parse_dates=["date"]).set_index("date")["gprd"]
    gpr = pd.to_numeric(gpr, errors="coerce").sort_index()
    gpr_rank = ((pct_rank(gpr, window=252, min_periods=60) - 0.5) / 0.45).clip(0.0, 1.0)
    parts["gpr"] = aligned(gpr_rank, 5)
    raw["gpr"] = aligned(gpr, 5)

    # 4) FINRA margin debt YoY (monthly, +45d lag)
    fm = pd.read_csv(MKT / "FINRA_margin.csv", parse_dates=["date"]).set_index("date")["debit_margin"]
    fm = pd.to_numeric(fm, errors="coerce").sort_index()
    margin_yoy = fm / fm.shift(12) - 1.0
    margin_yoy.index = margin_yoy.index + pd.Timedelta(days=45)
    raw["margin_yoy"] = aligned(margin_yoy, 30)
    parts["margin_yoy"] = raw["margin_yoy"].map(lambda x: interp(x, [(-0.10, 0.15), (0.0, 0.30), (0.10, 0.50), (0.20, 0.70), (0.35, 0.90), (0.60, 1.0)]))

    # 5) CFTC S&P 500 consolidated: leveraged funds net long as share of OI
    cf = pd.read_csv(MKT / "CFTC_SP500.csv", parse_dates=["date"])
    cf = cf[cf["market"].str.startswith("S&P 500 Consolidated")].sort_values("date")
    net = (cf["Lev_Money_Positions_Long_All"] - cf["Lev_Money_Positions_Short_All"]) / cf["Open_Interest_All"]
    net.index = pd.DatetimeIndex(cf["date"])
    net = net.sort_index()
    net_rank = ((pct_rank(net, window=156, min_periods=60) - 0.5) / 0.45).clip(0.0, 1.0)
    net_rank.index = net_rank.index + pd.Timedelta(days=4)
    parts["cftc_crowd"] = aligned(net_rank, 10)
    raw["cftc_crowd"] = aligned(net, 10)

    # 6) Cboe Put/Call (daily 5-day mean, 2010 .. 2019-10 only)
    for name in ("total", "equity"):
        pc = pd.read_csv(MKT / f"putcall_{name}.csv", parse_dates=["date"]).set_index("date")["pc_ratio"]
        pc = pd.to_numeric(pc, errors="coerce").sort_index().rolling(5, min_periods=3).mean()
        raw[f"putcall_{name}"] = aligned(pc, 5)
        parts[f"putcall_{name}"] = raw[f"putcall_{name}"].map(lambda x: interp(x, [(0.65, 0.10), (0.80, 0.30), (0.95, 0.50), (1.10, 0.75), (1.30, 1.0)]))

    parts = pd.DataFrame(parts).reindex(idx)
    print("=== coverage / part stats ===")
    for k in parts.columns:
        s, r = parts[k], raw[k].dropna()
        print(f"{k:15s} na={s.isna().sum():4d} part_mean={s.mean():.3f} >.5={(s>0.5).mean():.1%} "
              f"raw[{r.min():.3f} .. {r.quantile(.5):.3f} .. {r.max():.3f}]")

    all_parts = base_parts.join(parts)

    def overlay_of(weights, caps=CAPS):
        score = composite(all_parts, weights)
        lvl = levels(score, dd, vix, corr)
        exp = exposure(score, dd, index, vix, corr, level=lvl, caps=caps)[0]
        return apply_overlay(strategy, exp, cost_bps=COST_BPS), exp

    def run(weights, caps=CAPS):
        ov, exp = overlay_of(weights, caps)
        m = daily_metrics(ov)
        ev = rx._episode_dd(ov)
        return dict(cagr=round(m["cagr"]*100, 2), sharpe=round(m["sharpe"], 3),
                    mdd=round(m["mdd"]*100, 2), calmar=round(m["calmar"], 3),
                    exp=round(exp.mean()*100, 1),
                    chg=round((exp.diff().abs() > 1e-9).sum() / (len(exp) / 252.0), 1),
                    ep="/".join(f"{v*100:.0f}" for v in ev.values()))

    rows = [dict(name="M0 当前模型", **run(dict(WEIGHTS))),
            dict(name="M15 对照", **run(e2.wadd(WEIGHTS, {"dvr": 0.15}), M15_CAPS))]
    for k in parts.columns:
        rows.append(dict(name=f"M0+{k}", **run(e2.wadd(WEIGHTS, {k: 0.15}))))
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\n=== tier-2 results (added at 0.15 on M0) ===")
    print(out.to_string(index=False))
    out_dir = ROOT / "reports" / "risk_overlay" / "indicator_research"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "exp_tier2_results.csv", index=False, encoding="utf-8-sig")

    print("\n=== grid 0.10/0.15/0.20/0.25 for anything > M0 calmar ===")
    for k in parts.columns:
        cells = []
        for wgt in (0.10, 0.15, 0.20, 0.25):
            r = run(e2.wadd(WEIGHTS, {k: wgt}))
            cells.append(f"{r['calmar']:.3f}/{r['mdd']:.1f}")
        if float(cells[1].split("/")[0]) > 1.022:
            print(f"{k:15s} " + " | ".join(cells))

    # subperiod detail, especially for putcall whose coverage ends 2019-10
    print("\n=== subperiod cagr/mdd (2016-18 | 2019-21 | 2022-25) and M15 combo ===")
    segs = [("2016-01-01", "2018-12-31"), ("2019-01-01", "2021-12-31"), ("2022-01-01", "2025-12-31")]
    for k in parts.columns:
        for tag, w, caps in [(f"M0+{k}", e2.wadd(WEIGHTS, {k: 0.15}), CAPS),
                             (f"M15+{k}", e2.wadd(WEIGHTS, {"dvr": 0.15, k: 0.15}), M15_CAPS)]:
            ov, _ = overlay_of(w, caps)
            cells = []
            for a, b in segs:
                mm = daily_metrics(ov.loc[a:b])
                cells.append(f"{mm['cagr']*100:.1f}/{mm['mdd']*100:.1f}")
            r = run(w, caps)
            print(f"{tag:20s} calmar {r['calmar']:.3f} mdd {r['mdd']:.2f} cagr {r['cagr']:.2f} chg {r['chg']:.1f} | " + " | ".join(cells))
    # putcall restricted window comparison (coverage ends 2019-10-04)
    print("\n=== putcall restricted window 2016-01-04 .. 2019-10-04 (only where data exists) ===")
    for tag, w in [("M0", dict(WEIGHTS)), ("M0+putcall_total", e2.wadd(WEIGHTS, {"putcall_total": 0.15})),
                   ("M0+putcall_equity", e2.wadd(WEIGHTS, {"putcall_equity": 0.15}))]:
        ov, _ = overlay_of(w)
        seg = daily_metrics(ov.loc["2016-01-04":"2019-10-04"])
        print(f"{tag:20s} cagr {seg['cagr']:.2%}  mdd {seg['mdd']:.2%}  calmar {seg['calmar']:.3f}  sharpe {seg['sharpe']:.3f}")


if __name__ == "__main__":
    main()
