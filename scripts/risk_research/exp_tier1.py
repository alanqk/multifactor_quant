#!/usr/bin/env python3
"""Tier-1 batch test: indicators whose data is already on disk.

Sources: data/market/fred/*.csv (downloaded earlier) + local CRSP daily panel
(SPY/IEF for stock-bond correlation, banks vs market for bank relative).
Same protocol as before: 2015-warmed panel cached in exp_ext_cache.pkl,
2016-2025, 10bp cost, candidate added to production WEIGHTS at 0.15
(other weights scaled by 0.85).
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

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
CRSP = ROOT / "data" / "processed" / "crsp" / "daily_slim.parquet"
M15_CAPS = {1: 1.0, 2: 1.0, 3: 1.0, 4: 0.70, 5: 0.40, 6: 0.0}


def load_sid(sid: str) -> pd.Series:
    x = pd.read_csv(FRED / f"{sid}.csv", parse_dates=["date"])
    return pd.to_numeric(x.set_index("date")["value"], errors="coerce").sort_index()


def main() -> None:
    c = pickle.load(open(CACHE, "rb")) if CACHE.exists() else e2.prep()
    strategy, base_parts, index, vix, corr, dd = (c["strategy"], c["all_parts"], c["index"],
                                                 c["vix"], c["corr"], c["drawdown"])
    idx = strategy.index

    def aligned(s: pd.Series, limit: int) -> pd.Series:
        return s.reindex(s.index.union(idx)).sort_index().ffill(limit=limit).reindex(idx)

    def daily(sid, fn=None, lag=0, limit=5):
        s = load_sid(sid)
        if fn is not None:
            s = fn(s)
        if lag:
            s.index = s.index + pd.Timedelta(days=lag)
        s = s[~s.index.duplicated(keep="last")]
        return aligned(s, limit)

    def weekly(sid, fn=None, limit=7):
        s = load_sid(sid)
        if fn is not None:
            s = fn(s)
        s.index = s.index + pd.Timedelta(days=7)
        s = s[~s.index.duplicated(keep="last")]
        return aligned(s, limit)

    def monthly(sid, fn=None, lag=45, limit=30):
        s = load_sid(sid)
        if fn is not None:
            s = fn(s)
        s.index = s.index + pd.Timedelta(days=lag)
        s = s[~s.index.duplicated(keep="last")]
        return aligned(s, limit)

    def yoy(s: pd.Series) -> pd.Series:
        return s / s.shift(12) - 1.0

    def chg12(s: pd.Series) -> pd.Series:
        return s - s.shift(12)

    dd_knots = [(0.0, 0.0), (-0.03, 0.15), (-0.08, 0.45), (-0.12, 0.70), (-0.18, 0.90), (-0.25, 1.0)]

    raw, parts = {}, {}
    # ---- growth ----
    raw["y10y2y"] = daily("T10Y2Y")
    parts["y10y2y"] = raw["y10y2y"].map(lambda x: interp(x, [(1.50, 0.0), (1.00, 0.15), (0.50, 0.40), (0.00, 0.70), (-0.50, 1.0)]))
    raw["claims_cont"] = weekly("CCSA", lambda s: s.rolling(4).mean() / s.rolling(4).mean().shift(12) - 1.0)
    parts["claims_cont"] = raw["claims_cont"].map(lambda x: interp(x, [(-0.10, 0.0), (0.00, 0.25), (0.06, 0.50), (0.15, 0.75), (0.30, 1.0)]))
    raw["unrate_chg"] = monthly("UNRATE", chg12)
    parts["unrate_chg"] = raw["unrate_chg"].map(lambda x: interp(x, [(-0.5, 0.0), (0.0, 0.25), (0.5, 0.50), (1.0, 0.80), (1.5, 1.0)]))
    raw["payrolls_yoy"] = monthly("PAYEMS", yoy)
    parts["payrolls_yoy"] = raw["payrolls_yoy"].map(lambda x: interp(x, [(0.025, 0.0), (0.015, 0.20), (0.005, 0.45), (-0.005, 0.75), (-0.02, 1.0)]))
    raw["temphelp_yoy"] = monthly("TEMPHELPS", yoy)
    parts["temphelp_yoy"] = raw["temphelp_yoy"].map(lambda x: interp(x, [(0.06, 0.0), (0.02, 0.20), (0.00, 0.45), (-0.04, 0.75), (-0.10, 1.0)]))
    raw["hours_chg"] = monthly("AWHMAN", chg12)
    parts["hours_chg"] = raw["hours_chg"].map(lambda x: interp(x, [(0.3, 0.0), (0.0, 0.25), (-0.2, 0.50), (-0.5, 0.80), (-1.0, 1.0)]))
    raw["housing_yoy"] = monthly("HOUST", yoy)
    parts["housing_yoy"] = raw["housing_yoy"].map(lambda x: interp(x, [(0.20, 0.0), (0.05, 0.25), (-0.05, 0.50), (-0.20, 0.80), (-0.40, 1.0)]))
    raw["caporders_yoy"] = monthly("NEWORDER", yoy)
    parts["caporders_yoy"] = raw["caporders_yoy"].map(lambda x: interp(x, [(0.10, 0.0), (0.03, 0.25), (-0.02, 0.50), (-0.08, 0.80), (-0.15, 1.0)]))
    raw["retail_yoy"] = monthly("RSAFS", yoy)
    parts["retail_yoy"] = raw["retail_yoy"].map(lambda x: interp(x, [(0.08, 0.0), (0.04, 0.25), (0.01, 0.50), (-0.02, 0.80), (-0.06, 1.0)]))
    raw["sentiment"] = monthly("UMCSENT")
    parts["sentiment"] = raw["sentiment"].map(lambda x: interp(x, [(60, 1.0), (70, 0.80), (80, 0.50), (90, 0.25), (100, 0.0)]))
    raw["gdp_yoy"] = monthly("GDPC1", lambda s: s / s.shift(4) - 1.0, lag=120, limit=70)
    parts["gdp_yoy"] = raw["gdp_yoy"].map(lambda x: interp(x, [(0.035, 0.0), (0.025, 0.20), (0.015, 0.45), (0.005, 0.75), (-0.01, 1.0)]))
    # ---- inflation / rates ----
    raw["cpi_yoy"] = monthly("CPIAUCSL", yoy)
    parts["cpi_yoy"] = raw["cpi_yoy"].map(lambda x: interp(x, [(0.01, 0.10), (0.02, 0.25), (0.03, 0.50), (0.05, 0.80), (0.08, 1.0)]))
    raw["core_cpi_yoy"] = monthly("CPILFESL", yoy)
    parts["core_cpi_yoy"] = raw["core_cpi_yoy"].map(lambda x: interp(x, [(0.012, 0.10), (0.018, 0.25), (0.023, 0.45), (0.035, 0.75), (0.055, 1.0)]))
    raw["core_pce_yoy"] = monthly("PCEPILFE", yoy)
    parts["core_pce_yoy"] = raw["core_pce_yoy"].map(lambda x: interp(x, [(0.012, 0.10), (0.017, 0.25), (0.022, 0.45), (0.030, 0.75), (0.045, 1.0)]))
    raw["ppi_yoy"] = monthly("PPIFIS", yoy)
    parts["ppi_yoy"] = raw["ppi_yoy"].map(lambda x: interp(x, [(0.00, 0.10), (0.015, 0.30), (0.030, 0.50), (0.050, 0.80), (0.090, 1.0)]))
    raw["breakeven"] = daily("T10YIE")
    parts["breakeven"] = raw["breakeven"].map(lambda x: interp(x, [(1.3, 0.10), (1.8, 0.30), (2.2, 0.50), (2.7, 0.80), (3.3, 1.0)]))
    raw["fed_hikes"] = daily("DFF", lambda s: s.diff(252))
    parts["fed_hikes"] = raw["fed_hikes"].map(lambda x: interp(x, [(0.0, 0.10), (0.75, 0.25), (1.5, 0.50), (2.5, 0.80), (4.0, 1.0)]))
    raw["y2_chg"] = daily("DGS2", lambda s: s.diff(252))
    parts["y2_chg"] = raw["y2_chg"].map(lambda x: interp(x, [(-0.5, 0.10), (0.0, 0.25), (0.5, 0.45), (1.0, 0.70), (1.5, 1.0)]))
    raw["y10_chg"] = daily("DGS10", lambda s: s.diff(252))
    parts["y10_chg"] = raw["y10_chg"].map(lambda x: interp(x, [(-0.5, 0.10), (0.0, 0.25), (0.5, 0.45), (1.0, 0.70), (1.5, 1.0)]))
    raw["realy_chg"] = daily("DFII10", lambda s: s.diff(252))
    parts["realy_chg"] = raw["realy_chg"].map(lambda x: interp(x, [(-0.5, 0.10), (0.0, 0.25), (0.5, 0.45), (1.0, 0.70), (1.5, 1.0)]))
    # stock-bond correlation from local SPY / IEF
    t = pq.read_table(CRSP, columns=["permno", "date", "ret"],
                      filters=[("permno", "in", [84398, 89469]), ("date", ">=", rx.WARMUP), ("date", "<=", rx.END)]).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    wide = t.pivot_table(index="date", columns="permno", values="ret").sort_index()
    sb = wide[84398].rolling(60, min_periods=40).corr(wide[89469])
    sb_part = ((pct_rank(sb, window=252, min_periods=60) - 0.5) / 0.45).clip(0.0, 1.0)
    parts["stock_bond_corr"] = aligned(sb_part, 5)
    raw["stock_bond_corr"] = aligned(sb, 5)
    # ---- credit ----
    raw["sloos"] = monthly("DRTSCILM", lag=120, limit=70)
    parts["sloos"] = raw["sloos"].map(lambda x: interp(x, [(0.0, 0.05), (10.0, 0.30), (20.0, 0.50), (35.0, 0.75), (55.0, 1.0)]))
    raw["ciloans_yoy"] = monthly("BUSLOANS", yoy)
    parts["ciloans_yoy"] = raw["ciloans_yoy"].map(lambda x: interp(x, [(0.08, 0.10), (0.05, 0.25), (0.02, 0.45), (-0.01, 0.70), (-0.05, 1.0)]))
    raw["card_delinq"] = monthly("DRCCLACBS", lag=120, limit=70)
    parts["card_delinq"] = raw["card_delinq"].map(lambda x: interp(x, [(2.0, 0.10), (2.5, 0.30), (3.0, 0.50), (4.0, 0.80), (5.5, 1.0)]))
    # bank relative performance from local CRSP (SIC 6000-6199, cap-weighted)
    b = pq.read_table(CRSP, columns=["permno", "date", "ret", "cap", "siccd"],
                      filters=[("date", ">=", rx.WARMUP), ("date", "<=", rx.END),
                               ("siccd", ">=", 6000), ("siccd", "<=", 6199)]).to_pandas()
    b["date"] = pd.to_datetime(b["date"])
    b["ret"] = pd.to_numeric(b["ret"], errors="coerce")
    b["cap"] = pd.to_numeric(b["cap"], errors="coerce")
    b = b.dropna(subset=["ret", "cap"])
    b["w"] = b["cap"] / b.groupby("date")["cap"].transform("sum")
    bank_ret = (b["w"] * b["ret"]).groupby(b["date"]).sum()
    bank_idx = (1.0 + bank_ret.reindex(wide.index).fillna(0.0)).cumprod()
    mkt_idx = (1.0 + wide[84398].fillna(0.0)).cumprod()  # SPY total return as market proxy
    rel = bank_idx / mkt_idx
    gap = rel / rel.rolling(252, min_periods=120).max() - 1.0
    raw["bank_rel"] = aligned(gap, 5)
    parts["bank_rel"] = raw["bank_rel"].map(lambda d: interp(d, dd_knots))
    # ---- liquidity ----
    raw["anfci"] = weekly("ANFCI")
    parts["anfci"] = raw["anfci"].map(lambda x: interp(x, [(-0.60, 0.0), (-0.40, 0.20), (-0.20, 0.45), (0.00, 0.70), (0.30, 1.0)]))
    raw["sofr_spike"] = daily("SOFR", lambda s: s.diff(20))
    parts["sofr_spike"] = raw["sofr_spike"].map(lambda x: interp(x, [(0.0, 0.10), (0.2, 0.30), (0.5, 0.55), (1.0, 0.80), (2.0, 1.0)]))
    raw["walcl_yoy"] = weekly("WALCL", lambda s: s / s.shift(52) - 1.0)
    parts["walcl_yoy"] = raw["walcl_yoy"].map(lambda x: interp(x, [(0.20, 0.10), (0.10, 0.25), (0.0, 0.45), (-0.05, 0.70), (-0.10, 1.0)]))
    walcl = weekly("WALCL")
    tga = weekly("WTREGEN")
    rrp = daily("RRPONTSYD")
    net_liq = walcl - tga - rrp
    raw["net_liq"] = net_liq.pct_change(126)
    parts["net_liq"] = raw["net_liq"].map(lambda x: interp(x, [(0.10, 0.10), (0.05, 0.25), (0.0, 0.45), (-0.05, 0.70), (-0.15, 1.0)]))
    raw["m2_yoy"] = monthly("M2SL", yoy)
    parts["m2_yoy"] = raw["m2_yoy"].map(lambda x: interp(x, [(0.12, 0.10), (0.08, 0.25), (0.04, 0.45), (0.0, 0.70), (-0.03, 1.0)]))

    parts = pd.DataFrame(parts).reindex(idx)
    print("=== coverage / part stats ===")
    for k in parts.columns:
        s = parts[k]
        r = raw[k].dropna()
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

    rows = []
    for name, w, caps in [("M0 当前模型", dict(WEIGHTS), CAPS),
                          ("M15 对照", e2.wadd(WEIGHTS, {"dvr": 0.15}), M15_CAPS)]:
        rows.append(dict(name=name, **run(w, caps)))
    for k in parts.columns:
        rows.append(dict(name=f"M0+{k}", **run(e2.wadd(WEIGHTS, {k: 0.15}))))
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\n=== tier-1 results (added at weight 0.15 on M0; ep = 4 episodes) ===")
    print(out.to_string(index=False))
    out_dir = ROOT / "reports" / "risk_overlay" / "indicator_research"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "exp_tier1_results.csv", index=False, encoding="utf-8-sig")

    print("\n=== grid 0.10/0.15/0.20/0.25 for anything that beats M0 calmar ===")
    for k in parts.columns:
        scores = []
        for wgt in (0.10, 0.15, 0.20, 0.25):
            r = run(e2.wadd(WEIGHTS, {k: wgt}))
            scores.append(f"{r['calmar']:.3f}/{r['mdd']:.1f}")
        if float(scores[1].split("/")[0]) > 1.022:
            print(f"{k:15s} " + " | ".join(scores))

    print("\n=== passers: subperiod cagr/mdd and combos (seg 2016-18 | 2019-21 | 2022-25) ===")
    passers = [k for k in parts.columns if run(e2.wadd(WEIGHTS, {k: 0.15}))["calmar"] > 1.022]
    segs = [("2016-01-01", "2018-12-31"), ("2019-01-01", "2021-12-31"), ("2022-01-01", "2025-12-31")]
    for k in passers:
        for tag, w, caps in [(f"M0+{k}", e2.wadd(WEIGHTS, {k: 0.15}), CAPS),
                             (f"M0+{k}+两段", e2.wadd(WEIGHTS, {k: 0.15}), M15_CAPS),
                             (f"M15+{k}", e2.wadd(WEIGHTS, {"dvr": 0.15, k: 0.15}), M15_CAPS)]:
            ov, _ = overlay_of(w, caps)
            cells = []
            for a, b in segs:
                mm = daily_metrics(ov.loc[a:b])
                cells.append(f"{mm['cagr']*100:.1f}/{mm['mdd']*100:.1f}")
            r = run(w, caps)
            print(f"{tag:26s} calmar {r['calmar']:.3f} mdd {r['mdd']:.2f} cagr {r['cagr']:.2f} chg {r['chg']:.1f} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
