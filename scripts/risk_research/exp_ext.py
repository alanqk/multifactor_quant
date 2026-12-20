#!/usr/bin/env python3
"""Test newly obtainable indicators (sentiment / rates / ETF price proxies).

Same protocol as ``scripts/run_risk_experiments.py``: one 2015-warmed panel,
same book / cost / sample, each candidate added to the production weights at
0.15 (the other six scaled by 0.85).
"""
from __future__ import annotations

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

import run_risk_experiments as rx  # noqa: E402
from mf.risk.overlay import (  # noqa: E402
    CAPS, COST_BPS, WEIGHTS, apply_overlay, build_parts, composite, daily_metrics,
    exposure, interp, levels, market_drawdown, pct_rank,
)
from run_risk_overlay import rebuild_book  # noqa: E402

CRSP = ROOT / "data" / "processed" / "crsp" / "daily_slim.parquet"
HOLD = ROOT / "reports" / "long30_union" / "holdings_3F_union_cap.csv"
MKT = ROOT / "data" / "market"


def mkt_series(name: str) -> pd.Series:
    raw = pd.read_csv(MKT / f"{name}.csv", parse_dates=["date"]).set_index("date")["close"]
    return pd.to_numeric(raw, errors="coerce").sort_index()


def etf_ret(permno: int) -> pd.Series:
    t = pq.read_table(CRSP, columns=["permno", "date", "ret"],
                      filters=[("permno", "in", [permno]), ("date", ">=", rx.WARMUP), ("date", "<=", rx.END)])
    f = t.to_pandas()
    f["date"] = pd.to_datetime(f["date"])
    return pd.to_numeric(f.set_index("date")["ret"], errors="coerce").sort_index()


def rel_gap(a: pd.Series, b: pd.Series) -> pd.Series:
    rel = (1.0 + a.fillna(0.0)) / (1.0 + b.fillna(0.0))
    rel = rel.cumprod()
    return rel / rel.rolling(252, min_periods=120).max() - 1.0


def extra_features(panel: dict, idx: pd.DatetimeIndex) -> dict:
    out = {}
    v3m = mkt_series("VIX3M").reindex(idx).ffill(limit=5)
    v9d = mkt_series("VIX9D").reindex(idx).ffill(limit=5)
    vvix = mkt_series("VVIX").reindex(idx).ffill(limit=5)
    skew = mkt_series("SKEW").reindex(idx).ffill(limit=5)
    ust = pd.read_csv(MKT / "UST_yields.csv", parse_dates=["date"]).set_index("date").reindex(idx).ffill(limit=5)
    out["vix_ratio"] = v9d / v3m
    out["vvix"] = vvix
    out["skew"] = skew
    out["yc_10y3m"] = ust["y10y"] - ust["y3m"]

    hyg, ief = etf_ret(91933), etf_ret(89469)
    iwm, spy = etf_ret(88222), etf_ret(84398)
    cper, gld = etf_ret(13102), etf_ret(90448)
    out["hy_ig_gap"] = rel_gap(hyg, ief).reindex(idx).ffill()
    out["small_large_gap"] = rel_gap(iwm, spy).reindex(idx).ffill()
    out["copper_gold_gap"] = rel_gap(cper, gld).reindex(idx).ffill()

    # advance-decline line from the same 1200 names used elsewhere
    frame, keep = rx.load_sample(CRSP)
    rets = frame.pivot_table(index="date", columns="permno", values="ret", aggfunc="first").sort_index()
    up = (rets > 0).sum(axis=1)
    dn = (rets < 0).sum(axis=1)
    ad = ((up - dn) / (up + dn).replace(0, np.nan)).rolling(5, min_periods=3).mean()
    out["adv_dec"] = ad.reindex(idx).ffill()
    return out


DD_KNOTS = [(0.0, 0.0), (-0.03, 0.15), (-0.08, 0.45), (-0.12, 0.70), (-0.18, 0.90), (-0.25, 1.0)]


def extra_parts(panel: dict, ex: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=panel["index"].index)
    out["vix_ts"] = ex["vix_ratio"].map(
        lambda r: interp(r, [(0.80, 0.0), (0.90, 0.15), (1.00, 0.45), (1.10, 0.75), (1.25, 1.0)]))
    out["vvix"] = ((pct_rank(ex["vvix"]) - 0.5) / 0.45).clip(0.0, 1.0)
    out["skew"] = ((pct_rank(ex["skew"]) - 0.5) / 0.45).clip(0.0, 1.0)
    out["yield_curve"] = ex["yc_10y3m"].map(
        lambda s: interp(s, [(1.50, 0.0), (1.00, 0.15), (0.50, 0.40), (0.00, 0.70), (-0.50, 1.0)]))
    out["hy_ig"] = ex["hy_ig_gap"].map(lambda d: interp(d, DD_KNOTS))
    out["small_large"] = ex["small_large_gap"].map(lambda d: interp(d, DD_KNOTS))
    out["copper_gold"] = ex["copper_gold_gap"].map(lambda d: interp(d, DD_KNOTS))
    out["adv_dec"] = ex["adv_dec"].map(
        lambda a: interp(a, [(0.30, 0.0), (0.15, 0.15), (0.00, 0.45), (-0.15, 0.75), (-0.30, 1.0)]))
    return out


def main() -> None:
    strategy = rebuild_book(HOLD, CRSP, rx.START, rx.END)
    if rx.OUT.exists():
        pass
    panel = rx.build_panel(CRSP)
    parts = rx.parts_from(panel).reindex(strategy.index).ffill()
    ex = extra_features(panel, panel["index"].index)
    xparts = extra_parts(panel, ex).reindex(strategy.index).ffill()
    all_parts = parts.join(xparts)

    print("\n=== raw feature stats (2016-2025) ===")
    for k, v in ex.items():
        s = v.reindex(strategy.index).dropna()
        print(f"{k:16s} n={len(s):4d} min={s.min():8.3f} p10={s.quantile(.1):8.3f} "
              f"p50={s.median():8.3f} p90={s.quantile(.9):8.3f} max={s.max():8.3f}")
    print("\n=== part stats (mean / share>0.5) ===")
    for k in xparts.columns:
        s = xparts[k].dropna()
        print(f"{k:14s} mean={s.mean():.3f} >0.5={(s>0.5).mean():.2%} NaN0={xparts[k].isna().sum()}")

    print("\n=== corr(new part, base composite) and corr with base parts ===")
    base_score = composite(parts, WEIGHTS)
    for k in xparts.columns:
        s = xparts[k]
        row = {b: round(float(s.corr(parts[b])), 2) for b in parts.columns}
        print(f"{k:14s} comp={s.corr(base_score):.2f}  {row}")

    index = panel["index"].reindex(strategy.index).ffill()
    drawdown = market_drawdown(index)
    vix = panel["vix"].reindex(strategy.index).ffill(limit=5)
    corr = panel["corr_sector"].reindex(strategy.index).ffill()
    spd = rx._spy_ret(CRSP)
    base_stats = daily_metrics(strategy)
    base_ep = rx._episode_dd(strategy)

    def run(label, weights, caps=CAPS, key=None):
        score = composite(all_parts, weights)
        lvl = levels(score, drawdown, vix, corr)
        exp = exposure(score, drawdown, index, vix, corr, level=lvl, caps=caps)[0]
        ov = apply_overlay(strategy, exp, cost_bps=COST_BPS)
        m = daily_metrics(ov)
        ev = rx._episode_dd(ov)
        return dict(key=key or label, label=label, cagr=m["cagr"], vol=m["vol"], sharpe=m["sharpe"],
                    mdd=m["mdd"], calmar=m["calmar"], ulcer=m["ulcer"],
                    avg_exposure=float(exp.mean()),
                    changes_yr=float((exp.diff().abs() > 1e-9).sum() / (len(exp) / 252.0)),
                    **{f"mdd_{n.split()[0]}": v for n, v in ev.items()})

    rows = [run("基准（无风控）", {})] if False else []
    rows.append(dict(key="base", label="基准（无风控）", cagr=base_stats["cagr"], vol=base_stats["vol"],
                     sharpe=base_stats["sharpe"], mdd=base_stats["mdd"], calmar=base_stats["calmar"],
                     ulcer=base_stats["ulcer"], avg_exposure=1.0, changes_yr=12.0,
                     **{f"mdd_{n.split()[0]}": v for n, v in base_ep.items()}))
    M15_CAPS = {1: 1.0, 2: 1.0, 3: 1.0, 4: 0.70, 5: 0.40, 6: 0.0}
    rows.append(run("M0 当前模型", dict(WEIGHTS), key="M0"))
    rows.append(run("M15 (dvr+两段减仓)", rx._add(WEIGHTS, "dvr"), caps=M15_CAPS, key="M15"))
    for k in xparts.columns:
        rows.append(run(f"+{k}", rx._add(WEIGHTS, k), key=f"add_{k}"))
    # dvr + new indicator, without the 2-stage caps
    for k in xparts.columns:
        rows.append(run(f"M9+dvr+{k}", rx._add(rx._add(WEIGHTS, "dvr"), k), key=f"dvr_{k}"))
    # M15 + new indicator
    for k in xparts.columns:
        rows.append(run(f"M15+{k}", rx._add(rx._add(WEIGHTS, "dvr"), k), caps=M15_CAPS, key=f"m15_{k}"))
    # all new together on M0 (equal-ish small weights)
    w = {k: v * 0.5 for k, v in WEIGHTS.items()}
    for k in xparts.columns:
        w[k] = 0.5 / len(xparts.columns)
    rows.append(run("M0+全部8个新指标(等权0.5)", w, key="all_new"))

    table = pd.DataFrame(rows)
    table = table[["key", "label", "cagr", "vol", "sharpe", "mdd", "calmar", "ulcer", "avg_exposure", "changes_yr"]
                  + [c for c in table.columns if c.startswith("mdd_")]]
    pd.set_option("display.width", 250)
    print("\n=== results ===")
    print(table.assign(cagr=lambda d: (d.cagr * 100).round(2), vol=lambda d: (d.vol * 100).round(2),
                       mdd=lambda d: (d.mdd * 100).round(2), sharpe=lambda d: d.sharpe.round(3),
                       calmar=lambda d: d.calmar.round(3), ulcer=lambda d: d.ulcer.round(4),
                       avg_exposure=lambda d: (d.avg_exposure * 100).round(1),
                       changes_yr=lambda d: d.changes_yr.round(1))
          .drop(columns=["vol", "ulcer"])
          .to_string(index=False))
    out_dir = ROOT / "reports" / "risk_overlay" / "indicator_research"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "exp_ext_results.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
