#!/usr/bin/env python3
"""What changes if VIX history pre-2020 is filled from FRED VIXCLS?

Production data/market/VIX.csv starts 2020-01-01, so before 2020 the VIX part
is NaN and ``composite`` renormalises over the remaining five parts.  Here the
same 6-part formula is rebuilt with FRED VIXCLS (2014-01-02 .. 2025-12-31)
and compared under the same book / cost / sample.
"""
from __future__ import annotations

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
    levels, market_drawdown,
)
from run_risk_overlay import rebuild_book  # noqa: E402

CRSP = ROOT / "data" / "processed" / "crsp" / "daily_slim.parquet"
HOLD = ROOT / "reports" / "long30_union" / "holdings_3F_union_cap.csv"
M15_CAPS = {1: 1.0, 2: 1.0, 3: 1.0, 4: 0.70, 5: 0.40, 6: 0.0}


def main() -> None:
    # 0) sanity: FRED VIXCLS vs the Cboe file over the 2020-2025 overlap
    vix_prod = pd.read_csv(ROOT / "data" / "market" / "VIX.csv", parse_dates=["date"]).set_index("date")["close"]
    vix_fred = pd.read_csv(ROOT / "data" / "market" / "fred" / "VIXCLS.csv", parse_dates=["date"]).set_index("date")["value"]
    vix_fred = pd.to_numeric(vix_fred, errors="coerce").sort_index()
    both = pd.concat([vix_prod.rename("prod"), vix_fred.rename("fred")], axis=1, join="inner")
    diff = (both["prod"] - both["fred"]).abs()
    print(f"overlap {both.index.min().date()}..{both.index.max().date()} n={len(both)} "
          f"corr={both['prod'].corr(both['fred']):.6f} max_abs_diff={diff.max():.4f} mean_abs_diff={diff.mean():.5f} "
          f"n_diff_gt_0.01={(diff > 0.01).sum()}")
    print("prod VIX range:", vix_prod.index.min().date(), "->", vix_prod.index.max().date(), "fred VIX range:",
          vix_fred.index.min().date(), "->", vix_fred.index.max().date())

    strategy = rebuild_book(HOLD, CRSP, rx.START, rx.END)
    panel_old = rx.build_panel(CRSP)
    idx_rets = panel_old["index"].index
    vix_full = vix_fred.reindex(idx_rets).ffill(limit=5)
    panel_full = dict(panel_old)
    panel_full["vix"] = vix_full

    parts_old_all = rx.parts_from(panel_old).reindex(strategy.index).ffill()
    parts_full_all = rx.parts_from(panel_full).reindex(strategy.index).ffill()
    print("\nVIX part non-NaN share: old =", f"{parts_old_all['vix'].notna().mean():.1%}",
          " full =", f"{parts_full_all['vix'].notna().mean():.1%}")
    print("old 'spike' column mean pre-2020:", round(parts_old_all.loc['2016':'2019', 'spike'].mean(), 3),
          " full vix part mean pre-2020:", round(parts_full_all.loc['2016':'2019', 'vix'].mean(), 3))

    # advance-decline part for the candidate check, from the ext cache
    import pickle
    c = pickle.load(open(e2.CACHE, "rb")) if e2.CACHE.exists() else e2.prep()
    adv = c["all_parts"]["adv_dec"].reindex(strategy.index).ffill()

    index = panel_old["index"].reindex(strategy.index).ffill()
    dd = market_drawdown(index)
    corr = panel_old["corr_sector"].reindex(strategy.index).ffill()

    def run(parts_all, weights, caps=CAPS, vix_series=None, label=""):
        score = composite(parts_all, weights)
        vix = (vix_series if vix_series is not None else panel_old["vix"]).reindex(strategy.index).ffill(limit=5)
        lvl = levels(score, dd, vix, corr)
        exp = exposure(score, dd, index, vix, corr, level=lvl, caps=caps)[0]
        ov = apply_overlay(strategy, exp, cost_bps=COST_BPS)
        m = daily_metrics(ov)
        ev = rx._episode_dd(ov)
        pre = daily_metrics(ov.loc["2016-01-01":"2019-12-31"])
        post = daily_metrics(ov.loc["2020-01-01":"2025-12-31"])
        return dict(label=label, cagr=round(m["cagr"]*100, 2), vol=round(m["vol"]*100, 2),
                    sharpe=round(m["sharpe"], 3), mdd=round(m["mdd"]*100, 2),
                    calmar=round(m["calmar"], 3), ulcer=round(m["ulcer"], 4),
                    exp=round(exp.mean()*100, 1),
                    chg=round((exp.diff().abs() > 1e-9).sum()/(len(exp)/252), 1),
                    pre_cagr=round(pre["cagr"]*100, 2), pre_mdd=round(pre["mdd"]*100, 2),
                    post_cagr=round(post["cagr"]*100, 2), post_mdd=round(post["mdd"]*100, 2),
                    ep="/".join(f"{v*100:.0f}" for v in ev.values()))

    dvr = c["all_parts"]["dvr"].reindex(strategy.index).ffill()
    vix_prod = panel_old["vix"].reindex(strategy.index).ffill(limit=5)
    vix_all = vix_full.reindex(strategy.index).ffill(limit=5)
    extra_cols = {"dvr": dvr, "adv_dec": adv}
    base_old = parts_old_all[list(WEIGHTS.keys())].assign(**extra_cols)
    base_full = parts_full_all[list(WEIGHTS.keys())].assign(**extra_cols)
    specs = [
        ("M0 当前（VIX 仅2020+）", base_old, dict(WEIGHTS), CAPS, vix_prod),
        ("M0 补齐VIX全历史", base_full, dict(WEIGHTS), CAPS, vix_all),
        ("M15 当前（VIX仅2020+）", base_old, e2.wadd(WEIGHTS, {"dvr": 0.15}), M15_CAPS, vix_prod),
        ("M15 补齐VIX全历史", base_full, e2.wadd(WEIGHTS, {"dvr": 0.15}), M15_CAPS, vix_all),
        ("M0+adv_dec 当前", base_old, e2.wadd(WEIGHTS, {"adv_dec": 0.15}), CAPS, vix_prod),
        ("M0+adv_dec 补齐VIX", base_full, e2.wadd(WEIGHTS, {"adv_dec": 0.15}), CAPS, vix_all),
        ("adv_dec+两段 当前", base_old, e2.wadd(WEIGHTS, {"adv_dec": 0.15}), M15_CAPS, vix_prod),
        ("adv_dec+两段 补齐VIX", base_full, e2.wadd(WEIGHTS, {"adv_dec": 0.15}), M15_CAPS, vix_all),
    ]
    rows = []
    for label, p, w, caps, vser in specs:
        rows.append(run(p, w, caps, vix_series=vser, label=label))
    out = pd.DataFrame(rows)
    print("\n=== old (VIX.csv 2020+) vs full (FRED VIXCLS) ===")
    print(out.to_string(index=False))

    # exposure difference diagnostics for M0
    score_old = composite(base_old, WEIGHTS)
    score_full = composite(base_full, WEIGHTS)
    cmp = pd.DataFrame({"old": score_old, "full": score_full}).loc[strategy.index]
    for yr in range(2016, 2020):
        seg = cmp.loc[f"{yr}"]
        print(f"{yr}: mean old={seg['old'].mean():.3f}  full={seg['full'].mean():.3f}  corr={seg['old'].corr(seg['full']):.3f}")

    # M0 old-vs-full exposure paths
    exps = {}
    for tag, p, vser in [("old", base_old, vix_prod), ("full", base_full, vix_all)]:
        sc = composite(p, WEIGHTS)
        lvl = levels(sc, dd, vser, corr)
        exps[tag] = exposure(sc, dd, index, vser, corr, level=lvl, caps=CAPS)[0]
    print("\nM0 exposure: mean pre-2020 old/full =", f"{exps['old'].loc['2016':'2019'].mean():.1%}/{exps['full'].loc['2016':'2019'].mean():.1%}",
          " changes/yr pre-2020 old/full =",
          f"{(exps['old'].loc['2016':'2019'].diff().abs()>1e-9).sum()/4:.1f}/{(exps['full'].loc['2016':'2019'].diff().abs()>1e-9).sum()/4:.1f}")
    diff = (exps["full"] - exps["old"]).loc["2016":"2019"]
    print("pre-2020 exposure days differing:", f"{(diff.abs()>1e-9).sum()} / {len(diff)}")
    diff_all = (exps["full"] - exps["old"]).loc["2016":"2025"]
    print("full-sample exposure days differing:", f"{(diff_all.abs()>1e-9).sum()} / {len(diff_all)}")
    chg = diff_all[diff_all.abs() > 1e-9]
    print("differing days by year:", chg.groupby(chg.index.year).size().to_dict())
    print(chg.head(20).to_string())


if __name__ == "__main__":
    main()
