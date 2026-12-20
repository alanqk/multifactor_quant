#!/usr/bin/env python3
"""Sub-period + weight-grid checks for the new indicators (see exp_ext.py)."""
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

import exp_ext as ex  # noqa: E402
import run_risk_experiments as rx  # noqa: E402
from mf.risk.overlay import (  # noqa: E402
    CAPS, COST_BPS, WEIGHTS, apply_overlay, composite, daily_metrics, exposure,
    levels, market_drawdown,
)
from run_risk_overlay import rebuild_book  # noqa: E402

CACHE = ROOT / ".tmp" / "exp_ext_cache.pkl"
M15_CAPS = {1: 1.0, 2: 1.0, 3: 1.0, 4: 0.70, 5: 0.40, 6: 0.0}


def prep():
    if CACHE.exists():
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    strategy = rebuild_book(ex.HOLD, ex.CRSP, rx.START, rx.END)
    panel = rx.build_panel(ex.CRSP)
    parts = rx.parts_from(panel).reindex(strategy.index).ffill()
    exfeat = ex.extra_features(panel, panel["index"].index)
    xparts = ex.extra_parts(panel, exfeat).reindex(strategy.index).ffill()
    all_parts = parts.join(xparts)
    index = panel["index"].reindex(strategy.index).ffill()
    vix = panel["vix"].reindex(strategy.index).ffill(limit=5)
    corr = panel["corr_sector"].reindex(strategy.index).ffill()
    obj = dict(strategy=strategy, all_parts=all_parts, index=index, vix=vix, corr=corr,
               drawdown=market_drawdown(index))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(obj, f)
    return obj


def wadd(base: dict, extras: dict) -> dict:
    total = sum(extras.values())
    out = {k: v * (1.0 - total) for k, v in base.items()}
    out.update(extras)
    return out


def main() -> None:
    c = prep()
    strategy, parts, index, vix, corr, dd = (c["strategy"], c["all_parts"], c["index"], c["vix"],
                                             c["corr"], c["drawdown"])

    def ov_of(weights, caps=CAPS):
        score = composite(parts, weights)
        lvl = levels(score, dd, vix, corr)
        exp = exposure(score, dd, index, vix, corr, level=lvl, caps=caps)[0]
        return apply_overlay(strategy, exp, cost_bps=COST_BPS), exp

    specs = {
        "M0": (dict(WEIGHTS), CAPS),
        "M15(dvr+2stage)": (wadd(WEIGHTS, {"dvr": 0.15}), M15_CAPS),
        "M0+vix_ts": (wadd(WEIGHTS, {"vix_ts": 0.15}), CAPS),
        "M0+adv_dec": (wadd(WEIGHTS, {"adv_dec": 0.15}), CAPS),
        "M0+copper_gold": (wadd(WEIGHTS, {"copper_gold": 0.15}), CAPS),
        "M0+small_large": (wadd(WEIGHTS, {"small_large": 0.15}), CAPS),
        "M9(dvr)+vix_ts": (wadd(WEIGHTS, {"dvr": 0.15, "vix_ts": 0.15}), CAPS),
        "M9(dvr)+copper_gold": (wadd(WEIGHTS, {"dvr": 0.15, "copper_gold": 0.15}), CAPS),
        "M15+vix_ts": (wadd(WEIGHTS, {"dvr": 0.15, "vix_ts": 0.15}), M15_CAPS),
        "M15+adv_dec": (wadd(WEIGHTS, {"dvr": 0.15, "adv_dec": 0.15}), M15_CAPS),
        "M15+small_large": (wadd(WEIGHTS, {"dvr": 0.15, "small_large": 0.15}), M15_CAPS),
        "M15+copper_gold": (wadd(WEIGHTS, {"dvr": 0.15, "copper_gold": 0.15}), M15_CAPS),
    }
    segs = [("2016-2018", "2016-01-01", "2018-12-31"), ("2019-2021", "2019-01-01", "2021-12-31"),
            ("2022-2025", "2022-01-01", "2025-12-31")]

    print("=== 分段表现 cagr / mdd ===")
    hdr = " | ".join(f"{n}" for n, _, _ in segs)
    print(f"{'variant':22s} | {hdr} | full calmar/sharpe")
    for name, (w, caps) in specs.items():
        ov, exp = ov_of(w, caps)
        cells = []
        for _, a, b in segs:
            seg = ov.loc[pd.Timestamp(a):pd.Timestamp(b)]
            m = daily_metrics(seg)
            cells.append(f"{m['cagr']*100:5.1f}/{m['mdd']*100:5.1f}")
        mf = daily_metrics(ov)
        print(f"{name:22s} | " + " | ".join(f"{c:>12s}" for c in cells) +
              f" | {mf['calmar']:.3f}/{mf['sharpe']:.3f}")

    print("\n=== adv_dec 权重网格（在 M0 上） ===")
    for wgt in [0.10, 0.15, 0.20, 0.25]:
        ov, _ = ov_of(wadd(WEIGHTS, {"adv_dec": wgt}), CAPS)
        m = daily_metrics(ov)
        print(f"w={wgt:.2f}  cagr {m['cagr']:.2%}  mdd {m['mdd']:.2%}  calmar {m['calmar']:.3f}  sharpe {m['sharpe']:.3f}")

    print("\n=== vix_ts 权重 × L4 档（dvr=0.15，两段减仓） ===")
    for wv in [0.10, 0.15, 0.20]:
        line = []
        for l4 in [0.60, 0.70, 0.80]:
            caps = {1: 1.0, 2: 1.0, 3: 1.0, 4: l4, 5: 0.40, 6: 0.0}
            ov, _ = ov_of(wadd(WEIGHTS, {"dvr": 0.15, "vix_ts": wv}), caps)
            m = daily_metrics(ov)
            line.append(f"L4={l4:.0%}: calmar {m['calmar']:.3f} / mdd {m['mdd']:.2%} / cagr {m['cagr']:.2%}")
        print(f"vix_ts={wv:.2f}  " + " | ".join(line))

    print("\n=== adv_dec + 两段减仓（在 M0 上） ===")
    for wa in [0.10, 0.15, 0.20]:
        ov, _ = ov_of(wadd(WEIGHTS, {"adv_dec": wa}), M15_CAPS)
        m = daily_metrics(ov)
        print(f"adv_dec={wa:.2f}  cagr {m['cagr']:.2%}  mdd {m['mdd']:.2%}  calmar {m['calmar']:.3f}  sharpe {m['sharpe']:.3f}")


if __name__ == "__main__":
    main()
