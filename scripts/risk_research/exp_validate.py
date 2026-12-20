#!/usr/bin/env python3
"""Pre-registered validation of the adv_dec candidate.

Candidates (all on the same 3F-union book, same 2015-warmed panel, same cost):
  A = M0                       (production weights, CAPS)
  B = M0 + adv_dec 0.15        (CAPS)
  C = M0 + adv_dec 0.15        (two-stage caps: L4 70%, L5 40%)
  D = M15 = dvr 0.15 + two-stage caps

Sections:
  1. time split (2016-2021 dev / 2022-2025 test; reverse 2016-2020 / 2021-2025)
  2. transaction cost 10 / 20 / 30 bp
  3. calendar-year returns
  4. four crash episodes
  5. drop-one-event (remove each episode window from the full sample)
  6. exposure difference vs M0
  7. parameter neighbourhood (weight, L4 cap, adv_dec window, knots shift)
  8. universe sensitivity (sample-1200 vs eq-only vs all CRSP)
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
    interp, levels,
)

CACHE = ROOT / ".tmp" / "exp_ext_cache.pkl"
CRSP = ROOT / "data" / "processed" / "crsp" / "daily_slim.parquet"
M15_CAPS = {1: 1.0, 2: 1.0, 3: 1.0, 4: 0.70, 5: 0.40, 6: 0.0}
ADV_KNOTS = [(0.30, 0.0), (0.15, 0.15), (0.00, 0.45), (-0.15, 0.75), (-0.30, 1.0)]
SEGS = [
    ("full 2016-2025", "2016-01-01", "2025-12-31"),
    ("dev 2016-2021", "2016-01-01", "2021-12-31"),
    ("test 2022-2025", "2022-01-01", "2025-12-31"),
    ("dev_b 2016-2020", "2016-01-01", "2020-12-31"),
    ("test_b 2021-2025", "2021-01-01", "2025-12-31"),
]
TEST_PASS = [("test 2022-2025", "2022-01-01", "2025-12-31"),
             ("test_b 2021-2025", "2021-01-01", "2025-12-31")]


def wadd(base: dict, extras: dict) -> dict:
    total = sum(extras.values())
    out = {k: v * (1.0 - total) for k, v in base.items()}
    out.update(extras)
    return out


def seg_metrics(ov: pd.Series, a: str, b: str) -> dict:
    s = ov.loc[pd.Timestamp(a):pd.Timestamp(b)]
    return daily_metrics(s)


def cell(m: dict) -> str:
    return f"{m['cagr']*100:5.1f}/{m['mdd']*100:6.1f}/{m['calmar']:.3f}/{m['sharpe']:.3f}"


def main() -> None:
    if CACHE.exists():
        with open(CACHE, "rb") as f:
            c = pickle.load(f)
    else:
        c = e2.prep()
    strategy, parts, index, vix, corr, dd = (
        c["strategy"], c["all_parts"], c["index"], c["vix"], c["corr"], c["drawdown"])

    def run(weights, caps=CAPS, parts_df=None, cost=COST_BPS):
        p = parts if parts_df is None else parts_df
        score = composite(p, weights)
        lvl = levels(score, dd, vix, corr)
        exp = exposure(score, dd, index, vix, corr, level=lvl, caps=caps)[0]
        return apply_overlay(strategy, exp, cost_bps=cost), exp

    cands = {
        "A M0": (dict(WEIGHTS), CAPS),
        "B M0+adv_dec": (wadd(WEIGHTS, {"adv_dec": 0.15}), CAPS),
        "C adv_dec+2段": (wadd(WEIGHTS, {"adv_dec": 0.15}), M15_CAPS),
        "D M15": (wadd(WEIGHTS, {"dvr": 0.15}), M15_CAPS),
    }
    res = {k: run(w, caps) for k, (w, caps) in cands.items()}

    # ---------------------------------------------------------------- 1. split
    print("=== 1. 时间切分（年化% / 最大回撤% / Calmar / Sharpe） ===")
    rows = []
    for name, a, b in SEGS:
        print(f"\n-- {name}")
        for k in cands:
            m = seg_metrics(res[k][0], a, b)
            print(f"  {k:16s} {cell(m)}")
            rows.append(dict(section="split", variant=k, seg=name, cagr=m["cagr"], mdd=m["mdd"],
                             calmar=m["calmar"], sharpe=m["sharpe"]))
        m0 = seg_metrics(res["A M0"][0], a, b)
        for k in list(cands)[1:]:
            m = seg_metrics(res[k][0], a, b)
            print(f"    Δ {k:14s} calmar {m['calmar']-m0['calmar']:+.3f}  "
                  f"mdd {(m['mdd']-m0['mdd'])*100:+.2f}pp  cagr {(m['cagr']-m0['cagr'])*100:+.2f}pp")

    print("\n=== 预注册过关标准（检验段） ===")
    for k in list(cands)[1:]:
        flags = []
        for name, a, b in TEST_PASS:
            m = seg_metrics(res[k][0], a, b)
            m0 = seg_metrics(res["A M0"][0], a, b)
            ok = (m["calmar"] >= m0["calmar"] + 0.05) and (m["mdd"] >= m0["mdd"])
            flags.append(f"{name}: {'通过' if ok else '不通过'} "
                         f"(Δcalmar {m['calmar']-m0['calmar']:+.3f}, Δmdd {(m['mdd']-m0['mdd'])*100:+.2f}pp)")
        print(f"  {k:16s} " + " | ".join(flags))

    # ---------------------------------------------------------------- 2. cost
    print("\n=== 2. 成本敏感性（全样本） ===")
    for cost in (10, 20, 30):
        line = {}
        for k in cands:
            w, caps = cands[k]
            ov, _ = run(w, caps, cost=cost)
            line[k] = daily_metrics(ov)
            rows.append(dict(section=f"cost{cost}", variant=k, seg="full", cagr=line[k]["cagr"],
                             mdd=line[k]["mdd"], calmar=line[k]["calmar"], sharpe=line[k]["sharpe"]))
        print(f"  {cost:2d}bp  " + " | ".join(
            f"{k}: {line[k]['calmar']:.3f} (mdd {line[k]['mdd']*100:.1f}%, cagr {line[k]['cagr']*100:.1f}%)"
            for k in cands))
    print("  20bp 检验段 2022-2025:")
    for k in cands:
        w, caps = cands[k]
        ov, _ = run(w, caps, cost=20)
        m = seg_metrics(ov, "2022-01-01", "2025-12-31")
        print(f"    {k:16s} calmar {m['calmar']:.3f}  mdd {m['mdd']*100:.2f}%  cagr {m['cagr']*100:.2f}%")

    # ---------------------------------------------------------------- 3. yearly
    print("\n=== 3. 逐年收益（%） ===")
    years = list(range(2016, 2026))
    ytab = {}
    for k in cands:
        ov = res[k][0]
        ytab[k] = [float((1.0 + ov[ov.index.year == y]).prod() - 1.0) for y in years]
    print("  " + "variant".ljust(16) + "".join(f"{y:>8d}" for y in years))
    for k in cands:
        print("  " + k.ljust(16) + "".join(f"{v*100:8.1f}" for v in ytab[k]))
    for k in list(cands)[1:]:
        diff = [a - b for a, b in zip(ytab[k], ytab["A M0"])]
        print("  Δ" + k[1:].ljust(15) + "".join(f"{v*100:+8.1f}" for v in diff))
        rows.append(dict(section="yearly", variant=k, seg=",".join(map(str, years)),
                         **{f"y{y}": v for y, v in zip(years, ytab[k])}))

    # ---------------------------------------------------------------- 4. episodes
    print("\n=== 4. 四个大跌窗口的最大回撤 ===")
    for k in cands:
        ev = rx._episode_dd(res[k][0])
        print(f"  {k:16s} " + "  ".join(f"{n.split()[0]} {v*100:5.1f}%" for n, v in ev.items()))

    # ---------------------------------------------------------------- 5. drop one
    print("\n=== 5. 去掉单一事件（全样本去掉该窗口后重算 Calmar） ===")
    episodes = rx.EPISODES
    for k in cands:
        ov = res[k][0]
        cells = []
        for name, a, b in episodes:
            kept = ov.loc[~((ov.index >= pd.Timestamp(a)) & (ov.index <= pd.Timestamp(b)))]
            m = daily_metrics(kept)
            cells.append(f"去{name.split()[0]}: {m['calmar']:.3f}")
        mfull = daily_metrics(ov)
        print(f"  {k:16s} full {mfull['calmar']:.3f} | " + "  ".join(cells))
        rows.append(dict(section="drop_one", variant=k,
                         **{f"no_{name.split()[0]}": daily_metrics(
                             ov.loc[~((ov.index >= pd.Timestamp(a)) & (ov.index <= pd.Timestamp(b)))])["calmar"]
                            for name, a, b in episodes}))

    # ---------------------------------------------------------------- 6. exposure
    print("\n=== 6. 相对 M0 的仓位差异 ===")
    exp0 = res["A M0"][1]
    for k in list(cands)[1:]:
        e = res[k][1]
        diff = e.ne(e.shift())
        diff.iloc[0] = False
        same = (e - exp0).abs() < 1e-9
        ndiff = int((~same).sum())
        print(f"  {k:16s} 平均仓位 {e.mean()*100:.1f}% (M0 {exp0.mean()*100:.1f}%)  "
              f"与M0仓位不同的天数 {ndiff}/{len(e)} = {ndiff/len(e)*100:.1f}%  "
              f"调仓次数 {int(diff.sum())} (M0 {int(exp0.ne(exp0.shift()).iloc[1:].sum())})  "
              f"最大差 {float((e-exp0).abs().max())*100:.0f}pp")
        yr = [f"{y}:{(~same[e.index.year==y]).mean()*100:.0f}%" for y in years]
        print("    差异天数占比 " + " ".join(yr))

    # ---------------------------------------------------------------- 7. grid
    print("\n=== 7a. adv_dec 权重网格（B: CAPS / C: 两段） ===")
    for wv in (0.10, 0.12, 0.15, 0.18, 0.20, 0.25):
        cells = []
        for caps_name, caps in (("B", CAPS), ("C", M15_CAPS)):
            ov, _ = run(wadd(WEIGHTS, {"adv_dec": wv}), caps)
            mf = daily_metrics(ov)
            mt = seg_metrics(ov, "2022-01-01", "2025-12-31")
            cells.append(f"{caps_name} full {mf['calmar']:.3f}/{mf['mdd']*100:.1f}% test {mt['calmar']:.3f}/{mt['mdd']*100:.1f}%")
        print(f"  w={wv:.2f}  " + " | ".join(cells))
        rows.append(dict(section="grid_w", variant="B", seg=f"w{wv:.2f}", calmar=mf["calmar"]))

    print("\n=== 7b. C: adv_dec 权重 × L4 仓位（L5=40%） ===")
    print("  L4 \\ w   " + "".join(f"{wv:>10.2f}" for wv in (0.10, 0.15, 0.20)))
    for l4 in (0.60, 0.70, 0.80):
        caps = {1: 1.0, 2: 1.0, 3: 1.0, 4: l4, 5: 0.40, 6: 0.0}
        cells = []
        for wv in (0.10, 0.15, 0.20):
            ov, _ = run(wadd(WEIGHTS, {"adv_dec": wv}), caps)
            mf = daily_metrics(ov)
            mt = seg_metrics(ov, "2022-01-01", "2025-12-31")
            cells.append(f"full {mf['calmar']:.3f} test {mt['calmar']:.3f}")
        print(f"  {l4:.0%}      " + " | ".join(f"{x:>19s}" for x in cells))

    # ------------------------------------------------------- 8. raw adv_dec variants
    print("\n=== 8. adv_dec 原始口径：窗口 / 家数池 / 阈值平移 ===")
    print("  loading CRSP ...", flush=True)
    t = pq.read_table(CRSP, columns=["permno", "date", "ret", "sec_type"]).to_pandas()
    counts = t["permno"].value_counts()
    keep = set(int(p) for p in counts.head(rx.SAMPLE).index)
    t["date"] = pd.to_datetime(t["date"])
    t["ret"] = pd.to_numeric(t["ret"], errors="coerce")
    t = t.dropna(subset=["ret"])
    t = t[t["date"] >= pd.Timestamp(rx.WARMUP)]
    t = t.drop_duplicates(["permno", "date"], keep="first")
    is_sample = t["permno"].isin(keep).to_numpy()
    sec = t["sec_type"].fillna("N/A").to_numpy()
    ret = t["ret"].to_numpy()
    dates = t["date"].to_numpy()
    del t
    universes = {
        "sample1200(原)": is_sample,
        "sample1200仅股票": is_sample & (sec == "EQTY"),
        "全部EQTY": sec == "EQTY",
        "全部EQTY+FUND": np.isin(sec, ["EQTY", "FUND"]),
    }

    def ad_part(raw: pd.Series, knots=ADV_KNOTS) -> pd.Series:
        mapped = raw.map(lambda a: interp(a, knots))
        return mapped.reindex(strategy.index).ffill()

    def eval_adv(part: pd.Series, label: str):
        p = parts.assign(adv_dec=part)
        out = []
        for caps_name, caps in (("B", CAPS), ("C", M15_CAPS)):
            ov, _ = run(wadd(WEIGHTS, {"adv_dec": 0.15}), caps, parts_df=p)
            mf = daily_metrics(ov)
            mt = seg_metrics(ov, "2022-01-01", "2025-12-31")
            out.append(f"{caps_name} full {mf['cagr']*100:.2f}%/{mf['mdd']*100:.2f}%/{mf['calmar']:.3f} "
                       f"test {mt['cagr']*100:.2f}%/{mt['mdd']*100:.2f}%/{mt['calmar']:.3f}")
        print(f"  {label:28s} na={part.isna().sum():4d} | " + " | ".join(out))

    raw_main = None
    for name, mask in universes.items():
        sub = pd.DataFrame({
            "date": dates[mask],
            "up": (ret[mask] > 0).astype("int8"),
            "dn": (ret[mask] < 0).astype("int8"),
        }).groupby("date")[["up", "dn"]].sum()
        ratio = (sub["up"] - sub["dn"]) / (sub["up"] + sub["dn"]).replace(0, np.nan)
        if name == "sample1200(原)":
            sizes = (sub["up"] + sub["dn"]).reindex(strategy.index)
            print(f"    家数池规模 中位 up+dn = {float(sizes.median()):.0f}, "
                  f"最新 {int(sizes.iloc[-1])}")
            print(f"    与缓存 adv_dec 分量的最大绝对差 = "
                  f"{float((ad_part(ratio.rolling(5, min_periods=3).mean()) - parts['adv_dec']).abs().max()):.6f}")
            raw_main = ratio
        eval_adv(ad_part(ratio.rolling(5, min_periods=3).mean()), f"{name} w5")

    # window grid on the main pool
    for win, mp in ((3, 2), (10, 5), (20, 10)):
        eval_adv(ad_part(raw_main.rolling(win, min_periods=mp).mean()), f"sample1200 窗口{win}日")

    # shifted knots
    up_knots = [(x + 0.05, y) for x, y in ADV_KNOTS]
    dn_knots = [(round(x - 0.05, 2), y) for x, y in ADV_KNOTS]
    eval_adv(ad_part(raw_main.rolling(5, min_periods=3).mean(), up_knots), "sample1200 阈值+0.05")
    eval_adv(ad_part(raw_main.rolling(5, min_periods=3).mean(), dn_knots), "sample1200 阈值-0.05")

    out_dir = ROOT / "reports" / "risk_overlay" / "indicator_research"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "exp_validate_results.csv", index=False,
                              encoding="utf-8-sig")
    print(f"\nwritten: {out_dir / 'exp_validate_results.csv'}")


if __name__ == "__main__":
    main()
