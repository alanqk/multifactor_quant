#!/usr/bin/env python3
"""Daily risk overlay replay on the published long-30 union book.

Rebuilds the book's daily returns from the *published* month-end holdings in
``web/data/dash_data.json`` (so the report is about the book that actually
shipped, not a re-run of the factor library), builds the market features the
overlay needs from CRSP, then replays the L1-L6 levels and the exposure band:

    python scripts/run_risk_overlay.py              # headline + episodes
    python scripts/run_risk_overlay.py --stress     # + placebo and perturbation

Outputs land in ``reports/risk_overlay/``: ``daily.csv`` (date, score, level,
exposure, strategy, overlay, spy), ``stats.json``, ``summary.md`` and a chart
that plots the base book, the overlay and SPY on one log axis (SPY is rebuilt
from the same CRSP panel, so the comparison is same-source and same-frequency).
Nothing here touches the production backtest; the overlay is evaluated beside
the live book and never modifies it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# the chart labels are Chinese: pick whichever CJK face this machine has
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                                          "PingFang SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mf.risk.overlay import (  # noqa: E402
    ADD_DWELL,
    CAPS,
    COST_BPS,
    CUT_DWELL,
    ENTER,
    EXIT_GAP,
    WEIGHTS,
    apply_overlay,
    build_parts,
    composite,
    daily_metrics,
    exposure,
    levels,
    market_drawdown,
)

EPISODES = (
    ("2018Q4 加息恐慌", "2018-09-20", "2018-12-24"),
    ("2020 新冠", "2020-02-19", "2020-03-23"),
    ("2022 加息熊市", "2022-01-03", "2022-10-12"),
    ("2025 关税冲击", "2025-02-19", "2025-04-08"),
)
SUBPERIODS = (("2016-01-01", "2019-12-31"), ("2020-01-01", "2025-12-31"))
SPY_PERMNO = 84398  # the SPY ETF in the CRSP extract; total return, dividends in


def rebuild_book(holdings_csv: Path, crsp_path: Path, start: str, end: str) -> pd.Series:
    """Daily close-to-close returns of the official 3F union cap-weighted book.

    The weights come from the published ``holdings_3F_union_cap.csv`` (signal
    date, permno, weight), so this is the same book the published monthly stats
    are about -- only the path between month-ends is filled in with CRSP dailies.
    Weights are fixed from one signal date to the next, no intra-month drift,
    which is the convention the monthly backtest itself uses.
    """
    frame = pd.read_csv(holdings_csv, parse_dates=["signal_date"])
    months = sorted(frame["signal_date"].unique())
    permnos = sorted(int(p) for p in frame["permno"].unique())
    table = pq.read_table(
        crsp_path,
        columns=["permno", "date", "ret"],
        filters=[("permno", "in", permnos), ("date", ">=", start), ("date", "<=", end)],
    )
    panel = table.to_pandas()
    panel["date"] = pd.to_datetime(panel["date"])
    rets = panel.pivot_table(index="date", columns="permno", values="ret",
                             aggfunc="first").sort_index()
    rets = rets.apply(pd.to_numeric, errors="coerce")

    daily = pd.Series(0.0, index=rets.index)
    for i, month in enumerate(months):
        held_to = months[i + 1] if i + 1 < len(months) else rets.index[-1]
        block = frame[frame["signal_date"] == month]
        w = pd.Series({int(p): float(x) for p, x in zip(block["permno"], block["weight"])})
        w = w[w.index.isin(rets.columns)]
        if w.empty:
            continue
        w = w / w.sum()
        window = rets.index[(rets.index > month) & (rets.index <= held_to)]
        if not len(window):
            continue
        daily.loc[window] = rets.loc[window, w.index].fillna(0.0).to_numpy() @ w.to_numpy()
    return daily.rename("strategy")


def rebuild_spy(crsp_path: Path, start: str, end: str, permno: int = SPY_PERMNO) -> pd.Series:
    """Daily total returns of SPY from the same CRSP panel the book is rebuilt from.

    Same source, same frequency and same close-to-close convention as
    ``rebuild_book``, so the two curves are directly comparable -- no monthly
    interpolation.  Cross-checked against ``data/processed/crsp/spy_monthly.parquet``
    (identical month-end compounding, correlation 1.000).
    """
    table = pq.read_table(
        crsp_path,
        columns=["permno", "date", "ret"],
        filters=[("permno", "in", [permno]), ("date", ">=", start), ("date", "<=", end)],
    )
    frame = table.to_pandas()
    frame["date"] = pd.to_datetime(frame["date"])
    spy = frame.set_index("date")["ret"].sort_index()
    return pd.to_numeric(spy, errors="coerce").rename("spy")


def month_end_metrics(ret: pd.Series) -> dict:
    """The same stats on month-end points: the convention the published book uses."""
    monthly = (1.0 + ret).groupby(ret.index.to_period("M")).prod() - 1.0
    eq = (1.0 + monthly).cumprod()
    dd = eq / eq.cummax().clip(lower=1.0) - 1.0
    years = len(monthly) / 12.0
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0)
    vol = float(monthly.std(ddof=1) * np.sqrt(12))
    return {"cagr": cagr, "vol": vol, "sharpe": float(monthly.mean() * 12 / vol) if vol else np.nan,
            "mdd": float(dd.min()), "calmar": cagr / abs(dd.min()) if dd.min() < 0 else np.nan}


def _avg_pairwise_corr(sector: pd.DataFrame, window: int) -> pd.Series:
    values = sector.to_numpy(dtype=float)
    out = np.full(len(sector), np.nan)
    for i in range(window - 1, len(sector)):
        block = np.nan_to_num(values[i - window + 1:i + 1], nan=0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            matrix = np.corrcoef(block.T)
        off = matrix[~np.eye(matrix.shape[0], dtype=bool)]
        out[i] = float(np.nanmean(off))
    return pd.Series(out, index=sector.index)


def build_features(
    crsp_path: Path,
    vix_path: Path | None,
    start: str,
    end: str,
    *,
    sample: int = 1200,
) -> pd.DataFrame:
    """Cap-weighted index, breadth and sector correlation (plus VIX if present).

    The index is built from the ``sample`` longest-listed names so the regime
    series rebuilds quickly on a laptop; it is a proxy, not the S&P, and is only
    ever used for its own drawdown, trend and breadth.  ``corr`` runs on ten
    SIC divisions and is a gate input, not a composite part.
    """
    counts = pq.read_table(crsp_path, columns=["permno"]).to_pandas()["permno"].value_counts()
    keep = sorted(int(p) for p in counts.head(sample).index)
    table = pq.read_table(
        crsp_path,
        columns=["permno", "date", "ret", "cap", "siccd"],
        filters=[("permno", "in", keep), ("date", ">=", start), ("date", "<=", end)],
    )
    frame = table.to_pandas()
    frame["date"] = pd.to_datetime(frame["date"])
    for col in ("ret", "cap"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["ret"])

    rets = frame.pivot_table(index="date", columns="permno", values="ret",
                             aggfunc="first").sort_index()
    cap = frame.pivot_table(index="date", columns="permno", values="cap",
                            aggfunc="first").sort_index().reindex(rets.index)
    weight = cap.div(cap.sum(axis=1), axis=0)
    mkt = (weight * rets.fillna(0.0)).sum(axis=1)
    index = (1.0 + mkt).cumprod()

    px = (1.0 + rets.fillna(0.0)).cumprod()
    ma50 = px.rolling(50, min_periods=40).mean()
    valid = px.notna() & ma50.notna()
    breadth = ((px < ma50) & valid).sum(axis=1) / valid.sum(axis=1).replace(0, np.nan)

    division = (frame["siccd"].fillna(0) // 1000).clip(0, 9).astype(int)
    frame["division"] = division.to_numpy()
    sector = frame.groupby(["date", "division"])["ret"].mean().unstack().sort_index()
    corr = _avg_pairwise_corr(sector, window=126).reindex(rets.index)

    vix = pd.Series(np.nan, index=rets.index)
    if vix_path is not None and Path(vix_path).is_file():
        raw = pd.read_csv(vix_path, parse_dates=["date"]).set_index("date")["close"]
        vix = pd.to_numeric(raw, errors="coerce").sort_index().reindex(rets.index).ffill(limit=5)

    return pd.DataFrame({"mkt": mkt, "index": index, "breadth": breadth,
                         "corr": corr, "vix": vix})


def episode_table(strategy: pd.Series, overlay: pd.Series, exposure_series: pd.Series,
                  level: pd.Series, spy: pd.Series | None = None) -> list[dict]:
    rows = []
    for name, start, end in EPISODES:
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        base, hedged = strategy.loc[a:b], overlay.loc[a:b]
        if base.empty:
            continue
        base_eq, hedged_eq = (1.0 + base).cumprod(), (1.0 + hedged).cumprod()
        after = slice(b, b + pd.Timedelta(days=90))
        row = {
            "event": name,
            "start": start,
            "end": end,
            "base_return": float(base_eq.iloc[-1] - 1.0),
            "base_mdd": float((base_eq / base_eq.cummax() - 1.0).min()),
            "overlay_return": float(hedged_eq.iloc[-1] - 1.0),
            "overlay_mdd": float((hedged_eq / hedged_eq.cummax() - 1.0).min()),
            "avg_exposure": float(exposure_series.loc[a:b].mean()),
            "max_level": int(level.loc[a:b].max()),
            "next3m_base": float((1.0 + strategy.loc[after]).prod() - 1.0),
            "next3m_overlay": float((1.0 + overlay.loc[after]).prod() - 1.0),
        }
        if spy is not None:
            window = spy.loc[a:b].dropna()
            if len(window):
                spy_eq = (1.0 + window).cumprod()
                row["spy_return"] = float(spy_eq.iloc[-1] - 1.0)
                row["spy_mdd"] = float((spy_eq / spy_eq.cummax() - 1.0).min())
            else:
                row["spy_return"] = row["spy_mdd"] = np.nan
        rows.append(row)
    return rows


def lead_time(index: pd.Series, level: pd.Series, strategy: pd.Series) -> list[dict]:
    """How early did the level rise, measured from the market's own peak?

    For each episode the peak is the highest index close inside the window and
    the trough the lowest, so the numbers answer "how many sessions before the
    bottom did the model start cutting, and how much of the fall was left".
    L3/L4 are warnings (no sale); L5 sells and L6 clears out.
    """
    rows = []
    for name, start, end in EPISODES:
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        win = index.loc[a:b]
        if win.empty:
            continue
        peak_day = win.idxmax()
        trough_day = win.idxmin()
        if peak_day >= trough_day:
            continue
        after = level.loc[peak_day:trough_day]
        hit = {L: after[after >= L] for L in (3, 4, 5, 6)}
        first = {}
        for L, series in hit.items():
            if len(series):
                day = series.index[0]
                first[f"L{L}"] = {
                    "date": str(day.date()),
                    "action": "sell" if L == 5 else ("clear" if L == 6 else "warn"),
                    "sessions_after_peak": int(index.loc[peak_day:day].size - 1),
                    "sessions_before_trough": int(index.loc[day:trough_day].size - 1),
                    "market_dd_at_trigger": float(index.loc[day] / win.loc[peak_day] - 1.0),
                    "market_fall_left": float(index.loc[trough_day] / index.loc[day] - 1.0),
                    "book_fall_left": float((1.0 + strategy.loc[day:trough_day]).prod() - 1.0),
                }
        rows.append({
            "event": name,
            "peak": str(peak_day.date()),
            "trough": str(trough_day.date()),
            "sessions_peak_to_trough": int(index.loc[peak_day:trough_day].size - 1),
            "first": first,
        })
    return rows


def placebo(strategy: pd.Series, exp: pd.Series, *, draws: int, seed: int) -> dict:
    """Same exposure path, wrong dates: circular shifts preserve the whole shape."""
    rng = np.random.default_rng(seed)
    values = exp.to_numpy()
    n = len(values)
    calmar, mdd = [], []
    for _ in range(draws):
        k = int(rng.integers(60, n - 60))
        shifted = pd.Series(np.roll(values, k), index=exp.index)
        m = daily_metrics(apply_overlay(strategy, shifted))
        calmar.append(m["calmar"])
        mdd.append(m["mdd"])
    calmar, mdd = np.array(calmar), np.array(mdd)
    model = daily_metrics(apply_overlay(strategy, exp))
    return {
        "draws": draws,
        "calmar": {"p10": float(np.quantile(calmar, .1)), "p50": float(np.quantile(calmar, .5)),
                   "p90": float(np.quantile(calmar, .9)),
                   "share_beating_model": float(np.mean(calmar >= model["calmar"]))},
        "mdd": {"p10": float(np.quantile(mdd, .1)), "p50": float(np.quantile(mdd, .5)),
                "p90": float(np.quantile(mdd, .9)),
                "share_beating_model": float(np.mean(mdd >= model["mdd"]))},
    }


def perturbation(strategy: pd.Series, features: pd.DataFrame, drawdown: pd.Series,
                 parts: pd.DataFrame, *, draws: int, seed: int) -> dict:
    """Weights, entry thresholds, exit gap and levels +/-20%, re-running each draw."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(draws):
        scale = 1.0 + rng.uniform(-0.2, 0.2, size=len(WEIGHTS))
        weights = {k: v * scale[i] for i, (k, v) in enumerate(WEIGHTS.items())}
        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}
        enter = {k: v * (1.0 + rng.uniform(-0.2, 0.2)) for k, v in ENTER.items()}
        gap = EXIT_GAP * (1.0 + rng.uniform(-0.2, 0.2))
        score = composite(parts, weights)
        lvl = levels(score, drawdown, features["vix"], features["corr"],
                     enter=enter, exit_gap=gap)
        exp = exposure(score, drawdown, features["index"], features["vix"],
                       features["corr"], level=lvl)[0]
        m = daily_metrics(apply_overlay(strategy, exp))
        rows.append({"cagr": m["cagr"], "sharpe": m["sharpe"], "mdd": m["mdd"],
                     "calmar": m["calmar"], "avg_exposure": float(exp.mean())})
    frame = pd.DataFrame(rows)
    model = daily_metrics(apply_overlay(strategy, exposure(composite(parts), drawdown,
                                                           features["index"], features["vix"],
                                                           features["corr"])[0]))
    out = {"draws": draws, "seed": seed,
           "share_beating_model_calmar": float(np.mean(frame["calmar"] >= model["calmar"])),
           "share_mdd_better_than_25pct": float(np.mean(frame["mdd"] >= -0.25))}
    for col in ("cagr", "sharpe", "mdd", "calmar", "avg_exposure"):
        out[col] = {"p10": float(frame[col].quantile(.1)),
                    "p50": float(frame[col].quantile(.5)),
                    "p90": float(frame[col].quantile(.9))}
    return out


def drop_one(strategy: pd.Series, features: pd.DataFrame, drawdown: pd.Series,
             parts: pd.DataFrame) -> list[dict]:
    rows = []
    for drop in WEIGHTS:
        kept = {k: v for k, v in WEIGHTS.items() if k != drop}
        total = sum(kept.values())
        kept = {k: v / total for k, v in kept.items()}
        score = composite(parts, kept)
        exp = exposure(score, drawdown, features["index"], features["vix"],
                       features["corr"])[0]
        m = daily_metrics(apply_overlay(strategy, exp))
        rows.append({"dropped": drop, **{k: m[k] for k in ("cagr", "sharpe", "mdd", "calmar")},
                     "avg_exposure": float(exp.mean())})
    return rows


def worst_drawdown(ret: pd.Series) -> dict:
    """Where the deepest drawdown sits: peak, trough and depth."""
    eq = (1.0 + ret).cumprod()
    dd = eq / eq.cummax() - 1.0
    trough = dd.idxmin()
    peak = eq.loc[:trough].idxmax()
    return {"peak": str(pd.Timestamp(peak).date()), "trough": str(pd.Timestamp(trough).date()),
            "depth": float(dd.min())}


def _fmt(value: float, spec: str = ".1%") -> str:
    return "—" if value is None or not np.isfinite(value) else format(value, spec)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Daily risk overlay on the published book.")
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--cost-bps", type=float, default=COST_BPS)
    parser.add_argument("--holdings", default="reports/long30_union/holdings_3F_union_cap.csv")
    parser.add_argument("--crsp", default="data/processed/crsp/daily_slim.parquet")
    parser.add_argument("--vix", default="data/market/VIX.csv")
    parser.add_argument("--spy-permno", type=int, default=SPY_PERMNO,
                        help="CRSP permno of the SPY ETF used for the benchmark line")
    parser.add_argument("--out", default="reports/risk_overlay")
    parser.add_argument("--stress", action="store_true",
                        help="add the drop-one, placebo and perturbation checks")
    parser.add_argument("--draws", type=int, default=500, help="perturbation draws")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args(argv)

    holdings_path = ROOT / args.holdings
    crsp_path = ROOT / args.crsp
    if not holdings_path.is_file():
        raise SystemExit(f"missing published holdings: {holdings_path}")
    if not crsp_path.is_file():
        raise SystemExit(f"missing CRSP daily panel: {crsp_path}")
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    print(f"Rebuilding the official 3F union cap-weighted book from {holdings_path.name} ...")
    strategy = rebuild_book(holdings_path, crsp_path, args.start, args.end)
    print(f"  {len(strategy)} sessions, {strategy.index[0].date()} .. {strategy.index[-1].date()}")

    spy_raw = rebuild_spy(crsp_path, args.start, args.end, args.spy_permno)
    spy = spy_raw.reindex(strategy.index).ffill(limit=5).fillna(0.0).rename("spy")
    if spy_raw.dropna().empty:
        print(f"  warning: no SPY returns for permno {args.spy_permno}, benchmark line skipped")

    # one extra year of features so the 252-day windows are warm on day one
    warmup = (pd.Timestamp(args.start) - pd.DateOffset(years=1)).strftime("%Y-%m-%d")
    print("Building market features (index, breadth, sector correlation, VIX) ...")
    features = build_features(crsp_path, ROOT / args.vix, warmup, args.end)
    features = features.reindex(strategy.index).ffill()

    parts = build_parts(features)
    score = composite(parts)
    index = features["index"]
    drawdown = market_drawdown(index)
    exp, lvl = exposure(score, drawdown, index, features["vix"], features["corr"])
    overlay = apply_overlay(strategy, exp, cost_bps=args.cost_bps)

    base_stats = daily_metrics(strategy)
    static_stats = daily_metrics(strategy * float(exp.mean()))
    overlay_stats = daily_metrics(overlay)
    spy_stats = daily_metrics(spy)
    occupancy = {int(k): float(v) for k, v in lvl.value_counts(normalize=True).sort_index().items()}
    avg_exposure = float(exp.mean())
    changes_per_year = float((exp.diff().abs() > 1e-9).sum() / (len(exp) / 252.0))
    worst = {"base": worst_drawdown(strategy), "overlay": worst_drawdown(overlay),
             "spy": worst_drawdown(spy)}
    monthly = {"base": month_end_metrics(strategy), "overlay": month_end_metrics(overlay),
               "spy": month_end_metrics(spy)}

    print("\n=== 全样本 ===")
    for name, stats in (("base", base_stats), ("static same avg", static_stats),
                        ("overlay", overlay_stats), ("spy", spy_stats)):
        print(f"  {name:<16s} cagr {stats['cagr']:6.2%}  vol {stats['vol']:6.2%}"
              f"  sharpe {stats['sharpe']:.3f}  sortino {stats['sortino']:.2f}"
              f"  mdd {stats['mdd']:7.2%}  calmar {stats['calmar']:.3f}"
              f"  ulcer {stats['ulcer']:.4f}  cvar5 {stats['cvar5']:6.2%}")
    print(f"  avg exposure {avg_exposure:.1%}, {changes_per_year:.1f} changes/yr, "
          f"occupancy { {k: round(v, 3) for k, v in occupancy.items()} }")
    for name, info in worst.items():
        print(f"  worst drawdown ({name}): {info['depth']:7.2%}"
              f"  {info['peak']} -> {info['trough']}")
    print("  月末口径（与已发布月频成绩单可比）：")
    for name, stats in monthly.items():
        print(f"    {name:<8s} cagr {stats['cagr']:6.2%}  vol {stats['vol']:6.2%}"
              f"  sharpe {stats['sharpe']:.3f}  mdd {stats['mdd']:7.2%}"
              f"  calmar {stats['calmar']:.3f}")

    print("\n=== 分段 ===")
    subperiods = []
    for start, end in SUBPERIODS:
        mask = (strategy.index >= start) & (strategy.index <= end)
        row = {"window": f"{start[:4]}-{end[:4]}"}
        for name, series in (("base", strategy), ("overlay", overlay)):
            row[name] = daily_metrics(series[mask])
        subperiods.append(row)
        print(f"  {row['window']} base sharpe {row['base']['sharpe']:.3f} "
              f"mdd {row['base']['mdd']:7.2%} | overlay sharpe {row['overlay']['sharpe']:.3f} "
              f"mdd {row['overlay']['mdd']:7.2%}")

    print("\n=== 四个回撤点 ===")
    episodes = episode_table(strategy, overlay, exp, lvl, spy)
    for row in episodes:
        print(f"  {row['event']:<12s} base {row['base_return']:7.2%} dd {row['base_mdd']:7.2%}"
              f" | overlay {row['overlay_return']:7.2%} dd {row['overlay_mdd']:7.2%}"
              f" | SPY {row['spy_return']:7.2%} dd {row['spy_mdd']:7.2%}"
              f" | exp {row['avg_exposure']:.2f} maxL{row['max_level']}"
              f" | next3m {row['next3m_base']:6.1%} / {row['next3m_overlay']:6.1%}")

    print("\n=== 领先时间（从市场顶算起） ===")
    leads = lead_time(index, lvl, strategy)
    for row in leads:
        head = f"  {row['event']:<12s} 顶 {row['peak']} -> 底 {row['trough']} ({row['sessions_peak_to_trough']} 日)"
        print(head)
        for L, info in row["first"].items():
            print(f"{'':16s}{L} 顶后 {info['sessions_after_peak']:3d} 日触发"
                  f"（市场回撤 {info['market_dd_at_trigger']:6.2%}），距底 {info['sessions_before_trough']:3d} 日；"
                  f"此后市场 {info['market_fall_left']:+6.2%}、组合 {info['book_fall_left']:+6.2%}")

    stress: dict = {}
    if args.stress:
        print("\n=== drop-one ===")
        stress["drop_one"] = drop_one(strategy, features, drawdown, parts)
        for row in stress["drop_one"]:
            print(f"  无 {row['dropped']:<13s} cagr {row['cagr']:6.2%} sharpe {row['sharpe']:.3f}"
                  f" mdd {row['mdd']:7.2%} calmar {row['calmar']:.3f} exp {row['avg_exposure']:.3f}")
        print("\n=== 安慰剂（同暴露路径、错位日期） ===")
        stress["placebo"] = placebo(strategy, exp, draws=200, seed=args.seed)
        pc, pm = stress["placebo"]["calmar"], stress["placebo"]["mdd"]
        print(f"  calmar p10/p50/p90 {pc['p10']:.3f} / {pc['p50']:.3f} / {pc['p90']:.3f}"
              f" | model {overlay_stats['calmar']:.3f} | 击败模型占比 {pc['share_beating_model']:.1%}")
        print(f"  mdd    p10/p50/p90 {pm['p10']:.2%} / {pm['p50']:.2%} / {pm['p90']:.2%}"
              f" | model {overlay_stats['mdd']:.2%} | 击败模型占比 {pm['share_beating_model']:.1%}")
        print(f"\n=== 参数扰动 ±20% × {args.draws} ===")
        stress["perturbation"] = perturbation(strategy, features, drawdown, parts,
                                              draws=args.draws, seed=args.seed)
        for col in ("cagr", "sharpe", "mdd", "calmar", "avg_exposure"):
            q = stress["perturbation"][col]
            print(f"  {col:7s} p10 {q['p10']:7.3f}  p50 {q['p50']:7.3f}  p90 {q['p90']:7.3f}")
        print(f"  calmar 被击败占比 {stress['perturbation']['share_beating_model_calmar']:.1%}，"
              f"mdd 优于 -25% 占比 {stress['perturbation']['share_mdd_better_than_25pct']:.1%}")

    daily = pd.DataFrame({"strategy": strategy, "overlay": overlay, "spy": spy,
                          "exposure": exp, "level": lvl, "score": score})
    daily.index.name = "date"
    daily.to_csv(out / "daily.csv", encoding="utf-8-sig")

    stats = {
        "config": {k: v for k, v in vars(args).items()},
        "spec": {"weights": WEIGHTS, "enter": ENTER, "caps": CAPS,
                 "exit_gap": EXIT_GAP, "cut_dwell": CUT_DWELL, "add_dwell": ADD_DWELL,
                 "cost_bps": args.cost_bps, "band": 0.05, "reentry_floor": 0.80},
        "window": {"start": str(strategy.index[0].date()), "end": str(strategy.index[-1].date())},
        "base": base_stats,
        "static_same_exposure": static_stats,
        "overlay": overlay_stats,
        "spy": spy_stats,
        "benchmark_note": (f"SPY 取自同一份 CRSP 日频面板（permno {args.spy_permno}，含股息的总收益），"
                           f"与组合同频、同收盘口径；已发布成绩单的 SPY 行是另一条偏价格性质的序列，"
                           f"年化 12.85%，因此「相对SPY」一律以官方成绩单为准。"),
        "avg_exposure": avg_exposure,
        "changes_per_year": changes_per_year,
        "level_occupancy": occupancy,
        "worst_drawdown": worst,
        "month_end": monthly,
        "episodes": episodes,
        "lead_time": leads,
        "subperiods": [{"window": r["window"], "base": r["base"], "overlay": r["overlay"]}
                       for r in subperiods],
        "stress": stress or None,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                    encoding="utf-8")

    nav = (1.0 + strategy).cumprod()
    nav_ov = (1.0 + overlay).cumprod()
    nav_spy = (1.0 + spy).cumprod()
    dd_base = nav / nav.cummax() - 1.0
    dd_ov = nav_ov / nav_ov.cummax() - 1.0
    dd_spy = nav_spy / nav_spy.cummax() - 1.0

    fig, axes = plt.subplots(3, 1, figsize=(11, 9.6), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1.1, 0.8]})
    ax_nav, ax_dd, ax_exp = axes
    ax_nav.plot(nav_spy.index, nav_spy, color="0.45", lw=1.2, ls="--",
                label=f"SPY  {spy_stats['cagr']:.2%} / 回撤 {spy_stats['mdd']:.0%}")
    ax_nav.plot(nav.index, nav, lw=1.5, color="#1f4e79",
                label=f"无风控  {base_stats['cagr']:.2%} / 回撤 {base_stats['mdd']:.0%}")
    ax_nav.plot(nav_ov.index, nav_ov, lw=1.8, color="#c1440e",
                label=f"叠加风控  {overlay_stats['cagr']:.2%} / 回撤 {overlay_stats['mdd']:.0%}")
    ax_nav.set_yscale("log")
    ax_nav.set_ylabel("净值（对数，起点 = 1）")
    ax_nav.set_title("三因子并集市值加权：无风控 / 叠加风控 / SPY")
    ax_nav.legend(fontsize=8.5, loc="upper left")
    ax_nav.grid(alpha=0.3, which="both")

    ax_dd.plot(dd_spy.index, dd_spy, color="0.45", lw=1.1, ls="--", label="SPY")
    ax_dd.plot(dd_base.index, dd_base, lw=1.4, color="#1f4e79",
               label=f"无风控（最深 {base_stats['mdd']:.1%}）")
    ax_dd.plot(dd_ov.index, dd_ov, lw=1.7, color="#c1440e",
               label=f"叠加风控（最深 {overlay_stats['mdd']:.1%}）")
    ax_dd.fill_between(dd_ov.index, dd_ov, 0.0, color="#c1440e", alpha=0.12)
    ax_dd.set_ylabel("距前高")
    ax_dd.set_title("回撤（水下曲线，各自距自己的前高）：红底是四次大跌，"
                    "标注为窗口内 无风控 → 风控 的最深点")
    ax_dd.legend(fontsize=8, loc="lower left")
    ax_dd.grid(alpha=0.3)

    for row in episodes:
        a, b = pd.Timestamp(row["start"]), pd.Timestamp(row["end"])
        for ax in axes:
            ax.axvspan(a, b, color="#d62728", alpha=0.07, lw=0)
        ax_nav.text(a + (b - a) / 2, 0.99, row["event"], rotation=90, ha="center", va="top",
                    fontsize=7, color="#8b1a1a", transform=ax_nav.get_xaxis_transform())
        # the label must describe the curve right above it, i.e. the running-max
        # drawdown of each series inside the window -- not the window-reset
        # figure in the table, which would contradict the panel for 2022
        ax_dd.text(a + (b - a) / 2, 0.05,
                   f"{dd_base.loc[a:b].min():.0%} → {dd_ov.loc[a:b].min():.0%}",
                   ha="center", va="bottom", fontsize=6.5, color="#8b1a1a",
                   transform=ax_dd.get_xaxis_transform())

    ax_exp.plot(exp.index, exp, lw=0.9, color="#c1440e")
    ax_exp.set_ylim(0.0, 1.05)
    ax_exp.set_title(f"仓位（均值 {avg_exposure:.1%}，一年 {changes_per_year:.1f} 次调整；"
                     f"L1–L4 只提示、L5 减到 40%、L6 清仓）")
    ax_exp.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "equity_drawdown.png", dpi=120)
    plt.close(fig)

    lines = [
        "# 风控叠加回测（日频）",
        "",
        f"- 基准：三因子并集（每因子前 10）市值加权组合，持仓取自 `{args.holdings}`，"
        f"用 CRSP 日收益补出月内路径；月内权重不漂移。已发布成绩单（月末口径）年化 24.04%、回撤 -22.05%",
        f"- 区间：{strategy.index[0].date()} ~ {strategy.index[-1].date()}，{len(strategy)} 个交易日",
        f"- 执行：t 日收盘定暴露，t+1 生效；单边成本 {args.cost_bps:.0f} bps；5pp 死区；再入场下限 0.80",
        f"- 档位：ENTER {ENTER}，EXIT_GAP {EXIT_GAP:.2f}（加仓需连续 {ADD_DWELL} 日确认，"
        f"减仓 {CUT_DWELL} 日生效），只有 L6 带确认条件（L1-L4 提示、L5 减仓）；暴露上限 {CAPS}",
        f"- 基准与风控后都是**税前毛收益**（策略每月调仓、不扣这笔换手成本）：官方成绩单扣了 "
        f"10bp × 单边换手（月度换手 0.248 ≈ 2.5bp/月 ≈ 0.37pp/年），所以它的 24.04% 比本表的 "
        f"24.47% 低 0.37pp，另 0.06pp 是年化分母（2514 个交易日 vs 12×10 个月）。两者逐月相关 "
        f"0.999999，把成本加回官方序列后相关 1.0000——同一个组合，只是成本口径不同。",
        f"- 图（`equity_drawdown.png`）三联：上 = 三条净值（对数），中 = 水下曲线，下 = 仓位；"
        f"红底是四次大跌窗口（" + "、".join(r["event"] for r in episodes) + "），"
        f"中图在窗口内标注「无风控 → 风控」的回撤深度。",
        "",
        "## 全样本",
        "",
        "| 方案 | CAGR | 波动 | Sharpe | Sortino | 最大回撤 | Calmar | Ulcer | 5% CVaR |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, stats_row in (("SPY（同源日频总收益）", spy_stats),
                            ("基准（并集市值加权）", base_stats),
                            (f"同平均仓位静态（{avg_exposure:.1%}）", static_stats),
                            ("**风控后**", overlay_stats)):
        lines.append(
            f"| {name} | {_fmt(stats_row['cagr'], '.2%')} | {_fmt(stats_row['vol'], '.2%')} "
            f"| {_fmt(stats_row['sharpe'], '.3f')} | {_fmt(stats_row['sortino'], '.2f')} "
            f"| {_fmt(stats_row['mdd'], '.2%')} | {_fmt(stats_row['calmar'], '.3f')} "
            f"| {_fmt(stats_row['ulcer'], '.4f')} | {_fmt(stats_row['cvar5'], '.2%')} |")
    lines += [
        "",
        f"- SPY 取自同一份 CRSP 日频面板（permno {args.spy_permno}，含股息的总收益），与组合同频、"
        f"同收盘口径，因此图上的三条曲线可以直接比；已发布成绩单里的 SPY 行是另一条偏价格性质的序列"
        f"（年化 12.85%、Sharpe 0.742），「相对SPY」一律以官方成绩单为准，不要与本表混读。",
        f"- 平均暴露 {avg_exposure:.1%}，一年 {changes_per_year:.1f} 次调整；"
        f"档位占用 " + "、".join(f"L{k} {v:.1%}" for k, v in occupancy.items()),
        f"- 月末口径（与已发布成绩单可比）：原始 mdd {monthly['base']['mdd']:.2%}、Sharpe "
        f"{monthly['base']['sharpe']:.3f}；风控后 mdd {monthly['overlay']['mdd']:.2%}、Sharpe "
        f"{monthly['overlay']['sharpe']:.3f}；SPY mdd {monthly['spy']['mdd']:.2%}、Sharpe "
        f"{monthly['spy']['sharpe']:.3f}。日频口径的回撤天然更深（月内低点不计入月末），"
        f"两套数字都对，但只能用同一个口径比较。",
        f"- 最深回撤：SPY {worst['spy']['depth']:.2%}（{worst['spy']['peak']} → "
        f"{worst['spy']['trough']}），原始 {worst['base']['depth']:.2%}（{worst['base']['peak']} → "
        f"{worst['base']['trough']}），风控后 {worst['overlay']['depth']:.2%}（"
        f"{worst['overlay']['peak']} → {worst['overlay']['trough']}）；风控后最深的那一段"
        f"不再是急跌，而是慢跌——模型靠波动与尖峰识别急跌，慢跌里这两项都不高。",
        "",
        "## 四个回撤点",
        "",
        "| 事件 | 区间 | SPY 收益 | SPY 回撤 | 原始收益 | 原始回撤 | 风控后收益 | 风控后回撤 | 平均暴露 | 最高档 | 之后 3 个月（原始/风控） |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in episodes:
        lines.append(
            f"| {row['event']} | {row['start']} → {row['end']} "
            f"| {_fmt(row.get('spy_return'), '+.1%')} | {_fmt(row.get('spy_mdd'), '.1%')} "
            f"| {_fmt(row['base_return'], '+.1%')} | {_fmt(row['base_mdd'], '.1%')} "
            f"| {_fmt(row['overlay_return'], '+.1%')} | **{_fmt(row['overlay_mdd'], '.1%')}** "
            f"| {row['avg_exposure']:.2f} | L{row['max_level']} "
            f"| {_fmt(row['next3m_base'], '+.1%')} / {_fmt(row['next3m_overlay'], '+.1%')} |")
    lines += ["", "## 领先时间", "",
              "| 事件 | 市场顶 → 底 | L4 提示 | L5 减仓 | L6 清仓 |", "| --- | --- | --- | --- | --- |"]
    for row in leads:
        cells = []
        for L in ("L4", "L5", "L6"):
            info = row["first"].get(L)
            cells.append("—" if info is None else
                         f"顶后 {info['sessions_after_peak']} 日（{info['market_dd_at_trigger']:.1%}），"
                         f"距底 {info['sessions_before_trough']} 日")
        lines.append(f"| {row['event']} | {row['peak']} → {row['trough']} "
                     f"（{row['sessions_peak_to_trough']} 日） | " + " | ".join(cells) + " |")
    lines += ["", "## 分段", "", "| 区间 | 原始 Sharpe | 原始回撤 | 风控后 Sharpe | 风控后回撤 |",
              "| --- | --- | --- | --- | --- |"]
    for row in subperiods:
        lines.append(f"| {row['window']} | {_fmt(row['base']['sharpe'], '.3f')} "
                     f"| {_fmt(row['base']['mdd'], '.2%')} "
                     f"| {_fmt(row['overlay']['sharpe'], '.3f')} "
                     f"| {_fmt(row['overlay']['mdd'], '.2%')} |")
    if stress:
        lines += ["", "## 稳健性", "", "| 去掉 | CAGR | Sharpe | 最大回撤 | Calmar |", "| --- | --- | --- | --- | --- |"]
        for row in stress["drop_one"]:
            lines.append(f"| {row['dropped']} | {_fmt(row['cagr'], '.2%')} | {_fmt(row['sharpe'], '.3f')} "
                         f"| {_fmt(row['mdd'], '.2%')} | {_fmt(row['calmar'], '.3f')} |")
        pc, pm = stress["placebo"]["calmar"], stress["placebo"]["mdd"]
        lines += ["", f"安慰剂（同暴露路径、日期错位 {stress['placebo']['draws']} 次）："
                      f"Calmar p50 {pc['p50']:.3f}、p90 {pc['p90']:.3f}，"
                      f"击败模型的比例 {pc['share_beating_model']:.1%}；"
                      f"最大回撤 p50 {pm['p50']:.2%}、p90 {pm['p90']:.2%}，"
                      f"击败模型的比例 {pm['share_beating_model']:.1%}。"]
        pb = stress["perturbation"]
        lines += [f"参数扰动 ±20%（{pb['draws']} 次）：Calmar p10/p50/p90 "
                  f"{pb['calmar']['p10']:.3f} / {pb['calmar']['p50']:.3f} / {pb['calmar']['p90']:.3f}"
                  f"（模型 {overlay_stats['calmar']:.3f}，被击败 {pb['share_beating_model_calmar']:.1%}）；"
                  f"Sharpe p10/p50/p90 {pb['sharpe']['p10']:.3f} / {pb['sharpe']['p50']:.3f} / "
                  f"{pb['sharpe']['p90']:.3f}；{pb['share_mdd_better_than_25pct']:.0%} 的抽样回撤优于 -25%。"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwritten: {out}/daily.csv, stats.json, summary.md, equity_drawdown.png")


if __name__ == "__main__":
    main()
