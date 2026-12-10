#!/usr/bin/env python3
"""Daily risk overlay on the published long-30 union book.

Rebuilds the book's daily returns from the *published* month-end holdings in
``web/data/dash_data.json`` (so the report is about the book that actually
shipped, not a re-run of the factor library), builds the market features the
overlay needs from CRSP, then replays the L1-L6 levels, the drawdown ladder and
the exposure band:

    python scripts/run_risk_overlay.py

Outputs land in ``reports/risk_overlay/``: ``daily.csv`` (date, score, level,
exposure, strategy, overlay), ``stats.json``, ``summary.md`` and a chart.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mf.risk.overlay import (  # noqa: E402
    CAPS,
    COST_BPS,
    ENTER,
    WEIGHTS,
    apply_overlay,
    build_parts,
    composite,
    daily_metrics,
    exposure,
    levels,
)

EPISODES = (
    ("2018Q4 加息恐慌", "2018-09-20", "2018-12-24"),
    ("2020 新冠", "2020-02-19", "2020-03-23"),
    ("2022 加息熊市", "2022-01-03", "2022-10-12"),
    ("2025 关税冲击", "2025-02-19", "2025-04-08"),
)
SUBPERIODS = (("2016-01-01", "2019-12-31"), ("2020-01-01", "2025-12-31"))


def rebuild_book(
    holdings: dict[str, list[dict]],
    crsp_path: Path,
    start: str,
    end: str,
) -> tuple[pd.Series, pd.DataFrame]:
    """Daily close-to-close returns of the published book, weights fixed monthly."""
    months = sorted(holdings)
    permnos = sorted({int(row["t"]) for rows in holdings.values() for row in rows})
    table = pq.read_table(
        crsp_path,
        columns=["permno", "date", "ret"],
        filters=[("permno", "in", permnos), ("date", ">=", start), ("date", "<=", end)],
    )
    frame = table.to_pandas()
    frame["date"] = pd.to_datetime(frame["date"])
    rets = frame.pivot_table(index="date", columns="permno", values="ret",
                             aggfunc="first").sort_index()
    rets = rets.apply(pd.to_numeric, errors="coerce")

    daily = pd.Series(0.0, index=rets.index)
    for i, month in enumerate(months):
        held_from = pd.Timestamp(month)
        held_to = pd.Timestamp(months[i + 1]) if i + 1 < len(months) else rets.index[-1]
        w = pd.Series({int(row["t"]): float(row["w"]) for row in holdings[month]})
        w = w[w.index.isin(rets.columns)]
        if w.empty:
            continue
        w = w / w.sum()
        window = rets.index[(rets.index > held_from) & (rets.index <= held_to)]
        if not len(window):
            continue
        block = rets.loc[window, w.index].fillna(0.0)
        daily.loc[window] = block.to_numpy() @ w.to_numpy()
    return daily.rename("strategy"), rets


def build_features(
    crsp_path: Path,
    vix_path: Path | None,
    start: str,
    end: str,
    *,
    sample: int = 1200,
) -> pd.DataFrame:
    """Cap-weighted index, breadth, sector correlation, Amihud, VIX.

    The index is built from the ``sample`` longest-listed names so the regime
    series is cheap to rebuild on a laptop; it is a proxy, not the S&P, and is
    only ever used for its own drawdown, trend and breadth.
    """
    counts = pq.read_table(crsp_path, columns=["permno"]).to_pandas()["permno"].value_counts()
    keep = sorted(int(p) for p in counts.head(sample).index)
    table = pq.read_table(
        crsp_path,
        columns=["permno", "date", "ret", "prc", "vol", "cap", "siccd"],
        filters=[("permno", "in", keep), ("date", ">=", start), ("date", "<=", end)],
    )
    frame = table.to_pandas()
    frame["date"] = pd.to_datetime(frame["date"])
    for col in ("ret", "prc", "vol", "cap"):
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

    frame["dollar_vol"] = frame["prc"].abs() * frame["vol"]
    frame["illiq"] = frame["ret"].abs() / frame["dollar_vol"].replace(0, np.nan)
    illiq = frame.groupby("date")["illiq"].median().reindex(rets.index)

    vix = pd.Series(np.nan, index=rets.index)
    if vix_path is not None and Path(vix_path).is_file():
        raw = pd.read_csv(vix_path, parse_dates=["date"]).set_index("date")["close"]
        vix = pd.to_numeric(raw, errors="coerce").sort_index().reindex(rets.index).ffill(limit=5)

    return pd.DataFrame({
        "mkt": mkt,
        "index": index,
        "breadth": breadth,
        "corr": corr,
        "illiq": illiq,
        "vix": vix,
    })


def _avg_pairwise_corr(sector: pd.DataFrame, window: int) -> pd.Series:
    values = sector.to_numpy(dtype=float)
    out = np.full(len(sector), np.nan)
    for i in range(window - 1, len(sector)):
        block = np.nan_to_num(values[i - window + 1:i + 1], nan=0.0)
        matrix = np.corrcoef(block.T)
        off = matrix[~np.eye(matrix.shape[0], dtype=bool)]
        out[i] = float(np.nanmean(off))
    return pd.Series(out, index=sector.index)


def episode_table(strategy: pd.Series, overlay: pd.Series, exposure_series: pd.Series) -> list[dict]:
    rows = []
    for name, start, end in EPISODES:
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        base, hedged = strategy.loc[a:b], overlay.loc[a:b]
        if base.empty:
            continue
        base_eq, hedged_eq = (1.0 + base).cumprod(), (1.0 + hedged).cumprod()
        after = slice(b, b + pd.Timedelta(days=90))
        rows.append({
            "event": name,
            "start": start,
            "end": end,
            "base_return": float(base_eq.iloc[-1] - 1.0),
            "base_mdd": float((base_eq / base_eq.cummax() - 1.0).min()),
            "overlay_return": float(hedged_eq.iloc[-1] - 1.0),
            "overlay_mdd": float((hedged_eq / hedged_eq.cummax() - 1.0).min()),
            "avg_exposure": float(exposure_series.loc[a:b].mean()),
            "next3m_base": float((1.0 + strategy.loc[after]).prod() - 1.0),
            "next3m_overlay": float((1.0 + overlay.loc[after]).prod() - 1.0),
        })
    return rows


def perturbation(
    strategy: pd.Series,
    features: pd.DataFrame,
    drawdown: pd.Series,
    *,
    draws: int,
    seed: int,
) -> pd.DataFrame:
    """Weights and thresholds +/-20%, re-run the whole overlay each draw."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(draws):
        scale = 1.0 + rng.uniform(-0.2, 0.2, size=len(WEIGHTS))
        weights = {k: v * scale[i] for i, (k, v) in enumerate(WEIGHTS.items())}
        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}
        enter = {k: v * (1.0 + rng.uniform(-0.2, 0.2)) for k, v in ENTER.items()}
        parts = build_parts(features)
        score = composite(parts, weights)
        lvl = levels(score, drawdown, features["vix"], features["corr"], enter=enter)
        exp, _ = exposure(score, drawdown, features["index"],
                          features["vix"], features["corr"], level=lvl)
        ret = apply_overlay(strategy, exp)
        m = daily_metrics(ret)
        rows.append({"cagr": m["cagr"], "sharpe": m["sharpe"], "mdd": m["mdd"],
                     "calmar": m["calmar"], "avg_exposure": float(exp.mean())})
    return pd.DataFrame(rows)


def _fmt(value: float, spec: str = ".1%") -> str:
    return "—" if value is None or not np.isfinite(value) else format(value, spec)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Daily risk overlay on the published book.")
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--cost-bps", type=float, default=COST_BPS)
    parser.add_argument("--holdings", default="web/data/dash_data.json")
    parser.add_argument("--crsp", default="data/processed/crsp/daily_slim.parquet")
    parser.add_argument("--vix", default="data/market/VIX.csv")
    parser.add_argument("--out", default="reports/risk_overlay")
    parser.add_argument("--draws", type=int, default=200,
                        help="perturbation draws; 0 disables the stability check")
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

    payload = json.loads(holdings_path.read_text(encoding="utf-8"))
    print(f"Rebuilding the published book from {len(payload['holdings'])} months of holdings ...")
    strategy, _ = rebuild_book(payload["holdings"], crsp_path, args.start, args.end)
    print(f"  {len(strategy)} sessions, {strategy.index[0].date()} .. {strategy.index[-1].date()}")

    # one extra year of features so the 252-day windows are warm on day one
    warmup = (pd.Timestamp(args.start) - pd.DateOffset(years=1)).strftime("%Y-%m-%d")
    print("Building market features (index, breadth, correlation, Amihud, VIX) ...")
    features = build_features(crsp_path, ROOT / args.vix, warmup, args.end)
    features = features.reindex(strategy.index).ffill()

    parts = build_parts(features)
    score = composite(parts)
    index = features["index"]
    drawdown = index / index.rolling(252, min_periods=60).max() - 1.0
    exp, lvl = exposure(score, drawdown, index, features["vix"], features["corr"])
    overlay = apply_overlay(strategy, exp, cost_bps=args.cost_bps)

    base_stats = daily_metrics(strategy)
    static_stats = daily_metrics(strategy * float(exp.mean()))
    overlay_stats = daily_metrics(overlay)
    occupancy = {int(k): float(v) for k, v in lvl.value_counts(normalize=True).sort_index().items()}
    avg_exposure = float(exp.mean())
    changes_per_year = float((exp.diff().abs() > 1e-9).sum() / (len(exp) / 252.0))

    print("\n=== 全样本 ===")
    for name, stats in (("base", base_stats), ("static same avg", static_stats),
                        ("overlay", overlay_stats)):
        print(f"  {name:<16s} cagr {stats['cagr']:6.2%}  vol {stats['vol']:6.2%}"
              f"  sharpe {stats['sharpe']:.3f}  mdd {stats['mdd']:7.2%}"
              f"  calmar {stats['calmar']:.3f}")
    print(f"  avg exposure {avg_exposure:.1%}, {changes_per_year:.1f} changes/yr, "
          f"occupancy { {k: round(v, 3) for k, v in occupancy.items()} }")

    print("\n=== 分段 ===")
    subperiods = []
    for start, end in SUBPERIODS:
        mask = (strategy.index >= start) & (strategy.index <= end)
        row = {"window": f"{start[:4]}-{end[:4]}"}
        for name, series in (("base", strategy), ("overlay", overlay)):
            stats = daily_metrics(series[mask])
            row[name] = stats
        subperiods.append(row)
        print(f"  {row['window']} base sharpe {row['base']['sharpe']:.3f} "
              f"mdd {row['base']['mdd']:7.2%} | overlay sharpe {row['overlay']['sharpe']:.3f} "
              f"mdd {row['overlay']['mdd']:7.2%}")

    print("\n=== 四个回撤点 ===")
    episodes = episode_table(strategy, overlay, exp)
    for row in episodes:
        print(f"  {row['event']:<12s} base {row['base_return']:7.2%} dd {row['base_mdd']:7.2%}"
              f" | overlay {row['overlay_return']:7.2%} dd {row['overlay_mdd']:7.2%}"
              f" | exp {row['avg_exposure']:.2f}"
              f" | next3m {row['next3m_base']:6.1%} / {row['next3m_overlay']:6.1%}")

    draws = pd.DataFrame()
    if args.draws:
        print(f"\n=== 参数扰动 ±20% × {args.draws} ===")
        draws = perturbation(strategy, features, drawdown, draws=args.draws, seed=args.seed)
        for col in ("cagr", "sharpe", "mdd", "calmar"):
            print(f"  {col:7s} p10 {draws[col].quantile(0.1):7.3f}  p50 "
                  f"{draws[col].quantile(0.5):7.3f}  p90 {draws[col].quantile(0.9):7.3f}")

    daily = pd.DataFrame({"strategy": strategy, "overlay": overlay,
                          "exposure": exp, "level": lvl, "score": score})
    daily.index.name = "date"
    daily.to_csv(out / "daily.csv", encoding="utf-8-sig")

    stats = {
        "config": vars(args),
        "window": {"start": str(strategy.index[0].date()), "end": str(strategy.index[-1].date())},
        "base": base_stats,
        "static_same_exposure": static_stats,
        "overlay": overlay_stats,
        "avg_exposure": avg_exposure,
        "changes_per_year": changes_per_year,
        "level_occupancy": occupancy,
        "episodes": episodes,
        "subperiods": [{"window": r["window"], "base": r["base"], "overlay": r["overlay"]}
                       for r in subperiods],
        "perturbation": ({"draws": args.draws, "seed": args.seed,
                          "quantiles": {c: {"p10": float(draws[c].quantile(0.1)),
                                            "p50": float(draws[c].quantile(0.5)),
                                            "p90": float(draws[c].quantile(0.9))}
                                        for c in ("cagr", "sharpe", "mdd", "calmar")}}
                         if len(draws) else None),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                    encoding="utf-8")

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    nav = (1.0 + strategy).cumprod()
    nav_ov = (1.0 + overlay).cumprod()
    axes[0].plot(nav.index, nav, label=f"base  {base_stats['cagr']:.2%}", lw=1.6)
    axes[0].plot(nav_ov.index, nav_ov, label=f"overlay  {overlay_stats['cagr']:.2%}", lw=1.6)
    axes[0].set_yscale("log")
    axes[0].set_title("Long-30 union book: base vs daily risk overlay")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].plot(exp.index, exp, lw=0.9)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title(f"Exposure (mean {avg_exposure:.1%}, {changes_per_year:.1f} changes/yr)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "equity_drawdown.png", dpi=120)
    plt.close(fig)

    lines = [
        "# 风控叠加回测（日频）",
        "",
        f"- 组合：`{args.holdings}` 里的已发布月末持仓，按 CRSP 日收益重建；月内权重不漂移",
        f"- 区间：{strategy.index[0].date()} ~ {strategy.index[-1].date()}，{len(strategy)} 个交易日",
        f"- 执行：t 日收盘定暴露，t+1 生效；单边成本 {args.cost_bps:.0f} bps；5pp 死区",
        f"- 档位：ENTER {ENTER}，L5/L6 带确认条件；暴露上限 {CAPS}",
        "",
        "## 全样本",
        "",
        "| 方案 | CAGR | 波动 | Sharpe | Sortino | 最大回撤 | Calmar | Ulcer | 5% CVaR |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, stats in (("原始策略", base_stats),
                        (f"同平均仓位静态（{avg_exposure:.1%}）", static_stats),
                        ("**风控后**", overlay_stats)):
        lines.append(
            f"| {name} | {_fmt(stats['cagr'], '.2%')} | {_fmt(stats['vol'], '.2%')} "
            f"| {_fmt(stats['sharpe'], '.3f')} | {_fmt(stats['sortino'], '.2f')} "
            f"| {_fmt(stats['mdd'], '.2%')} | {_fmt(stats['calmar'], '.3f')} "
            f"| {_fmt(stats['ulcer'], '.4f')} | {_fmt(stats['cvar5'], '.2%')} |")
    lines += [
        "",
        f"- 平均暴露 {avg_exposure:.1%}，一年 {changes_per_year:.1f} 次调整；"
        f"档位占用 " + "、".join(f"L{k} {v:.1%}" for k, v in occupancy.items()),
        "",
        "## 四个回撤点",
        "",
        "| 事件 | 区间 | 原始收益 | 原始回撤 | 风控后收益 | 风控后回撤 | 平均暴露 | 之后 3 个月（原始/风控） |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in episodes:
        lines.append(
            f"| {row['event']} | {row['start']} → {row['end']} "
            f"| {_fmt(row['base_return'], '+.1%')} | {_fmt(row['base_mdd'], '.1%')} "
            f"| {_fmt(row['overlay_return'], '+.1%')} | **{_fmt(row['overlay_mdd'], '.1%')}** "
            f"| {row['avg_exposure']:.2f} "
            f"| {_fmt(row['next3m_base'], '+.1%')} / {_fmt(row['next3m_overlay'], '+.1%')} |")
    lines += ["", "## 分段", "", "| 区间 | 原始 Sharpe | 原始回撤 | 风控后 Sharpe | 风控后回撤 |",
              "| --- | --- | --- | --- | --- |"]
    for row in subperiods:
        lines.append(f"| {row['window']} | {_fmt(row['base']['sharpe'], '.3f')} "
                     f"| {_fmt(row['base']['mdd'], '.2%')} "
                     f"| {_fmt(row['overlay']['sharpe'], '.3f')} "
                     f"| {_fmt(row['overlay']['mdd'], '.2%')} |")
    if len(draws):
        lines += ["", f"## 参数扰动（±20%，{args.draws} 组，seed {args.seed}）", "",
                  "| 指标 | p10 | p50 | p90 |", "| --- | --- | --- | --- |"]
        for col in ("cagr", "sharpe", "mdd", "calmar"):
            lines.append(f"| {col} | {draws[col].quantile(0.1):.3f} "
                         f"| {draws[col].quantile(0.5):.3f} | {draws[col].quantile(0.9):.3f} |")
    lines += [
        "",
        "## 复现",
        "",
        "```bash",
        "python scripts/run_risk_overlay.py",
        "```",
        "",
        "产物：`daily.csv`（逐日分数、档位、暴露、原始与风控后收益）、`stats.json`、"
        "`equity_drawdown.png`。",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {out.relative_to(ROOT)}/daily.csv, stats.json, summary.md, equity_drawdown.png")


if __name__ == "__main__":
    main()
