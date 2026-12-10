#!/usr/bin/env python3
"""Long-only 30-name books on CRSP + Compustat + CCM.

Each month-end every factor is ranked across the pool, the ranks are averaged
into one composite score (a name must be scored by *all* enabled factors), and
the top 30 names are held through the next month -- equal weighted or market-cap
weighted inside the book.

* 三因子 = momentum + low-vol + value
* 四因子 = the same three plus quality

The single-factor top-30 books are kept as attribution rows so the reader can
see which factor actually drove a month.

    python scripts/run_multifactor_long30.py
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mf.backtest.sleeves import (  # noqa: E402
    build_universe,
    daily_from_weights,
    monthly_from_daily,
    pool_weights,
    run_sleeve_book,
    summarize_monthly,
)
from mf.data.crsp import month_end_sessions  # noqa: E402
from mf.data.exercise import load_benchmarks  # noqa: E402
from mf.data.loader import load_crsp_compustat  # noqa: E402
from mf.factors.combine import combine_factors  # noqa: E402
from mf.factors.low_vol import low_vol_factor  # noqa: E402
from mf.factors.momentum import momentum_12_1  # noqa: E402
from mf.factors.quality import quality_factor_pit  # noqa: E402
from mf.factors.value import value_factor  # noqa: E402
from mf.risk.filters import liquidity_price_mask  # noqa: E402

FACTORS = ["momentum", "low_vol", "value", "quality"]
LABEL = {"momentum": "动量", "low_vol": "低波动", "value": "价值", "quality": "质量"}
THREE = ["momentum", "low_vol", "value"]
FOUR = ["momentum", "low_vol", "value", "quality"]
WLABEL = {"equal": "组合内等权", "cap": "组合内市值加权"}


def write_excel(path: Path, returns_table: pd.DataFrame, nav_table: pd.DataFrame,
                score_table: pd.DataFrame, notes: dict) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        returns_table.to_excel(xw, sheet_name="因子收益")
        nav_table.to_excel(xw, sheet_name="净值")
        score_table.to_excel(xw, sheet_name="成绩单", index=False)
        pd.DataFrame({"参数": list(notes), "取值": [str(v) for v in notes.values()]}
                     ).to_excel(xw, sheet_name="说明", index=False)
        for name in ("因子收益", "净值"):
            ws = xw.sheets[name]
            ws.column_dimensions["A"].width = 34
            ws.freeze_panes = "B2"
            for col in ws.iter_cols(min_col=2, max_col=ws.max_column):
                ws.column_dimensions[col[0].column_letter].width = 11
        ws = xw.sheets["成绩单"]
        for i, width in enumerate([34, 12, 12, 10, 13, 16], start=1):
            ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = width


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Long-only top-N books, 3F and 4F.")
    p.add_argument("--start", default="2016-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--universe-size", type=int, default=1000)
    p.add_argument("--n-names", type=int, default=30)
    p.add_argument("--cost-bps", type=float, default=10.0)
    p.add_argument("--min-price", type=float, default=5.0)
    p.add_argument("--min-adv", type=float, default=1_000_000.0)
    p.add_argument("--min-history", type=int, default=252)
    p.add_argument("--min-coverage", type=float, default=1.0,
                   help="share of factor weight a name must have to be ranked")
    p.add_argument("--sector-scheme", default="ff48", choices=["gics", "division", "ff48"])
    p.add_argument("--link", default="ccm", choices=["auto", "ccm", "cusip"])
    p.add_argument("--out", default="reports/long30")
    args = p.parse_args(argv)

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    signal_start = (start.to_period("M") - 1).to_timestamp(how="end").normalize()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading CRSP + Compustat (link={args.link}) ...")
    md = load_crsp_compustat(
        crsp_path=ROOT / "data/processed/crsp_dsf.parquet",
        compustat_path=ROOT / "data/processed/compq.parquet",
        start=args.start, end=args.end, warmup_days=550,
        link_overlap_days=30, ttm_quarters=4, fallback_lag_days=180,
        sector_scheme=args.sector_scheme, link_source=args.link, verbose=True,
    )
    print(f"Panel: {md.close.shape[0]} sessions x {md.close.shape[1]} permnos | "
          f"{(md.diagnostics or {}).get('fund_permnos')} permnos with fundamentals")

    returns = md.returns
    dates = returns.index
    tradable = liquidity_price_mask(
        md.prices, md.volume, min_price=args.min_price, min_adv_usd=args.min_adv,
        min_history_days=args.min_history)
    signal_dates = month_end_sessions(dates[(dates >= signal_start) & (dates <= end)])
    signal_dates = signal_dates[signal_dates < dates[-1]]
    print(f"Signal dates: {len(signal_dates)} "
          f"({signal_dates[0].date()} .. {signal_dates[-1].date()})")

    universe = build_universe(tradable, md.market_cap, signal_dates, args.universe_size)
    pool_n = universe.sum(axis=1)
    print(f"Pool: {int(pool_n.median())} names/month")

    print("Building signals ...")
    me = signal_dates
    scores = {
        "momentum": momentum_12_1(md.close, lookback=252, skip=21).reindex(me),
        "low_vol": low_vol_factor(returns, lookback=250, zombie_zero_frac=0.50,
                                  sector=md.sector, industry_neutral=md.sector is not None
                                  ).reindex(me),
        "value": value_factor(md.close.reindex(me), md.fundamentals, dimension="ART",
                              market_cap=md.market_cap.reindex(me)).reindex(me),
        "quality": quality_factor_pit(md.fundamentals, me, md.close.columns,
                                      dimension="ART", quarters=20, min_years=4.5,
                                      zero_debt_coverage=100.0),
    }

    composites = {
        "3F": combine_factors({f: scores[f] for f in THREE}, None,
                              min_coverage=args.min_coverage),
        "4F": combine_factors({f: scores[f] for f in FOUR}, None,
                              min_coverage=args.min_coverage),
    }
    for tag, comp in composites.items():
        n = comp.notna().sum(axis=1)
        print(f"  composite {tag}: {n.mean():.0f} scored names/month "
              f"(min {n.min()}, max {n.max()})")

    def run(score: pd.DataFrame, weighting: str):
        return run_sleeve_book(
            {"book": score}, returns, tradable, universe=universe,
            market_cap=md.market_cap, signal_dates=signal_dates,
            n_per_factor=args.n_names, weighting=weighting,
            cost_bps_one_way=args.cost_bps, first_hold_date=start,
            sector=md.sector)

    print(f"Running top-{args.n_names} books ...")
    books = {}
    for tag, comp in composites.items():
        for w in ("equal", "cap"):
            books[f"{tag}__{w}"] = run(comp, w)
            print(f"  {tag} {w:<5s} held "
                  f"{books[f'{tag}__{w}'].holdings.groupby('signal_date').size().mean():.1f} "
                  f"names/month")
    single = {}
    for f in FACTORS:
        for w in ("equal", "cap"):
            single[f"{f}__{w}"] = run(scores[f], w)

    months = books["3F__equal"].monthly.index
    rf_all, spy_sheet = load_benchmarks()
    spy_crsp = monthly_from_daily(
        md.benchmark["sprtrn"] if md.benchmark is not None else pd.Series(dtype=float))
    spy = (spy_sheet.dropna() if len(spy_sheet.dropna()) else spy_crsp).rename("spy")
    spy = spy.reindex(months)
    rf = rf_all.reindex(months).fillna(0.0).rename("rf")
    pool = {
        "pool_ew": monthly_from_daily(daily_from_weights(
            pool_weights(universe, tradable, md.market_cap, "equal"), returns, signal_dates)),
        "pool_cw": monthly_from_daily(daily_from_weights(
            pool_weights(universe, tradable, md.market_cap, "cap"), returns, signal_dates)),
    }

    table = pd.DataFrame(index=months)
    for key, book in books.items():
        table[key] = book.monthly["portfolio"].reindex(months)
    for key, book in single.items():
        table[key] = book.monthly["portfolio"].reindex(months)
    table["pool_ew"], table["pool_cw"] = pool["pool_ew"], pool["pool_cw"]
    table["spy"], table["rf"] = spy, rf

    # ---------------------------------------------------------- 因子收益 ----
    name_of = {
        "3F__equal": "三因子（动量+低波动+价值）·组合内等权",
        "3F__cap": "三因子（动量+低波动+价值）·组合内市值加权",
        "4F__equal": "四因子（动量+低波动+价值+质量）·组合内等权",
        "4F__cap": "四因子（动量+低波动+价值+质量）·组合内市值加权",
        "pool_ew": "全部在池股票·等权",
        "pool_cw": "全部在池股票·市值加权",
        "spy": "SPY",
        "rf": "国债（无风险收益率）",
    }
    for f in FACTORS:
        for w in ("equal", "cap"):
            name_of[f"{f}__{w}"] = f"{LABEL[f]}·前{args.n_names}·{WLABEL[w].replace('组合内', '')}"

    order = ["3F__equal", "3F__cap", "4F__equal", "4F__cap"]
    order += [f"{f}__{w}" for f in FACTORS for w in ("equal", "cap")]
    order += ["pool_ew", "pool_cw", "spy", "rf"]

    returns_table = pd.DataFrame({name_of[k]: table[k] for k in order}).T
    returns_table.index.name = "持有月"
    returns_table.columns = [c.strftime("%Y-%m") for c in returns_table.columns]

    # ------------------------------------------------------------ 成绩单 ----
    def stats_of(key: str) -> dict:
        turnover = None
        if key in books:
            turnover = books[key].turnover["portfolio"]
        elif key in single:
            turnover = single[key].turnover["portfolio"]
        return summarize_monthly(table[key], rf=rf, benchmark=spy, turnover=turnover)

    rows = []
    for key in [k for k in order if k not in ("rf",)]:
        s = stats_of(key)
        rows.append({
            "组合": name_of[key],
            "年化收益": s.get("cagr"),
            "波动": s.get("ann_vol"),
            "夏普": s.get("sharpe"),
            "最大回撤": s.get("max_drawdown"),
            "相对SPY（年化）": s.get("excess_cagr_vs_bench"),
            "单边月换手": s.get("avg_turnover_one_way"),
        })
    score_table = pd.DataFrame(rows).round(4)

    # -------------------------------------------------------------- 净值 ----
    nav_rows = []
    for key in [k for k in order if k not in ("spy", "rf")]:
        ret = table[key].fillna(0.0)
        nav = (1.0 + ret).cumprod()
        dd = nav / nav.cummax().clip(lower=1.0) - 1.0
        nav_rows.append(pd.concat([
            nav.rename(f"{name_of[key]}·净值"),
            dd.rename(f"{name_of[key]}·回撤"),
            (ret - rf).rename(f"{name_of[key]}·超额收益"),
        ], axis=1).T)
    nav_table = pd.concat(nav_rows)
    nav_table.columns = returns_table.columns

    notes = {
        "数据": "CRSP 日频 + Compustat 季频 + CCM 链接表",
        "区间": f"{args.start} ~ {args.end}（月末信号，持有次月）",
        "股票池": f"每月末市值前 {args.universe_size} 名美国本土普通股，价格>={args.min_price:.0f}，"
                  f"20日ADV>={args.min_adv:,.0f}，上市满 {args.min_history} 个交易日",
        "选股": f"因子排名等权合成总分（需全部因子有分），取前 {args.n_names} 名，只做多",
        "加权": "组合内等权 / 组合内按市值加权",
        "策略": "三因子=动量+低波动+价值；四因子=再加质量",
        "成本": f"单边 {args.cost_bps:.0f} bps",
        "基准": "SPY 与 1 个月期国债",
    }
    xlsx = out / "多因子回测结果_30只.xlsx"
    write_excel(xlsx, returns_table, nav_table, score_table, notes)

    score_table.to_csv(out / "成绩单.csv", index=False, encoding="utf-8-sig")
    returns_table.to_csv(out / "因子收益.csv", encoding="utf-8-sig")
    table.to_csv(out / "月度收益_原始.csv", encoding="utf-8-sig")

    # 每月持仓：每本书各一份
    ticker = (md.tickers.drop_duplicates("ticker").set_index("ticker")["name"]
              if md.tickers is not None and not md.tickers.empty else pd.Series(dtype=str))
    me_returns = (1.0 + returns).groupby(returns.index.to_period("M")).prod() - 1.0
    me_returns.index = me_returns.index.to_timestamp(how="end").normalize()
    conc: dict[str, tuple[float, float]] = {}
    for key, book in books.items():
        hold = book.holdings.copy()
        hold["hold_month"] = (hold["signal_date"].dt.to_period("M") + 1).astype(str)
        hold_end = (hold["signal_date"].dt.to_period("M") + 1).dt.to_timestamp(
            how="end").dt.normalize()
        hold["ticker"] = [ticker.get(str(x), "") for x in hold["permno"]]
        comp = composites[key.split("__")[0]]
        hold["composite_score"] = [
            comp.at[d, p] if d in comp.index else np.nan
            for d, p in zip(hold["signal_date"], hold["permno"])
        ]
        hold["next_month_return"] = [
            me_returns.at[d, p] if d in me_returns.index and p in me_returns.columns else np.nan
            for d, p in zip(hold_end, hold["permno"])
        ]
        hold["contribution"] = hold["weight"] * hold["next_month_return"].fillna(0.0)
        g = hold.groupby("hold_month")["weight"]
        conc[key] = (float(g.max().mean()),
                     float(g.apply(lambda s: s.nlargest(5).sum()).mean()))
        hold[["signal_date", "hold_month", "permno", "ticker", "weight", "score_book",
              "composite_score", "next_month_return", "contribution"]].to_csv(
            out / f"holdings_{key}.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------- 图表 -----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    for key, lab, lw in (("3F__equal", "3F EW", 1.6), ("3F__cap", "3F CW", 1.6),
                         ("4F__equal", "4F EW", 1.6), ("4F__cap", "4F CW", 2.2),
                         ("spy", "SPY", 1.2)):
        nav = (1.0 + table[key].fillna(0.0)).cumprod()
        ax.plot(nav.index, nav, label=lab, lw=lw)
    ax.set_title(f"Long-only top-{args.n_names} books vs SPY")
    ax.set_ylabel("NAV")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    for key, lab in (("3F__cap", "3F CW"), ("4F__cap", "4F CW"), ("spy", "SPY")):
        nav = (1.0 + table[key].fillna(0.0)).cumprod()
        ax.plot(nav.index, nav / nav.cummax().clip(lower=1.0) - 1.0, label=lab)
    ax.set_title("Drawdown (monthly)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "equity_curve.png", dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------- 摘要 -----
    s = {k: stats_of(k) for k in order if k != "rf"}
    lines = [
        "# 只做多 30 只组合（CRSP + Compustat + CCM）",
        "",
        f"- 区间：{args.start} ~ {args.end}，{len(months)} 个月，月末信号、持有次月",
        f"- 股票池：每月末市值前 {args.universe_size} 名美国本土普通股（剔除低流动性）",
        f"- 选股：因子排名等权合成总分，取前 {args.n_names} 名，只做多；"
        f"组合内分别等权与按市值加权",
        f"- 成本：单边 {args.cost_bps:.0f} bps",
        "",
        "## 策略绩效（与 SPY 比较）",
        "",
        "| 组合 | 年化 | 波动 | 夏普 | 最大回撤 | 相对 SPY | 单边月换手 |",
        "|---|---|---|---|---|---|---|",
    ]
    for key in ["3F__equal", "3F__cap", "4F__equal", "4F__cap", "pool_ew", "pool_cw", "spy"]:
        d = s[key]
        exc = "0.00%" if key == "spy" else f"{d.get('excess_cagr_vs_bench', 0):+.2%}"
        lines.append(
            f"| {name_of[key]} | {d['cagr']:.2%} | {d['ann_vol']:.2%} | {d['sharpe']:.3f} "
            f"| {d['max_drawdown']:.2%} | {exc} | "
            f"{d.get('avg_turnover_one_way') or 0:.1%} |")
    lines += ["", "## 单因子参照（各取前 30，只做多）", "",
              "| 因子 | 等权年化 | 等权夏普 | 市值加权年化 | 市值加权夏普 |",
              "|---|---|---|---|---|"]
    for f in FACTORS:
        e, c = s[f"{f}__equal"], s[f"{f}__cap"]
        lines.append(f"| {LABEL[f]} | {e['cagr']:.2%} | {e['sharpe']:.3f} "
                     f"| {c['cagr']:.2%} | {c['sharpe']:.3f} |")
    b3, b4 = s["4F__equal"], s["4F__cap"]
    lines += [
        "",
        "## 结论",
        "",
        f"- 四因子·市值加权年化 {b4['cagr']:.2%}，对 SPY 超额 "
        f"{b4['excess_cagr_vs_bench']:+.2%}，夏普 {b4['sharpe']:.3f} 对 {s['spy']['sharpe']:.3f}；"
        f"等权版本年化 {b3['cagr']:.2%}，超额 {b3['excess_cagr_vs_bench']:+.2%}。",
        f"- 加入质量后四因子对三因子：市值加权 {b4['cagr'] - s['3F__cap']['cagr']:+.2%}、"
        f"等权 {b3['cagr'] - s['3F__equal']['cagr']:+.2%}（年化）。",
        f"- 30 只的集中度让波动（约 {b4['ann_vol']:.0%}）与回撤（{b4['max_drawdown']:.0%}）"
        "都高于宽基，收益差异主要来自少数持仓。",
        f"- 市值加权版集中度极高：单一持仓平均占 {conc['4F__cap'][0]:.0%}、前五大占 "
        f"{conc['4F__cap'][1]:.0%}（等权版分别 {conc['4F__equal'][0]:.0%} 和 "
        f"{conc['4F__equal'][1]:.0%}），所以按市值加权的 30 只书实际上由 2–3 只股票决定。",
        "- 总分是各因子百分位排名的简单平均，动量会被稀释：单因子动量前 30 名年化 "
        f"{s['momentum__cap']['cagr']:.2%}（市值加权），合成后只有 {b4['cagr']:.2%}。",
        "",
        "## 口径",
        "",
        "- 动量：`close(t-21)/close(t-252)-1`，复权价由 `DlyRet` 复利构建。",
        "- 低波动：250 日日收益标准差，剔除 250 日内零收益占比 >50% 的僵尸股，行业内去均值后排名。",
        "- 价值：E/P、B/P、S/P、EBITDA/EV 四项横截面百分位等权平均（PIT：`rdq`、当日市值）。",
        "- 质量：毛利/资产、其 5 年复合增速（不足 4.5 年回退 3 年）、EBIT/利息（零负债按上限 100）"
        "三项排名等权。",
        "- 总分 = 各因子百分位排名的等权平均；要求启用因子全部有分才进入候选（`--min-coverage`）。",
        "- 退市收益并入收益面板；月内不调仓，成本按单边换手在调仓日扣除。",
        "",
        "## 产物",
        "",
        f"- `{xlsx.relative_to(ROOT)}`（因子收益 / 净值 / 成绩单 / 说明）",
        f"- `{(out / 'holdings_4F__cap.csv').relative_to(ROOT)}` 等 4 份持仓明细（每月 30 只、权重、总分、下月收益）",
        f"- `{(out / 'equity_curve.png').relative_to(ROOT)}`",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps({
        "config": vars(args), "months": len(months),
        "composite_names": {t: float(c.notna().sum(axis=1).mean()) for t, c in composites.items()},
        "stats": score_table.set_index("组合").to_dict(orient="index"),
    }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print("\n=== long-only books ===")
    for key in ["3F__equal", "3F__cap", "4F__equal", "4F__cap", "pool_ew", "pool_cw", "spy"]:
        d = s[key]
        print(f"  {key:<10s} cagr {d['cagr']:7.2%}  vol {d['ann_vol']:6.2%}"
              f"  sharpe {d['sharpe']:.3f}  mdd {d['max_drawdown']:7.2%}"
              f"  vsSPY {d.get('excess_cagr_vs_bench') or 0:+.2%}")
    print("\n=== single factor, top-30 ===")
    for f in FACTORS:
        e, c = s[f"{f}__equal"], s[f"{f}__cap"]
        print(f"  {f:<9s} EW {e['cagr']:7.2%}/{e['sharpe']:.3f}   "
              f"CW {c['cagr']:7.2%}/{c['sharpe']:.3f}")
    print(f"\nWrote {xlsx.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
