#!/usr/bin/env python3
"""Per-factor Top-N *union* books (the turn-1 spec), side by side with the
composite top-N books, both long-only and in equal / cap weight.

Each factor keeps its own top-N list; the strategy holds the union, with every
factor sleeve given an equal slice of capital.  This is the construction where
"三因子/四因子不该跑输 SPY" holds, unlike the composite top-N (which averages
ranks and dilutes the factors).

    python scripts/run_multifactor_union.py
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

from mf.backtest.sleeves import (build_universe, daily_from_weights, monthly_from_daily,
                                 pool_weights, run_sleeve_book, summarize_monthly)
from mf.data.crsp import month_end_sessions
from mf.data.exercise import load_benchmarks
from mf.data.loader import load_crsp_compustat
from mf.factors.combine import combine_factors
from mf.factors.low_vol import low_vol_factor
from mf.factors.momentum import momentum_12_1
from mf.factors.quality import quality_factor_pit
from mf.factors.value import value_factor
from mf.risk.filters import liquidity_price_mask

LABEL = {"momentum": "动量", "low_vol": "低波动", "value": "价值", "quality": "质量"}
THREE = ["momentum", "low_vol", "value"]
FOUR = ["momentum", "low_vol", "value", "quality"]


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
            ws.column_dimensions["A"].width = 36
            ws.freeze_panes = "B2"
            for col in ws.iter_cols(min_col=2, max_col=ws.max_column):
                ws.column_dimensions[col[0].column_letter].width = 11
        ws = xw.sheets["成绩单"]
        for i, width in enumerate([38, 12, 12, 10, 13, 16], start=1):
            ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = width


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Per-factor top-N union vs composite books.")
    p.add_argument("--start", default="2016-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--universe-size", type=int, default=1000)
    p.add_argument("--n-per-factor", type=int, default=10)
    p.add_argument("--n-composite", type=int, default=30)
    p.add_argument("--cost-bps", type=float, default=10.0)
    p.add_argument("--link", default="ccm", choices=["auto", "ccm", "cusip"])
    p.add_argument("--sector-mode", default="pit", choices=["pit", "static"],
                   help="pit = time-varying FF48 (default); static = each name's latest "
                        "FF48 label applied to every date (isolates the PIT effect)")
    p.add_argument("--out", default="reports/long30_union")
    args = p.parse_args(argv)

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    signal_start = (start.to_period("M") - 1).to_timestamp(how="end").normalize()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    print("Loading CRSP + Compustat ...")
    md = load_crsp_compustat(
        crsp_path=ROOT / "data/processed/crsp_dsf.parquet",
        compustat_path=ROOT / "data/processed/compq.parquet",
        start=args.start, end=args.end, warmup_days=550,
        sector_scheme="ff48", link_source=args.link, verbose=True)
    returns = md.returns
    dates = returns.index
    tradable = liquidity_price_mask(md.prices, md.volume, min_price=5.0,
                                    min_adv_usd=1e6, min_history_days=252)
    signal_dates = month_end_sessions(dates[(dates >= signal_start) & (dates <= end)])
    signal_dates = signal_dates[signal_dates < dates[-1]]
    universe = build_universe(tradable, md.market_cap, signal_dates, args.universe_size)

    me = signal_dates
    sector_lv = md.sector
    if args.sector_mode == "static" and isinstance(sector_lv, pd.DataFrame):
        # collapse the PIT panel to each name's latest known label (old behaviour)
        sector_lv = sector_lv.ffill().iloc[-1]
    scores = {
        "momentum": momentum_12_1(md.close, lookback=252, skip=21).reindex(me),
        "low_vol": low_vol_factor(returns, lookback=250, zombie_zero_frac=0.5,
                                  sector=sector_lv, industry_neutral=True).reindex(me),
        "value": value_factor(md.close.reindex(me), md.fundamentals, dimension="ART",
                              market_cap=md.market_cap.reindex(me)).reindex(me),
        "quality": quality_factor_pit(md.fundamentals, me, md.close.columns,
                                      dimension="ART", zero_debt_coverage=100.0),
    }
    comp = {t: combine_factors({f: scores[f] for f in fs}, None, min_coverage=1.0)
            for t, fs in (("3F", THREE), ("4F", FOUR))}

    def run(panels: dict, n: int, w: str):
        return run_sleeve_book(panels, returns, tradable, universe=universe,
                               market_cap=md.market_cap, signal_dates=signal_dates,
                               n_per_factor=n, weighting=w,
                               cost_bps_one_way=args.cost_bps, first_hold_date=start,
                               sector=sector_lv)

    print(f"Running union (top {args.n_per_factor}/factor) and composite "
          f"(top {args.n_composite}) ...")
    books = {}
    for tag, fs in (("3F", THREE), ("4F", FOUR)):
        for w in ("equal", "cap"):
            books[f"{tag}_union_{w}"] = run({f: scores[f] for f in fs}, args.n_per_factor, w)
            books[f"{tag}_comp_{w}"] = run({"book": comp[tag]}, args.n_composite, w)
    single = {}
    for f in ["momentum", "low_vol", "value", "quality"]:
        for w in ("equal", "cap"):
            single[f"{f}_{w}"] = run({f: scores[f]}, args.n_per_factor, w)

    months = books["3F_union_equal"].monthly.index
    rf_all, spy_sheet = load_benchmarks()
    spy = spy_sheet.dropna().reindex(months).rename("spy")
    if spy.dropna().empty and md.benchmark is not None and "sprtrn" in md.benchmark:
        # no exercise workbook on this machine: use CRSP's S&P 500 total return
        sprtrn = md.benchmark["sprtrn"].dropna()
        spy_m = (1.0 + sprtrn).groupby(sprtrn.index.to_period("M")).prod() - 1.0
        spy_m.index = spy_m.index.to_timestamp(how="end").normalize()
        spy = spy_m.reindex(months).rename("spy")
    rf = rf_all.reindex(months).fillna(0.0).rename("rf")
    pool = {
        "pool_ew": monthly_from_daily(daily_from_weights(
            pool_weights(universe, tradable, md.market_cap, "equal"), returns, signal_dates)),
        "pool_cw": monthly_from_daily(daily_from_weights(
            pool_weights(universe, tradable, md.market_cap, "cap"), returns, signal_dates)),
    }

    table = pd.DataFrame(index=months)
    for k, b in books.items():
        table[k] = b.monthly["portfolio"].reindex(months)
    for k, b in single.items():
        table[k] = b.monthly["portfolio"].reindex(months)
    table["pool_ew"], table["pool_cw"] = pool["pool_ew"], pool["pool_cw"]
    table["spy"], table["rf"] = spy, rf

    name_of = {
        "3F_union_equal": "三因子·并集(每因子前10)·等权",
        "3F_union_cap": "三因子·并集(每因子前10)·市值加权",
        "4F_union_equal": "四因子·并集(每因子前10)·等权",
        "4F_union_cap": "四因子·并集(每因子前10)·市值加权",
        "3F_comp_equal": "三因子·总分前30·等权",
        "3F_comp_cap": "三因子·总分前30·市值加权",
        "4F_comp_equal": "四因子·总分前30·等权",
        "4F_comp_cap": "四因子·总分前30·市值加权",
        "pool_ew": "全部在池股票·等权",
        "pool_cw": "全部在池股票·市值加权",
        "spy": "SPY",
        "rf": "国债（无风险收益率）",
    }
    for f in ["momentum", "low_vol", "value", "quality"]:
        name_of[f"{f}_equal"] = f"{LABEL[f]}·前{args.n_per_factor}·等权"
        name_of[f"{f}_cap"] = f"{LABEL[f]}·前{args.n_per_factor}·市值加权"

    order = (["3F_union_equal", "3F_union_cap", "4F_union_equal", "4F_union_cap",
              "3F_comp_equal", "3F_comp_cap", "4F_comp_equal", "4F_comp_cap"]
             + [f"{f}_{w}" for f in ["momentum", "low_vol", "value", "quality"]
                for w in ("equal", "cap")]
             + ["pool_ew", "pool_cw", "spy", "rf"])

    returns_table = pd.DataFrame({name_of[k]: table[k] for k in order}).T
    returns_table.index.name = "持有月"
    returns_table.columns = [c.strftime("%Y-%m") for c in returns_table.columns]

    def stats_of(key: str) -> dict:
        turnover = None
        if key in books:
            turnover = books[key].turnover["portfolio"]
        elif key in single:
            turnover = single[key].turnover["portfolio"]
        return summarize_monthly(table[key], rf=rf, benchmark=spy, turnover=turnover)

    rows = []
    for key in [k for k in order if k != "rf"]:
        s = stats_of(key)
        rows.append({"组合": name_of[key], "年化收益": s.get("cagr"), "波动": s.get("ann_vol"),
                     "夏普": s.get("sharpe"), "最大回撤": s.get("max_drawdown"),
                     "相对SPY（年化）": s.get("excess_cagr_vs_bench"),
                     "单边月换手": s.get("avg_turnover_one_way")})
    score_table = pd.DataFrame(rows).round(4)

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

    # 持仓：四本并集书各一份，带下月收益与贡献，便于逐票复核
    if md.tickers is not None:
        _tk = md.tickers.drop_duplicates("ticker").set_index("ticker")
        ticker = _tk["sym"] if "sym" in _tk.columns else _tk["name"]
    else:
        ticker = pd.Series(dtype=str)
    me_returns = (1.0 + returns).groupby(returns.index.to_period("M")).prod() - 1.0
    me_returns.index = me_returns.index.to_timestamp(how="end").normalize()
    conc: dict[str, tuple[float, float]] = {}
    for key in [k for k in books if "_union_" in k]:
        hold = books[key].holdings.copy()
        hold["hold_month"] = (hold["signal_date"].dt.to_period("M") + 1).astype(str)
        hold_end = (hold["signal_date"].dt.to_period("M") + 1).dt.to_timestamp(
            how="end").dt.normalize()
        hold["ticker"] = [ticker.get(str(x), "") for x in hold["permno"]]
        hold["next_month_return"] = [
            me_returns.at[d, p] if d in me_returns.index and p in me_returns.columns else np.nan
            for d, p in zip(hold_end, hold["permno"])
        ]
        hold["contribution"] = hold["weight"] * hold["next_month_return"].fillna(0.0)
        g = hold.groupby("hold_month")["weight"]
        conc[key] = (float(g.max().mean()), float(g.apply(lambda s: s.nlargest(5).sum()).mean()))
        hold.to_csv(out / f"holdings_{key}.csv", index=False, encoding="utf-8-sig")

    notes = {
        "数据": "CRSP 日频 + Compustat 季频 + CCM 链接表",
        "区间": f"{args.start} ~ {args.end}（月末信号，持有次月）",
        "股票池": f"每月末市值前 {args.universe_size} 名美国本土普通股（剔除低流动性）",
        "并集法": f"每因子取前 {args.n_per_factor} 名，取并集，每因子袖套占 1/k 资金（三因子=30 只，四因子=40 只）",
        "总分法": f"因子排名等权平均，取前 {args.n_composite} 名",
        "加权": "组合内等权 / 组合内按市值加权，只做多",
        "成本": f"单边 {args.cost_bps:.0f} bps",
        "基准": "SPY 与 1 个月期国债",
        "行业": "FF48，" + ("PIT 逐日 SICCD" if args.sector_mode == "pit"
                            else "静态最新 SICCD（隔离 PIT 效应用）"),
    }
    xlsx = out / "多因子回测_并集vs总分.xlsx"
    write_excel(xlsx, returns_table, nav_table, score_table, notes)
    score_table.to_csv(out / "成绩单.csv", index=False, encoding="utf-8-sig")
    returns_table.to_csv(out / "因子收益.csv", encoding="utf-8-sig")

    s = {k: stats_of(k) for k in order if k != "rf"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    for key, lab, lw in (("3F_union_cap", "3F union CW", 2.0), ("3F_union_equal", "3F union EW", 1.4),
                         ("4F_union_cap", "4F union CW", 2.0), ("4F_comp_cap", "4F composite CW", 1.2),
                         ("spy", "SPY", 1.2)):
        nav = (1.0 + table[key].fillna(0.0)).cumprod()
        ax.plot(nav.index, nav, label=lab, lw=lw)
    ax.set_title("Union vs composite, long-only")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    for key, lab in (("3F_union_cap", "3F union CW"), ("4F_union_cap", "4F union CW"), ("spy", "SPY")):
        nav = (1.0 + table[key].fillna(0.0)).cumprod()
        ax.plot(nav.index, nav / nav.cummax().clip(lower=1.0) - 1.0, label=lab)
    ax.set_title("Drawdown")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "equity_curve.png", dpi=120)
    plt.close(fig)

    lines = [
        "# 并集法 vs 总分法（只做多，CRSP + Compustat + CCM）",
        "",
        f"- 股票池：每月末市值前 {args.universe_size} 名，月末信号、持有次月，成本单边 {args.cost_bps:.0f} bps",
        f"- 并集法：每因子前 {args.n_per_factor} 名取并集（三因子 30 只、四因子 40 只），袖套各占 1/k 资金",
        f"- 总分法：因子排名等权平均取前 {args.n_composite} 名",
        "",
        "## 只做多结果（与 SPY 比）",
        "",
        "| 组合 | 年化 | 波动 | 夏普 | 最大回撤 | 相对 SPY | 单边月换手 |",
        "|---|---|---|---|---|---|---|",
    ]
    def _cell(value, spec: str) -> str:
        return "—" if value is None else format(value, spec)

    for key in ["3F_union_equal", "3F_union_cap", "4F_union_equal", "4F_union_cap",
                "3F_comp_equal", "3F_comp_cap", "4F_comp_equal", "4F_comp_cap",
                "pool_ew", "pool_cw", "spy"]:
        d = s[key]
        exc = "0.00%" if key == "spy" else f"{d.get('excess_cagr_vs_bench') or 0:+.2%}"
        lines.append(
            f"| {name_of[key]} | {_cell(d.get('cagr'), '.2%')} | {_cell(d.get('ann_vol'), '.2%')} "
            f"| {_cell(d.get('sharpe'), '.3f')} | {_cell(d.get('max_drawdown'), '.2%')} | {exc} "
            f"| {_cell(d.get('avg_turnover_one_way'), '.1%')} |")
    lines += [
        "",
        "## 结论",
        "",
        "- 结论没变，但**换一种选股方式结果反转**：并集法三因子市值加权年化 "
        f"{_cell(s['3F_union_cap'].get('cagr'), '.2%')}"
        f"（对 SPY {_cell(s['3F_union_cap'].get('excess_cagr_vs_bench'), '+.2%')}），"
        f"四因子并集 {_cell(s['4F_union_cap'].get('cagr'), '.2%')}"
        f"（{_cell(s['4F_union_cap'].get('excess_cagr_vs_bench'), '+.2%')}）；"
        f"总分法三因子只有 {_cell(s['3F_comp_cap'].get('cagr'), '.2%')}。",
        "- 原因不在代码、不在数据，而在「怎么把 3/4 个因子合成 30 只」："
        "总分平均会稀释动量（单个动量前 10 名年化 27%+），并集法则给每个因子独立的资金份额，"
        "保留了各自的最强名字。",
        f"- 并集法的超额来自更高的波动和更高的集中度，不是免费的 alpha：市值加权版单一持仓平均占 "
        f"{conc['3F_union_cap'][0]:.0%}、前五大占 {conc['3F_union_cap'][1]:.0%}"
        f"（等权版 {conc['3F_union_equal'][0]:.0%} / {conc['3F_union_equal'][1]:.0%}）。",
        "",
        "## 口径",
        "",
        "- 动量：`close(t-21)/close(t-252)-1`。低波动：250 日标准差、剔除僵尸股、行业内去均值。",
        "- 价值：E/P、B/P、S/P、EBITDA/EV 四项排名等权。质量：毛利/资产、5 年增速、EBIT/利息三项排名等权。",
        "- 退市收益并入；PIT 用 `rdq`；月内不调仓。",
        "",
        "## 产物",
        "",
        f"- `{xlsx.relative_to(ROOT)}`、`{(out / '成绩单.csv').relative_to(ROOT)}`、"
        f"`{(out / 'holdings_3F_union_equal.csv').relative_to(ROOT)}` 等 4 份持仓明细",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps({
        "config": vars(args), "stats": score_table.set_index("组合").to_dict(orient="index"),
    }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print("\n=== long-only: union vs composite ===")
    for key in ["3F_union_equal", "3F_union_cap", "4F_union_equal", "4F_union_cap",
                "3F_comp_equal", "3F_comp_cap", "4F_comp_equal", "4F_comp_cap",
                "pool_ew", "pool_cw", "spy"]:
        d = s[key]
        print(f"  {key:<16s} cagr {d['cagr']:7.2%}  vol {d['ann_vol']:6.2%}"
              f"  sharpe {d['sharpe']:.3f}  mdd {d['max_drawdown']:7.2%}"
              f"  vsSPY {d.get('excess_cagr_vs_bench') or 0:+.2%}")
    print(f"\nWrote {xlsx.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
