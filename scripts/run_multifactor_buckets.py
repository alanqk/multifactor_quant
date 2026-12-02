#!/usr/bin/env python3
"""Three- and four-factor books on CRSP + Compustat + CCM, answer-sheet layout.

Construction follows ``因子练习_答案版.xlsx`` rather than the composite-score
engine: each month-end, every factor is cut at its own 70th / 30th percentile
inside the pool, the top bucket is held long and the bottom bucket short, and a
multi-factor strategy is the equal-weight average of its factor portfolios.

Strategies produced (both in equal weight and in cap weight):

* 三因子 = momentum + low-vol + value
* 四因子 = momentum + low-vol + value + quality

Output: an Excel workbook with the same three sheets as the answer version
(因子收益 / 净值 / 成绩单) plus a 说明 sheet, a markdown summary and a JSON dump.

    python scripts/run_multifactor_buckets.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mf.backtest.buckets import run_factor_buckets  # noqa: E402
from mf.backtest.sleeves import (  # noqa: E402
    daily_from_weights,
    monthly_from_daily,
    summarize_monthly,
)
from mf.data.crsp import month_end_sessions  # noqa: E402
from mf.data.exercise import find_workbook, load_benchmarks  # noqa: E402
from mf.data.loader import load_crsp_compustat  # noqa: E402
from mf.factors.low_vol import low_vol_factor  # noqa: E402
from mf.factors.momentum import momentum_12_1  # noqa: E402
from mf.factors.quality import quality_factor_pit  # noqa: E402
from mf.factors.value import value_factor  # noqa: E402
from mf.risk.filters import liquidity_price_mask  # noqa: E402

FACTORS = ["value", "momentum", "quality", "low_vol"]
LABEL = {"value": "价值", "momentum": "动量", "quality": "质量", "low_vol": "低波动"}
WLABEL = {"equal": "等权", "cap": "市值加权"}
THREE = ["momentum", "low_vol", "value"]
FOUR = ["momentum", "low_vol", "value", "quality"]


# ------------------------------------------------------------------ helpers --

def build_universe(tradable: pd.DataFrame, market_cap: pd.DataFrame,
                   signal_dates: pd.DatetimeIndex, size: int) -> pd.DataFrame:
    """Month-end pool: the ``size`` largest tradable names by that day's cap."""
    out = pd.DataFrame(False, index=signal_dates, columns=tradable.columns)
    for dt in signal_dates:
        if dt not in tradable.index or dt not in market_cap.index:
            continue
        ok = tradable.loc[dt].fillna(False) & market_cap.loc[dt].gt(0)
        out.loc[dt, market_cap.loc[dt].where(ok).nlargest(size).index] = True
    return out


def pool_weights(universe: pd.DataFrame, tradable: pd.DataFrame,
                 market_cap: pd.DataFrame, weighting: str) -> pd.DataFrame:
    w_hist = pd.DataFrame(np.nan, index=universe.index, columns=tradable.columns,
                          dtype="float32")
    for dt in universe.index:
        names = (universe.loc[dt].fillna(False) & tradable.loc[dt].fillna(False))
        names = names[names].index
        if not len(names):
            continue
        if weighting == "cap":
            c = market_cap.loc[dt].reindex(names).astype(float).where(lambda x: x > 0)
            if c.notna().all() and float(c.sum()) > 0:
                w_hist.loc[dt, names] = (c / float(c.sum())).to_numpy(dtype="float32")
                continue
        w_hist.loc[dt, names] = 1.0 / len(names)
    return w_hist


def side_rows(factor: str, side: str, weighting: str) -> str:
    return f"{factor}__{side}__{weighting}"


def label(factor: str, side: str, weighting: str) -> str:
    side_cn = {"long": "多头", "short": "空头", "ls": "多空"}[side]
    return f"{LABEL[factor]}·{side_cn}·{WLABEL[weighting]}"


def combo(monthly: pd.DataFrame, factors: list[str], side: str, weighting: str) -> pd.Series:
    cols = [side_rows(f, side, weighting) for f in factors]
    return monthly[cols].mean(axis=1)


def write_excel(path: Path, returns_table: pd.DataFrame, nav_table: pd.DataFrame,
                score_table: pd.DataFrame, notes: dict) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        returns_table.to_excel(xw, sheet_name="因子收益")
        nav_table.to_excel(xw, sheet_name="净值")
        score_table.to_excel(xw, sheet_name="成绩单", index=False)
        pd.DataFrame({"参数": list(notes), "取值": [str(v) for v in notes.values()]}
                     ).to_excel(xw, sheet_name="说明", index=False)
        for name, frame in (("因子收益", returns_table), ("净值", nav_table)):
            ws = xw.sheets[name]
            ws.column_dimensions["A"].width = 34
            ws.freeze_panes = "B2"
            for col in ws.iter_cols(min_col=2, max_col=ws.max_column):
                ws.column_dimensions[col[0].column_letter].width = 11
        ws = xw.sheets["成绩单"]
        for i, width in enumerate([34, 12, 12, 10, 13, 16], start=1):
            ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = width


# --------------------------------------------------------------------- main --

def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="3F / 4F percentile-bucket backtest.")
    p.add_argument("--start", default="2016-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--universe-size", type=int, default=1000)
    p.add_argument("--long-pct", type=float, default=0.30)
    p.add_argument("--short-pct", type=float, default=0.30)
    p.add_argument("--cost-bps", type=float, default=10.0)
    p.add_argument("--min-price", type=float, default=5.0)
    p.add_argument("--min-adv", type=float, default=1_000_000.0)
    p.add_argument("--min-history", type=int, default=252)
    p.add_argument("--sector-scheme", default="ff48", choices=["gics", "division", "ff48"])
    p.add_argument("--link", default="ccm", choices=["auto", "ccm", "cusip"])
    p.add_argument("--out", default="reports/factor_buckets")
    args = p.parse_args(argv)

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    signal_start = (start.to_period("M") - 1).to_timestamp(how="end").normalize()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading CRSP + Compustat (link={args.link}) ...")
    md = load_crsp_compustat(
        crsp_path=ROOT / "data/processed/crsp_dsf.parquet",
        compustat_path=ROOT / "data/processed/compq.parquet",
        start=args.start, end=args.end,
        # 550 days is enough: the 5y GP/assets growth is read off the filing
        # calendar, not off a shifted daily panel
        warmup_days=550,
        link_overlap_days=30, ttm_quarters=4, fallback_lag_days=180,
        sector_scheme=args.sector_scheme, link_source=args.link, verbose=True,
    )
    diag = md.diagnostics or {}
    print(f"Panel: {md.close.shape[0]} sessions x {md.close.shape[1]} permnos | "
          f"linked fundamentals for {diag.get('fund_permnos')} permnos")

    returns = md.returns
    dates = returns.index
    tradable = liquidity_price_mask(
        md.prices, md.volume, min_price=args.min_price, min_adv_usd=args.min_adv,
        min_history_days=args.min_history,
    )
    signal_dates = month_end_sessions(dates[(dates >= signal_start) & (dates <= end)])
    signal_dates = signal_dates[signal_dates < dates[-1]]
    print(f"Signal dates: {len(signal_dates)} "
          f"({signal_dates[0].date()} .. {signal_dates[-1].date()})")

    universe = build_universe(tradable, md.market_cap, signal_dates, args.universe_size)
    print(f"Pool: {int(universe.sum(axis=1).median())} names/month "
          f"({int(universe.sum(axis=1).min())}..{int(universe.sum(axis=1).max())})")

    print("Building signals ...")
    me = signal_dates
    scores = {
        "value": value_factor(md.close.reindex(me), md.fundamentals, dimension="ART",
                              market_cap=md.market_cap.reindex(me)).reindex(me),
        "momentum": momentum_12_1(md.close, lookback=252, skip=21).reindex(me),
        "quality": quality_factor_pit(
            md.fundamentals, me, md.close.columns, dimension="ART",
            quarters=20, min_years=4.5, zero_debt_coverage=100.0),
        "low_vol": low_vol_factor(
            returns, lookback=250, zombie_zero_frac=0.50,
            sector=md.sector, industry_neutral=md.sector is not None).reindex(me),
    }
    first = me[0]
    for name, panel in scores.items():
        n = int((panel.loc[first].notna() & universe.loc[first]).sum())
        print(f"  {name:<9s} scored {int(panel.loc[first].notna().sum()):>5d} "
              f"names on {first.date()}, {n} of them in the pool")

    print("Running percentile buckets ...")
    book = run_factor_buckets(
        scores, returns, tradable, universe=universe, market_cap=md.market_cap,
        signal_dates=signal_dates, long_pct=args.long_pct, short_pct=args.short_pct,
        weightings=("equal", "cap"), cost_bps_one_way=args.cost_bps,
        first_hold_date=start,
    )
    months = book.monthly.index
    cnt = book.counts.reindex(signal_dates)
    for f in FACTORS:
        print(f"  {f:<9s} long {cnt[f'{f}__long__n'].mean():.0f} / "
              f"short {cnt[f'{f}__short__n'].mean():.0f} names per month")

    # ---------------------------------------------------------- benchmarks --
    rf_all, spy_sheet = load_benchmarks()
    spy_crsp = monthly_from_daily(
        md.benchmark["sprtrn"] if md.benchmark is not None else pd.Series(dtype=float))
    spy = (spy_sheet.dropna() if len(spy_sheet.dropna()) else spy_crsp).rename("spy")
    rf = rf_all.reindex(months).fillna(0.0).rename("rf")
    pool = {
        "pool_ew": monthly_from_daily(
            daily_from_weights(pool_weights(universe, tradable, md.market_cap, "equal"),
                               returns, signal_dates)),
        "pool_cw": monthly_from_daily(
            daily_from_weights(pool_weights(universe, tradable, md.market_cap, "cap"),
                               returns, signal_dates)),
    }

    # ------------------------------------------------------------ assemble --
    table = pd.DataFrame(index=months)
    table["spy"] = spy
    table["rf"] = rf
    table["pool_ew"] = pool["pool_ew"]
    table["pool_cw"] = pool["pool_cw"]

    # strategies first: they are the deliverable
    for side in ("long", "ls"):
        for w in ("equal", "cap"):
            table[f"3F__{side}__{w}"] = combo(book.monthly, THREE, side, w).reindex(months)
            table[f"4F__{side}__{w}"] = combo(book.monthly, FOUR, side, w).reindex(months)
    for f in FACTORS:
        for side in ("long", "short", "ls"):
            for w in ("equal", "cap"):
                table[side_rows(f, side, w)] = book.monthly[side_rows(f, side, w)].reindex(months)

    table = table.dropna(subset=["pool_ew"])

    # ------------------------------------------------------- 因子收益 sheet --
    order = []
    for side in ("long", "ls"):
        for w in ("equal", "cap"):
            for tag, combo_name, factors in (("3F", "三因子", THREE), ("4F", "四因子", FOUR)):
                order.append((f"{combo_name}（{'+'.join(LABEL[f] for f in factors)}）"
                              f"·{'只做多' if side == 'long' else '多空'}·{WLABEL[w]}",
                              f"{tag}__{side}__{w}"))
    order.append(("全部在池股票·等权", "pool_ew"))
    order.append(("全部在池股票·市值加权", "pool_cw"))
    order.append(("SPY", "spy"))
    order.append(("国债（无风险收益率）", "rf"))
    for f in FACTORS:
        for side in ("long", "short", "ls"):
            for w in ("equal", "cap"):
                order.append((label(f, side, w), side_rows(f, side, w)))

    returns_table = pd.DataFrame(
        {lab: table[key] for lab, key in order}).T
    returns_table.index.name = "持有月"
    returns_table.columns = [c.strftime("%Y-%m") for c in returns_table.columns]

    # ------------------------------------------------------------ 成绩单 ----
    def stats_of(key: str, is_ls: bool) -> dict:
        return summarize_monthly(
            table[key], rf=None if is_ls else rf,
            benchmark=None if is_ls else spy,
        )

    rows = []
    def add(label_txt: str, key: str, is_ls: bool) -> None:
        s = stats_of(key, is_ls)
        rows.append({
            "组合": label_txt,
            "年化收益": s.get("cagr"),
            "波动": s.get("ann_vol"),
            "夏普": s.get("sharpe"),
            "最大回撤": s.get("max_drawdown"),
            "相对SPY（年化）": None if is_ls else s.get("excess_cagr_vs_bench"),
        })

    for w in ("equal", "cap"):
        # 多空: compared with the risk-free rate
        for f in FACTORS:
            add(label(f, "ls", w), side_rows(f, "ls", w), True)
        add(f"三因子·多空·{WLABEL[w]}", f"3F__ls__{w}", True)
        add(f"四因子·多空·{WLABEL[w]}", f"4F__ls__{w}", True)
        # 只做多: compared with SPY
        for f in FACTORS:
            add(label(f, "long", w), side_rows(f, "long", w), False)
        add(f"三因子·只做多·{WLABEL[w]}", f"3F__long__{w}", False)
        add(f"四因子·只做多·{WLABEL[w]}", f"4F__long__{w}", False)
        add(f"全部在池股票·{WLABEL[w]}", "pool_ew" if w == "equal" else "pool_cw", False)
    add("SPY", "spy", False)
    score_table = pd.DataFrame(rows).round(4)

    # -------------------------------------------------------------- 净值 ----
    nav_rows = []
    nav_list = [(lab, key, key.endswith("__ls__equal") or key.endswith("__ls__cap"))
                for lab, key in order if key not in ("spy", "rf")]
    for lab, key, is_ls in nav_list:
        ret = table[key].fillna(0.0)
        nav = (1.0 + ret).cumprod()
        dd = nav / nav.cummax().clip(lower=1.0) - 1.0
        excess = ret if is_ls else ret - rf
        nav_rows.append(pd.concat([
            nav.rename(f"{lab}·净值"),
            dd.rename(f"{lab}·回撤"),
            excess.rename(f"{lab}·超额收益"),
        ], axis=1).T)
    nav_table = pd.concat(nav_rows)
    nav_table.columns = returns_table.columns

    notes = {
        "数据": "CRSP 日频 + Compustat 季频 + CCM 链接表",
        "区间": f"{args.start} ~ {args.end}（信号月末，持有次月）",
        "股票池": f"每月末市值前 {args.universe_size} 名美国本土普通股，"
                  f"价格>={args.min_price:.0f}，20日ADV>={args.min_adv:,.0f}，"
                  f"上市满 {args.min_history} 个交易日",
        "分组": f"因子分位前 {args.long_pct:.0%} 做多、后 {args.short_pct:.0%} 做空",
        "策略": "三因子=动量+低波动+价值；四因子=再加质量；各因子组合等权平均",
        "加权": "组合内等权 / 组合内市值加权",
        "成本": f"单边 {args.cost_bps:.0f} bps",
        "基准": "SPY 与 1 个月期国债（练习数据 基准 表）",
        "说明": "多空收益=多头收益−空头收益（逐月相减）；多头超额=多头−国债",
    }

    xlsx = out / "多因子回测结果.xlsx"
    write_excel(xlsx, returns_table, nav_table, score_table, notes)
    score_table.to_csv(out / "成绩单.csv", index=False, encoding="utf-8-sig")
    returns_table.to_csv(out / "因子收益.csv", encoding="utf-8-sig")
    table.rename(columns=lambda c: c).to_csv(out / "月度收益_原始.csv",
                                             encoding="utf-8-sig")

    # ------------------------------------------------------------- 摘要 -----
    s3e, s3c = stats_of("3F__long__equal", False), stats_of("3F__long__cap", False)
    s4e, s4c = stats_of("4F__long__equal", False), stats_of("4F__long__cap", False)
    spy_s = stats_of("spy", False)
    pool_s = stats_of("pool_ew", False)
    lines = [
        "# 三因子 / 四因子回测（CRSP + Compustat + CCM）",
        "",
        f"- 区间：{args.start} ~ {args.end}，共 {len(months)} 个月，月末出信号、持有次月",
        f"- 股票池：每月末市值前 {args.universe_size} 名美国本土普通股（剔除低流动性）",
        f"- 分组：每因子取前 {args.long_pct:.0%} 做多 / 后 {args.short_pct:.0%} 做空，"
        f"因子组合等权平均为策略",
        f"- 成本：单边 {args.cost_bps:.0f} bps",
        "",
        "## 只做多策略（与 SPY 比较）",
        "",
        "| 组合 | 年化 | 波动 | 夏普 | 最大回撤 | 相对 SPY |",
        "|---|---|---|---|---|---|",
        f"| 三因子·组合内等权 | {s3e['cagr']:.2%} | {s3e['ann_vol']:.2%} | {s3e['sharpe']:.3f} "
        f"| {s3e['max_drawdown']:.2%} | {s3e['excess_cagr_vs_bench']:+.2%} |",
        f"| 三因子·组合内市值加权 | {s3c['cagr']:.2%} | {s3c['ann_vol']:.2%} | {s3c['sharpe']:.3f} "
        f"| {s3c['max_drawdown']:.2%} | {s3c['excess_cagr_vs_bench']:+.2%} |",
        f"| 四因子·组合内等权 | {s4e['cagr']:.2%} | {s4e['ann_vol']:.2%} | {s4e['sharpe']:.3f} "
        f"| {s4e['max_drawdown']:.2%} | {s4e['excess_cagr_vs_bench']:+.2%} |",
        f"| 四因子·组合内市值加权 | {s4c['cagr']:.2%} | {s4c['ann_vol']:.2%} | {s4c['sharpe']:.3f} "
        f"| {s4c['max_drawdown']:.2%} | {s4c['excess_cagr_vs_bench']:+.2%} |",
        f"| SPY | {spy_s['cagr']:.2%} | {spy_s['ann_vol']:.2%} | {spy_s['sharpe']:.3f} "
        f"| {spy_s['max_drawdown']:.2%} | 0.00% |",
        f"| 全部在池·等权 | {pool_s['cagr']:.2%} | {pool_s['ann_vol']:.2%} | {pool_s['sharpe']:.3f} "
        f"| {pool_s['max_drawdown']:.2%} | {pool_s['excess_cagr_vs_bench']:+.2%} |",
        "",
        "## 多空策略（与无风险收益比较）",
        "",
        "| 组合 | 年化 | 波动 | 夏普 | 最大回撤 |",
        "|---|---|---|---|---|",
    ]
    for w, wtxt in (("equal", "等权"), ("cap", "市值加权")):
        for combo_name, key in (("三因子", f"3F__ls__{w}"), ("四因子", f"4F__ls__{w}")):
            s = stats_of(key, True)
            lines.append(f"| {combo_name}·{wtxt} | {s['cagr']:.2%} | {s['ann_vol']:.2%} "
                         f"| {s['sharpe']:.3f} | {s['max_drawdown']:.2%} |")
    lines += ["", "## 单因子（多头 / 多空，市值加权）", "",
              "| 因子 | 多头年化 | 多头夏普 | 多空年化 | 多空夏普 |", "|---|---|---|---|---|"]
    for f in FACTORS:
        l = stats_of(side_rows(f, "long", "cap"), False)
        s = stats_of(side_rows(f, "ls", "cap"), True)
        lines.append(f"| {LABEL[f]} | {l['cagr']:.2%} | {l['sharpe']:.3f} "
                     f"| {s['cagr']:.2%} | {s['sharpe']:.3f} |")
    lines += [
        "",
        "## 口径",
        "",
        "- 价值：E/P、B/P、S/P、EBITDA/EV 四项横截面百分位等权平均（PIT：`rdq`，市值用当日 `DlyCap`）。",
        "- 动量：`close(t-21)/close(t-252)-1`，复权价由 `DlyRet` 复利构建。",
        "- 质量：毛利/资产（盈利）、其 5 年复合增速（成长，缺失回退 3 年）、"
        "利息保障倍数 EBIT/利息（安全，零负债按上限 100 计）；三项排名等权平均。",
        "- 低波动：250 日日收益标准差，剔除 250 日内零收益占比 >50% 的僵尸股，"
        "行业内去均值后排名（低波动得分高）。",
        "- 多空组合 = 各因子多头收益 − 空头收益的等权平均；"
        "练习指引的多空组合不含低波动（其多空长期为负），本表按你的要求保留。",
        "- 多头超额 = 多头收益 − 当月国债收益；净值起点 1。",
        "",
        f"## 产物",
        "",
        f"- `{xlsx.relative_to(ROOT)}`（因子收益 / 净值 / 成绩单 / 说明）",
        f"- `{(out / '成绩单.csv').relative_to(ROOT)}`、`{(out / '因子收益.csv').relative_to(ROOT)}`",
        f"- `{(out / '月度收益_原始.csv').relative_to(ROOT)}`（未缩写的列名）",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    stats_json = {
        "config": vars(args),
        "months": len(months),
        "universe_median": int(universe.sum(axis=1).median()),
        "counts": {f: {"long": float(cnt[f"{f}__long__n"].mean()),
                       "short": float(cnt[f"{f}__short__n"].mean())} for f in FACTORS},
        "spy_corr_crsp": float(spy.reindex(spy_crsp.index).corr(spy_crsp)),
        "stats": score_table.set_index("组合").to_dict(orient="index"),
    }
    (out / "stats.json").write_text(
        json.dumps(stats_json, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    # -------------------------------------------------------------- print ---
    print("\n=== 只做多（与 SPY 比） ===")
    for name, s in (("三因子·等权", s3e), ("三因子·市值加权", s3c),
                    ("四因子·等权", s4e), ("四因子·市值加权", s4c),
                    ("SPY", spy_s), ("全部在池·等权", pool_s)):
        print(f"  {name:<16s} cagr {s['cagr']:7.2%}  vol {s['ann_vol']:6.2%}"
              f"  sharpe {s['sharpe']:.3f}  mdd {s['max_drawdown']:7.2%}"
              f"  vsSPY {s.get('excess_cagr_vs_bench') or 0:+.2%}")
    print("\n=== 多空（与无风险比） ===")
    for w, wtxt in (("equal", "等权"), ("cap", "市值加权")):
        for combo_name, key in (("三因子", f"3F__ls__{w}"), ("四因子", f"4F__ls__{w}")):
            s = stats_of(key, True)
            print(f"  {combo_name+'·'+wtxt:<16s} cagr {s['cagr']:7.2%}"
                  f"  vol {s['ann_vol']:6.2%}  sharpe {s['sharpe']:.3f}"
                  f"  mdd {s['max_drawdown']:7.2%}")
    print(f"\nWrote {xlsx.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
