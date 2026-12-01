#!/usr/bin/env python3
"""Export the monthly rebalance book of a backtest run to a formatted workbook.

One workbook per run, five sheets:

* ``月度调仓汇总``  one row per rebalance: holdings, turnover, holding-period
  return vs the equal-weight universe, entries/exits.
* ``持仓明细``      one row per (rebalance, held name) with every factor score.
* ``调仓变动``      entry / exit log, with the score at the time of the trade.
* ``行业权重``      sector weights per rebalance.
* ``说明``          run parameters and headline metrics.

Usage::

    python scripts/export_rebalance.py reports/crsp_4f_fix
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]

SECTOR_ZH = {
    # GICS sectors (Compustat gsector)
    "energy": "能源",
    "materials": "材料",
    "industrials": "工业",
    "consumer_discretionary": "可选消费",
    "consumer_staples": "必选消费",
    "health_care": "医疗保健",
    "financials": "金融",
    "information_technology": "信息技术",
    "communication_services": "通信服务",
    "utilities": "公用事业",
    "real_estate": "房地产",
    # SIC divisions (fallback scheme)
    "agriculture": "农业",
    "mining": "采矿",
    "construction": "建筑",
    "manufacturing_light": "轻制造",
    "manufacturing_heavy": "重制造",
    "transport_utilities": "运输公用",
    "trade": "批发零售",
    "finance": "金融",
    "services": "服务",
    "public": "公共部门",
}

FONT = "Arial"
HEADER_FILL = PatternFill("solid", start_color="1F3864")
HEADER_FONT = Font(name=FONT, bold=True, color="FFFFFF", size=10)
BODY_FONT = Font(name=FONT, size=10)
TITLE_FONT = Font(name=FONT, bold=True, size=12, color="1F3864")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(bottom=THIN)


def _load(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    detail = pd.read_csv(run_dir / "holdings_detail.csv", parse_dates=["date"])
    curve = pd.read_csv(run_dir / "equity_curve.csv", index_col=0, parse_dates=True)
    stats = json.loads((run_dir / "stats.json").read_text(encoding="utf-8"))
    return detail, curve, stats


def _monthly(detail: pd.DataFrame, curve: pd.DataFrame) -> pd.DataFrame:
    dates = sorted(detail["date"].unique())
    port = curve["strategy_ret"]
    bench = curve["benchmark_ew"].pct_change()

    def hold_return(series: pd.Series, start, end) -> float:
        seg = series.loc[(series.index > start) & (series.index <= end)].dropna()
        return float((1.0 + seg).prod() - 1.0) if len(seg) else np.nan

    rows = []
    prev_w = None
    prev_names: set = set()
    for i, dt in enumerate(dates):
        month = detail[detail["date"] == dt]
        w = month.set_index("permno")["weight"]
        names = set(w.index)
        if prev_w is None:
            # building the book from cash: 100% of NAV traded = 50% one-way
            turnover, added, removed = 0.5, names, set()
        else:
            union = w.index.union(prev_w.index)
            turnover = 0.5 * (w.reindex(union).fillna(0.0)
                              - prev_w.reindex(union).fillna(0.0)).abs().sum()
            added, removed = names - prev_names, prev_names - names
        nxt = dates[i + 1] if i + 1 < len(dates) else curve.index[-1]
        pr = hold_return(port, dt, nxt)
        br = hold_return(bench, dt, nxt)
        top = month.sort_values("score_combined", ascending=False).iloc[0]
        rows.append({
            "调仓日期": pd.Timestamp(dt),
            "持仓数": len(month),
            "单边换手": turnover,
            "持有期收益": pr,
            "等权全域基准": br,
            "超额收益": pr - br,
            "新增": len(added),
            "剔除": len(removed),
            "组合内最高分": float(top["score_combined"]),
            "最高分个股": str(top["ticker"]),
            "期末权益": float(curve["strategy"].loc[:nxt].iloc[-1]),
        })
        prev_w, prev_names = w, names
    return pd.DataFrame(rows)


def _changes(detail: pd.DataFrame) -> pd.DataFrame:
    dates = sorted(detail["date"].unique())
    prev: dict = {}
    rows = []
    for dt in dates:
        month = detail[detail["date"] == dt]
        cur = month.set_index("permno")
        cur_names = set(cur.index)
        for p in sorted(cur_names - set(prev)):
            r = cur.loc[p]
            rows.append({"调仓日期": pd.Timestamp(dt), "动作": "买入", "代码": r["ticker"],
                         "PERMNO": p, "行业": r["sector"], "权重": r["weight"],
                         "综合分": r["score_combined"],
                         "价值分": r.get("score_value", np.nan),
                         "动量分": r.get("score_momentum", np.nan),
                         "低波分": r.get("score_low_vol", np.nan),
                         "质量分": r.get("score_quality", np.nan)})
        for p in sorted(set(prev) - cur_names):
            r = prev[p]
            rows.append({"调仓日期": pd.Timestamp(dt), "动作": "卖出", "代码": r["ticker"],
                         "PERMNO": p, "行业": r["sector"], "权重": 0.0,
                         "综合分": np.nan, "价值分": np.nan, "动量分": np.nan,
                         "低波分": np.nan, "质量分": np.nan})
        prev = {p: cur.loc[p] for p in cur_names}
    return pd.DataFrame(rows)


def _sector_weights(detail: pd.DataFrame) -> pd.DataFrame:
    sec = (detail.pivot_table(index="date", columns="sector", values="weight",
                              aggfunc="sum")
           .fillna(0.0).sort_index())
    return sec.loc[:, sec.iloc[-1].sort_values(ascending=False).index]


def _write_table(ws, df: pd.DataFrame, fmts: dict[str, str], start_row: int = 1,
                 freeze: str = "A3") -> int:
    for j, col in enumerate(df.columns, start=1):
        cell = ws.cell(row=start_row, column=j, value=col)
        cell.font, cell.fill = HEADER_FONT, HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, row in enumerate(df.itertuples(index=False), start=start_row + 1):
        for j, val in enumerate(row, start=1):
            cell = ws.cell(row=i, column=j, value=val)
            cell.font, cell.border = BODY_FONT, BORDER
            fmt = fmts.get(df.columns[j - 1])
            if fmt:
                cell.number_format = fmt
            if isinstance(val, (int, float, np.floating)):
                cell.alignment = Alignment(horizontal="right")
            elif isinstance(val, pd.Timestamp):
                cell.number_format = "yyyy-mm-dd"
                cell.alignment = Alignment(horizontal="center")
    for j, col in enumerate(df.columns, start=1):
        width = max(len(str(col)) * 1.6, 10)
        ws.column_dimensions[get_column_letter(j)].width = min(width, 26)
    if len(df):
        ws.auto_filter.ref = (f"A{start_row}:"
                             f"{get_column_letter(len(df.columns))}{start_row + len(df)}")
        ws.freeze_panes = freeze
    return start_row + len(df) + 1


def _write_info(ws, run_dir: Path, stats: dict, detail: pd.DataFrame) -> None:
    factors = [c.removeprefix("score_") for c in detail.columns
               if c.startswith("score_") and c != "score_combined"]
    lines = [
        ("回测目录", str(run_dir.relative_to(ROOT))),
        ("因子", ", ".join(factors)),
        ("区间", f"{stats.get('start')} ~ {stats.get('end')} ({stats.get('years')} 年)"),
        ("持股数 / 权重", f"{int(detail.groupby('date').size().iloc[0])} 只，等权 1/n"),
        ("调仓频率", "月末（每月最后一个交易日收盘调仓）"),
        ("分数口径", "各因子为当日横截面百分位排名（0~1，越高越好），综合分为加权平均"),
        ("分数门槛", "所有启用因子都必须有数据（min_coverage = 1.0），否则不参与选股"),
        ("行业上限", "选股阶段每行业 ≤ floor(35% × n) 只，不做事后权重压缩"),
        ("成本", "10 bps 单边，已计入「持有期收益」"),
        ("换手口径", "单边 = 0.5 × Σ|Δw|；首个调仓期按从空仓建仓计 50%"),
        ("行业映射(上)", "；".join(f"{k}={v}" for k, v in list(SECTOR_ZH.items())[:5])),
        ("行业映射(下)", "；".join(f"{k}={v}" for k, v in list(SECTOR_ZH.items())[5:])),
        ("表格说明", "「持有期」= 本期末调仓后到下一次调仓的收益；最后一期尚未产生持有期收益"),
        ("表格说明", "「合计」行按持有期逐期复合，与下方按日净值统计的累计收益略有差异"),
        ("", ""),
        ("累计收益", stats.get("total_return")),
        ("CAGR", stats.get("cagr")),
        ("年化波动", stats.get("ann_vol")),
        ("Sharpe", stats.get("sharpe")),
        ("最大回撤", stats.get("max_drawdown")),
        ("Calmar", stats.get("calmar")),
        ("年化单边换手", stats.get("avg_turnover_one_way")),
        ("IC 均值", stats.get("ic_mean")),
        ("IC IR", stats.get("ic_ir")),
        ("信息比率 vs 等权全域", stats.get("information_ratio")),
    ]
    ws["A1"] = "月度调仓导出说明"
    ws["A1"].font = TITLE_FONT
    for i, (k, v) in enumerate(lines, start=3):
        ws.cell(row=i, column=1, value=k).font = Font(name=FONT, size=10, bold=True)
        c = ws.cell(row=i, column=2, value=v)
        c.font = BODY_FONT
        if k in ("累计收益", "CAGR", "年化波动", "最大回撤", "年化单边换手"):
            c.number_format = "0.0%"
        elif k in ("Sharpe", "Calmar", "IC 均值", "IC IR", "信息比率 vs 等权全域"):
            c.number_format = "0.000"
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 60


def export(run_dir: Path) -> Path:
    detail, curve, stats = _load(run_dir)
    detail["sector"] = detail["sector"].map(lambda s: SECTOR_ZH.get(s, s))
    summary = _monthly(detail, curve)
    changes = _changes(detail)
    sectors = _sector_weights(detail)

    holdings = detail.copy()
    rename = {"date": "调仓日期", "rank": "排名", "ticker": "代码", "permno": "PERMNO",
              "sector": "行业", "weight": "权重", "price": "价格",
              "score_momentum": "动量分", "score_low_vol": "低波分",
              "score_value": "价值分", "score_quality": "质量分",
              "score_combined": "综合分"}
    holdings = holdings.rename(columns=rename)
    order = ["调仓日期", "排名", "代码", "PERMNO", "行业", "权重", "价格",
             "动量分", "低波分", "价值分", "质量分", "综合分"]
    holdings = holdings[[c for c in order if c in holdings.columns]]

    wb = Workbook()
    ws = wb.active
    ws.title = "月度调仓汇总"
    last = _write_table(ws, summary, {
        "单边换手": "0.0%", "持有期收益": "0.0%", "等权全域基准": "0.0%",
        "超额收益": "0.0%", "组合内最高分": "0.000", "期末权益": "#,##0",
    })
    # values, not formulas: openpyxl cannot cache results and the recalc helper
    # is Unix-only, so a formula row would show blanks until someone opens it
    total_row = last
    total = float((1 + summary["持有期收益"]).prod() - 1)
    bench_total = float((1 + summary["等权全域基准"]).prod() - 1)
    totals = {
        "调仓日期": "合计 / 平均",
        "持仓数": round(float(summary["持仓数"].mean()), 1),
        "单边换手": float(summary["单边换手"].mean()),
        "持有期收益": total,
        "等权全域基准": bench_total,
        "超额收益": (1 + total) / (1 + bench_total) - 1,
        "新增": int(summary["新增"].sum()),
        "剔除": int(summary["剔除"].sum()),
        "组合内最高分": float(summary["组合内最高分"].max()),
        "期末权益": float(summary["期末权益"].iloc[-1]),
    }
    for j, col in enumerate(summary.columns, start=1):
        if col not in totals:
            continue
        c = ws.cell(row=total_row, column=j, value=totals[col])
        c.font = Font(name=FONT, size=10, bold=True)
        fmt = {"单边换手": "0.0%", "持有期收益": "0.0%", "等权全域基准": "0.0%",
               "超额收益": "0.0%", "持仓数": "0.0"}.get(col)
        if fmt:
            c.number_format = fmt

    ws2 = wb.create_sheet("持仓明细")
    _write_table(ws2, holdings, {
        "权重": "0.00%", "价格": "#,##0.00", "动量分": "0.000", "低波分": "0.000",
        "价值分": "0.000", "质量分": "0.000", "综合分": "0.000", "排名": "0",
    }, freeze="C3")

    ws3 = wb.create_sheet("调仓变动")
    _write_table(ws3, changes, {"权重": "0.00%", "综合分": "0.000", "价值分": "0.000",
                                "动量分": "0.000", "低波分": "0.000", "质量分": "0.000"},
                 freeze="C3")

    ws4 = wb.create_sheet("行业权重")
    sec = sectors.reset_index().rename(columns={"date": "调仓日期", "index": "调仓日期"})
    _write_table(ws4, sec,
                 {c: "0.0%" for c in sectors.columns}, freeze="B3")

    ws5 = wb.create_sheet("说明")
    _write_info(ws5, run_dir, stats, detail)

    out = run_dir / "rebalance_detail.xlsx"
    wb.save(out)
    print(f"{run_dir.name}: {len(summary)} 期, {len(holdings)} 条持仓, "
          f"{len(changes)} 条调仓记录 -> {out.relative_to(ROOT)}")
    print(f"  累计收益(逐期复合) {total:.2%}, 基准 {bench_total:.2%}")
    return out


def main(argv: list[str]) -> None:
    targets = [Path(a) for a in argv] or [
        ROOT / "reports" / "crsp_3f_n30_fix", ROOT / "reports" / "crsp_4f_fix"]
    for t in targets:
        export(t if t.is_absolute() else ROOT / t)


if __name__ == "__main__":
    main(sys.argv[1:])
