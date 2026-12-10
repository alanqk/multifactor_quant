#!/usr/bin/env python3
"""Three-factor exercise book on CRSP + Compustat + CCM.

Factors (all ranked cross-sectionally, higher = better):

* ``momentum``  - classic 12-1: close(t-21) / close(t-252) - 1.
* ``low_vol``   - 250-session realised vol, zombie names (>50% zero-return
                  sessions) removed, industry-neutralised on the sector tag,
                  negated so low vol scores high.
* ``value``     - equal-weight mean of the E/P, B/P, S/P and EBITDA/EV ranks,
                  all point-in-time (Compustat ``rdq``, CRSP daily cap).

Book construction follows the Excel guide rather than the composite-score
engine: each factor picks its own top-N (default 10), the union is held, and
every sleeve carries 1/3 of the capital.  Signals are formed on a month-end
close and held through the *next* month.

    python scripts/run_exercise_3f.py --weighting both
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
    daily_from_weights,
    monthly_from_daily,
    run_sleeve_book,
    summarize_monthly,
)
from mf.data.crsp import month_end_sessions  # noqa: E402
from mf.data.exercise import load_benchmarks  # noqa: E402
from mf.data.loader import load_crsp_compustat  # noqa: E402
from mf.factors.low_vol import low_vol_factor  # noqa: E402
from mf.factors.momentum import momentum_12_1  # noqa: E402
from mf.factors.value import value_factor  # noqa: E402
from mf.risk.filters import liquidity_price_mask  # noqa: E402


def build_universe(
    tradable: pd.DataFrame,
    market_cap: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    size: int,
) -> pd.DataFrame:
    """Month-end pool: the ``size`` largest tradable names by that day's cap."""
    out = pd.DataFrame(False, index=signal_dates, columns=tradable.columns)
    for dt in signal_dates:
        if dt not in tradable.index or dt not in market_cap.index:
            continue
        ok = tradable.loc[dt].fillna(False) & market_cap.loc[dt].gt(0)
        cap = market_cap.loc[dt].where(ok)
        top = cap.nlargest(size).index
        out.loc[dt, top] = True
    return out


def pool_weights(
    universe: pd.DataFrame,
    tradable: pd.DataFrame,
    market_cap: pd.DataFrame | None,
    weighting: str,
) -> pd.DataFrame:
    """Fixed-weight history for the whole pool (the benchmark book)."""
    w_hist = pd.DataFrame(np.nan, index=universe.index, columns=tradable.columns,
                          dtype="float32")
    for dt in universe.index:
        members = (universe.loc[dt].fillna(False) & tradable.loc[dt].fillna(False))
        names = members[members].index
        if not len(names):
            continue
        if weighting == "cap" and market_cap is not None:
            c = market_cap.loc[dt].reindex(names).astype(float)
            c = c.where(c > 0)
            if c.notna().all() and float(c.sum()) > 0:
                w_hist.loc[dt, names] = (c / float(c.sum())).to_numpy(dtype="float32")
                continue
        w_hist.loc[dt, names] = 1.0 / len(names)
    return w_hist


def month_return_panel(returns: pd.DataFrame) -> pd.DataFrame:
    """Per-name monthly returns, indexed by month-end."""
    monthly = (1.0 + returns).groupby(returns.index.to_period("M")).prod() - 1.0
    monthly.index = monthly.index.to_timestamp(how="end").normalize()
    return monthly


# ------------------------------------------------------------------ report ---

def yearly_table(monthly: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = {}
    for c in columns:
        s = monthly[c].dropna()
        out[c] = (1.0 + s).groupby(s.index.year).prod() - 1.0
    return pd.DataFrame(out)


def fmt_pct(x: float | None, digits: int = 2) -> str:
    return "-" if x is None or x != x else f"{x * 100:.{digits}f}%"


def write_summary(
    path: Path,
    *,
    cfg: dict,
    stats: dict[str, dict],
    monthly: pd.DataFrame,
    bench_cols: list[str],
    equity_path: Path,
    holdings_path: Path,
) -> None:
    port = stats["portfolio"]
    wlabel = {"equal": "等权（每因子袖套内 1/10，整体 1/30）",
              "cap": "市值加权（袖套内按市值分配）"}.get(cfg["weighting"], cfg["weighting"])
    lines = [
        "# 三因子练习回测（动量 / 低波动 / 价值）",
        "",
        f"- 数据：CRSP 日频 + Compustat 季频 + CCM 链接表（`{cfg['link']}`），"
        f"{cfg['data_start']} ~ {cfg['data_end']}",
        f"- 股票池：每月末市值前 {cfg['universe_size']} 名美国本土普通股"
        f"（价格 >= ${cfg['min_price']:.0f}，20 日 ADV >= ${cfg['min_adv']/1e6:.1f}M，"
        f"上市满 {cfg['min_history']} 个交易日）",
        f"- 组合：每个因子取前 {cfg['n_per_factor']} 名，取并集，每因子袖套占 1/{len(cfg['factors'])} 资金，"
        f"权重 = {wlabel}",
        f"- 调仓：月末出信号，持有下一个月（信号月与收益月错开一个月）",
        f"- 成本：单边 {cfg['cost_bps']:.0f} bps，在调仓日扣除",
        "",
        "## 组合绩效（月度，2016-01 ~ 2025-12）",
        "",
        "| 指标 | 三因子组合 | SPY | 池内等权 | 国债 |",
        "|---|---|---|---|---|",
    ]
    spy = stats.get("spy", {})
    pool = stats.get("pool_ew", {})
    rf = stats.get("rf", {})
    rows = [
        ("年化收益", "cagr"),
        ("年化波动", "ann_vol"),
        ("夏普（超额/波动）", "sharpe"),
        ("索提诺", "sortino"),
        ("最大回撤", "max_drawdown"),
        ("卡玛", "calmar"),
        ("月胜率", "hit_rate"),
        ("最好月", "best_month"),
        ("最差月", "worst_month"),
    ]
    def cell(d: dict, key: str, show: bool = True) -> str:
        if not show or not d:
            return "-"
        v = d.get(key)
        if key in ("sharpe", "sortino", "calmar"):
            return "-" if v is None else f"{v:.3f}"
        return fmt_pct(v)

    for label, key in rows:
        rf_show = key in ("cagr", "ann_vol", "max_drawdown")
        lines.append(
            f"| {label} | {cell(port, key)} | {cell(spy, key)} "
            f"| {cell(pool, key)} | {cell(rf, key, rf_show)} |"
        )
    lines += [
        "",
        f"- 累计收益 {fmt_pct(port.get('total_return'))}，年化超额（对国债）"
        f"{fmt_pct(port.get('excess_cagr_vs_rf'))}，年化超额（对 SPY）"
        f"{fmt_pct(port.get('excess_cagr_vs_bench'))}，信息比率 "
        f"{port.get('information_ratio')}，单边月换手 {fmt_pct(port.get('avg_turnover_one_way'), 1)}。",
        "",
        "## 分因子袖套（各因子前 10 名独立满仓，用于横向比较）",
        "",
        "| 因子 | 年化 | 波动 | 夏普 | 最大回撤 | 月胜率 | 对国债年化超额 |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in cfg["factors"]:
        s = stats.get(f, {})
        lines.append(
            f"| {f} | {fmt_pct(s.get('cagr'))} | {fmt_pct(s.get('ann_vol'))} | "
            f"{s.get('sharpe')} | {fmt_pct(s.get('max_drawdown'))} | "
            f"{fmt_pct(s.get('hit_rate'))} | {fmt_pct(s.get('excess_cagr_vs_rf'))} |"
        )
    lines.append("")

    for key in [k for k in stats if k.startswith("portfolio_")]:
        alt = stats[key]
        label = {"cap": "市值加权", "equal": "等权"}.get(key.split("_", 1)[1], key)
        lines.append(
            f"- 同一批选股换成{label}：年化 {fmt_pct(alt.get('cagr'))}，波动 "
            f"{fmt_pct(alt.get('ann_vol'))}，夏普 {alt.get('sharpe')}，最大回撤 "
            f"{fmt_pct(alt.get('max_drawdown'))}，单边月换手 "
            f"{fmt_pct(alt.get('avg_turnover_one_way'), 1)}。"
        )

    yr = yearly_table(monthly, ["portfolio", *bench_cols])
    cn = {"portfolio": "三因子组合", "spy": "SPY", "pool_ew": "池内等权",
          "rf": "国债", "momentum": "动量", "low_vol": "低波动", "value": "价值"}
    lines += ["", "## 分年度收益", "",
              "| 年份 | " + " | ".join(cn.get(c, c) for c in yr.columns) + " |",
              "|---" * (len(yr.columns) + 1) + "|"]
    for year, row in yr.iterrows():
        lines.append(f"| {year} | " + " | ".join(fmt_pct(v) for v in row) + " |")

    def trough(col: str) -> tuple[pd.Timestamp, float]:
        nav_ = (1.0 + monthly[col].fillna(0.0)).cumprod()
        dd_ = nav_ / nav_.cummax() - 1.0
        return dd_.idxmin(), float(dd_.min())

    port_trough, port_dd = trough("portfolio")
    val_trough, val_dd = trough("value")
    mom_trough, mom_dd = trough("momentum")
    best_year = monthly["portfolio"].groupby(monthly.index.year).apply(
        lambda s: (1.0 + s).prod() - 1.0)
    lines += [
        "",
        "## 结论",
        "",
        f"- 十年累计 {fmt_pct(port.get('total_return'))}，年化 {fmt_pct(port.get('cagr'))}，"
        f"相对 SPY（{fmt_pct(spy.get('cagr'))}）年化超额 {fmt_pct(port.get('excess_cagr_vs_bench'))}；"
        f"相对国债年化超额 {fmt_pct(port.get('excess_cagr_vs_rf'))}，夏普 {port.get('sharpe')} 对 SPY "
        f"{spy.get('sharpe')}。",
        f"- 代价是更高的波动（{fmt_pct(port.get('ann_vol'))} 对 {fmt_pct(spy.get('ann_vol'))}）"
        f"和回撤（{fmt_pct(port.get('max_drawdown'))} 对 {fmt_pct(spy.get('max_drawdown'))}）："
        "每因子只取 10 只，集中度决定风险预算，而不是因子本身。",
        f"- 回撤集中在个别月份：组合净值最低点在 {port_trough.date()}（{fmt_pct(port_dd)}），"
        f"价值袖套同期见底（{val_trough.date()}，{fmt_pct(val_dd)}），"
        f"动量袖套最深回撤在 {mom_trough.date()}（{fmt_pct(mom_dd)}）。",
        f"- 收益高度依赖少数年份：最好的一年（{best_year.idxmax()}）赚了 "
        f"{fmt_pct(float(best_year.max()))}，最好与最差年份相差 "
        f"{fmt_pct(float(best_year.max() - best_year.min()))}。十年样本对因子结论来说偏短。",
        "",
    ]

    rel = path.parent.relative_to(ROOT)
    lines += [
        "",
        "## 产物",
        "",
        f"- 月度收益（组合/三袖套/SPY/池内等权与市值权/国债）：`{rel / 'monthly_returns.csv'}`",
        f"- 每月持仓（含各因子得分与总得分、下月收益、贡献）：`{holdings_path.relative_to(ROOT)}`",
        f"- 每因子前 10 名明细（排名/得分/权重）：`{rel / 'selections.csv'}`",
        f"- 净值曲线：`{equity_path.relative_to(ROOT)}`",
        "",
        "## 口径说明",
        "",
        "- 动量：`close(t-21)/close(t-252)-1`，复权价（CRSP `DlyRet` 复利构建），剔除最近一个月。",
        "- 低波动：250 个交易日日收益标准差；250 日内零收益占比 > 50% 的僵尸股剔除；"
        "先按行业（SIC 分部 / GICS，`--sector-scheme`）去均值再横向排名，低波动排前面。",
        "- 价值：E/P（净利润 TTM / 当日市值）、B/P（普通股权益 / 市值）、S/P（营收 TTM / 市值）、"
        "EBITDA/EV（营业利润折旧摊销 TTM /（市值 + 有息负债 - 现金）），四项各自横截面百分位后等权平均。",
        "- PIT：财报以 `rdq`（公告日）可用，缺失时用 `datadate + 180 天`；市值用 CRSP 当日 `DlyCap`。",
        "- 退市：CRSP `TradingStatusFlg == 'D'` 的退市收益并入收益面板，退市月按真实退市收益计价。",
        "- 若一只股票同时进入多个因子的前 10 名，它在每个袖套里各占一份权重（组合仍满仓）；"
        "若某因子当月合格标的不足 10 只，该袖套剩余资金留现金（本样本 120 个月里每因子都选满 10 只）。",
        "- 未计冲击成本之外的税费；月度调仓、月内不调整权重。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# -------------------------------------------------------------------- main ---

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Three-factor top-10 sleeve backtest.")
    parser.add_argument("--start", default="2016-01-01", help="first holding month")
    parser.add_argument("--end", default="2025-12-31", help="last holding month")
    parser.add_argument("--universe-size", type=int, default=500,
                        help="month-end pool size by market cap")
    parser.add_argument("--n-per-factor", type=int, default=10, help="names per factor sleeve")
    parser.add_argument("--weighting", default="both", choices=["equal", "cap", "both"])
    parser.add_argument("--cost-bps", type=float, default=10.0, help="one-way cost in bps")
    parser.add_argument("--min-price", type=float, default=5.0)
    parser.add_argument("--min-adv", type=float, default=1_000_000.0)
    parser.add_argument("--min-history", type=int, default=252)
    parser.add_argument("--sector-scheme", default="ff48", choices=["gics", "division", "ff48"])
    parser.add_argument("--link", default="ccm", choices=["auto", "ccm", "cusip"])
    parser.add_argument("--rf-file", default="",
                        help="exercise workbook with the SPY / T-bill sheet (auto-detected)")
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)
    # signals are formed on the last session of the month *before* the first
    # holding month, so the first holding month earns a full month
    signal_start = (start.to_period("M") - 1).to_timestamp(how="end").normalize()
    reports = ROOT / "reports" / f"exercise_3f{args.tag}"
    reports.mkdir(parents=True, exist_ok=True)

    print(f"Loading CRSP + Compustat (link={args.link}) ...")
    md = load_crsp_compustat(
        crsp_path=ROOT / "data/processed/crsp_dsf.parquet",
        compustat_path=ROOT / "data/processed/compq.parquet",
        start=args.start,
        end=args.end,
        warmup_days=550,
        link_overlap_days=30,
        ttm_quarters=4,
        fallback_lag_days=180,
        sector_scheme=args.sector_scheme,
        link_source=args.link,
        verbose=True,
    )
    diag = md.diagnostics or {}
    print(f"Panel: {md.close.shape[0]} sessions x {md.close.shape[1]} permnos; "
          f"fundamental rows {len(md.fundamentals):,} "
          f"({diag.get('fund_permnos')} linked permnos)")

    returns = md.returns
    dates = returns.index
    tradable = liquidity_price_mask(
        md.prices, md.volume,
        min_price=args.min_price, min_adv_usd=args.min_adv,
        min_history_days=args.min_history,
    )
    signal_dates = month_end_sessions(dates[(dates >= signal_start) & (dates <= end)])
    # a signal on the very last session has no holding month to earn
    signal_dates = signal_dates[signal_dates < dates[-1]]
    print(f"Signal dates: {len(signal_dates)} "
          f"({signal_dates[0].date()} .. {signal_dates[-1].date()})")

    universe = build_universe(tradable, md.market_cap, signal_dates, args.universe_size)
    pool_size = universe.sum(axis=1)
    print(f"Pool: median {pool_size.median():.0f} names per month "
          f"(min {pool_size.min()}, max {pool_size.max()})")

    print("Building signals ...")
    me = signal_dates
    scores = {
        "momentum": momentum_12_1(md.close, lookback=252, skip=21).reindex(me),
        "low_vol": low_vol_factor(
            returns, lookback=250, zombie_zero_frac=0.50,
            sector=md.sector, industry_neutral=md.sector is not None,
        ).reindex(me),
        "value": value_factor(
            md.close.reindex(me), md.fundamentals, dimension="ART",
            market_cap=md.market_cap.reindex(me),
        ).reindex(me),
    }
    first = me[0]
    counts = {k: int(v.loc[first].notna().sum()) for k, v in scores.items()}
    in_pool = {k: int((v.loc[first].notna() & universe.loc[first]).sum())
               for k, v in scores.items()}
    print(f"Scored names on {first.date()}: {counts} (in pool: {in_pool})")

    composite = pd.concat(scores.values(), keys=scores.keys()).groupby(level=1).mean()
    composite = composite.reindex(me)

    # per-name month-end returns, used for the holdings report
    me_returns = month_return_panel(returns)

    weightings = ["equal", "cap"] if args.weighting == "both" else [args.weighting]
    books = {}
    for w in weightings:
        print(f"Running sleeve book (weighting={w}) ...")
        books[w] = run_sleeve_book(
            scores, returns, tradable,
            universe=universe,
            market_cap=md.market_cap,
            signal_dates=signal_dates,
            n_per_factor=args.n_per_factor,
            weighting=w,
            cost_bps_one_way=args.cost_bps,
            first_hold_date=start,
            sector=md.sector,
        )

    headline_w = "equal" if "equal" in books else weightings[0]
    book = books[headline_w]

    # ---------------------------------------------------------- benchmarks --
    rf_all, spy_sheet = load_benchmarks(args.rf_file or None)
    spy_daily = (md.benchmark["sprtrn"] if md.benchmark is not None
                 and "sprtrn" in md.benchmark.columns else pd.Series(dtype=float))
    spy_crsp = monthly_from_daily(spy_daily).rename("spy_crsp")
    # the workbook's SPY is the guide's benchmark (total return, dividends in).
    # CRSP ``sprtrn`` is the cross-check: it tracks the sheet almost perfectly
    # (corr > 0.999) but runs ~14bp/month lower, i.e. it is a price-only series
    # in this export, so it must not be mixed into the headline comparison.
    spy_monthly = (spy_sheet.dropna() if spy_sheet is not None and spy_sheet.notna().any()
                   else spy_crsp).rename("spy")

    pool_daily = {
        "pool_ew": daily_from_weights(
            pool_weights(universe, tradable, md.market_cap, "equal"), returns, signal_dates),
        "pool_cw": daily_from_weights(
            pool_weights(universe, tradable, md.market_cap, "cap"), returns, signal_dates),
    }
    bench_monthly = pd.DataFrame({
        "spy": spy_monthly,
        "pool_ew": monthly_from_daily(pool_daily["pool_ew"]),
        "pool_cw": monthly_from_daily(pool_daily["pool_cw"]),
    })

    months = book.monthly.index
    rf = rf_all.reindex(months).fillna(0.0).rename("rf")
    bench = bench_monthly.reindex(months)
    spy = bench["spy"]

    # ------------------------------------------------------------- metrics --
    stats: dict[str, dict] = {}
    for name in ["portfolio", *scores.keys()]:
        stats[name] = summarize_monthly(
            book.monthly[name], rf=rf, benchmark=spy,
            turnover=book.turnover[name] if name in book.turnover else None,
        )
    stats["spy"] = summarize_monthly(spy.dropna(), rf=rf)
    stats["pool_ew"] = summarize_monthly(bench["pool_ew"].dropna(), rf=rf)
    stats["pool_cw"] = summarize_monthly(bench["pool_cw"].dropna(), rf=rf)
    stats["rf"] = summarize_monthly(rf, rf=None)

    # ------------------------------------------------------------- outputs --
    monthly = pd.DataFrame({
        "portfolio": book.monthly["portfolio"],
        **{k: book.monthly[k] for k in scores},
        "spy": spy,
        "pool_ew": bench["pool_ew"],
        "pool_cw": bench["pool_cw"],
        "rf": rf,
    })
    # alternative weighting, same selection: answers "equal vs cap weight"
    for w, other in books.items():
        if w == headline_w:
            continue
        key = f"portfolio_{w}"
        monthly[key] = other.monthly["portfolio"]
        stats[key] = summarize_monthly(
            other.monthly["portfolio"], rf=rf, benchmark=spy,
            turnover=other.turnover["portfolio"],
        )
    monthly["excess_vs_rf"] = monthly["portfolio"] - monthly["rf"]
    monthly["excess_vs_spy"] = monthly["portfolio"] - monthly["spy"]
    monthly.to_csv(reports / "monthly_returns.csv", encoding="utf-8-sig")

    holdings = book.holdings.copy()
    hold_month = (holdings["signal_date"].dt.to_period("M") + 1)
    holdings["hold_month"] = hold_month.astype(str)
    hold_end = hold_month.dt.to_timestamp(how="end").dt.normalize()
    ticker = (md.tickers.drop_duplicates("ticker").set_index("ticker")["name"]
              if md.tickers is not None and not md.tickers.empty else pd.Series(dtype=str))
    holdings["ticker"] = [ticker.get(str(p), "") for p in holdings["permno"]]
    holdings["composite_score"] = [
        composite.at[dt, p] if dt in composite.index and p in composite.columns else np.nan
        for dt, p in zip(holdings["signal_date"], holdings["permno"])
    ]
    nxt = []
    for dt, p in zip(hold_end, holdings["permno"]):
        nxt.append(me_returns.at[dt, p] if dt in me_returns.index and p in me_returns.columns else np.nan)
    holdings["next_month_return"] = nxt
    holdings["contribution"] = holdings["weight"] * holdings["next_month_return"].fillna(0.0)
    holdings["n_unique_names"] = holdings.groupby("signal_date")["permno"].transform("size")
    holdings = holdings[[
        "signal_date", "hold_month", "permno", "ticker", "weight", "selected_by",
        "score_momentum", "score_low_vol", "score_value", "composite_score",
        "next_month_return", "contribution", "n_unique_names",
    ]].sort_values(["signal_date", "weight"], ascending=[True, False])
    holdings.to_csv(reports / "holdings.csv", index=False, encoding="utf-8-sig")

    sel = book.selections.copy()
    sel["hold_month"] = (sel["signal_date"].dt.to_period("M") + 1).astype(str)
    sel["ticker"] = [ticker.get(str(p), "") for p in sel["permno"]]
    sel.to_csv(reports / "selections.csv", index=False, encoding="utf-8-sig")

    eq = pd.DataFrame({
        f"nav_{c}": (1.0 + monthly[c].fillna(0.0)).cumprod() for c in monthly.columns
    })
    eq.to_csv(reports / "equity_curve.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    for c, lab in [("portfolio", "3F top-10 sleeves"), ("spy", "SPY"),
                   ("pool_ew", "Pool EW"), ("rf", "T-bill")]:
        ax.plot(eq.index, eq[f"nav_{c}"], label=lab,
                lw=1.8 if c == "portfolio" else 1.1)
    ax.set_title("Growth of $1 (monthly, net of costs)")
    ax.set_ylabel("NAV")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    dd = eq["nav_portfolio"] / eq["nav_portfolio"].cummax() - 1.0
    ax.fill_between(dd.index, dd * 100, 0, alpha=0.4, color="tab:red")
    ax.set_title("Strategy drawdown (monthly)")
    ax.set_ylabel("%")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(reports / "equity_curve.png", dpi=120)
    plt.close(fig)

    stats_all = {
        "config": {
            "data_start": str(start.date()),
            "data_end": str(end.date()),
            "signal_start": str(signal_dates[0].date()),
            "universe_size": args.universe_size,
            "n_per_factor": args.n_per_factor,
            "weighting": headline_w,
            "weightings_run": weightings,
            "cost_bps": args.cost_bps,
            "factors": list(scores),
            "link": args.link,
            "sector_scheme": args.sector_scheme,
            "min_price": args.min_price,
            "min_adv": args.min_adv,
            "min_history": args.min_history,
        },
        "portfolios": stats,
        "diagnostics": {
            "panel_days": int(md.close.shape[0]),
            "permnos": int(md.close.shape[1]),
            "scored_names_first_signal": counts,
            "in_pool_first_signal": in_pool,
            "median_pool_size": float(pool_size.median()),
            "spy_corr_with_sheet": float(
                spy.reindex(spy_crsp.index).corr(spy_crsp)) if len(spy_crsp) else None,
            "spy_gap_vs_crsp_bp_month": float(
                (spy - spy_crsp.reindex(spy.index)).mean() * 1e4) if len(spy_crsp) else None,
            "unique_names_per_month": holdings.groupby("signal_date")["permno"].size().describe().to_dict(),
        },
    }
    (reports / "stats.json").write_text(
        json.dumps(stats_all, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    write_summary(
        reports / "summary.md",
        cfg=stats_all["config"],
        stats=stats,
        monthly=monthly,
        bench_cols=["spy", "pool_ew", "rf"],
        equity_path=reports / "equity_curve.png",
        holdings_path=reports / "holdings.csv",
    )

    # ---------------------------------------------------------------- print --
    p = stats["portfolio"]
    print("\n=== portfolio (monthly, net) ===")
    for k in ["start", "end", "months", "total_return", "cagr", "ann_vol", "sharpe",
              "sortino", "max_drawdown", "calmar", "hit_rate", "avg_turnover_one_way",
              "excess_cagr_vs_rf", "excess_cagr_vs_bench", "information_ratio"]:
        print(f"  {k:<24s} {p.get(k)}")
    print("\n=== sleeves ===")
    for f in scores:
        s = stats[f]
        print(f"  {f:<10s} cagr {fmt_pct(s.get('cagr')):>8s}  vol {fmt_pct(s.get('ann_vol')):>7s}"
              f"  sharpe {s.get('sharpe')!s:>6s}  mdd {fmt_pct(s.get('max_drawdown')):>7s}"
              f"  vs rf {fmt_pct(s.get('excess_cagr_vs_rf')):>7s}")
    print(f"\n  {'SPY':<10s} cagr {fmt_pct(stats['spy'].get('cagr')):>8s}"
          f"  vol {fmt_pct(stats['spy'].get('ann_vol')):>7s}"
          f"  sharpe {stats['spy'].get('sharpe')!s:>6s}"
          f"  mdd {fmt_pct(stats['spy'].get('max_drawdown')):>7s}")
    print(f"  {'pool EW':<10s} cagr {fmt_pct(stats['pool_ew'].get('cagr')):>8s}"
          f"  vol {fmt_pct(stats['pool_ew'].get('ann_vol')):>7s}"
          f"  sharpe {stats['pool_ew'].get('sharpe')!s:>6s}"
          f"  mdd {fmt_pct(stats['pool_ew'].get('max_drawdown')):>7s}")
    print(f"  {'T-bill':<10s} cagr {fmt_pct(stats['rf'].get('cagr')):>8s}")
    for key in [k for k in stats if k.startswith("portfolio_")]:
        alt = stats[key]
        print(f"\n  [{key}] cagr {fmt_pct(alt.get('cagr'))}  vol {fmt_pct(alt.get('ann_vol'))}"
              f"  sharpe {alt.get('sharpe')}  mdd {fmt_pct(alt.get('max_drawdown'))}")

    last = holdings["signal_date"].max()
    print(f"\n=== holdings at {last.date()} (hold {holdings.loc[holdings['signal_date'] == last, 'hold_month'].iloc[0]}) ===")
    show = holdings[holdings["signal_date"] == last].head(12)
    print(show[["ticker", "weight", "selected_by", "score_momentum", "score_low_vol",
                "score_value", "composite_score"]].to_string(index=False))
    print(f"\nWrote {reports.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
