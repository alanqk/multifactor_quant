#!/usr/bin/env python3
"""Build factors, run backtest, write reports."""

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
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mf.backtest.engine import (  # noqa: E402
    BacktestResult,
    run_backtest,
    summarize_performance,
)
from mf.backtest.sleeves import build_universe, run_sleeve_book  # noqa: E402
from mf.dashboard_data import build_dashboard_payload, write_snapshots  # noqa: E402
from mf.regime import (  # noqa: E402
    attach_market_regime,
    attach_market_regime_from_crsp,
)
from mf.data.crsp import month_end_sessions  # noqa: E402
from mf.data.exercise import load_benchmarks  # noqa: E402
from mf.data.loader import (  # noqa: E402
    latest_sector,
    load_crsp_compustat,
    load_sharadar,
    sector_at,
)
from mf.factors.combine import combine_factors  # noqa: E402
from mf.factors.low_vol import low_vol_factor  # noqa: E402
from mf.factors.momentum import momentum_12_1  # noqa: E402
from mf.factors.quality import quality_factor  # noqa: E402
from mf.factors.value import value_factor  # noqa: E402
from mf.risk.filters import liquidity_price_mask  # noqa: E402


def load_market_data(cfg, link_source: str = "auto"):
    """Dispatch on ``data.source`` so the factor/backtest code stays source-agnostic."""
    source = str(cfg["data"].get("source", "sharadar")).lower()
    if source == "crsp":
        ccfg = cfg["data"]["crsp"]
        fcfg = cfg["data"]["compustat"]
        return load_crsp_compustat(
            crsp_path=ROOT / ccfg["parquet"],
            compustat_path=ROOT / fcfg["parquet"],
            start=ccfg["start"],
            end=ccfg["end"],
            warmup_days=ccfg["warmup_days"],
            link_overlap_days=ccfg["link_min_overlap_days"],
            ttm_quarters=ccfg["ttm_quarters"],
            fallback_lag_days=fcfg["price_lag_days"],
            sector_scheme=cfg["universe"].get("sector_scheme", "ff48"),
            link_source=link_source,
            verbose=True,
        )
    if source == "sharadar":
        return load_sharadar(ROOT / cfg["data"]["raw_dir"])
    raise SystemExit(f"unknown data.source: {source!r}")


def export_holdings(result, factors, score, md, reports: Path, top_n: int = 20) -> pd.DataFrame:
    """One row per (month-end, held name) with every factor score and the weight."""
    weights = result.weights
    if weights.empty:
        print("No holdings to export")
        return pd.DataFrame()

    months = pd.DatetimeIndex(weights.index).to_period("M")
    month_ends = weights.groupby(months).tail(1)

    names: dict[str, str] = {}
    if md.tickers is not None and not md.tickers.empty and "name" in md.tickers.columns:
        names = (md.tickers.drop_duplicates("ticker")
                 .set_index("ticker")["name"].fillna("").to_dict())
    price_panel = md.prices if md.source == "crsp" else md.close

    rows = []
    for dt, row in month_ends.iterrows():
        held = row[row > 1e-8].sort_values(ascending=False)
        if held.empty:
            continue
        idx = held.index
        rec = pd.DataFrame({"date": dt, "permno": idx, "weight": held.to_numpy()})
        rec["ticker"] = [names.get(str(p), "") for p in idx]
        sec = sector_at(md.sector, dt) if md.sector is not None else None
        rec["sector"] = (sec.reindex(idx).to_numpy() if sec is not None else "")
        rec["price"] = (price_panel.loc[dt].reindex(idx).to_numpy()
                        if dt in price_panel.index else np.nan)
        for name, panel in factors.items():
            rec[f"score_{name}"] = (panel.loc[dt].reindex(idx).to_numpy()
                                    if dt in panel.index else np.nan)
        rec["score_combined"] = (score.loc[dt].reindex(idx).to_numpy()
                                 if dt in score.index else np.nan)
        rows.append(rec)

    detail = pd.concat(rows, ignore_index=True)
    detail["rank"] = (detail.groupby("date")["score_combined"]
                      .rank(ascending=False, method="min").astype("Int64"))
    detail = detail.sort_values(["date", "rank"]).reset_index(drop=True)

    csv_path = reports / "holdings_detail.csv"
    detail.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"\nHoldings detail: {len(detail):,} rows -> {csv_path.relative_to(ROOT)}")
    print("\nmonthly summary (one line per rebalance):")
    summary = detail.groupby("date").agg(
        n=("permno", "size"),
        mean_score=("score_combined", "mean"),
        top_name=("ticker", "first"),
        top_score=("score_combined", "first"),
    )
    for dt, r in summary.iterrows():
        print(f"  {dt.date()}  n={r['n']:>4d}  mean={r['mean_score']:.3f}  "
              f"top={r['top_name'] or '-':<6s} {r['top_score']:.3f}")

    last = summary.index[-1]
    cols = ["rank", "ticker", "sector", "weight", "price", "score_momentum",
            "score_value", "score_low_vol", "score_combined"]
    cols = [c for c in cols if c in detail.columns]
    print(f"\nlast rebalance {last.date()}, first {top_n} by score:")
    print(detail.loc[detail["date"] == last].head(top_n)[cols].to_string(index=False))

    weights_path = reports / "weights.parquet"
    weights.to_parquet(weights_path)
    print(f"\ndaily weights -> {weights_path.relative_to(ROOT)}")
    return detail


def sleeve_to_result(book, returns, tradable, *, initial_capital: float) -> BacktestResult:
    """Adapt a union ``SleeveBook`` into the ``BacktestResult`` shape the dashboard expects."""
    daily_ret = book.daily["portfolio"]
    equity = (1.0 + daily_ret).cumprod() * initial_capital

    daily_w = pd.DataFrame(0.0, index=returns.index, columns=returns.columns)
    sdates = pd.DatetimeIndex(sorted(book.signal_dates))
    ret_idx = daily_ret.index
    for i, dt in enumerate(sdates):
        rows = book.holdings[book.holdings["signal_date"] == dt]
        if rows.empty:
            continue
        nxt = sdates[i + 1] if i + 1 < len(sdates) else None
        hold_idx = (ret_idx[(ret_idx >= dt) & (ret_idx < nxt)]
                    if nxt is not None else ret_idx[ret_idx >= dt])
        for permno, weight in zip(rows["permno"], rows["weight"]):
            if permno in daily_w.columns:
                daily_w.loc[hold_idx, permno] = float(weight)

    turnover = pd.Series(0.0, index=returns.index)
    for dt in sdates:
        if dt in book.turnover.index:
            turnover.loc[dt] = float(book.turnover.loc[dt, "portfolio"])

    # equal-weight universe benchmark, rebalanced on the same month-end sessions
    bench_w = pd.DataFrame(np.nan, index=sdates, columns=returns.columns)
    for dt in sdates:
        if dt in tradable.index:
            members = tradable.loc[dt]
            members = members[members.fillna(False)].index
            if len(members):
                bench_w.loc[dt, members] = 1.0 / len(members)
    bench_w = bench_w.reindex(returns.index).ffill().fillna(0.0)
    ew = (bench_w.shift(1).fillna(0.0) * returns.fillna(0.0)).sum(axis=1)
    benchmark = (1.0 + ew).cumprod() * initial_capital

    stats = summarize_performance(daily_ret, equity, turnover, None, ew)
    return BacktestResult(
        returns=daily_ret, equity=equity, weights=daily_w, turnover=turnover,
        stats=stats, benchmark=benchmark, ic=None,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build factors and run the monthly backtest.")
    parser.add_argument("--factors", default="",
                        help="comma list overriding factors.enabled, "
                             "e.g. momentum,value,low_vol")
    parser.add_argument("--tag", default="", help="suffix for the reports folder, e.g. _3f")
    parser.add_argument("--no-dashboard", action="store_true",
                        help="skip the Pages snapshot (saves time and disk)")
    parser.add_argument("--export-holdings", action="store_true",
                        help="write per-name factor scores and weights to holdings_detail.csv")
    parser.add_argument("--sectors", default="", choices=["", "gics", "division", "ff48"],
                        help="override universe.sector_scheme")
    parser.add_argument("--no-halt", action="store_true",
                        help="disable the drawdown circuit breaker (cleaner factor comparison)")
    parser.add_argument("--link", default="auto", choices=["auto", "ccm", "cusip"],
                        help="gvkey->permno bridge: auto (CCM if present), ccm, or cusip")
    parser.add_argument("--union", action="store_true",
                        help="per-factor top-10 union book, cap-weighted (momentum/low_vol/value), "
                             "instead of the composite top-N")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    if args.sectors:
        cfg["universe"]["sector_scheme"] = args.sectors
    if args.no_halt:
        cfg["risk"]["drawdown_halt"] = None
    source = str(cfg["data"].get("source", "sharadar")).lower()
    raw = ROOT / cfg["data"]["raw_dir"]
    reports = ROOT / cfg["backtest"]["reports_dir"] / f"{source}{args.tag}"
    reports.mkdir(parents=True, exist_ok=True)

    print(f"Loading data (source={source})...")
    md = load_market_data(cfg, link_source=args.link)
    print(f"Prices: {md.close.shape[0]} days x {md.close.shape[1]} names")
    print(f"Fundamentals rows: {len(md.fundamentals)}; sector available: {md.sector is not None}")
    if md.diagnostics:
        diag = md.diagnostics
        print(f"Linked permnos: {diag.get('fund_permnos')}; warmup from {diag.get('warmup_start')}")
        print(f"Sector scheme: {diag.get('sector_scheme')} "
              f"({diag.get('sectors')} buckets, coverage {diag.get('sector_coverage', 0):.1%}, "
              f"GICS-tagged {diag.get('sector_gics_share', 0):.1%} of names)")
        link_diag = diag.get("link") or {}
        if link_diag:
            print(f"Link pass: {link_diag.get('gvkey_matched')}/{link_diag.get('gvkey_total')} "
                  f"gvkeys, issuer fallback +{link_diag.get('issuer_links', 0)}, "
                  f"confidence {link_diag.get('confidence')}")

    fcfg = cfg["factors"]
    requested = args.factors or ",".join(fcfg.get("enabled", []))
    enabled = [n.strip() for n in requested.split(",") if n.strip()]
    if not enabled:
        enabled = ["momentum", "low_vol", "value", "quality"]
    unknown = set(enabled) - {"momentum", "low_vol", "value", "quality"}
    if unknown:
        raise SystemExit(f"unknown factors: {sorted(unknown)}")
    if args.union:
        enabled = [f for f in enabled if f != "quality"]
        if len(enabled) < 2:
            raise SystemExit("--union needs at least two factors")
    print(f"Factors: {', '.join(enabled)}")

    factors: dict[str, pd.DataFrame] = {}
    if "momentum" in enabled:
        print("Building momentum...")
        factors["momentum"] = momentum_12_1(
            md.close,
            lookback=fcfg["momentum"]["lookback_days"],
            skip=fcfg["momentum"]["skip_days"],
        )
    if "low_vol" in enabled:
        print("Building low vol...")
        factors["low_vol"] = low_vol_factor(
            md.returns,
            lookback=fcfg["low_vol"]["lookback_days"],
            zombie_zero_frac=cfg["universe"]["zombie_zero_ret_frac"],
            sector=md.sector,
            industry_neutral=fcfg["low_vol"]["industry_neutral"] and md.sector is not None,
        )
    if "value" in enabled:
        print("Building value (PIT)...")
        factors["value"] = value_factor(
            md.close, md.fundamentals, dimension="ART", market_cap=md.market_cap)
    if "quality" in enabled:
        print("Building quality...")
        factors["quality"] = quality_factor(
            md.close,
            md.fundamentals,
            dimension="ART",
            target_cagr_years=fcfg["quality"]["target_cagr_years"],
            min_years=fcfg["quality"]["min_years_for_cagr"],
        )

    pcfg = cfg["portfolio"]
    rcfg = cfg["risk"]
    processed = ROOT / cfg["data"]["processed_dir"]
    processed.mkdir(parents=True, exist_ok=True)

    # the price floor must be checked on traded prices: md.close is a
    # returns-compounded index for CRSP and would let $3 stocks through
    price_panel = md.prices if md.source == "crsp" else md.close
    tradable = liquidity_price_mask(
        price_panel,
        md.volume,
        min_price=cfg["universe"]["min_price"],
        min_adv_usd=cfg["universe"]["min_adv_usd"],
        min_history_days=cfg["universe"]["min_history_days"],
    )

    union_eq_returns = None
    if args.union:
        # per-factor top-10 union, cap-weighted: each sleeve keeps its strongest
        # names instead of diluting them into one composite rank. Matches the
        # reports/long30_union construction (24.8% CAGR, Sharpe 0.98 vs SPY).
        u_start = pd.Timestamp(cfg["data"]["crsp"]["start"])
        u_end = pd.Timestamp(cfg["data"]["crsp"]["end"])
        signal_start = (u_start.to_period("M") - 1).to_timestamp(how="end").normalize()
        signal_dates = month_end_sessions(md.returns.index)
        signal_dates = signal_dates[(signal_dates >= signal_start) & (signal_dates <= u_end)]
        signal_dates = signal_dates[signal_dates < md.returns.index[-1]]
        pool_mask = build_universe(tradable, md.market_cap, signal_dates, 1000)
        print("Running union backtest (per-factor top-10, cap-weighted)...")
        book = run_sleeve_book(
            factors, md.returns, tradable,
            universe=pool_mask, market_cap=md.market_cap, signal_dates=signal_dates,
            n_per_factor=10, weighting="cap",
            cost_bps_one_way=rcfg["cost_bps_one_way"],
            first_hold_date=u_start,
            sector=md.sector,
        )
        # same union book, equal-weighted: a second reference line on the dashboard
        print("Running union backtest (per-factor top-10, equal-weighted)...")
        book_eq = run_sleeve_book(
            factors, md.returns, tradable,
            universe=pool_mask, market_cap=md.market_cap, signal_dates=signal_dates,
            n_per_factor=10, weighting="equal",
            cost_bps_one_way=rcfg["cost_bps_one_way"],
            first_hold_date=u_start,
            sector=md.sector,
        )
        union_eq_returns = book_eq.daily["portfolio"]
        panel_score = (book.holdings.pivot_table(index="signal_date", columns="permno",
                                                 values="weight", fill_value=0.0)
                       .sort_index())
        panel_score.index.name = "date"
        # rows before md.start exist only to warm up the 12-month windows
        if md.start is not None:
            factors = {k: v.loc[v.index >= md.start] for k, v in factors.items()}
        for name, panel in {**factors, "combined": panel_score}.items():
            months = pd.DatetimeIndex(panel.index).to_period("M")
            month_end = panel.groupby(months).tail(1)
            month_end.to_parquet(processed / f"{name}{args.tag}.parquet")
        result = sleeve_to_result(book, md.returns, tradable,
                                  initial_capital=cfg["backtest"]["initial_capital"])
        # the dashboard "combined" rank shows the held book at each month end
        # (not the signal-day weights), so it lines up with the holdings table
        invested = result.weights.sum(axis=1)
        invested = invested[invested > 0]
        month_ends = (pd.Series(invested.index, index=invested.index)
                      .groupby(invested.index.to_period("M")).max())
        score = result.weights.loc[month_ends.values]
        score = score.loc[(score > 0).any(axis=1)]
        weights = {f: round(1.0 / len(enabled), 3) for f in enabled}
        min_coverage = 1.0
    else:
        weights = {k: v for k, v in fcfg["combine"]["weights"].items() if k in factors}
        missing = set(factors) - set(weights)
        if missing:
            raise SystemExit(f"combine.weights has no entry for: {sorted(missing)}")
        min_coverage = float(fcfg["combine"].get("min_coverage", 1.0))
        score = combine_factors(factors, weights, min_coverage=min_coverage)
        coverage = score.notna().sum(axis=1) / len(score.columns)
        print(f"Composite score: {min_coverage:.0%} coverage gate -> "
              f"{coverage.mean():.1%} of names scored per date "
              f"({coverage.iloc[-1]:.1%} on {score.index[-1].date()})")

        # rows before md.start exist only to warm up the 12-month windows
        if md.start is not None:
            factors = {k: v.loc[v.index >= md.start] for k, v in factors.items()}
            score = score.loc[score.index >= md.start]

        for name, panel in {**factors, "combined": score}.items():
            months = pd.DatetimeIndex(panel.index).to_period("M")
            month_end = panel.groupby(months).tail(1)
            month_end.to_parquet(processed / f"{name}{args.tag}.parquet")

        print("Running backtest...")
        result = run_backtest(
            score,
            md.returns,
            tradable,
            sector=md.sector,
            long_pct=pcfg["long_pct"],
            weighting=pcfg["weighting"],
            max_name_weight=pcfg["max_name_weight"],
            max_sector_weight=pcfg["max_sector_weight"],
            min_names=pcfg["min_names"],
            n_names=pcfg.get("n_names"),
            cost_bps_one_way=rcfg["cost_bps_one_way"],
            vol_target=rcfg.get("vol_target"),
            drawdown_halt=rcfg.get("drawdown_halt"),
            initial_capital=cfg["backtest"]["initial_capital"],
        )

    # outputs
    eq = pd.DataFrame(
        {
            "strategy": result.equity,
            "benchmark_ew": result.benchmark,
            "strategy_ret": result.returns,
        }
    )
    eq_path = reports / "equity_curve.csv"
    eq.to_csv(eq_path)

    stats_path = reports / "stats.json"
    stats_path.write_text(json.dumps(result.stats, indent=2), encoding="utf-8")

    if args.export_holdings:
        export_holdings(result, factors, score, md, reports)

    # plot
    fig, ax = plt.subplots(figsize=(10, 5))
    (result.equity / result.equity.iloc[0]).plot(ax=ax, label="Multifactor")
    (result.benchmark / result.benchmark.iloc[0]).plot(ax=ax, label="EW Universe", alpha=0.8)
    ax.set_title(f"Multifactor vs Equal-Weight Universe ({source})")
    ax.set_ylabel("Growth of $1")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(reports / "equity_curve.png", dpi=120)
    plt.close(fig)

    # summary markdown
    s = result.stats
    n_names = int(md.close.shape[1])
    caveats: list[str] = []
    if md.source == "crsp":
        diag = md.diagnostics or {}
        caveats.append(
            f"Universe: {n_names} CRSP permnos (EQTY/NS on NYSE/AMEX/NASDAQ), "
            f"liquid names per month after the $5 / ADV filter. Delisted names are "
            f"kept, so results are not survivorship-biased at the listing level."
        )
        link_diag = (diag.get("link") or {})
        caveats.append(
            f"gvkey->permno via the CUSIP fallback ({diag.get('fund_permnos', 0)} linked "
            f"permnos; +{link_diag.get('issuer_links', 0)} from the 6-digit issuer pass): no "
            f"CCM link table in the workspace, so names whose Compustat CUSIP *and* ticker both "
            f"changed, plus non-US / OTC listings, stay unlinked and have no value/quality score."
        )
        caveats.append(
            "Fundamentals: Compustat quarterly, flow items TTM, availability = rdq "
            "(fallback datadate+180d). Market cap and EV use CRSP daily cap plus PIT net debt."
        )
        caveats.append(
            "Quality growth needs 5y of history and falls back to 3y; with a "
            f"{source} panel the first years of the sample use the shorter window."
        )
    else:
        if n_names <= 30:
            caveats.append(
                "Universe is Sharadar free DJIA-30 sample (~30 mega-caps). Cross-sectional "
                "dispersion is limited; factor premia estimates are illustrative only."
            )
        if md.fundamentals.empty:
            caveats.append("No fundamentals file — value/quality factors empty.")
        else:
            caveats.append(
                "Quality 5y CAGR of GP/Assets falls back to 3y when history is short "
                "(free sample ≈ 5 years of fundamentals)."
            )
        if md.sector is None:
            caveats.append("No sector metadata — low-vol industry neutralization skipped.")
        else:
            caveats.append(
                "Sector available from TICKERS; low-vol industry neutralization enabled. "
                "Sample has no delisted names (survivorship within DJIA constituents)."
            )
    caveats.append(
        f"Score coverage: a name needs >={min_coverage:.0%} of the factor weight in real data "
        "to be ranked, so a missing value/quality score can no longer win on renormalised "
        "momentum alone."
    )
    scheme = (md.diagnostics or {}).get("sector_scheme", "gics")
    caveats.append(
        "Risk defaults: min price $5, 20d ADV filter, equal weight at 1/n, max sector "
        f"{pcfg['max_sector_weight']:.0%} ({scheme}) enforced by a per-sector quota *at selection* "
        "(not by rescaling finished weights), "
        f"{rcfg['cost_bps_one_way']} bps one-way costs, {rcfg.get('drawdown_halt')} drawdown "
        "circuit breaker. Vol targeting off."
    )

    lines = [
        "# Multifactor Backtest Summary",
        "",
        f"- Factors: {', '.join(enabled)} (weights {weights})",
        f"- Data source: {source}",
        "",
        "## Headline metrics",
        "",
        f"| Metric | Value |",
        f"|---|---|",
        f"| Period | {s.get('start')} → {s.get('end')} ({s.get('years')}y) |",
        f"| Total return | {s.get('total_return')} |",
        f"| CAGR | {s.get('cagr')} |",
        f"| Ann. volatility | {s.get('ann_vol')} |",
        f"| Sharpe | {s.get('sharpe')} |",
        f"| Sortino | {s.get('sortino')} |",
        f"| Max drawdown | {s.get('max_drawdown')} |",
        f"| Calmar | {s.get('calmar')} |",
        f"| Hit rate | {s.get('hit_rate')} |",
        f"| Avg one-way turnover | {s.get('avg_turnover_one_way')} |",
        f"| Information ratio vs EW | {s.get('information_ratio')} |",
        f"| IC mean (monthly) | {s.get('ic_mean')} |",
        f"| IC IR | {s.get('ic_ir')} |",
        f"| Final equity (start 1e6) | {s.get('final_equity')} |",
        "",
        "## Artifacts",
        "",
        f"- Equity curve CSV: `{eq_path.relative_to(ROOT)}`",
        f"- Equity curve PNG: `{(reports / 'equity_curve.png').relative_to(ROOT)}`",
        f"- Stats JSON: `{stats_path.relative_to(ROOT)}`",
        f"- Factor panels: `data/processed/*.parquet`",
        "",
        "## Caveats",
        "",
    ]
    for c in caveats:
        lines.append(f"- {c}")
    lines.append("")
    (reports / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    if args.no_dashboard:
        print("Skipping dashboard snapshot (--no-dashboard)")
    else:
        if md.source == "crsp":
            # md.prices is already a wide true-close panel; md.close is a
            # returns-compounded index and would be a misleading price chart
            display_px = md.prices
            universe = f"CRSP/Compustat full market ({n_names} permnos)"
        else:
            px_col = "close" if "close" in md.prices.columns else None
            if px_col:
                display_px = md.prices.pivot(
                    index="date", columns="ticker", values=px_col).sort_index()
            else:
                display_px = md.close
            universe = ("Sharadar DJIA-30 sample" if n_names <= 30
                        else f"Sharadar sample ({n_names} names)")
        rf_all, _spy_sheet = load_benchmarks()
        spy_series = None
        if md.benchmark is not None and not md.benchmark.empty and "sprtrn" in md.benchmark:
            spy_series = md.benchmark["sprtrn"]
        payload = build_dashboard_payload(
            result=result,
            factors=factors,
            score=score,
            prices=display_px,
            tickers=md.tickers,
            sector=latest_sector(md.sector),
            universe=universe,
            rebalance=pcfg["rebalance"],
            long_pct=pcfg["long_pct"],
            weighting="union-cap" if args.union else pcfg["weighting"],
            max_name_weight=pcfg["max_name_weight"],
            drawdown_halt=rcfg.get("drawdown_halt"),
            max_rows_per_month=cfg["backtest"].get("dashboard_rows_per_month"),
            rf=rf_all if len(rf_all) else None,
            spy=spy_series,
            extra_curves={"并集等权": union_eq_returns} if union_eq_returns is not None else None,
        )
        if md.benchmark is not None and not md.benchmark.empty:
            # local CRSP run: full-history S&P 500 total return + broad breadth
            attach_market_regime_from_crsp(
                payload, md.benchmark, md.close, ROOT / "data" / "market" / "VIX.csv")
        else:
            attach_market_regime(
                payload, ROOT / "data" / "raw" / "SEP.csv", ROOT / "data" / "market" / "VIX.csv")
        written = write_snapshots(payload, ROOT)
        for path in written:
            print(f"Wrote {path.relative_to(ROOT)}")

    print(json.dumps(result.stats, indent=2))
    print(f"Wrote {reports / 'summary.md'}")


if __name__ == "__main__":
    main()
