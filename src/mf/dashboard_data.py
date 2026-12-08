"""Build and write the static dashboard snapshot.

The Pages site reads ``web/data/dash_data.json``. That file is a copy of
``dashboard/dash_data.json``. ``reports/equity_curve.csv`` and
``reports/stats.json`` do not contain holdings or factor ranks, so the full
snapshot is assembled here from the in-memory backtest (weights, factor
panels, and reference tickers) and then copied for GitHub Pages.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = (
    "meta",
    "stats",
    "equity",
    "months",
    "holdings",
    "factor_ranks",
    "tickers",
    "calendar",
    "risk",
    "drawdown",
    "market_regime",
)

FACTOR_KEYS = ("momentum", "low_vol", "value")
RANK_KEYS = ("combined",) + FACTOR_KEYS

DASHBOARD_PATH = Path("dashboard") / "dash_data.json"
WEB_PATH = Path("web") / "data" / "dash_data.json"


def validate_payload(payload: dict) -> None:
    if not isinstance(payload, dict):
        raise SystemExit("dashboard payload is not a JSON object")
    missing = [key for key in REQUIRED if key not in payload]
    if missing:
        raise SystemExit("dashboard payload missing keys: " + ", ".join(missing))
    if not payload["equity"]:
        raise SystemExit("dashboard payload has an empty equity series")


def dump_payload(payload: dict) -> str:
    validate_payload(payload)
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def write_snapshots(payload: dict, root: Path) -> list[Path]:
    text = dump_payload(payload)
    written: list[Path] = []
    for rel in (DASHBOARD_PATH, WEB_PATH):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


def pretty_name(raw: str) -> str:
    text = " ".join(str(raw).split())
    if not text or text != text.upper():
        return text
    return text.title()


def enrich_tickers(payload: dict, tickers_csv: Path) -> dict:
    """Fill company name, exchange, and full sector from TICKERS.csv.

    Existing snapshots stored sector strings (sometimes truncated) and no
    company name. The chart panel reads ``tickers[symbol].name`` / ``.exch``
    when those fields are present, and still accepts a plain sector string.
    """
    if not tickers_csv.is_file():
        return payload
    ref: dict[str, dict[str, str]] = {}
    with tickers_csv.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            symbol = (row.get("ticker") or "").strip()
            if symbol:
                ref[symbol] = row

    tickers = payload.setdefault("tickers", {})
    symbols = set(tickers) | set(ref)
    for symbol in symbols:
        info = tickers.get(symbol)
        if isinstance(info, str):
            info = {"sec": info}
        elif not isinstance(info, dict):
            info = {}
        src = ref.get(symbol, {})
        name = (src.get("name") or "").strip()
        exch = (src.get("exchange") or "").strip()
        sec = (src.get("sector") or "").strip() or (info.get("sec") or "")
        if name:
            info["name"] = pretty_name(name)
        if exch:
            info["exch"] = exch.upper()
        if sec:
            info["sec"] = sec
        tickers[symbol] = info
    return payload


def _trade_stats(values: list[float]) -> dict:
    """Win rate, profit factor, and payoff from a list of period returns."""
    clean = [float(value) for value in values if value is not None]
    wins = [value for value in clean if value > 0]
    losses = [value for value in clean if value < 0]
    win_rate = round(len(wins) / len(clean), 4) if clean else None
    gross_loss = abs(sum(losses))
    profit_factor = round(sum(wins) / gross_loss, 3) if gross_loss > 0 else None
    payoff = None
    if wins and losses:
        payoff = round((sum(wins) / len(wins)) / (abs(sum(losses)) / len(losses)), 3)
    return {
        "n": len(clean),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "payoff_ratio": payoff,
    }


def portfolio_risk(
    equity: pd.Series,
    returns: pd.Series | None,
    turnover: pd.Series | None,
    monthly_returns: list[float],
    stats: dict | None = None,
    max_name_weight: float | None = None,
    drawdown_halt: float | None = None,
    rf: pd.Series | None = None,
) -> tuple[dict, list[dict]]:
    """Risk block on the monthly net asset value, matching ``summarize_monthly``.

    The equity and drawdown charts on the page are sampled at month ends, so the
    headline ratios use the same monthly grid: twelve periods a year, Sharpe over
    the one-month T-bill, and the drawdown taken off the month-end NAV with a
    starting peak of 1.0.

    Reporting a *daily* drawdown above a monthly curve is what made the page
    disagree with ``reports/long30_union``: the 2020-03 selloff read -36% in the
    header while the curve right below it bottomed at -22%.  Daily figures survive
    as ``*_daily`` side fields instead of driving the headline.
    """
    del monthly_returns, stats  # superseded by the recomputed monthly series
    eq = pd.to_numeric(equity, errors="coerce").dropna().astype(float).sort_index()
    if eq.empty:
        raise ValueError("equity series is empty")

    # Month-end NAV.  The daily curve starts at the initial capital, so the first
    # month-end is usually not flat and its return has to be kept explicitly.
    month_end = eq.groupby(eq.index.to_period("M")).tail(1)
    if len(month_end) >= 2:
        start_level = float(eq.iloc[0])
        mret = month_end.pct_change()
        # ``eq`` starts on the first session's close, so month_end[0] / eq.iloc[0]
        # would drop that first day; compound the daily series for month one.
        first_period = month_end.index[0].to_period("M")
        first_ret = None
        if returns is not None:
            daily_ret = pd.to_numeric(returns, errors="coerce").dropna()
            first = daily_ret[daily_ret.index.to_period("M") == first_period]
            if len(first):
                first_ret = float((1.0 + first).prod() - 1.0)
        mret.iloc[0] = (first_ret if first_ret is not None
                        else (month_end.iloc[0] / start_level - 1.0) if start_level else 0.0)
        mret = mret.fillna(0.0)
    else:
        mret = eq.pct_change().fillna(0.0)
    nav = (1.0 + mret).cumprod()
    years = max(len(mret) / 12.0, 1e-9)

    peak = nav.cummax().clip(lower=1.0)
    drawdown = nav / peak - 1.0
    max_dt = drawdown.idxmin()
    max_dd = float(drawdown.loc[max_dt])
    current = float(drawdown.iloc[-1])
    final_peak = float(peak.iloc[-1])
    at_peak = nav[nav >= final_peak - 1e-8]
    peak_dt = at_peak.index[-1] if len(at_peak) else nav.index[-1]

    vol = float(mret.std(ddof=1) * np.sqrt(12)) if len(mret) > 1 else float("nan")
    if rf is not None and len(rf):
        # align on the month period: the NAV month end is a trading day, the
        # T-bill series is stamped on calendar month ends, so a raw reindex
        # would silently drop most months to zero.
        rf_series = pd.to_numeric(rf, errors="coerce").dropna()
        rf_by_month = rf_series.groupby(rf_series.index.to_period("M")).last()
        rf_aligned = pd.Series(
            rf_by_month.reindex(mret.index.to_period("M")).to_numpy(dtype=float),
            index=mret.index,
        ).fillna(0.0)
    else:
        rf_aligned = pd.Series(0.0, index=mret.index)
    excess = mret - rf_aligned
    ex_std = float(excess.std(ddof=1)) if len(excess) > 1 else float("nan")
    sharpe = float(excess.mean() / ex_std * np.sqrt(12)) if ex_std and ex_std > 0 else float("nan")
    downside = float(excess.clip(upper=0).std(ddof=1) * np.sqrt(12)) if len(excess) > 1 else float("nan")
    sortino = float(excess.mean() * 12 / downside) if downside and downside > 0 else float("nan")
    total = float(nav.iloc[-1] - 1.0)
    cagr = float((1.0 + total) ** (1.0 / years) - 1.0) if years > 0 else float("nan")
    calmar = cagr / abs(max_dd) if max_dd < 0 else float("nan")

    # Daily side fields: the intra-month path can be deeper than the month-end
    # curve, which is worth showing but must not drive the headline.
    daily = (pd.to_numeric(returns, errors="coerce").dropna().astype(float)
             if returns is not None else eq.pct_change().dropna())
    d_vol = float(daily.std(ddof=1) * np.sqrt(252)) if len(daily) > 1 else float("nan")
    d_mu = float(daily.mean() * 252) if len(daily) else float("nan")
    d_sharpe = d_mu / d_vol if d_vol and d_vol > 0 else float("nan")
    d_dd = float((eq / eq.cummax() - 1.0).min())
    d_win = float((daily > 0).mean()) if len(daily) else float("nan")

    months = _trade_stats([float(value) for value in mret.tolist()])
    avg_to = None
    if turnover is not None:
        turned = pd.to_numeric(turnover, errors="coerce").dropna()
        positive = turned[turned > 0]
        if len(positive):
            avg_to = float(positive.mean())

    halt_hit = None
    if drawdown_halt is not None and drawdown_halt == drawdown_halt:
        halt_hit = bool(max_dd <= float(drawdown_halt) + 1e-12)

    risk = {
        "basis": "monthly",
        "max_drawdown": _num(max_dd, 4),
        "max_drawdown_date": _date_str(pd.Timestamp(max_dt)),
        "current_drawdown": _num(current, 4),
        "peak_date": _date_str(pd.Timestamp(peak_dt)),
        "ann_vol": _num(vol, 4),
        "downside_vol": _num(downside, 4),
        "sharpe": _num(sharpe, 3),
        "sortino": _num(sortino, 3),
        "calmar": _num(calmar, 3),
        "cagr": _num(cagr, 4),
        "monthly_win_rate": months["win_rate"],
        "profit_factor": months["profit_factor"],
        "payoff_ratio": months["payoff_ratio"],
        "avg_turnover_one_way": _num(avg_to if avg_to is not None else float("nan"), 3),
        "max_name_weight": None if max_name_weight is None else float(max_name_weight),
        "drawdown_halt": None if drawdown_halt is None else float(drawdown_halt),
        "drawdown_halt_hit": halt_hit,
        "monthly_n": len(mret),
        "rf": "1m T-bill" if rf is not None and len(rf) else 0,
        "rf_monthly_mean": _num(float(rf_aligned.mean()), 5),
        "max_drawdown_daily": _num(d_dd, 4),
        "ann_vol_daily": _num(d_vol, 4),
        "sharpe_daily": _num(d_sharpe, 3),
        "daily_win_rate": _num(d_win, 3),
    }
    series = [
        {"label": pd.Timestamp(dt).strftime("%Y-%m"), "drawdown": _num(float(value), 4)}
        for dt, value in drawdown.items()
    ]
    return risk, series


def ensure_risk(
    payload: dict,
    equity_csv: Path,
    *,
    max_name_weight: float | None = None,
    drawdown_halt: float | None = None,
) -> dict:
    """Fill ``risk`` and ``drawdown`` from the equity curve when missing."""
    if payload.get("risk") and payload.get("drawdown"):
        return payload
    if not equity_csv.is_file():
        return payload
    frame = pd.read_csv(equity_csv, parse_dates=["date"]).set_index("date").sort_index()
    monthly = [row.get("month_return") for row in payload.get("months") or []]
    if monthly:
        monthly = monthly[:-1]
    risk, series = portfolio_risk(
        frame["strategy"],
        frame["strategy_ret"] if "strategy_ret" in frame.columns else None,
        None,
        monthly,
        payload.get("stats"),
        max_name_weight if max_name_weight is not None else (payload.get("risk") or {}).get("max_name_weight"),
        drawdown_halt if drawdown_halt is not None else (payload.get("risk") or {}).get("drawdown_halt"),
    )
    payload["risk"] = risk
    payload["drawdown"] = series
    return payload


def build_dashboard_payload(
    *,
    result,
    factors: dict[str, pd.DataFrame],
    score: pd.DataFrame,
    prices: pd.DataFrame,
    tickers: pd.DataFrame | None,
    sector: pd.Series | None,
    universe: str,
    rebalance: str,
    long_pct: float,
    weighting: str,
    max_name_weight: float | None = None,
    drawdown_halt: float | None = None,
    max_rows_per_month: int | None = None,
    rf: pd.Series | None = None,
    spy: pd.Series | None = None,
    extra_curves: dict[str, pd.Series] | None = None,
) -> dict:
    """Full Pages snapshot: equity, stats, holdings, factor ranks, tickers.

    ``max_rows_per_month`` caps the per-month holdings / rank detail.  Without it
    a full-market book (hundreds of names x 120 months x 4 panels) produces a
    snapshot in the hundreds of megabytes, which the Pages front end cannot load.

    ``rf`` is the monthly one-month T-bill series used by the Sharpe numerator;
    pass ``None`` to report a rf = 0 Sharpe.  ``spy`` is the S&P 500 total-return
    daily series (CRSP ``sprtrn``) shown alongside the strategy and equal-weight
    benchmark on the equity and monthly-return charts.

    ``extra_curves`` maps a display label to a daily return series, adding more
    comparison lines to the same charts (e.g. the equal-weighted union book).
    """
    names, syms, exchanges, sectors = _reference_maps(tickers, sector)
    rebalance_days = _invested_month_ends(result.weights)
    panels = {"combined": score, **{key: factors[key] for key in FACTOR_KEYS if key in factors}}
    spy_nav = _nav_from_returns(spy, result.equity.index) if spy is not None else None
    extra_navs: dict[str, pd.Series] = {}
    for key, series in (extra_curves or {}).items():
        nav = _nav_from_returns(series, result.equity.index)
        if nav is not None:
            extra_navs[key] = nav

    equity_rows = _equity_curve(result, spy_nav, extra_navs)
    month_rows = []
    holdings: dict[str, list] = {}
    factor_ranks = {key: {} for key in RANK_KEYS}
    calendar = []

    level_s = result.equity
    level_b = result.benchmark
    level_spy = spy_nav
    for i, dt in enumerate(rebalance_days):
        nxt = rebalance_days[i + 1] if i + 1 < len(rebalance_days) else None
        cur_s = float(_at(level_s, dt))
        cur_b = float(_at(level_b, dt))
        nxt_s = float(_at(level_s, nxt)) if nxt is not None else None
        nxt_b = float(_at(level_b, nxt)) if nxt is not None else None
        cur_spy = _at(level_spy, dt) if level_spy is not None else None
        nxt_spy = _at(level_spy, nxt) if level_spy is not None else None
        month_return = _forward_return(cur_s, nxt_s)
        bench_return = _forward_return(cur_b, nxt_b)
        spy_return = _forward_return(cur_spy, nxt_spy) if cur_spy is not None else None
        extra_returns: dict[str, float | None] = {}
        for key, nav in extra_navs.items():
            cur = _at(nav, dt)
            extra_returns[key] = (
                _forward_return(cur, _at(nav, nxt)) if cur is not None else None
            )
        active = None
        if month_return is not None and bench_return is not None:
            active = round(month_return - bench_return, 4)

        held = _weights_on(result.weights, dt)
        if max_rows_per_month and len(held) > max_rows_per_month:
            held = dict(sorted(held.items(), key=lambda kv: -kv[1])[:max_rows_per_month])
        date = _date_str(dt)
        hold_rows = _holding_rows(dt, held, panels, prices, sectors)
        holdings[date] = hold_rows
        for key in RANK_KEYS:
            factor_ranks[key][date] = _rank_rows(
                dt, panels.get(key), held, sectors, limit=max_rows_per_month)

        ic_val = _num(_at(result.ic, dt), 4) if result.ic is not None else None
        turnover = _num(_at(result.turnover, dt), 4)
        month_row = {
            "date": date,
            "month": dt.strftime("%Y-%m"),
            "n_hold": len(hold_rows),
            "turnover": 0.0 if turnover is None else turnover,
            "month_return": month_return,
            "bench_return": bench_return,
            "spy_return": spy_return,
            "active": active,
            "equity": _num(cur_s, 2),
            "ic": ic_val,
        }
        if extra_returns:
            month_row["extra"] = extra_returns
        month_rows.append(month_row)
        calendar.append(
            {
                "date": date,
                "value": None if month_return is None else round(month_return * 100, 2),
            }
        )

    stats = _plain(result.stats or {})
    end = stats.get("end") or (rebalance_days[-1].strftime("%Y-%m-%d") if rebalance_days else None)
    start = stats.get("start")
    meta = {
        "universe": universe,
        "rebalance": _rebalance_label(rebalance),
        "long_pct": float(long_pct),
        "weighting": weighting,
        "start": start,
        "end": end,
        "as_of": end,
        "note": (
            "由 scripts/run_backtest.py 根据 data/raw 样本生成。"
            "网页「执行回测」会在 GitHub Actions 中重跑并更新这份快照；浏览器不会执行 Python。"
        ),
    }
    payload = {
        "meta": meta,
        "stats": stats,
        "equity": equity_rows,
        "months": month_rows,
        "holdings": holdings,
        "factor_ranks": factor_ranks,
        "tickers": _ticker_objects(prices, names, syms, exchanges, sectors),
        "calendar": calendar,
    }
    monthly_returns = [row["month_return"] for row in month_rows[:-1]]
    risk, drawdown = portfolio_risk(
        result.equity,
        result.returns,
        result.turnover,
        monthly_returns,
        stats,
        max_name_weight,
        drawdown_halt,
        rf=rf,
    )
    payload["risk"] = risk
    payload["drawdown"] = drawdown
    return _plain(payload)


def _rebalance_label(value: str) -> str:
    mapping = {"M": "month-end", "month-end": "month-end"}
    return mapping.get(str(value), str(value))


def _reference_maps(tickers: pd.DataFrame | None, sector: pd.Series | None):
    names: dict[str, str] = {}
    syms: dict[str, str] = {}
    exchanges: dict[str, str] = {}
    sectors: dict[str, str] = {}
    if tickers is not None and not tickers.empty and "ticker" in tickers.columns:
        frame = tickers.drop_duplicates("ticker")
        for _, row in frame.iterrows():
            symbol = str(row["ticker"]).strip()
            if not symbol or symbol.lower() == "nan":
                continue
            raw_name = row["name"] if "name" in frame.columns else None
            raw_sym = row["sym"] if "sym" in frame.columns else None
            raw_exch = row["exchange"] if "exchange" in frame.columns else None
            raw_sec = row["sector"] if "sector" in frame.columns else None
            if isinstance(raw_name, str) and raw_name.strip():
                names[symbol] = pretty_name(raw_name)
            if isinstance(raw_sym, str) and raw_sym.strip() and raw_sym.lower() != "nan":
                syms[symbol] = raw_sym.strip().upper()
            if isinstance(raw_exch, str) and raw_exch.strip():
                exchanges[symbol] = raw_exch.strip().upper()
            if isinstance(raw_sec, str) and raw_sec.strip():
                sectors[symbol] = raw_sec.strip()
    if sector is not None:
        for symbol, value in sector.items():
            key = str(symbol)
            if key not in sectors and isinstance(value, str) and value.strip():
                sectors[key] = value.strip()
    return names, syms, exchanges, sectors


def _ticker_objects(prices, names, syms, exchanges, sectors) -> dict:
    symbols = set(names) | set(syms) | set(exchanges) | set(sectors)
    if prices is not None:
        symbols.update(str(col) for col in prices.columns)
    out = {}
    for symbol in sorted(symbols):
        if not symbol or symbol.lower() == "nan":
            continue
        info = {
            "name": names.get(symbol) or symbol,
            "sym": syms.get(symbol),
            "sec": sectors.get(symbol),
            "exch": exchanges.get(symbol),
            "px": _last_price(prices, symbol),
        }
        out[symbol] = {key: value for key, value in info.items() if value is not None}
    return out


def _invested_month_ends(weights: pd.DataFrame) -> list[pd.Timestamp]:
    index = weights.index
    if not isinstance(index, pd.DatetimeIndex):
        index = pd.DatetimeIndex(index)
    if index.empty:
        return []
    ends = pd.Series(index, index=index).groupby(index.to_period("M")).max()
    dates = []
    for value in ends.tolist():
        dt = pd.Timestamp(value)
        held = _weights_on(weights, dt)
        if held:
            dates.append(dt)
    return dates


def _nav_from_returns(ret: pd.Series | None, index: pd.DatetimeIndex) -> pd.Series | None:
    """Daily total-return series -> NAV rebased on ``index``."""
    if ret is None:
        return None
    ret = pd.to_numeric(ret, errors="coerce").dropna()
    if ret.empty:
        return None
    ret = ret[~ret.index.duplicated(keep="last")].sort_index()
    return (1.0 + ret).cumprod().reindex(index).ffill()


def _equity_curve(
    result,
    spy_nav: pd.Series | None = None,
    extra_navs: dict[str, pd.Series] | None = None,
) -> list[dict]:
    equity = result.equity.dropna()
    if equity.empty:
        return []
    bench = result.benchmark.reindex(equity.index)
    base_s = float(equity.iloc[0]) or 1.0
    base_b = float(bench.iloc[0]) if pd.notna(bench.iloc[0]) else 1.0
    if not base_b:
        base_b = 1.0
    spy = spy_nav.reindex(equity.index).ffill() if spy_nav is not None else None
    base_spy = float(spy.iloc[0]) if spy is not None and pd.notna(spy.iloc[0]) else None
    extras = {key: nav.reindex(equity.index).ffill()
              for key, nav in (extra_navs or {}).items()}
    extra_bases = {
        key: float(nav.iloc[0]) if pd.notna(nav.iloc[0]) else None
        for key, nav in extras.items()
    }
    month_last = equity.groupby(equity.index.to_period("M")).tail(1)
    rows = []
    for dt, value in month_last.items():
        bval = bench.loc[dt]
        if isinstance(bval, pd.Series):
            bval = bval.iloc[-1]
        sval = spy.loc[dt] if spy is not None else None
        row = {
            "label": pd.Timestamp(dt).strftime("%Y-%m"),
            "strategy": _num(float(value) / base_s, 4),
            "benchmark": _num(float(bval) / base_b, 4) if pd.notna(bval) else None,
            "spy": _num(float(sval) / base_spy, 4)
            if sval is not None and pd.notna(sval) and base_spy else None,
        }
        if extras:
            row["extra"] = {
                key: (_num(float(nav.loc[dt]) / extra_bases[key], 4)
                      if pd.notna(nav.loc[dt]) and extra_bases[key] else None)
                for key, nav in extras.items()
            }
        rows.append(row)
    return rows


def _holding_rows(dt, held, panels, prices, sectors) -> list[dict]:
    combined = _row_at(panels.get("combined"), dt)
    rows = []
    for symbol, weight in held.items():
        rows.append(
            {
                "t": symbol,
                "w": _num(weight, 4),
                "c": _score(combined, symbol),
                "m": _score(_row_at(panels.get("momentum"), dt), symbol),
                "l": _score(_row_at(panels.get("low_vol"), dt), symbol),
                "v": _score(_row_at(panels.get("value"), dt), symbol),
                "p": _price_on(prices, symbol, dt),
                "sec": sectors.get(symbol),
            }
        )
    rows.sort(key=lambda row: (-(row["c"] if row["c"] is not None else -1.0), row["t"]))
    return rows


def _rank_rows(dt, panel, held, sectors, limit: int | None = None) -> list[dict]:
    series = _row_at(panel, dt)
    if series is None:
        return []
    series = series.dropna()
    if series.empty:
        return []
    ranks = series.rank(ascending=False, method="min")
    ordered = series.sort_values(ascending=False)
    if limit:
        ordered = ordered.head(limit)
    rows = []
    for symbol, score in ordered.items():
        key = str(symbol)
        rows.append(
            {
                "t": key,
                "s": _num(score, 4),
                "r": int(ranks.loc[symbol]),
                "h": 1 if key in held else 0,
                "sec": sectors.get(key),
            }
        )
    rows.sort(key=lambda row: (row["r"], row["t"]))
    return rows


def _weights_on(weights: pd.DataFrame, dt: pd.Timestamp) -> dict[str, float]:
    try:
        row = weights.loc[dt]
    except KeyError:
        return {}
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]
    row = pd.to_numeric(row, errors="coerce").fillna(0.0)
    return {str(symbol): float(value) for symbol, value in row.items() if float(value) > 1e-8}


def _row_at(frame: pd.DataFrame | None, dt: pd.Timestamp):
    if frame is None or dt not in frame.index:
        return None
    row = frame.loc[dt]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]
    return pd.to_numeric(row, errors="coerce")


def _lookup_key(index, symbol: str):
    """Actual label for ``symbol`` in ``index``.

    Holdings keys are stringified in the payload, but a CRSP run keys the factor
    panels and the price matrix on integer ``permno`` columns, so a plain
    ``"11809" in frame.index`` check silently misses every name.
    """
    if symbol in index:
        return symbol
    try:
        cast = type(index[0])(symbol)
    except (IndexError, ValueError, TypeError):
        return None
    return cast if cast in index else None


def _score(series, symbol: str):
    if series is None:
        return None
    key = _lookup_key(series.index, symbol)
    if key is None:
        return None
    return _num(series.loc[key], 4)


def _price_on(prices: pd.DataFrame | None, symbol: str, dt: pd.Timestamp):
    if prices is None:
        return None
    column = _lookup_key(prices.columns, symbol)
    if column is None:
        return None
    series = prices[column]
    if dt in series.index and pd.notna(series.loc[dt]):
        value = series.loc[dt]
        if isinstance(value, pd.Series):
            value = value.dropna()
            if value.empty:
                return None
            value = value.iloc[-1]
        return _num(value, 2)
    prior = series.loc[:dt].dropna()
    if prior.empty:
        return None
    return _num(prior.iloc[-1], 2)


def _last_price(prices: pd.DataFrame | None, symbol: str):
    if prices is None:
        return None
    column = _lookup_key(prices.columns, symbol)
    if column is None:
        return None
    series = prices[column].dropna()
    if series.empty:
        return None
    return _num(series.iloc[-1], 2)


def _forward_return(current: float, nxt: float | None):
    if nxt is None:
        return 0.0
    if current == 0:
        return None
    return round(nxt / current - 1.0, 4)


def _at(series, dt):
    if series is None or dt is None:
        return None
    try:
        value = series.loc[dt]
    except KeyError:
        return None
    if isinstance(value, pd.Series):
        value = value.dropna()
        if value.empty:
            return None
        value = value.iloc[-1]
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _date_str(dt: pd.Timestamp) -> str:
    return pd.Timestamp(dt).strftime("%Y-%m-%d")


def _num(value, digits: int):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return round(number, digits)


def _plain(value):
    """Convert pandas / numpy scalars so json.dumps can write the payload."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return _plain(value.item())
        except (ValueError, AttributeError):
            pass
    return value
