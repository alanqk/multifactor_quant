"""Per-factor Top-N sleeves: the exercise book (10 names per factor, 30 total).

The production engine (:mod:`mf.backtest.engine`) ranks one composite score and
cuts the top ``n_names``.  The exercise book is built the other way round: every
factor produces its own top-N list, the *union* of the lists is held, and each
factor sleeve gets an equal slice of capital -- so a name that makes two lists
carries two slices and the book still spends 100% of capital on N x k names.

Signals are formed at a month-end close and the position is held over the *next*
month.  Keeping the two months apart is the whole point of the exercise: ranking
on this month's signal and booking this month's return would read the return
before the stock is picked.

Weights are fixed inside the holding month (no intra-month rebalancing), the
return stream is close-to-close daily, and one-way costs are charged on the
rebalance session only.

The finished union book is then capped by :mod:`mf.risk.limits` (single name
10%, sector 30%, MCTR 45%).  Without it a cap-weighted sleeve hands one name
whatever share its market cap implies, and a name that makes two lists adds the
two slices -- the published book peaked at 31% in NVDA before the cap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mf.data.crsp import month_end_sessions
from mf.data.loader import sector_at
from mf.risk.limits import (
    DEFAULT_BOOK_LIMITS,
    BookLimits,
    apply_book_limits,
    trailing_cov,
)

MONTHS_PER_YEAR = 12


@dataclass
class SleeveBook:
    """Backtest output for one weighting scheme."""

    weighting: str
    daily: pd.DataFrame        # index=session, columns = factors + "portfolio", gross of costs
    monthly: pd.DataFrame      # month-end, net of costs
    nav: pd.DataFrame          # month-end, starts at 1.0
    turnover: pd.DataFrame     # index=signal date, one-way
    selections: pd.DataFrame   # one row per (signal date, sleeve, name)
    holdings: pd.DataFrame     # one row per (signal date, held name), union of sleeves
    signal_dates: pd.DatetimeIndex


def build_universe(
    tradable: pd.DataFrame,
    market_cap: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    size: int,
) -> pd.DataFrame:
    """Month-end pool: the ``size`` largest tradable names by that day's cap.

    Ranked on the day's own market cap, so the pool is point-in-time (a name that
    was a mid cap in 2016 does not get in on its 2025 size).
    """
    out = pd.DataFrame(False, index=signal_dates, columns=tradable.columns)
    for dt in signal_dates:
        if dt not in tradable.index or dt not in market_cap.index:
            continue
        ok = tradable.loc[dt].fillna(False) & market_cap.loc[dt].gt(0)
        out.loc[dt, market_cap.loc[dt].where(ok).nlargest(size).index] = True
    return out


def pool_weights(
    universe: pd.DataFrame,
    tradable: pd.DataFrame,
    market_cap: pd.DataFrame | None,
    weighting: str,
) -> pd.DataFrame:
    """Fixed-weight history of the whole pool (the benchmark book)."""
    w_hist = pd.DataFrame(np.nan, index=universe.index, columns=tradable.columns,
                          dtype="float32")
    for dt in universe.index:
        members = universe.loc[dt].fillna(False) & tradable.loc[dt].fillna(False)
        names = members[members].index
        if not len(names):
            continue
        if weighting == "cap" and market_cap is not None and dt in market_cap.index:
            c = market_cap.loc[dt].reindex(names).astype(float)
            c = c.where(c > 0)
            if c.notna().all() and float(c.sum()) > 0:
                w_hist.loc[dt, names] = (c / float(c.sum())).to_numpy(dtype="float32")
                continue
        w_hist.loc[dt, names] = 1.0 / len(names)
    return w_hist


def select_top(
    score: pd.Series,
    tradable: pd.Series | None,
    universe: pd.Series | None,
    n: int,
) -> pd.Series:
    """Top ``n`` names by score, restricted to tradable / in-pool names."""
    s = score.dropna()
    if s.empty or n <= 0:
        return pd.Series(dtype=float)
    keep = np.ones(len(s), dtype=bool)
    if tradable is not None:
        keep &= tradable.reindex(s.index).fillna(False).to_numpy(dtype=bool)
    if universe is not None:
        keep &= universe.reindex(s.index).fillna(False).to_numpy(dtype=bool)
    s = s[keep]
    if s.empty:
        return s
    return s.sort_values(ascending=False).head(n)


def _sleeve_weights(
    selected: pd.Series,
    cap: pd.Series | None,
    weighting: str,
    capital: float,
) -> pd.Series:
    """Weights inside one sleeve, scaled to ``capital`` (a share of the book)."""
    if selected.empty:
        return pd.Series(dtype=float)
    if weighting == "cap" and cap is not None:
        c = cap.reindex(selected.index).astype(float)
        c = c.where(c > 0)
        if c.notna().all() and float(c.sum()) > 0:
            w = c / float(c.sum())
            return w * capital
        # a name with no market cap would silently leave the sleeve: fall back
        # to equal weight rather than drop it
    elif weighting not in ("equal", "cap"):
        raise ValueError(f"unknown weighting: {weighting!r}")
    return pd.Series(capital / len(selected), index=selected.index)


def daily_from_weights(
    w_hist: pd.DataFrame,
    returns: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
) -> pd.Series:
    """Hold each signal date's weights from the next session to the next signal."""
    idx = returns.index
    out = pd.Series(0.0, index=idx)
    for i, dt in enumerate(signal_dates):
        start = int(idx.searchsorted(dt)) + 1          # weights set at dt's close
        end = (int(idx.searchsorted(signal_dates[i + 1])) + 1
               if i + 1 < len(signal_dates) else len(idx))
        if start >= end:
            continue
        w = w_hist.loc[dt].dropna()
        w = w[w > 0]
        if w.empty:
            continue
        block = returns.iloc[start:end][w.index].fillna(0.0)
        out.iloc[start:end] = block.mul(w, axis=1).sum(axis=1).to_numpy()
    return out


def monthly_from_daily(daily: pd.Series) -> pd.Series:
    """Compound a daily return stream into month-end returns."""
    if daily.empty:
        return daily
    monthly = (1.0 + daily).groupby(daily.index.to_period("M")).prod() - 1.0
    monthly.index = monthly.index.to_timestamp(how="end").normalize()
    monthly.index.name = "date"
    return monthly


def run_sleeve_book(
    scores: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    tradable: pd.DataFrame,
    *,
    universe: pd.DataFrame | None = None,
    market_cap: pd.DataFrame | None = None,
    signal_dates: pd.DatetimeIndex | None = None,
    n_per_factor: int = 10,
    weighting: str = "equal",
    cost_bps_one_way: float = 0.0,
    first_hold_date: pd.Timestamp | None = None,
    sector: pd.DataFrame | pd.Series | None = None,
    book_limits: BookLimits | None = DEFAULT_BOOK_LIMITS,
) -> SleeveBook:
    """Rank each factor, hold the union of the top-N lists, rebalance monthly.

    ``scores`` maps a factor name to a wide score panel (higher = better) and
    every sleeve receives ``1 / len(scores)`` of the capital.  ``universe`` is the
    boolean pool mask (e.g. the month-end top-500 by cap); ``tradable`` is the
    price / liquidity mask.  Scores must already be PIT.

    The finished union book is passed through :func:`mf.risk.limits.apply_book_limits`
    (single name 10%, sector 30%, MCTR 45%), because a name that makes two lists
    and a cap-weighted sleeve otherwise concentrate the book far beyond what
    the composite path allows.  Pass ``book_limits=None`` for the uncapped
    construction; ``sector`` may be a PIT panel (indexed by date) or a static
    name -> sector map.
    """
    if not scores:
        raise ValueError("no factor scores")
    full_idx = returns.index
    if signal_dates is None:
        signal_dates = month_end_sessions(full_idx)
    else:
        signal_dates = pd.DatetimeIndex(sorted(set(signal_dates))).intersection(full_idx)
    if len(signal_dates) < 2:
        raise ValueError("need at least two signal dates")
    # the first signal sits on the last session *before* the holding window, so
    # it must not be clipped away by first_hold_date
    idx = full_idx
    if first_hold_date is not None:
        idx = full_idx[full_idx >= pd.Timestamp(first_hold_date)]
    if not len(idx):
        raise ValueError("no sessions inside the holding window")

    port_names = [*scores.keys(), "portfolio"]
    k = len(scores)
    w_hist = {
        name: pd.DataFrame(np.nan, index=signal_dates, columns=returns.columns,
                           dtype="float32")
        for name in port_names
    }
    turnover = pd.DataFrame(0.0, index=signal_dates, columns=port_names)
    prev = {name: pd.Series(dtype=float) for name in port_names}
    sel_rows: list[pd.DataFrame] = []
    hold_rows: list[pd.DataFrame] = []

    for dt in signal_dates:
        total = pd.Series(dtype=float)
        members: dict[str, list[int]] = {}
        for fname, panel in scores.items():
            if dt not in panel.index:
                continue
            cap = market_cap.loc[dt] if market_cap is not None and dt in market_cap.index else None
            uni = universe.loc[dt] if universe is not None and dt in universe.index else None
            sel = select_top(panel.loc[dt], tradable.loc[dt], uni, n_per_factor)
            if sel.empty:
                continue
            # sleeves are tracked at 100% of a standalone book so their CAGR /
            # vol can be compared with SPY; the combined book spends 1/k each
            w = _sleeve_weights(sel, cap, weighting, capital=1.0)
            if w.empty:
                continue
            w_hist[fname].loc[dt, w.index] = w.to_numpy(dtype="float32")
            total = w if total.empty else total.add(w, fill_value=0.0)
            members[fname] = list(w.index)
            sel_rows.append(pd.DataFrame({
                "signal_date": dt,
                "sleeve": fname,
                "permno": w.index,
                "rank": np.arange(1, len(w) + 1),
                "score": sel.reindex(w.index).to_numpy(),
                "weight": w.to_numpy(),
            }))
        if not total.empty:
            book = total / k
            if book_limits is not None:
                cov = (trailing_cov(returns, dt, book.index,
                                    window=book_limits.mctr_window,
                                    min_obs=book_limits.mctr_min_obs)
                       if book_limits.mctr < 1.0 else None)
                book = apply_book_limits(book, sector=sector_at(sector, dt), cov=cov,
                                         limits=book_limits)
            w_hist["portfolio"].loc[dt, book.index] = book.to_numpy(dtype="float32")

        # turnover is measured on every sleeve, including one that went to cash
        for name in port_names:
            cur = w_hist[name].loc[dt].dropna()
            p = prev[name].reindex(cur.index.union(prev[name].index)).fillna(0.0)
            c = cur.reindex(p.index).fillna(0.0)
            turnover.loc[dt, name] = 0.5 * float((c - p).abs().sum())
            prev[name] = cur
        if total.empty:
            continue

        rec = pd.DataFrame({"signal_date": dt, "permno": book.index,
                            "weight": book.to_numpy()})
        rec["selected_by"] = ["+".join(f for f, names in members.items() if p in names)
                              for p in book.index]
        for fname, panel in scores.items():
            rec[f"score_{fname}"] = (panel.loc[dt].reindex(book.index).to_numpy()
                                     if dt in panel.index else np.nan)
        hold_rows.append(rec)

    daily = {"portfolio": daily_from_weights(w_hist["portfolio"], returns, signal_dates)}
    for fname in scores:
        daily[fname] = daily_from_weights(w_hist[fname], returns, signal_dates)
    daily_df = pd.DataFrame(daily).fillna(0.0)

    # costs: one-way turnover x bps, charged on the session the book changes
    if cost_bps_one_way:
        cost = turnover * (cost_bps_one_way / 1e4)
        for name in port_names:
            on = cost[name].reindex(daily_df.index).dropna()
            daily_df.loc[on.index, name] = daily_df.loc[on.index, name] - on

    daily_df = daily_df.loc[daily_df.index >= idx[0]]
    monthly = daily_df.apply(monthly_from_daily)
    nav = (1.0 + monthly).cumprod()

    selections = (pd.concat(sel_rows, ignore_index=True)
                  if sel_rows else pd.DataFrame(columns=["signal_date", "sleeve", "permno",
                                                         "rank", "score", "weight"]))
    holdings = (pd.concat(hold_rows, ignore_index=True)
                if hold_rows else pd.DataFrame(columns=["signal_date", "permno", "weight"]))
    return SleeveBook(
        weighting=weighting,
        daily=daily_df,
        monthly=monthly,
        nav=nav,
        turnover=turnover,
        selections=selections,
        holdings=holdings,
        signal_dates=signal_dates,
    )


def summarize_monthly(
    ret: pd.Series,
    *,
    rf: pd.Series | None = None,
    benchmark: pd.Series | None = None,
    turnover: pd.Series | None = None,
) -> dict:
    """Headline metrics on a monthly return series (the guide's conventions).

    Annualisation uses 12 months (CAGR is geometric, volatility is
    ``std * sqrt(12)``), Sharpe is ``mean(excess) / std(excess) * sqrt(12)`` with
    excess measured over the risk-free month, and drawdown comes off the monthly
    net asset value -- all identical to the Excel sheet.
    """
    ret = ret.dropna()
    if ret.empty:
        return {}
    n = len(ret)
    years = n / MONTHS_PER_YEAR
    total = float((1.0 + ret).prod() - 1.0)
    cagr = float((1.0 + total) ** (1.0 / years) - 1.0) if years > 0 else np.nan
    vol = float(ret.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR))

    if rf is not None:
        ex = (ret - rf.reindex(ret.index).fillna(0.0)).dropna()
    else:
        ex = ret
    sharpe = float(ex.mean() / ex.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR)) if ex.std(ddof=1) > 0 else np.nan
    down = ex.clip(upper=0.0)
    sortino = (float(ex.mean() / down.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR))
               if down.std(ddof=1) > 0 else np.nan)

    nav = (1.0 + ret).cumprod()
    # the starting NAV of 1 is the first peak (the guide's MAX(1, ...)), otherwise
    # a book that loses money in month one reports a 0% drawdown
    dd = nav / nav.cummax().clip(lower=1.0) - 1.0
    mdd = float(dd.min())
    calmar = float(cagr / abs(mdd)) if mdd < 0 else np.nan

    out = {
        "months": int(n),
        "years": round(years, 2),
        "start": str(ret.index[0].date()),
        "end": str(ret.index[-1].date()),
        "total_return": round(total, 4),
        "cagr": round(cagr, 4),
        "ann_vol": round(vol, 4),
        "sharpe": round(sharpe, 3) if sharpe == sharpe else None,
        "sortino": round(sortino, 3) if sortino == sortino else None,
        "max_drawdown": round(mdd, 4),
        "calmar": round(calmar, 3) if calmar == calmar else None,
        "hit_rate": round(float((ret > 0).mean()), 3),
        "best_month": round(float(ret.max()), 4),
        "worst_month": round(float(ret.min()), 4),
    }
    if rf is not None:
        rf_m = rf.reindex(ret.index).fillna(0.0)
        out["rf_cagr"] = round(float((1.0 + rf_m).prod() ** (1.0 / years) - 1.0), 4)
        out["excess_cagr_vs_rf"] = round(cagr - out["rf_cagr"], 4)
        out["excess_mean_ann"] = round(float(ex.mean() * MONTHS_PER_YEAR), 4)
    if benchmark is not None:
        b = benchmark.reindex(ret.index)
        b_cagr = float((1.0 + b.dropna()).prod() ** (1.0 / years) - 1.0)
        active = (ret - b.fillna(0.0))
        te = float(active.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR))
        out["bench_cagr"] = round(b_cagr, 4)
        out["excess_cagr_vs_bench"] = round(cagr - b_cagr, 4)
        out["tracking_error"] = round(te, 4)
        out["information_ratio"] = round(float(active.mean() * MONTHS_PER_YEAR / te), 3) if te > 0 else None
    if turnover is not None:
        t = turnover.dropna()
        out["avg_turnover_one_way"] = round(float(t[t > 0].mean()), 3) if (t > 0).any() else 0.0
    return out
