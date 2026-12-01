"""Percentile long/short factor buckets (the exercise sheet's 30% / 30% sort).

Each month-end a factor's score is cut at its 70th / 30th percentile inside the
pool: the names above 70 are held long, the names below 30 are shorted, and the
middle 40% is ignored.  This is the construction in ``因子练习_答案版.xlsx``
(``PERCENTILE(...,0.7)`` / ``0.3``), and it is what makes a factor's own return
series readable without picking an arbitrary "10 names" cut-off.

The long-short series is the *difference of the two monthly return series*, not
a compounded spread, because that is how the workbook's 因子收益 sheet defines it
(``多空 = 多头 − 空头`` row by row).  Single-side portfolios are charged one-way
costs on their own turnover.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mf.backtest.sleeves import daily_from_weights, month_end_sessions, monthly_from_daily


@dataclass
class BucketBook:
    """Monthly return matrix plus the diagnostics behind it."""

    monthly: pd.DataFrame      # columns: "<factor>__<long|short|ls>__<weighting>"
    turnover: pd.DataFrame     # index = signal date, same columns as monthly
    counts: pd.DataFrame       # index = signal date, columns "<factor>__<side>__n"
    signal_dates: pd.DatetimeIndex


def _eligible(
    score: pd.Series,
    tradable: pd.Series,
    universe: pd.Series | None,
) -> pd.Series:
    s = score.dropna()
    if s.empty:
        return s
    keep = tradable.reindex(s.index).fillna(False).to_numpy(dtype=bool, copy=True)
    if universe is not None:
        keep &= universe.reindex(s.index).fillna(False).to_numpy(dtype=bool, copy=True)
    return s[keep]


def _side_weights(
    names: pd.Index,
    cap: pd.Series | None,
    weighting: str,
) -> pd.Series:
    """Weights inside one side of the book (they always sum to 1)."""
    if len(names) == 0:
        return pd.Series(dtype=float)
    if weighting == "cap" and cap is not None:
        c = cap.reindex(names).astype(float).where(lambda x: x > 0)
        if c.notna().all() and float(c.sum()) > 0:
            return c / float(c.sum())
    elif weighting not in ("equal", "cap"):
        raise ValueError(f"unknown weighting: {weighting!r}")
    return pd.Series(1.0 / len(names), index=names)


def run_factor_buckets(
    scores: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    tradable: pd.DataFrame,
    *,
    universe: pd.DataFrame | None = None,
    market_cap: pd.DataFrame | None = None,
    signal_dates: pd.DatetimeIndex | None = None,
    long_pct: float = 0.30,
    short_pct: float = 0.30,
    weightings: tuple[str, ...] = ("equal", "cap"),
    cost_bps_one_way: float = 0.0,
    min_names: int = 5,
    first_hold_date: pd.Timestamp | None = None,
) -> BucketBook:
    """Long the top ``long_pct``, short the bottom ``short_pct``, every month."""
    if not scores:
        raise ValueError("no factor scores")
    full_idx = returns.index
    if signal_dates is None:
        signal_dates = month_end_sessions(full_idx)
    else:
        signal_dates = pd.DatetimeIndex(sorted(set(signal_dates))).intersection(full_idx)
    if len(signal_dates) < 2:
        raise ValueError("need at least two signal dates")

    monthly_cols: dict[str, pd.Series] = {}
    turnover = pd.DataFrame(0.0, index=signal_dates, columns=[])
    counts = pd.DataFrame(0, index=signal_dates, columns=[])

    for w in weightings:
        for fname, panel in scores.items():
            w_long = pd.DataFrame(np.nan, index=signal_dates, columns=returns.columns,
                                  dtype="float32")
            w_short = pd.DataFrame(np.nan, index=signal_dates, columns=returns.columns,
                                   dtype="float32")
            to_long: dict[pd.Timestamp, float] = {}
            to_short: dict[pd.Timestamp, float] = {}
            n_long: dict[pd.Timestamp, int] = {}
            n_short: dict[pd.Timestamp, int] = {}
            prev_l = pd.Series(dtype=float)
            prev_s = pd.Series(dtype=float)

            for dt in signal_dates:
                if dt not in panel.index:
                    continue
                cap = (market_cap.loc[dt]
                       if market_cap is not None and dt in market_cap.index else None)
                uni = (universe.loc[dt]
                       if universe is not None and dt in universe.index else None)
                s = _eligible(panel.loc[dt], tradable.loc[dt], uni)
                if len(s) < max(min_names, 2):
                    continue
                hi = float(s.quantile(1.0 - long_pct))
                lo = float(s.quantile(short_pct))
                longs = s[s >= hi]
                shorts = s[s <= lo]
                if len(longs) < min_names or len(shorts) < min_names:
                    continue
                wl = _side_weights(longs.index, cap, w)
                ws = _side_weights(shorts.index, cap, w)
                w_long.loc[dt, wl.index] = wl.to_numpy(dtype="float32")
                w_short.loc[dt, ws.index] = ws.to_numpy(dtype="float32")
                to_long[dt] = 0.5 * float(
                    (wl - prev_l.reindex(wl.index).fillna(0.0)).abs().sum()
                    + prev_l.drop(wl.index, errors="ignore").abs().sum())
                to_short[dt] = 0.5 * float(
                    (ws - prev_s.reindex(ws.index).fillna(0.0)).abs().sum()
                    + prev_s.drop(ws.index, errors="ignore").abs().sum())
                prev_l, prev_s = wl, ws
                n_long[dt] = len(wl)
                n_short[dt] = len(ws)

            daily_l = daily_from_weights(w_long, returns, signal_dates)
            daily_s = daily_from_weights(w_short, returns, signal_dates)
            if cost_bps_one_way:
                bps = cost_bps_one_way / 1e4
                tl = pd.Series(to_long).reindex(daily_l.index).fillna(0.0)
                ts = pd.Series(to_short).reindex(daily_s.index).fillna(0.0)
                daily_l = daily_l - tl * bps
                daily_s = daily_s - ts * bps

            m_long = monthly_from_daily(daily_l)
            m_short = monthly_from_daily(daily_s)
            monthly_cols[f"{fname}__long__{w}"] = m_long
            monthly_cols[f"{fname}__short__{w}"] = m_short
            monthly_cols[f"{fname}__ls__{w}"] = m_long - m_short

            turnover[f"{fname}__long__{w}"] = pd.Series(to_long).reindex(signal_dates)
            turnover[f"{fname}__short__{w}"] = pd.Series(to_short).reindex(signal_dates)
            counts[f"{fname}__long__n"] = pd.Series(n_long).reindex(signal_dates).fillna(0).astype(int)
            counts[f"{fname}__short__n"] = pd.Series(n_short).reindex(signal_dates).fillna(0).astype(int)

    monthly = pd.DataFrame(monthly_cols)
    if first_hold_date is not None:
        monthly = monthly.loc[monthly.index >= pd.Timestamp(first_hold_date)]
    return BucketBook(monthly=monthly, turnover=turnover, counts=counts,
                      signal_dates=signal_dates)
