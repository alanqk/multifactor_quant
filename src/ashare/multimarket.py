"""Blend the US multifactor book with the A-share small-cap book.

Both series are daily fee-paid returns on their own trading calendars.  The
blend is formed on the union of the two calendars over the overlapping period;
days on which one market is closed contribute a zero return for that sleeve,
which is the usual calendar-alignment convention for a two-market portfolio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ashare.performance import stats

DEFAULT_STEP = 0.05


def align(ashare: pd.Series, us: pd.Series) -> pd.DataFrame:
    a = ashare.dropna()
    u = us.dropna()
    if a.empty or u.empty:
        raise ValueError("both return series must contain observations")
    start = max(a.index[0], u.index[0])
    end = min(a.index[-1], u.index[-1])
    idx = a.index.union(u.index).sort_values()
    idx = idx[(idx >= start) & (idx <= end)]
    frame = pd.DataFrame({
        "ashare": a.reindex(idx).fillna(0.0),
        "us": u.reindex(idx).fillna(0.0),
    })
    return frame


def combine(frame: pd.DataFrame, w_ashare: float) -> pd.Series:
    return w_ashare * frame["ashare"] + (1.0 - w_ashare) * frame["us"]


@dataclass
class ScanRow:
    w_ashare: float
    cagr: float
    vol: float
    sharpe: float
    max_drawdown: float
    calmar: float


def scan(frame: pd.DataFrame, step: float = DEFAULT_STEP) -> pd.DataFrame:
    weights = np.round(np.arange(0.0, 1.0 + 1e-9, step), 4)
    rows = []
    for w in weights:
        st = stats(combine(frame, float(w)))
        rows.append({"w_ashare": float(w), "w_us": float(1.0 - w), **st})
    return pd.DataFrame(rows)


def best(scan_frame: pd.DataFrame, objective: str = "sharpe") -> pd.Series:
    if objective not in scan_frame.columns:
        raise KeyError(f"unknown objective {objective!r}")
    col = scan_frame[objective]
    ranked = scan_frame.assign(_key=col.fillna(-np.inf))
    return ranked.sort_values("_key", ascending=False).iloc[0].drop(labels="_key")


def correlation(frame: pd.DataFrame) -> float:
    return float(frame["ashare"].corr(frame["us"]))


__all__ = ["align", "combine", "scan", "best", "correlation", "ScanRow"]
