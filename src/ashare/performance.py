"""Performance statistics (spec section 14).

All numbers come from the fee-paid daily account returns; nothing is rounded
before the cumulative net value is built.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365.2425
TRADING_DAYS = 252


def drawdown(nav: pd.Series) -> pd.Series:
    peak = nav.cummax().clip(lower=1.0)
    return nav / peak - 1.0


def stats(ret: pd.Series) -> dict[str, float]:
    r = ret.dropna()
    if r.empty:
        return {k: float("nan") for k in
                ("cagr", "sharpe", "vol", "max_drawdown", "calmar", "years",
                 "total_return", "hit_rate")}
    nav = (1.0 + r).cumprod()
    dd = drawdown(nav)
    years = ((r.index[-1] - r.index[0]).days + 1) / DAYS_PER_YEAR
    sd = float(r.std(ddof=1))
    flat = not np.isfinite(sd) or sd <= 1e-12
    vol = 0.0 if flat else sd * np.sqrt(TRADING_DAYS)
    sharpe = float("nan") if flat else float(r.mean()) / sd * np.sqrt(TRADING_DAYS)
    cagr = float(nav.iloc[-1]) ** (1.0 / years) - 1.0 if years > 0 else np.nan
    mdd = float(dd.min())
    return {
        "cagr": cagr,
        "sharpe": sharpe,
        "vol": vol,
        "max_drawdown": mdd,
        "calmar": cagr / abs(mdd) if mdd < 0 else float("nan"),
        "years": years,
        "total_return": float(nav.iloc[-1]) - 1.0,
        "hit_rate": float((r > 0).mean()),
    }


def annual_returns(ret: pd.Series) -> pd.Series:
    r = ret.dropna()
    if r.empty:
        return pd.Series(dtype=float)
    return (1.0 + r).groupby(r.index.year).prod() - 1.0


def monthly_returns(ret: pd.Series) -> pd.Series:
    r = ret.dropna()
    if r.empty:
        return pd.Series(dtype=float)
    out = (1.0 + r).groupby(r.index.to_period("M")).prod() - 1.0
    out.index = out.index.to_timestamp(how="end").normalize()
    return out


__all__ = ["stats", "drawdown", "annual_returns", "monthly_returns"]
