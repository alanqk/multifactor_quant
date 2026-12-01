"""Cross-sectional ranking helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def cs_rank(df: pd.DataFrame, ascending: bool = True) -> pd.DataFrame:
    """Percentile rank in [0, 1] across columns (tickers) for each row (date)."""
    return df.rank(axis=1, pct=True, ascending=ascending, method="average")


def cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0)


def industry_neutralize(raw: pd.DataFrame, sector: pd.Series | None) -> pd.DataFrame:
    """Subtract cross-sectional sector mean (within date). If no sector, return raw.

    Columns are grouped once and the means are broadcast, instead of looping over
    dates: at 3k dates x 9k names the per-date Python loop dominated runtime.
    """
    if sector is None:
        return raw
    sec = sector.reindex(raw.columns)
    mask = sec.notna()
    if not mask.any():
        return raw
    sub = raw.loc[:, mask]
    means = sub.T.groupby(sec[mask]).transform("mean").T
    out = raw.copy()
    out.loc[:, mask] = sub - means
    return out


def safe_div(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    return a.div(b.replace(0, np.nan))
