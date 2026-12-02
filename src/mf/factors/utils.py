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


def industry_neutralize(raw: pd.DataFrame, sector) -> pd.DataFrame:
    """Subtract cross-sectional sector mean (within date). If no sector, return raw.

    ``sector`` may be a static ``pd.Series`` (one label per name, broadcast across
    dates) or a point-in-time ``pd.DataFrame`` (``date x name`` panel whose rows
    carry the sector the name held *on that date*).  The latter groups per date so
    a name that changed industry is demeaned against its then-peers, not today's.
    """
    if sector is None:
        return raw
    if isinstance(sector, pd.DataFrame):
        sec = sector.reindex(index=raw.index, columns=raw.columns)
        out_np = raw.to_numpy().copy()
        sec_np = sec.to_numpy(dtype=object)
        raw_np = raw.to_numpy()
        for i in range(len(raw)):
            row_sec = sec_np[i]
            if row_sec is None:
                continue
            sec_ok = ~pd.isna(row_sec)
            raw_ok = ~np.isnan(raw_np[i])
            both = sec_ok & raw_ok
            if not both.any():
                continue
            labels, inv = np.unique(row_sec[both], return_inverse=True)
            vals = raw_np[i][both]
            sums = np.bincount(inv, weights=vals)
            counts = np.bincount(inv)
            means = sums / np.maximum(counts, 1)
            out_np[i, both] = vals - means[inv]
        return pd.DataFrame(out_np, index=raw.index, columns=raw.columns)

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
