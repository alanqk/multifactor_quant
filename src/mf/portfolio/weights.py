"""Map composite scores to portfolio weights with risk overlays."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mf.risk.constraints import apply_name_cap, apply_sector_cap

_UNKNOWN_SECTOR = "__unknown__"


def _select_with_sector_quota(
    s: pd.Series,
    n: int,
    sector: pd.Series | None,
    max_sector_weight: float,
) -> pd.Series:
    """Take the top ``n`` names by score, capping how many may come per sector.

    The cap is applied while *choosing* names (``max_sector_weight * n`` slots
    per sector) instead of rescaling finished weights.  A post-hoc squash
    forces sector members below ``1/n`` and then dilutes the rest, so the book
    stops being equal weight and the cap is only approximately met.
    """
    ranked = s.sort_values(ascending=False, kind="mergesort")
    if sector is None or max_sector_weight is None or max_sector_weight >= 1.0:
        return ranked.head(n)

    sec = sector.reindex(ranked.index).astype("object")
    sec = sec.where(sec.notna(), _UNKNOWN_SECTOR)
    quota = max(1, int(np.floor(max_sector_weight * n + 1e-9)))

    picked: list = []
    counts: dict = {}
    for name in ranked.index:
        grp = sec.loc[name]
        if counts.get(grp, 0) >= quota:
            continue
        counts[grp] = counts.get(grp, 0) + 1
        picked.append(name)
        if len(picked) == n:
            break
    return ranked.loc[picked]


def scores_to_weights(
    score: pd.Series,
    tradable: pd.Series,
    *,
    long_pct: float = 0.30,
    n_names: int | None = None,
    weighting: str = "equal",
    max_name_weight: float = 0.10,
    max_sector_weight: float = 0.35,
    min_names: int = 5,
    sector: pd.Series | None = None,
) -> pd.Series:
    """Top-N by composite score, equal weight unless ``weighting='score'``.

    ``max_sector_weight`` limits the *number* of names per sector at selection
    time, so an equal-weight book stays at ``1/n`` per name.  ``max_name_weight``
    only binds for ``weighting='score'``: at ``n`` names the equal-weight
    ceiling is ``1/n`` by construction.
    """
    s = pd.to_numeric(score, errors="coerce")
    s = s.where(tradable.reindex(s.index).fillna(False)).dropna()
    if s.empty:
        return pd.Series(dtype=float)

    if n_names:
        n = min(max(min_names, int(n_names)), len(s))
    else:
        n = max(min_names, int(np.ceil(len(s) * long_pct)))
        n = min(n, len(s))
    top = _select_with_sector_quota(s, n, sector, max_sector_weight)
    if top.empty:
        return pd.Series(dtype=float)

    if weighting == "score":
        # shift to positive
        x = top - top.min() + 1e-6
        w = x / x.sum()
        w = apply_name_cap(w, max_name_weight)
        # score weights drift away from 1/n, so the sector cap is re-checked
        w = apply_sector_cap(w, sector, max_sector_weight)
        return w

    return pd.Series(1.0 / len(top), index=top.index)
