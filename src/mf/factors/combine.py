"""Combine factor ranks into a composite score."""

from __future__ import annotations

import pandas as pd


def combine_factors(
    factors: dict[str, pd.DataFrame],
    weights: dict[str, float] | None = None,
    *,
    min_coverage: float = 1.0,
) -> pd.DataFrame:
    """Weighted average of CS rank panels, gated on factor coverage.

    ``min_coverage`` is the share of the total weight that must be backed by
    real data before a name gets a composite score (1.0 = every enabled factor
    must be present, which is the default).

    The gate matters more than it looks.  Renormalising over whatever factors
    happen to exist (``sum(w_i f_i) / sum(w_i)``) is not missing-neutral: a name
    with no value score keeps its momentum / low-vol weights *at full strength*,
    so an absent fundamental signal silently becomes a bonus instead of a
    penalty, and those names crowd out fully-measured ones.  Names below the
    gate stay ``NaN`` and are dropped by the selection step.
    """
    if not factors:
        raise ValueError("No factors to combine")
    if not 0.0 < min_coverage <= 1.0:
        raise ValueError("min_coverage must be in (0, 1]")

    weights = weights or {k: 1.0 / len(factors) for k in factors}
    # normalize over available keys
    keys = [k for k in factors if k in weights]
    if not keys:
        raise ValueError("weights do not cover any of the factors")
    wsum = sum(weights[k] for k in keys)

    acc = None
    cov = None
    for k in keys:
        f = factors[k]
        w = weights[k] / wsum
        piece = f.fillna(0.0) * w
        mask = f.notna().astype(float) * w
        acc = piece if acc is None else acc.add(piece, fill_value=0)
        cov = mask if cov is None else cov.add(mask, fill_value=0)

    acc = acc.where(cov > 0)
    cov = cov.where(cov > 0)
    out = acc.div(cov)
    out = out.where(cov >= min_coverage - 1e-9)
    return out.astype(float)
