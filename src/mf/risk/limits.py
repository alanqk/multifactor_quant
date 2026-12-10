"""Book-level limits for the sleeve (union) construction, P0.

The composite top-N path (``mf.portfolio.weights``) caps a name at
``max_name_weight`` and a sector at ``max_sector_weight`` when it *builds* the
book.  The sleeve path never did: each factor sleeve was weighted inside itself
and the sleeves were simply summed, so a cap-weighted sleeve handed one
mega-cap whatever share its market cap implied.  On the published long-30
union book that produced a mean of 16.3% and a peak of **31.2%** in a single
name (NVDA, 2023-09), which is the concentration the risk guide calls the
first thing to fix -- position sizing is the only risk control that always
works, because it needs no forecast.

This module applies the cap to the finished union book instead of to each
sleeve, which is the only place where the overlap between sleeves is visible:

- **single name 10%**: if the fixed point cannot get under the ceiling (caps
  that contradict each other) the book falls back to equal weight, the tightest
  feasible book.
- **sector 30%** when a sector label is supplied (names without a label are
  pooled into one ``__unknown__`` group).
- **MCTR 45%**: no single name may contribute more than 45% of book variance.
  This is the cap that catches a quiet-looking weight with a violent vol, and
  it needs a covariance matrix -- :func:`trailing_cov` builds one from the
  backtest's own daily returns, so there is no look-ahead.

Every step preserves the capital already deployed.  A book whose sleeves are
not all filled (``sum(w) < 1``) keeps its cash: the caps redistribute *within*
the invested part and never lever the book back to 100%.  A book with fewer
than ``min_names`` names cannot satisfy a 10% cap (``n * 0.10 < 1``), so it is
returned untouched rather than silently equal-weighted; production books hold
30-40 names and never hit that branch.

The cap is insurance, not alpha: on the 2016-2025 cap-weighted union book it
costs 24.0% -> 19.1% CAGR and, because the concentration was in mega-caps that
also fell less, the sampled max drawdown got *worse* (-22.0% -> -25.0%).  It is
still the rule because a 31% single name is an uninsurable idiosyncratic bet --
see the cap scan in ``docs/2026-12-10_风控模型方案.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mf.risk.constraints import apply_name_cap, apply_sector_cap

UNKNOWN_SECTOR = "__unknown__"
TOL = 1e-9


@dataclass(frozen=True)
class BookLimits:
    """Limits applied to a finished book.  Fractions of the deployed capital."""

    single: float = 0.10
    single_hard: float = 0.10
    sector: float = 0.30
    mctr: float = 0.45
    min_names: int = 10          # ceil(1 / 0.10): below this a 10% cap is infeasible
    mctr_window: int = 252
    mctr_min_obs: int = 60
    max_iter: int = 60


DEFAULT_BOOK_LIMITS = BookLimits()


def trailing_cov(
    returns: pd.DataFrame,
    as_of: pd.Timestamp,
    names,
    *,
    window: int = 252,
    min_obs: int = 60,
) -> pd.DataFrame | None:
    """Daily covariance of ``names`` over the sessions up to and including ``as_of``.

    ``returns`` must be sorted by date; the window ends at ``as_of`` because the
    book is struck at that close.  Pairs with fewer than ``min_obs`` overlapping
    sessions get a zero covariance and a median-variance diagonal -- a
    name with no history has no measured risk contribution to allocate.
    """
    names = list(dict.fromkeys(names))
    if not names or returns.empty:
        return None
    idx = returns.index
    cut = int(idx.searchsorted(pd.Timestamp(as_of), side="right"))
    start = max(0, cut - window)
    block = returns.iloc[start:cut].reindex(columns=names)
    if len(block) < min_obs:
        return None
    var = block.var(ddof=1).to_numpy(dtype=float)
    cov = block.cov(min_periods=min_obs).reindex(index=names, columns=names)
    values = cov.to_numpy(dtype=float)
    diag = np.diag(values).copy()
    finite = var[np.isfinite(var)]
    fallback = float(np.median(finite)) if finite.size else 0.0
    diag = np.where(np.isfinite(diag), diag, fallback)
    values = np.where(np.isfinite(values), values, 0.0)
    np.fill_diagonal(values, np.maximum(diag, 0.0))
    return pd.DataFrame(values, index=names, columns=names)


def mctr_shares(weights: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Share of book variance contributed by each name (sums to 1 when var > 0)."""
    names = list(weights.index)
    w = weights.to_numpy(dtype=float)
    sigma = cov.reindex(index=names, columns=names).to_numpy(dtype=float)
    var = float(w @ sigma @ w)
    if not np.isfinite(var) or var <= 0:
        return pd.Series(0.0, index=names)
    return pd.Series(w * (sigma @ w) / var, index=names)


def apply_book_limits(
    weights: pd.Series,
    *,
    sector: pd.Series | None = None,
    cov: pd.DataFrame | None = None,
    limits: BookLimits | None = DEFAULT_BOOK_LIMITS,
) -> pd.Series:
    """Cap names, sectors and risk contributions on a finished book.

    ``limits=None`` disables every cap and returns the input unchanged (the
    old behaviour, kept so older reports can still be reproduced).
    """
    w = pd.to_numeric(weights, errors="coerce").dropna()
    w = w[w > 0].astype(float)
    if limits is None or w.empty:
        return w
    total = float(w.sum())
    n = len(w)
    if total <= 0 or n * limits.single < 1.0 - TOL:
        return w

    w = w / total
    sec = None
    if sector is not None and limits.sector < 1.0:
        sec = sector.reindex(w.index).astype("object")
        sec = sec.where(sec.notna(), UNKNOWN_SECTOR)

    # name and sector caps pull against each other, so alternate to a fixed point
    for _ in range(4):
        before = w
        if sec is not None:
            w = apply_sector_cap(w, sec, limits.sector)
        w = apply_name_cap(w, limits.single)
        if float((w - before).abs().max()) < 1e-12:
            break

    if cov is not None and limits.mctr < 1.0:
        w = _cap_mctr(w, cov, limits.mctr, limits.max_iter)
        if sec is not None:
            w = apply_sector_cap(w, sec, limits.sector)
        w = apply_name_cap(w, limits.single)

    if float(w.max()) > limits.single_hard + 1e-9:
        # the caps are inconsistent with the names available (or the fixed
        # point stalled): equal weight is the tightest book we can build
        w = pd.Series(1.0 / n, index=w.index)

    return w * total


def _cap_mctr(w: pd.Series, cov: pd.DataFrame, cap: float, max_iter: int) -> pd.Series:
    """Shrink names above ``cap`` of variance, spreading the remainder pro-rata."""
    w = w.copy()
    for _ in range(max_iter):
        shares = mctr_shares(w, cov)
        over = shares > cap + TOL
        if not over.any():
            break
        w.loc[over] = w.loc[over] * (cap / shares.loc[over])
        total = float(w.sum())
        if total <= 0:
            break
        w = w / total
    return w
