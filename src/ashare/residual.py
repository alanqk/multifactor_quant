"""Residual momentum (spec section 8).

Every month ``m`` gets equal-weight market and size factors built from the
*previous* month-end non-micro universe, plus a leave-one-out industry return.
Each stock then runs a 36-month rolling OLS with intercept; the last six
residuals (at least four) are averaged to form ``J``.  The three-factor fit
replaces the two-factor fit whenever it is admissible, but a missing industry
does not remove a stock permanently.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ashare.universe import LARGE, SMALL, UniversePanel

WINDOW = 36
MIN_MONTHS = 24
AVG_MONTHS = 6
MIN_AVG = 4
IND_MIN = 6
_CHUNK = 4000


@dataclass
class ResidualPanel:
    dates: pd.DatetimeIndex
    j: pd.DataFrame            # dates x codes, mean residual over the last 6 months
    mkt: pd.Series
    smb: pd.Series


def build(monthly: pd.DataFrame, universe: UniversePanel,
          industry: pd.DataFrame) -> ResidualPanel:
    months = universe.dates
    codes = universe.mc.columns
    ret = monthly.reindex(index=months, columns=codes)
    ind = industry.reindex(index=months, columns=codes)

    r = ret.to_numpy(dtype=float)
    g = universe.group.to_numpy()
    ind_v = ind.to_numpy(dtype=object)

    n_months, n_codes = r.shape
    mkt = np.full(n_months, np.nan)
    smb = np.full(n_months, np.nan)
    ind_ret = np.full((n_months, n_codes), np.nan)

    for i in range(1, n_months):
        g_prev = g[i - 1]
        ri = r[i]
        pool = (g_prev == SMALL) | (g_prev == LARGE)
        valid = pool & np.isfinite(ri)
        if not valid.any():
            continue
        mkt[i] = ri[valid].mean()
        small = valid & (g_prev == SMALL)
        large = valid & (g_prev == LARGE)
        if small.any() and large.any():
            smb[i] = ri[small].mean() - ri[large].mean()
        ind_ret[i] = _peer_returns(ri, ind_v[i - 1], valid)

    j = np.full((n_months, n_codes), np.nan)
    for k in range(WINDOW - 1, n_months):
        lo = k - WINDOW + 1
        j[k] = _window_j(r[lo:k + 1].T, mkt[lo:k + 1], smb[lo:k + 1],
                         ind_ret[lo:k + 1].T)

    return ResidualPanel(
        dates=months,
        j=pd.DataFrame(j, index=months, columns=codes),
        mkt=pd.Series(mkt, index=months),
        smb=pd.Series(smb, index=months),
    )


def _peer_returns(r: np.ndarray, ind_row: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Leave-one-out industry mean; NaN unless the cohort has >= 6 valid names."""
    out = np.full(r.shape, np.nan)
    sel = valid & pd.notna(ind_row)
    if not sel.any():
        return out
    s = pd.Series(r[sel], index=ind_row[sel])
    counts = s.groupby(level=0).transform("count")
    sums = s.groupby(level=0).transform("sum")
    peer = ((sums - s) / (counts - 1)).where(counts >= IND_MIN)
    out[sel] = peer.to_numpy(dtype=float)
    return out


def _window_j(y_w: np.ndarray, mkt_w: np.ndarray, smb_w: np.ndarray,
              ind_w: np.ndarray) -> np.ndarray:
    """Mean tap of residuals in a 36-month window, per stock."""
    n = y_w.shape[0]
    out = np.full(n, np.nan)
    valid2 = np.isfinite(y_w) & np.isfinite(mkt_w) & np.isfinite(smb_w)
    y0 = np.where(valid2, y_w, 0.0)
    x2 = np.stack([np.ones_like(y_w),
                   np.broadcast_to(mkt_w, y_w.shape),
                   np.broadcast_to(smb_w, y_w.shape)], axis=2)
    x2 = np.where(valid2[:, :, None], x2, 0.0)
    j2 = _ols_tap(y_w, x2, y0, valid2)

    valid3 = valid2 & np.isfinite(ind_w)
    if valid3.any():
        y3 = np.where(valid3, y_w, 0.0)
        x3 = np.concatenate([np.where(valid3[:, :, None], x2, 0.0),
                             np.where(valid3, ind_w, 0.0)[:, :, None]], axis=2)
        j3 = _ols_tap(y_w, x3, y3, valid3)
        j2 = np.where(np.isfinite(j3), j3, j2)
    out[:] = j2
    return out


def _ols_tap(y_w: np.ndarray, x: np.ndarray, y0: np.ndarray,
             valid: np.ndarray) -> np.ndarray:
    """Fit one OLS per stock and average its last six admissible residuals."""
    n, window, p = x.shape
    out = np.full(n, np.nan)
    for start in range(0, n, _CHUNK):
        sl = slice(start, min(start + _CHUNK, n))
        xc = x[sl]
        yc = y0[sl]
        vc = valid[sl]
        xtx = np.einsum("nmi,nmj->nij", xc, xc)
        xty = np.einsum("nmi,nm->ni", xc, yc)
        cnt = vc.sum(axis=1)
        ok = cnt >= MIN_MONTHS
        if not ok.any():
            continue
        rank = np.linalg.matrix_rank(xtx)
        ok &= rank == p
        beta = np.full((xc.shape[0], p), np.nan)
        if ok.any():
            beta[ok] = np.linalg.solve(xtx[ok], xty[ok][..., None])[..., 0]
        tail = slice(window - AVG_MONTHS, window)
        v6 = vc[:, tail]
        pred = np.einsum("nmi,ni->nm", xc[:, tail], beta)
        eps = np.where(v6, y_w[sl][:, tail] - pred, np.nan)
        n_eps = np.isfinite(eps).sum(axis=1)
        total = np.nansum(eps, axis=1)
        mean = np.where(n_eps > 0, total / np.maximum(n_eps, 1), np.nan)
        out[sl] = np.where(n_eps >= MIN_AVG, mean, np.nan)
    return out


__all__ = ["ResidualPanel", "build", "WINDOW", "MIN_MONTHS", "AVG_MONTHS", "MIN_AVG"]
