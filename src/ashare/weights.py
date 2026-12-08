"""Historical rank ICs and the linear-programming factor weights (spec 9).

Each month keeps the five factor scores of its *candidate* set.  The next
month's return label, measured from the first close after the signal to the
last close of the holding month, gives that month's five rank ICs.  At every
signal date the last twelve *consecutive* calendar months are required; any
gap or any missing cell falls back to the fixed weights.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from ashare.data import AshareData
from ashare.schema import FALLBACK_WEIGHTS, IC_MIN_NAMES, IC_MONTHS

FACTOR_COLUMNS = ("d_score", "v_score", "h_score", "l_score", "j_score")
WEIGHT_KEYS = ("dividend", "value", "quality_growth", "low_vol", "residual_momentum")


def month_label(s) -> pd.Period:
    return pd.Period(pd.Timestamp(s), freq="M")


def monthly_ic(cand_scores: pd.DataFrame, s_prev, s, md: AshareData) -> pd.Series:
    """Five rank ICs for the holding month that ends on ``s`` (spec 9.1)."""
    cal = md.calendar
    i0 = cal.get_loc(pd.Timestamp(s_prev))
    i1 = cal.get_loc(pd.Timestamp(s))
    start = i0 + 2                      # returns strictly after the entry close
    end = i1 + 1
    if start < end:
        seg = md.returns.iloc[start:end]
        y = (1.0 + seg).prod(min_count=1) - 1.0
    else:
        y = pd.Series(np.nan, index=md.returns.columns)

    y = y.reindex(cand_scores.index)
    if "delist_date" in md.securities.columns:
        delist = pd.to_datetime(md.securities.set_index("code")["delist_date"],
                                errors="coerce").reindex(cand_scores.index)
        entry = cal[i0 + 1] if i0 + 1 < len(cal) else cal[-1]
        late = delist.gt(entry) & delist.le(cal[i1])
        y[late.fillna(False)] = -1.0

    valid = y.notna()
    if int(valid.sum()) < IC_MIN_NAMES:
        return pd.Series(np.nan, index=list(FACTOR_COLUMNS))
    yv = y[valid].rank()
    if yv.nunique() < 2:
        return pd.Series(np.nan, index=list(FACTOR_COLUMNS))
    xs = cand_scores.loc[valid, list(FACTOR_COLUMNS)]
    out = {}
    for col in FACTOR_COLUMNS:
        xr = xs[col].rank()
        out[col] = float(xr.corr(yv)) if xr.nunique() > 1 else np.nan
    return pd.Series(out)


def ic_matrix(history: dict[pd.Period, pd.Series], s) -> pd.DataFrame | None:
    """The 12 x 5 matrix for signal month ``s``; ``None`` when incomplete."""
    p = month_label(s)
    months = [p - k for k in range(IC_MONTHS - 1, -1, -1)]
    rows = []
    for m in months:
        row = history.get(m)
        if row is None:
            return None
        rows.append(row.reindex(list(FACTOR_COLUMNS)))
    mat = pd.DataFrame(rows, index=months)
    if mat.isna().to_numpy().any():
        return None
    return mat


@dataclass
class WeightResult:
    weights: dict[str, float]
    fallback: bool
    objective: float | None = None
    matrix: pd.DataFrame | None = None


def fallback() -> WeightResult:
    return WeightResult(weights=dict(FALLBACK_WEIGHTS), fallback=True)


def optimise(mat: pd.DataFrame) -> WeightResult:
    """Maximise the average of the three worst weighted ICs (spec 9.3)."""
    values = mat.to_numpy(dtype=float)
    m, n = values.shape
    # x = [w (n), eta (1), u (m)]
    c = np.concatenate([np.zeros(n), [-1.0], np.full(m, 1.0 / 3.0)])
    a_ub = np.hstack([-values, np.ones((m, 1)), -np.eye(m)])
    b_ub = np.zeros(m)
    a_eq = np.zeros((1, n + 1 + m))
    a_eq[0, :n] = 1.0
    bounds = [(0.0, 1.0)] * n + [(None, None)] + [(0.0, None)] * m

    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=[1.0],
                  bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"linprog failed: {res.message}")

    w = np.clip(res.x[:n], 0.0, 1.0)
    total = w.sum()
    if total <= 0:
        raise RuntimeError("linprog returned an all-zero weight vector")
    w = w / total
    return WeightResult(
        weights={k: float(v) for k, v in zip(WEIGHT_KEYS, w)},
        fallback=False,
        objective=float(-res.fun),
        matrix=mat,
    )


def weights_at(history: dict[pd.Period, pd.Series], s) -> WeightResult:
    mat = ic_matrix(history, s)
    if mat is None:
        return fallback()
    return optimise(mat)


__all__ = ["monthly_ic", "ic_matrix", "weights_at", "optimise", "fallback",
           "month_label", "WeightResult", "FACTOR_COLUMNS", "WEIGHT_KEYS"]
