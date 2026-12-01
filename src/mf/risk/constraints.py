"""Portfolio risk overlays: name/sector caps, costs, drawdown halt, optional vol target."""

from __future__ import annotations

import numpy as np
import pandas as pd


def apply_name_cap(weights: pd.Series, max_w: float, tol: float = 1e-12,
                   max_iter: int = 200) -> pd.Series:
    """Scale down names above ``max_w`` until the renormalised book respects it.

    A one-shot ``clip`` + renormalise leaks: the clip removes weight, the
    renormalisation hands it back, and the largest name lands above the cap
    again.  The fixed point has to be iterated.
    """
    w = weights.astype(float)
    s = w.sum()
    if max_w is None or max_w <= 0 or s <= 0:
        return w / s if s > 0 else w
    w = w / s
    for _ in range(max_iter):
        over = w > max_w + tol
        if not over.any():
            break
        w = w.where(~over, max_w)
        s = w.sum()
        if s <= 0:
            break
        w = w / s
    return w


def apply_sector_cap(weights: pd.Series, sector: pd.Series | None, max_sector: float,
                     tol: float = 1e-12, max_iter: int = 200) -> pd.Series:
    """Same fixed-point idea at sector level (names without a sector are free)."""
    if sector is None or weights.empty:
        return weights
    w = weights.astype(float)
    s = w.sum()
    if s <= 0:
        return w
    w = w / s
    sec = sector.reindex(w.index)
    for _ in range(max_iter):
        tot = w.groupby(sec).transform("sum")
        over = tot > max_sector + tol
        if not over.any():
            break
        w = w * np.where(over, max_sector / tot, 1.0)
        s = w.sum()
        if s <= 0:
            break
        w = w / s
    return w


def apply_costs(turnover: pd.Series, cost_bps_one_way: float) -> pd.Series:
    """turnover is one-way sum |Δw|; cost = turnover * bps/1e4."""
    return turnover * (cost_bps_one_way / 1e4)


def vol_target_scaler(
    port_ret: pd.Series,
    target: float,
    lookback: int = 63,
    max_leverage: float = 2.0,
) -> pd.Series:
    realized = port_ret.rolling(lookback, min_periods=21).std() * np.sqrt(252)
    scale = (target / realized).clip(upper=max_leverage)
    return scale.fillna(1.0)


def drawdown_halt_mask(
    equity: pd.Series,
    halt: float = -0.20,
    recovery_days: int = 21,
) -> pd.Series:
    """True = invest; False = flattened because the drawdown limit was hit.

    A halted book earns nothing, so its drawdown never improves: waiting for a
    "new high" before re-entering locks the strategy out forever.  Instead the
    breaker trips for ``recovery_days`` sessions and then resets its reference
    peak to the flat net asset value, so re-entry starts from a clean drawdown
    of zero.
    """
    if equity.empty:
        return pd.Series(dtype=bool)

    values = equity.to_numpy()
    ref = values[0]
    halted = False
    cooldown = 0
    flags = np.empty(len(values), dtype=bool)
    for i, v in enumerate(values):
        ref = max(ref, v)
        if halted:
            cooldown -= 1
            if cooldown <= 0:
                halted = False
                ref = v
            flags[i] = not halted
            continue
        if v / ref - 1.0 <= halt:
            halted = True
            cooldown = recovery_days
            flags[i] = False
        else:
            flags[i] = True
    return pd.Series(flags, index=equity.index)
