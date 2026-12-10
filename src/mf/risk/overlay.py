"""Daily risk overlay: market regime level (L1-L6), drawdown ladder, exposure.

The overlay is the "risk control" half of the plan in
``docs/2026-12-10_风控模型方案.md``.  It is deliberately not a timing model: it
answers "how dangerous is the market today" from data that is real-time and not
revised (vol, VIX, trend, drawdown, breadth), and turns that answer into an
exposure cap.  Slow variables (credit spreads, NFCI, growth) are background
only -- the risk guide's own lesson is that they say nothing about *when*.

Two layers produce the final exposure:

1. the **level** L1-L6 (composite risk score plus an L5/L6 confirmation gate),
   mapped to an exposure cap 1.00 / 0.90 / 0.75 / 0.55 / 0.25 / 0.00;
2. the **drawdown ladder** on the market index (-12% / -18% / -24% / -30% ->
   0.85 / 0.65 / 0.45 / 0.25), confirmed over three sessions, so a slow bleed
   that never trips the level score still de-risks gradually.

``min(level cap, ladder)`` -- never a product, otherwise the two layers
double-count the same drawdown.  A recovery floor lifts exposure back to 0.80
once the market is more than 15% off its high, has bounced 3% in five sessions
and is back above its 10-day average; that is the "add back slowly" half of
"cut fast, add slow".  A 5pp no-trade band stops the book from churning on
threshold noise.

Everything here is pure: give it a feature panel and it returns scores, levels,
exposure and overlay returns.  ``scripts/run_risk_overlay.py`` supplies the
panel from CRSP and writes the report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Composite weights.  Volatility carries the block (0.62) because the ablation
# in the doc showed it is the only block that works on its own (Sharpe 1.13);
# price structure confirms (0.24) but is far too late alone (0.97); breadth,
# correlation and illiquidity are supporting evidence only.
WEIGHTS = {
    "realized_vol": 0.28,
    "vix": 0.24,
    "trend": 0.13,
    "drawdown": 0.11,
    "spike": 0.10,
    "breadth": 0.08,
    "corr": 0.04,
    "illiq": 0.02,
}

# Score needed to enter each level.  Leaving a level needs the score to fall
# EXIT_GAP below the threshold that was used to enter it, and a worse level is
# adopted only after DWELL_DAYS consecutive sessions.
ENTER = {2: 0.30, 3: 0.45, 4: 0.60, 5: 0.75, 6: 0.90}
EXIT_GAP = 0.06
DWELL_DAYS = 2

CAPS = {1: 1.00, 2: 0.90, 3: 0.75, 4: 0.55, 5: 0.25, 6: 0.00}

# L5/L6 need a confirmation beyond the score, otherwise a -12% air pocket with
# VIX 50 reads as 2008.  (max drawdown, VIX floor OR correlation floor)
GATES = {
    6: (-0.25, 45.0, 0.85),
    5: (-0.18, 30.0, 0.80),
}

RUNGS = ((0.00, 1.00), (-0.12, 0.85), (-0.18, 0.65), (-0.24, 0.45), (-0.30, 0.25))
LADDER_DOWN_DAYS = 3
LADDER_UP_DAYS = 5

REENTRY_FLOOR = 0.80
REENTRY_DD = -0.15
REENTRY_RET = 0.03
NO_TRADE_BAND = 0.05
COST_BPS = 10.0

if abs(sum(WEIGHTS.values()) - 1.0) > 1e-9:
    raise RuntimeError("overlay weights must sum to 1")


def build_parts(features: pd.DataFrame) -> pd.DataFrame:
    """Map raw market features to the eight 0-1 risk parts.

    ``features`` must carry ``index`` (market price index), ``breadth`` (share
    of names below their 50-day average), ``corr`` (average pairwise sector
    correlation), ``illiq`` (Amihud median) and ``vix``.  A missing ``vix``
    block is not filled: the composite renormalises the remaining weights.
    """
    index = features["index"].astype(float)
    rets = index.pct_change()
    ma50 = index.rolling(50, min_periods=40).mean()
    ma200 = index.rolling(200, min_periods=160).mean()
    peak = index.rolling(252, min_periods=60).max()
    drawdown = index / peak - 1.0
    rv20 = rets.rolling(20, min_periods=20).std() * np.sqrt(252)
    rv5 = rets.rolling(5, min_periods=5).std() * np.sqrt(252)
    rv60 = rets.rolling(60, min_periods=60).std() * np.sqrt(252)
    rv_pct = pct_rank(rv20)
    illiq_pct = pct_rank(features["illiq"].astype(float))

    gap200 = index / ma200 - 1.0
    gap50 = index / ma50 - 1.0
    trend = (0.65 * gap200.map(lambda g: interp(g, [(0.08, 0.0), (0.03, 0.10), (0.0, 0.35),
                                                    (-0.05, 0.70), (-0.12, 1.0)]))
             + 0.35 * gap50.map(lambda g: interp(g, [(0.04, 0.0), (0.0, 0.25),
                                                     (-0.03, 0.60), (-0.08, 1.0)])))
    dd_part = drawdown.map(lambda d: interp(d, [(0.0, 0.0), (-0.03, 0.15), (-0.08, 0.45),
                                                 (-0.12, 0.70), (-0.18, 0.90), (-0.25, 1.0)]))
    rv_part = ((rv_pct - 0.5) / 0.45).clip(0.0, 1.0)
    spike = (rv5 / rv60).map(lambda x: interp(x, [(0.8, 0.0), (1.0, 0.20), (1.5, 0.60),
                                                  (2.0, 1.0)]))

    vix = features["vix"].astype(float) if "vix" in features else pd.Series(np.nan, index=index.index)
    vix_pct = pct_rank(vix)
    vix_level = vix.map(lambda v: interp(v, [(12, 0.0), (16, 0.15), (20, 0.35), (25, 0.55),
                                             (30, 0.75), (40, 1.0)]))
    # no VIX3M in the committed data: the term-structure leg is replaced by the
    # realised-vol spike, which carries the same "front end is panicking" signal
    vix_part = 0.5 * vix_level + 0.3 * vix_pct + 0.2 * spike

    breadth = features["breadth"].astype(float).map(
        lambda b: interp(b, [(0.30, 0.0), (0.45, 0.25), (0.60, 0.55), (0.75, 0.85), (0.90, 1.0)]))
    corr = features["corr"].astype(float).map(
        lambda c: interp(c, [(0.55, 0.0), (0.65, 0.20), (0.75, 0.55), (0.85, 0.90), (0.95, 1.0)]))
    illiq = ((illiq_pct - 0.6) / 0.4).clip(0.0, 1.0)

    return pd.DataFrame({
        "trend": trend,
        "drawdown": dd_part,
        "realized_vol": rv_part,
        "spike": spike,
        "vix": vix_part,
        "breadth": breadth,
        "corr": corr,
        "illiq": illiq,
    }, index=index.index)


def composite(parts: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.Series:
    """Weighted average of the parts, renormalised over the parts that exist."""
    w = pd.Series(weights or WEIGHTS).reindex(parts.columns).astype(float)
    use = parts.notna()
    wsum = use.mul(w, axis=1).sum(axis=1)
    return (parts.fillna(0.0) * w).sum(axis=1) / wsum.replace(0.0, np.nan)


def levels(
    score: pd.Series,
    drawdown: pd.Series,
    vix: pd.Series | None = None,
    corr: pd.Series | None = None,
    *,
    enter: dict[int, float] | None = None,
    exit_gap: float = EXIT_GAP,
    dwell: int = DWELL_DAYS,
) -> pd.Series:
    """L1-L6 with the two-day dwell, the exit gap and the L5/L6 gates.

    A missing score holds the current level (fail-safe: never fall back to
    full exposure because a feed died).
    """
    ent = enter or ENTER
    dd = drawdown.reindex(score.index)
    vx = (vix.reindex(score.index) if vix is not None
          else pd.Series(np.nan, index=score.index))
    cp = (corr.reindex(score.index) if corr is not None
          else pd.Series(np.nan, index=score.index))

    out = np.ones(len(score), dtype=int)
    cur, target, streak = 1, None, 0
    for i, (dt, s) in enumerate(score.items()):
        if np.isfinite(s):
            want = 1
            while want < 6 and s >= ent[want + 1]:
                want += 1
            d = float(dd.iloc[i]) if np.isfinite(dd.iloc[i]) else np.nan
            v = float(vx.iloc[i]) if np.isfinite(vx.iloc[i]) else np.nan
            c = float(cp.iloc[i]) if np.isfinite(cp.iloc[i]) else np.nan
            for lvl, (need_dd, need_vix, need_corr) in GATES.items():
                if want >= lvl and not (d <= need_dd and (v >= need_vix or c >= need_corr)):
                    want = lvl - 1
            if want > cur:
                if want == target:
                    streak += 1
                else:
                    target, streak = want, 1
                if streak >= dwell:
                    cur, target, streak = want, None, 0
            elif want < cur:
                if s < ent[cur] - exit_gap:
                    cur = max(want, cur - 1)
                target, streak = None, 0
            else:
                target, streak = None, 0
        out[i] = cur
    return pd.Series(out, index=score.index, name="level")


def ladder(
    drawdown: pd.Series,
    *,
    rungs=RUNGS,
    down_days: int = LADDER_DOWN_DAYS,
    up_days: int = LADDER_UP_DAYS,
) -> pd.Series:
    """Drawdown ladder: step down after ``down_days``, back up after ``up_days``."""
    out = np.ones(len(drawdown))
    cur = 1.0
    target, streak = None, 0
    for i, d in enumerate(drawdown.to_numpy(dtype=float)):
        if not np.isfinite(d):
            out[i] = cur
            continue
        mult = 1.0
        for thr, rung in rungs:
            if d <= thr:
                mult = rung
        if abs(mult - cur) < 1e-12:
            target, streak = None, 0
            out[i] = cur
            continue
        need = down_days if mult < cur else up_days
        if mult == target:
            streak += 1
        else:
            target, streak = mult, 1
        if streak >= need:
            cur, target, streak = mult, None, 0
        out[i] = cur
    return pd.Series(out, index=drawdown.index, name="ladder")


def exposure(
    score: pd.Series,
    drawdown: pd.Series,
    index: pd.Series,
    vix: pd.Series | None = None,
    corr: pd.Series | None = None,
    *,
    level: pd.Series | None = None,
    band: float = NO_TRADE_BAND,
    reentry_floor: float = REENTRY_FLOOR,
    reentry_dd: float = REENTRY_DD,
    reentry_ret: float = REENTRY_RET,
) -> tuple[pd.Series, pd.Series]:
    """Exposure cap for the *next* session, plus the level that produced it.

    Returns ``(exposure, level)`` unshifted: the decision is struck at the close
    of the index date, so callers apply ``.shift(1)`` (see :func:`apply_overlay`).
    Pass ``level`` to reuse an already computed level series (a parameter
    perturbation re-scores the parts but should not re-run the hysteresis).
    """
    lvl = levels(score, drawdown, vix, corr) if level is None else level
    cap = lvl.map(CAPS)
    lad = ladder(drawdown)
    raw = np.minimum(cap, lad)

    mkt5 = index.pct_change(5)
    ma10 = index.rolling(10, min_periods=8).mean()
    rebound = (drawdown <= reentry_dd) & (mkt5 >= reentry_ret) & (index > ma10)
    raw = raw.where(~rebound, np.maximum(raw, reentry_floor))

    out = np.empty(len(raw))
    cur = 1.0
    for i, v in enumerate(raw.to_numpy(dtype=float)):
        if abs(v - cur) >= band:
            cur = v
        out[i] = cur
    return pd.Series(out, index=raw.index, name="exposure"), lvl


def apply_overlay(
    returns: pd.Series,
    exposure_series: pd.Series,
    *,
    cost_bps: float = COST_BPS,
) -> pd.Series:
    """Strategy returns times yesterday's exposure, minus the cost of the change."""
    ex = exposure_series.reindex(returns.index).shift(1).ffill().fillna(1.0)
    cost = ex.diff().abs().fillna(0.0) * (cost_bps / 1e4)
    return (returns * ex - cost).rename("overlay")


def daily_metrics(ret: pd.Series) -> dict:
    """Daily headline stats (252 sessions a year, no risk-free in the Sharpe)."""
    ret = ret.dropna()
    if ret.empty:
        return {}
    eq = (1.0 + ret).cumprod()
    years = len(ret) / 252.0
    dd = eq / eq.cummax().clip(lower=1.0) - 1.0
    vol = float(ret.std(ddof=1) * np.sqrt(252))
    mu = float(ret.mean() * 252)
    downside = float(ret.clip(upper=0.0).std(ddof=1) * np.sqrt(252))
    mdd = float(dd.min())
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else np.nan
    return {
        "cagr": cagr,
        "vol": vol,
        "sharpe": mu / vol if vol > 0 else np.nan,
        "sortino": mu / downside if downside > 0 else np.nan,
        "mdd": mdd,
        "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "ulcer": float(np.sqrt((dd.clip(upper=0.0) ** 2).mean())),
        "cvar5": float(ret.quantile(0.05)),
    }


def pct_rank(series: pd.Series, window: int = 252, min_periods: int = 60) -> pd.Series:
    """Trailing percentile of the latest value, skipping missing observations."""
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    for i, value in enumerate(values):
        if not np.isfinite(value):
            continue
        block = values[max(0, i - window + 1): i + 1]
        block = block[np.isfinite(block)]
        if len(block) < min_periods:
            continue
        out[i] = float((block <= value).mean())
    return pd.Series(out, index=series.index)


def interp(value: float, knots) -> float:
    """Piecewise-linear map with flat ends; NaN in, NaN out."""
    if value is None or not np.isfinite(value):
        return np.nan
    pts = sorted(knots)
    if value <= pts[0][0]:
        return pts[0][1]
    if value >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= value <= x1:
            return y0 + (value - x0) / (x1 - x0) * (y1 - y0)
    return pts[-1][1]
