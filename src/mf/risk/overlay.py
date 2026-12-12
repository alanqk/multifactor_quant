"""Daily risk overlay: market risk level (L1-L6) -> exposure cap.

Read ``docs/2026-12-12_风控模型方案.md`` for the evidence behind every number
here.  The overlay is not a timing model: it answers "how dangerous is the
market today" from data that is real time and never revised, and turns that
answer into an exposure *cap* for the book.  The risk guide's own doctrine is
the design constraint: 分散管平时、风控管危机; the overlay's job is to compress
the left tail, and it is judged by how much drawdown it buys per unit of
premium paid, not by its stand-alone return.

Three stages:

1. **parts** -- six 0-1 risk readings from the market index: trend (distance to
   the 200/50-day average), drawdown (to the 252-day peak), realised vol
   (trailing percentile), vol spike (5d/60d), VIX (level + percentile + spike),
   breadth (share of names below their own 50-day average).  Each is a
   piecewise-linear map, so every threshold is readable and can be perturbed.
2. **score** -- weighted average, renormalised over the parts a date actually
   has (VIX is missing before 2020 in the committed data).
3. **level -> cap** -- 0.30 / 0.45 / 0.55 / 0.60 / 0.90 enter L2..L6.  L1-L4 are
   warnings: they say 谨慎 / 警惕 / 高风险 but hold 100%, because the user's rule
   is that only L5 sells and only L6 clears out.  The hysteresis is deliberately
   asymmetric (减仓快、加仓慢): a worse level is adopted the session the score
   says so, while adding exposure back needs the score 0.12 below the threshold
   that entered the level, on three consecutive sessions, one rung at a time.
   Symmetric hysteresis flipped L4/L3 eight times in 2018Q4 and fourteen times
   in 2022, re-buying after every bounce.  Only L6 needs crisis confirmation
   (market drawdown plus VIX or sector correlation): clearing out is the one
   irreversible decision, while a partial cut can always be reversed.

Caps are 100 / 100 / 100 / 100 / 40 / 0 percent.  That is the user's policy, not
an optimum: the earlier 100/80/60/40/15/0 ladder cut at L3/L4 and compressed the
daily max drawdown from -36.4% to -16.0%, while this one only acts from L5 and
gets to -21.3%.  A 0.80 recovery floor lifts exposure back once the market is
>15% off its high, has bounced 3% in five sessions and is back above its 10-day
average: slow add-back always arrives late at the bottom (the guide's 底部悖论),
so this one leg bypasses the level cap rather than waiting for three sessions of
confirmation.  With it the overlay earns 0.7pp more a year and a better Calmar
than without.  A 5pp no-trade band stops the book churning on threshold noise.

Everything here is pure: hand it a feature panel, get scores, levels, exposure
and overlay returns back.  ``scripts/run_risk_overlay.py`` builds the panel
from CRSP and writes the report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MAX_LEVEL = 6

# Composite weights.  Volatility carries the largest single share (0.28) and
# the volatility block (rv + spike + vix = 0.62); price structure (trend +
# drawdown = 0.24) confirms but is far too late on its own; breadth (0.14) is
# how wide the damage is.  Sector correlation and Amihud illiquidity were
# tested and dropped: alone they scored 0.85 / 1.02 Sharpe against a 1.08
# baseline, and removing them from the composite changed nothing.
WEIGHTS = {
    "realized_vol": 0.28,
    "vix": 0.21,
    "trend": 0.15,
    "breadth": 0.14,
    "spike": 0.13,
    "drawdown": 0.09,
}

# Score needed to enter each level.  L1-L4 are **warnings only**: they are
# displayed (谨慎 / 警惕 / 高风险) but carry a 100% cap, so the first level that
# actually sells is L5, and L6 is the only one that clears out.  Leaving needs
# the score EXIT_GAP below the threshold that entered *and* ADD_DWELL sessions
# of confirmation; cutting needs only CUT_DWELL.  That asymmetry is the guide's
# 减仓快、加仓慢: with a symmetric rule the level flipped 8 times in 2018Q4 and
# 14 times in 2022, re-buying after every bounce.
#
# L5's threshold is 0.60, not 0.75: with L1-L4 forbidden to sell, L5 has to be
# the early cut or the overlay does nothing until the market is already -18%
# (in testing that left 2018Q4, 2022 and 2025 completely untouched).
ENTER = {2: 0.30, 3: 0.45, 4: 0.55, 5: 0.60, 6: 0.90}
EXIT_GAP = 0.12
CUT_DWELL = 1
ADD_DWELL = 3

# Exposure cap by level: 提示 / 提示 / 提示 / 提示 / 减仓到四成 / 清仓.
CAPS = {1: 1.00, 2: 1.00, 3: 1.00, 4: 1.00, 5: 0.40, 6: 0.00}

# Only L6 needs confirmation: clearing out is the one irreversible decision, so
# it waits for (market drawdown <= x) and (VIX >= y or sector correlation >= z).
# L5 sells, but selling can be undone, and requiring confirmation there pushed
# the first cut from -5% to -18% of market drawdown (Calmar 1.015 -> 0.960).
GATES = {
    6: (-0.25, 45.0, 0.85),
}

REENTRY_FLOOR = 0.80
REENTRY_DD = -0.15
REENTRY_RET = 0.03
NO_TRADE_BAND = 0.05
COST_BPS = 10.0
LAG_DAYS = 1

if abs(sum(WEIGHTS.values()) - 1.0) > 1e-9:
    raise RuntimeError("overlay weights must sum to 1")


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


def market_drawdown(index: pd.Series, window: int = 252, min_periods: int = 60) -> pd.Series:
    """Distance to the trailing-year peak; the same series the gates read."""
    return index / index.rolling(window, min_periods=min_periods).max() - 1.0


def build_parts(features: pd.DataFrame) -> pd.DataFrame:
    """Map raw market features to the six 0-1 risk parts.

    ``features`` must carry ``index`` (market price index) and ``breadth``
    (share of names below their own 50-day average); ``vix`` is optional and,
    when missing, is simply excluded from the composite rather than filled.
    """
    index = features["index"].astype(float)
    rets = index.pct_change()
    ma50 = index.rolling(50, min_periods=40).mean()
    ma200 = index.rolling(200, min_periods=160).mean()
    drawdown = market_drawdown(index)
    rv20 = rets.rolling(20, min_periods=20).std() * np.sqrt(252)
    rv5 = rets.rolling(5, min_periods=5).std() * np.sqrt(252)
    rv60 = rets.rolling(60, min_periods=60).std() * np.sqrt(252)

    gap200 = index / ma200 - 1.0
    gap50 = index / ma50 - 1.0
    trend = (0.65 * gap200.map(lambda g: interp(g, [(0.08, 0.0), (0.03, 0.10), (0.0, 0.35),
                                                    (-0.05, 0.70), (-0.12, 1.0)]))
             + 0.35 * gap50.map(lambda g: interp(g, [(0.04, 0.0), (0.0, 0.25),
                                                     (-0.03, 0.60), (-0.08, 1.0)])))
    drawdown_part = drawdown.map(lambda d: interp(d, [(0.0, 0.0), (-0.03, 0.15), (-0.08, 0.45),
                                                      (-0.12, 0.70), (-0.18, 0.90), (-0.25, 1.0)]))
    vol_part = ((pct_rank(rv20) - 0.5) / 0.45).clip(0.0, 1.0)
    spike = (rv5 / rv60).map(lambda x: interp(x, [(0.8, 0.0), (1.0, 0.20), (1.5, 0.60),
                                                  (2.0, 1.0)]))

    vix = (features["vix"].astype(float) if "vix" in features
           else pd.Series(np.nan, index=index.index))
    vix_level = vix.map(lambda v: interp(v, [(12, 0.0), (16, 0.15), (20, 0.35), (25, 0.55),
                                             (30, 0.75), (40, 1.0)]))
    # No VIX3M in the committed data, so the term-structure leg is the realised
    # vol spike: same "front end is panicking" signal, no extra data source.
    vix_part = 0.5 * vix_level + 0.3 * pct_rank(vix) + 0.2 * spike

    breadth = features["breadth"].astype(float).map(
        lambda b: interp(b, [(0.30, 0.0), (0.45, 0.25), (0.60, 0.55), (0.75, 0.85), (0.90, 1.0)]))

    return pd.DataFrame({
        "realized_vol": vol_part,
        "vix": vix_part,
        "trend": trend,
        "breadth": breadth,
        "spike": spike,
        "drawdown": drawdown_part,
    }, index=index.index)


def composite(parts: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.Series:
    """Weighted average of the parts, renormalised over the parts that exist."""
    w = pd.Series(weights or WEIGHTS).reindex(parts.columns).astype(float)
    use = parts.notna()
    wsum = use.mul(w, axis=1).sum(axis=1)
    return ((parts.fillna(0.0) * w).sum(axis=1) / wsum.replace(0.0, np.nan)).rename("score")


def levels(
    score: pd.Series,
    drawdown: pd.Series,
    vix: pd.Series | None = None,
    corr: pd.Series | None = None,
    *,
    enter: dict[int, float] | None = None,
    exit_gap: float = EXIT_GAP,
    cut_dwell: int = CUT_DWELL,
    add_dwell: int = ADD_DWELL,
    gates: dict[int, tuple[float, float, float]] | None = None,
) -> pd.Series:
    """L1-L6 from the composite score, with the asymmetric hysteresis.

    Risk off: a worse level is adopted after ``cut_dwell`` sessions.  Risk on:
    the score must sit ``exit_gap`` below the threshold that entered the current
    level for ``add_dwell`` consecutive sessions before exposure steps up one
    rung, and it never steps up more than one rung a session.  A missing score
    holds the current level: never fall back to full exposure because a feed
    died.
    """
    ent = ENTER if enter is None else enter
    gts = GATES if gates is None else gates
    dd = drawdown.reindex(score.index).to_numpy(dtype=float)
    vx = (vix.reindex(score.index).to_numpy(dtype=float) if vix is not None
          else np.full(len(score), np.nan))
    cp = (corr.reindex(score.index).to_numpy(dtype=float) if corr is not None
          else np.full(len(score), np.nan))

    out = np.ones(len(score), dtype=int)
    cur, target, cut_streak, add_streak = 1, None, 0, 0
    for i, s in enumerate(score.to_numpy(dtype=float)):
        if np.isfinite(s):
            want = 1
            while want < MAX_LEVEL and s >= ent[want + 1]:
                want += 1
            d, v, c = dd[i], vx[i], cp[i]
            for lvl, (need_dd, need_vix, need_corr) in gts.items():
                if want >= lvl and not (d <= need_dd and (v >= need_vix or c >= need_corr)):
                    want = lvl - 1
            if want > cur:
                add_streak = 0
                if want == target:
                    cut_streak += 1
                else:
                    target, cut_streak = want, 1
                if cut_streak >= cut_dwell:
                    cur, target, cut_streak = want, None, 0
            elif want < cur:
                target, cut_streak = None, 0
                if s < ent[cur] - exit_gap:
                    add_streak += 1
                    if add_streak >= add_dwell:
                        cur, add_streak = max(want, cur - 1), 0
                else:
                    add_streak = 0
            else:
                target, cut_streak, add_streak = None, 0, 0
        out[i] = cur
    return pd.Series(out, index=score.index, name="level")


def exposure(
    score: pd.Series,
    drawdown: pd.Series,
    index: pd.Series,
    vix: pd.Series | None = None,
    corr: pd.Series | None = None,
    *,
    level: pd.Series | None = None,
    caps: dict[int, float] | None = None,
    band: float = NO_TRADE_BAND,
    reentry_floor: float = REENTRY_FLOOR,
    reentry_dd: float = REENTRY_DD,
    reentry_ret: float = REENTRY_RET,
) -> tuple[pd.Series, pd.Series]:
    """Exposure for the *next* session, plus the level that produced it.

    Returns ``(exposure, level)`` unshifted: the decision is struck at the close
    of the index date, so callers apply ``.shift(1)`` (see :func:`apply_overlay`).
    Pass ``level`` to reuse an already computed level series (a weight-perturbed
    score should not re-run the hysteresis).
    """
    lvl = levels(score, drawdown, vix, corr) if level is None else level
    raw = lvl.map(CAPS if caps is None else caps)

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
    lag: int = LAG_DAYS,
) -> pd.Series:
    """Book returns times the exposure known at the previous close, net of cost."""
    ex = exposure_series.reindex(returns.index).shift(lag).ffill().fillna(1.0)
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
