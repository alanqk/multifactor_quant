"""Raw factor values and the nested cross-sectional percentile scores (spec 6-7).

All percentiles are computed on the complete sample ``S0`` (the small-cap pool
whose twelve required raw values are all present); the outer ranks are applied
to the average of the inner ranks, exactly as section 7.4 specifies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ashare.data import AshareData
from ashare.fundamentals import Fundamentals
from ashare.residual import ResidualPanel
from ashare.universe import UniversePanel

REQUIRED = ("m1", "m2", "m3", "q1", "q2", "q3", "g1", "g2", "v1", "v2", "v3", "d")


@dataclass
class RawFactors:
    signal_date: pd.Timestamp
    table: pd.DataFrame       # all listed codes: raw values, mc, bad_sync
    pool: pd.Index            # the small-cap pool


def percentile(x: pd.Series) -> pd.Series:
    """Average-rank percentile, in (0, 1]; missing stays missing (spec 7.2)."""
    n = int(x.notna().sum())
    if n == 0:
        return pd.Series(np.nan, index=x.index)
    return x.rank(method="average") / n


def low_vol(md: AshareData, s: pd.Timestamp) -> pd.Series:
    """``-std(ddof=1) * sqrt(252)`` over the last 252 sessions (spec 6.5)."""
    idx = md.calendar.get_loc(s)
    start = max(0, idx - 251)
    window = md.returns.iloc[start:idx + 1]
    cnt = np.isfinite(window.to_numpy()).sum(axis=0)
    recent = np.isfinite(window.iloc[-5:].to_numpy()).sum(axis=0)
    with np.errstate(invalid="ignore"):
        sd = window.std(axis=0, ddof=1, skipna=True)
    out = -sd * np.sqrt(252.0)
    out[(cnt < 202) | (recent < 1)] = np.nan
    return out


def compute(md: AshareData, universe: UniversePanel, residual: ResidualPanel,
            fund: Fundamentals, s: pd.Timestamp) -> RawFactors:
    s = pd.Timestamp(s)
    tab = universe.at(s)
    codes = tab.index
    snap = fund.snapshot(s)
    mc = tab["mc"]

    table = pd.DataFrame(index=codes)
    table["mc"] = mc
    met = snap.metrics.reindex(codes)
    for col in ("m1", "m2", "m3", "q1", "q2", "q3", "g1", "g2"):
        table[col] = met[col] if col in met else np.nan
    table["bad_sync"] = met["bad_sync"].fillna(False).astype(bool)

    val = snap.value.reindex(codes)
    table["v1"] = val["ni_ttm"] / mc
    table["v2"] = val["equity"] / mc
    table["v3"] = val["tr_ttm"] / mc
    for col in ("v1", "v2", "v3"):
        table.loc[~(table[col] > 0), col] = np.nan

    # No dividend event at all means D = 0; an unusable event makes D missing.
    cash = pd.Series(0.0, index=codes)
    event_codes = snap.cash_dividend.index.intersection(codes)
    if len(event_codes):
        cash.loc[event_codes] = snap.cash_dividend.reindex(codes).loc[event_codes]
    table["d"] = cash / mc

    table["l_raw"] = low_vol(md, s).reindex(codes)
    table["j_raw"] = residual.j.reindex(columns=codes).loc[s] if s in residual.j.index \
        else pd.Series(np.nan, index=codes)

    table = table.replace([np.inf, -np.inf], np.nan)
    pool = tab.index[tab["label"] == "small"]
    return RawFactors(signal_date=s, table=table, pool=pool)


def complete_sample(raw: RawFactors) -> pd.DataFrame:
    """``S0``: pool names with all twelve required values, sorted by code."""
    sub = raw.table.loc[raw.pool]
    s0 = sub[list(REQUIRED)].notna().all(axis=1)
    return sub[s0].sort_index()


def scores(raw: RawFactors, s0: pd.DataFrame) -> pd.DataFrame:
    """Nested percentile scores; ``L``/``J`` missing map to 0.5 (spec 7.4)."""
    p = {c: percentile(s0[c]) for c in REQUIRED}
    p["l_raw"] = percentile(s0["l_raw"])
    p["j_raw"] = percentile(s0["j_raw"])

    mom = percentile((p["m1"] + p["m2"] + p["m3"]) / 3.0)
    out = pd.DataFrame(index=s0.index)
    out["mom"] = mom
    out["d_score"] = p["d"]
    out["v_score"] = percentile((p["v1"] + p["v2"] + p["v3"]) / 3.0)
    q_score = percentile((p["q1"] + p["q2"] + p["q3"]) / 3.0)
    g_score = percentile((p["g1"] + p["g2"]) / 2.0)
    out["q_score"] = q_score
    out["g_score"] = g_score
    out["h_score"] = percentile((q_score + g_score) / 2.0)
    out["l_score"] = p["l_raw"].fillna(0.5)
    out["j_score"] = p["j_raw"].fillna(0.5)
    return out


def composite(scores: pd.DataFrame, s_score: pd.Series,
              weights: dict[str, float]) -> pd.Series:
    """``S_score / 6 + 5/6 * w . [D, V, H, L, J]`` (spec 10.1)."""
    five = (weights["dividend"] * scores["d_score"]
            + weights["value"] * scores["v_score"]
            + weights["quality_growth"] * scores["h_score"]
            + weights["low_vol"] * scores["l_score"]
            + weights["residual_momentum"] * scores["j_score"])
    return s_score / 6.0 + (5.0 / 6.0) * five


__all__ = ["RawFactors", "compute", "complete_sample", "scores", "composite",
           "percentile", "low_vol", "REQUIRED"]
