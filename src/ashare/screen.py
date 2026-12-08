"""Signal construction: S0, joint exclusion, industry size score, top 20.

The five factor scores are computed on the complete sample; the momentum cut,
the synchronous-deterioration removal and the industry size rank are applied
afterwards, in that order, without recomputing any percentile (spec 7.3-7.5).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ashare.factors import RawFactors, composite
from ashare.schema import N_STOCKS


@dataclass
class Selection:
    signal_date: pd.Timestamp
    universe_size: int
    pool_size: int
    s0_size: int
    momentum_cut: int
    sync_cut: int
    overlap: int
    candidate_size: int
    candidates: pd.Index
    cand_scores: pd.DataFrame        # five actual factor scores for C
    s_score: pd.Series
    score: pd.Series
    names: list[str]
    weights: dict[str, float]
    fallback: bool
    notes: dict = field(default_factory=dict)


def industry_size(candidates: pd.Index, raw: RawFactors,
                  industry: pd.Series) -> pd.Series:
    """Rank MC descending inside each SW industry; small cap scores highest."""
    frame = pd.DataFrame({
        "ind": industry.reindex(candidates),
        "mc": raw.table.loc[candidates, "mc"],
    })
    valid = frame["ind"].notna() & frame["mc"].notna()
    out = pd.Series(0.5, index=candidates, dtype=float)
    if valid.any():
        grouped = frame.loc[valid].groupby("ind")["mc"]
        count = grouped.transform("count")
        rank = grouped.rank(ascending=False, method="average")
        score = (rank / count).where(count >= 5).reindex(candidates)
        out = score.fillna(0.5)
    return out


def build(raw: RawFactors, s0: pd.DataFrame, scored: pd.DataFrame,
          industry: pd.Series, weights: dict[str, float],
          fallback: bool = False, n_stocks: int = N_STOCKS) -> Selection:
    codes = s0.index
    n0 = len(codes)
    k = int(np.floor(n0 / 5.0))

    order = pd.DataFrame({"mom": scored["mom"].to_numpy(), "code": codes.to_numpy()})
    order = order.sort_values(["mom", "code"], kind="mergesort")
    momentum_cut = pd.Index(order["code"].iloc[:k])

    bad = raw.table.loc[codes, "bad_sync"]
    sync_cut = codes[bad.to_numpy(dtype=bool)]
    excluded = momentum_cut.union(sync_cut)
    overlap = len(momentum_cut.intersection(sync_cut))
    candidates = codes.difference(excluded)

    s_score = industry_size(candidates, raw, industry)
    score = composite(scored.loc[candidates], s_score, weights)

    top = pd.DataFrame({"score": score.to_numpy(), "code": candidates.to_numpy()})
    top = top.sort_values(["score", "code"], ascending=[False, True], kind="mergesort")
    names = list(top["code"].iloc[:n_stocks])

    return Selection(
        signal_date=raw.signal_date,
        universe_size=int(len(raw.table)),
        pool_size=int(len(raw.pool)),
        s0_size=n0,
        momentum_cut=k,
        sync_cut=len(sync_cut),
        overlap=overlap,
        candidate_size=len(candidates),
        candidates=candidates,
        cand_scores=scored.loc[candidates, ["d_score", "v_score", "h_score",
                                           "l_score", "j_score"]],
        s_score=s_score,
        score=score,
        names=names,
        weights=weights,
        fallback=fallback,
    )


__all__ = ["Selection", "build", "industry_size"]
