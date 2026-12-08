"""Historical listing universe, market-cap ranking and industry membership.

The ranking is rebuilt at every signal date from that date's *historically
listed* set (spec 3.1/3.2), not from today's survivors:

* listed on or before ``s`` and not yet delisted (delisted names stay in history);
* main / GEM / STAR boards, plus BSE only from 2021-11-15;
* no B shares, no CDRs, no extra ST / age / PE screens.

Stocks are ordered by total market cap (smallest first, missing last, ties by
unified code) and cut into a 1% micro group (excluded), the small-cap pool and
the large group.  Market cap carries the last positive value forward, with no
expiry threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ashare.schema import BOARDS, BSE_START, PARAMS, StrategyParams

MICRO, SMALL, LARGE = 1, 2, 3
GROUP_LABELS = {0: None, MICRO: "micro", SMALL: "small", LARGE: "large"}


def board_from_code(code: str) -> str:
    """Exchange-board fallback when the security master omits ``board``."""
    c = str(code).split(".")[0]
    if c[:3] in ("688", "689"):
        return "star"
    if c[:3] in ("300", "301"):
        return "gem"
    if c[:1] in ("8", "4"):
        return "bse"
    if c[:1] in ("6", "0"):
        return "main"
    return "other"


@dataclass
class UniversePanel:
    """Monthly listing/ranking state, one row per confirmed month end."""

    dates: pd.DatetimeIndex
    mc: pd.DataFrame          # last positive total market cap, dates x codes
    group: pd.DataFrame       # 0 not listed, 1 micro, 2 small, 3 large
    params: StrategyParams

    def at(self, s) -> pd.DataFrame:
        """Slice for one signal date: ``mc``, ``group``/``label``, ``listed``."""
        i = self.dates.get_loc(pd.Timestamp(s))
        if isinstance(i, slice) or isinstance(i, np.ndarray):
            raise KeyError(f"signal date {s} is not a single month end")
        g = self.group.iloc[i]
        return pd.DataFrame({
            "mc": self.mc.iloc[i],
            "group": g,
            "label": g.map(GROUP_LABELS),
        })

    def members(self, s, kind: str = "small") -> pd.Index:
        table = self.at(s)
        return table.index[table["label"] == kind]


def build(securities: pd.DataFrame, total_mv: pd.DataFrame,
          dates: pd.DatetimeIndex,
          params: StrategyParams = PARAMS) -> UniversePanel:
    """Rank each month end and label micro / small / large."""
    codes = np.asarray(total_mv.columns)
    pos = {c: i for i, c in enumerate(codes)}

    sec = securities.copy()
    sec["code"] = sec["code"].astype(str)
    sec = sec.drop_duplicates("code").set_index("code").reindex(codes)
    list_date = pd.to_datetime(sec["list_date"], errors="coerce").to_numpy()
    if "delist_date" in sec.columns:
        delist = pd.to_datetime(sec["delist_date"], errors="coerce").to_numpy()
    else:
        delist = np.full(len(codes), np.datetime64("NaT"))

    if "board" in sec.columns and sec["board"].notna().any():
        board = sec["board"].astype(str).str.lower().to_numpy()
        board = np.where(sec["board"].isna().to_numpy(),
                         np.array([board_from_code(c) for c in codes]), board)
    else:
        board = np.array([board_from_code(c) for c in codes])

    is_b = _flag(sec, "is_b_share", codes)
    is_cdr = _flag(sec, "is_cdr", codes)

    d = dates.to_numpy()[:, None]
    with np.errstate(invalid="ignore"):
        live = (list_date[None, :] <= d) & (np.isnat(delist)[None, :]
                                           | (delist[None, :] > d))
    board_ok = np.isin(board, BOARDS) & ~is_b & ~is_cdr
    board_ok = board_ok[None, :] & ~((board == "bse")[None, :]
                                     & (d < np.datetime64(BSE_START)))
    listed = live & board_ok

    mc_frame = total_mv.where(total_mv > 0).ffill().reindex(dates)
    mc = mc_frame.to_numpy(dtype=float)
    mc = np.where(listed, mc, np.nan)

    group = np.zeros((len(dates), len(codes)), dtype=np.int8)
    code_pos = np.arange(len(codes))
    for i in range(len(dates)):
        idx = np.flatnonzero(listed[i])
        if idx.size == 0:
            continue
        vals = mc[i, idx]
        nan_flag = np.isnan(vals).astype(np.int8)
        order = np.lexsort((idx, np.where(nan_flag, 0.0, vals), nan_flag))
        ranked = idx[order]
        k_min = params.k_min(idx.size)
        k_half = params.k_half(idx.size)
        group[i, ranked[:k_min]] = MICRO
        group[i, ranked[k_min:k_half]] = SMALL
        group[i, ranked[k_half:]] = LARGE

    return UniversePanel(
        dates=dates,
        mc=pd.DataFrame(np.where(listed, mc, np.nan), index=dates, columns=codes),
        group=pd.DataFrame(group, index=dates, columns=codes),
        params=params,
    )


def _flag(sec: pd.DataFrame, name: str, codes) -> np.ndarray:
    if name not in sec.columns:
        return np.zeros(len(codes), dtype=bool)
    col = sec[name]
    if col.dtype == object:
        col = col.astype(str).str.lower().isin(("1", "true", "yes", "y", "是"))
    return col.fillna(False).to_numpy(dtype=bool)


def build_industry(industry: pd.DataFrame, dates: pd.DatetimeIndex,
                   codes) -> pd.DataFrame:
    """Month-end SW level-1 membership; NaN when absent or not unique."""
    df = industry.copy()
    df["code"] = df["code"].astype(str)
    df["in_date"] = pd.to_datetime(df["in_date"], errors="coerce")
    df["out_date"] = pd.to_datetime(df["out_date"], errors="coerce")
    out = pd.DataFrame(np.nan, index=dates, columns=pd.Index(codes), dtype=object)
    for d in dates:
        live = df[(df["in_date"] <= d)
                  & (df["out_date"].isna() | (df["out_date"] > d))]
        if live.empty:
            continue
        nun = live.groupby("code")["sw_l1"].nunique()
        first = live.groupby("code")["sw_l1"].first()
        unique = first[nun.reindex(first.index) == 1]
        aligned = unique.reindex(codes)
        row = aligned.to_numpy(dtype=object)
        out.loc[d] = row
    return out


__all__ = ["UniversePanel", "build", "build_industry", "board_from_code",
           "MICRO", "SMALL", "LARGE", "GROUP_LABELS"]
