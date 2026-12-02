"""CRSP CIZ v2 daily stock file (``dsf``) loader.

Source file::

    data/raw/CRSP-Annual Update-Stock daily（Version 2  CIZ) 19251231-20251231/...
        CRSP-Annual Update-Stock daily 19251231-20251231.csv    56 GB, 94 vars

Converted once to::

    data/processed/crsp_dsf.parquet     2.7 GB, 47 vars, 110,285,669 rows

Cleaning rules that the raw file *requires* (all verified against the data):

1. drop exact duplicates on ``(PERMNO, DlyCalDt)``      ~39.9k rows
2. keep ``TradingStatusFlg == 'A'`` for the price / volume / share panels; the
   ``'D'`` pseudo rows (one per delisting, dated the session *after* the last
   trade, ``SecurityType='N/A'``, ``DlyPrc=0``) must not reach those panels,
   but they are **not** discarded: they carry the delisting return and are put
   back into the return matrix only (see :func:`_delisting_returns`)
3. keep ``SecurityType='EQTY'`` + ``ShareType='NS'``      otherwise ~40% of the
   post-2020 rows are ETFs / closed-end funds
4. keep primary exchanges only                           N, Q, R, A, B
5. ``DlyPrc > 0``                                        CIZ v2 has no negative
   (bid/ask midpoint) prices but does contain 3.2k zeros

Delisting: CIZ stores the delisting return on a separate ``status='D'`` row
dated the session after the last trade (-1.0 for a total loss), *not* on the
last trading row.  Dropping it silently values every delisting at 0% and
inflates returns, so it is merged back into ``returns`` after the panels are
built.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_PARQUET = Path("data/processed/crsp_dsf.parquet")

#: primary exchange codes that represent a US listing in CRSP
US_EXCHANGES = ("N", "Q", "R", "A", "B")

_PANEL_COLUMNS = [
    "PERMNO", "DlyCalDt", "DlyRet", "DlyPrc", "DlyVol", "DlyCap", "ShrOut",
    "DlyClose", "PrimaryExch", "ExchangeTier", "SecurityType", "ShareType",
    "TradingStatusFlg", "SICCD", "Ticker", "CUSIP", "DelActionType",
    "DelStatusType", "DelPaymentType", "vwretd", "ewretd", "sprtrn",
]


@dataclass
class CRSPPanel:
    """Wide, date-indexed panels plus the filtered long frame."""

    dates: pd.DatetimeIndex
    permnos: pd.Index
    returns: pd.DataFrame
    prices: pd.DataFrame
    volume: pd.DataFrame
    shares: pd.DataFrame
    market_cap: pd.DataFrame
    tradable: pd.DataFrame
    adv_usd: pd.DataFrame
    benchmark: pd.DataFrame
    delisting: pd.DataFrame
    siccd: pd.DataFrame = field(default_factory=pd.DataFrame)  # wide PIT SIC panel
    meta: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def close(self) -> pd.DataFrame:
        return self.prices

    def to_long(self, frame: pd.DataFrame, name: str = "value") -> pd.DataFrame:
        """Wide panel -> long ``[date, permno, value]`` frame."""
        out = frame.stack(future_stack=True).rename(name).reset_index()
        out.columns = ["date", "permno", name]
        return out


def _read_long(path: Path, start, end, columns: list[str]) -> pd.DataFrame:
    filters = []
    if start is not None:
        filters.append(("DlyCalDt", ">=", pd.Timestamp(start)))
    if end is not None:
        filters.append(("DlyCalDt", "<=", pd.Timestamp(end)))
    df = pd.read_parquet(path, columns=columns, filters=filters or None)
    if "DlyCalDt" not in df.columns:  # pragma: no cover - defensive
        raise ValueError("DlyCalDt missing from parquet")
    # the snapshot stores DlyCalDt as date objects; downstream pivots need a
    # DatetimeIndex or every resample / period call fails
    df["DlyCalDt"] = pd.to_datetime(df["DlyCalDt"], errors="coerce")
    # halve the footprint of the long frame before it is pivoted
    for col in df.columns:
        if df[col].dtype == "float64":
            df[col] = df[col].astype("float32")
    return df


def _delisting_returns(df: pd.DataFrame) -> pd.DataFrame:
    """``PERMNO, DlyCalDt, DlyRet`` for the ``status='D'`` delisting pseudo rows.

    CIZ puts the delisting return on a row dated the session *after* the last
    trade (``SecurityType='N/A'``, ``DlyPrc=0``, ``-1.0`` for a total loss).
    It is a genuine return: it must be excluded from the price panels but must
    also survive the universe filter, otherwise every delisting is valued at 0%.
    """
    cols = ["PERMNO", "DlyCalDt", "DlyRet"]
    mask = (df["TradingStatusFlg"] == "D") & df["DlyRet"].notna()
    if not mask.any():
        return df.iloc[0:0][cols]
    return (df.loc[mask, cols]
              .drop_duplicates(["PERMNO", "DlyCalDt"], keep="last"))


def _apply_delisting_returns(
    returns: pd.DataFrame,
    del_ret: pd.DataFrame,
    as_float32: bool,
) -> pd.DataFrame:
    """Overlay the delisting returns onto the daily return matrix (returns only)."""
    if returns.empty or del_ret.empty:
        return returns
    del_ret = del_ret[del_ret["PERMNO"].isin(returns.columns)]
    if del_ret.empty:
        return returns
    extra = del_ret.pivot(index="DlyCalDt", columns="PERMNO", values="DlyRet")
    extra = extra.reindex(index=returns.index.union(extra.index),
                          columns=returns.columns)
    out = returns.reindex(index=extra.index).mask(extra.notna(), extra)
    return out.astype("float32") if as_float32 else out.astype("float64")


def load_crsp(
    path: str | Path | None = None,
    start: str | pd.Timestamp = "1990-01-01",
    end: str | pd.Timestamp = "2025-12-31",
    *,
    min_price: float = 5.0,
    min_adv_usd: float = 1_000_000.0,
    adv_window: int = 20,
    exchanges: tuple[str, ...] = US_EXCHANGES,
    security_type: str = "EQTY",
    share_type: str = "NS",
    as_float32: bool = True,
    verbose: bool = False,
) -> CRSPPanel:
    """Build return / price / tradability panels from the CRSP daily file.

    Parameters mirror ``config/default.yaml`` (``universe`` block): price floor,
    20-day dollar volume floor, and the exchange / security-type filters.
    """
    p = Path(path) if path else DEFAULT_PARQUET
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; convert the CRSP CSV to parquet first")

    df = _read_long(p, start, end, _PANEL_COLUMNS)
    n_raw = len(df)
    if verbose:
        print(f"[crsp] rows read: {n_raw:,}")

    df = df.drop_duplicates(subset=["PERMNO", "DlyCalDt"], keep="last")
    n_dedup = len(df)

    # keep the delisting returns aside before the universe filter removes them
    del_ret = _delisting_returns(df)

    df = df[df["TradingStatusFlg"] == "A"]
    if security_type:
        df = df[df["SecurityType"] == security_type]
    if share_type:
        df = df[df["ShareType"] == share_type]
    if exchanges:
        df = df[df["PrimaryExch"].isin(exchanges)]
    df = df[df["DlyPrc"] > 0]
    df = df[df["DlyRet"].notna()]
    n_filtered = len(df)
    if verbose:
        print(f"[crsp] after dedupe {n_dedup:,} | after universe filter {n_filtered:,}")

    df = df.sort_values(["DlyCalDt", "PERMNO"], kind="mergesort")

    def wide(col: str) -> pd.DataFrame:
        w = df.pivot(index="DlyCalDt", columns="PERMNO", values=col).sort_index()
        return w.astype("float32") if as_float32 else w

    returns = _apply_delisting_returns(wide("DlyRet"), del_ret, as_float32)
    # every panel shares the return index so the boolean masks below align
    prices = wide("DlyPrc").reindex(index=returns.index)
    volume = wide("DlyVol").reindex(index=returns.index)
    shares = wide("ShrOut").reindex(index=returns.index)
    market_cap = wide("DlyCap").reindex(index=returns.index)
    # SICCD is stamped per daily row: keep the full time series (forward-filled)
    # so industry classification is point-in-time rather than a single header tag.
    siccd = wide("SICCD").reindex(index=returns.index).ffill()

    # 20-day average dollar volume, shifted so today's value uses past data only
    dollar_vol = (prices * volume).astype("float32")
    # min(adv_window, ...) so short windows stay valid (pandas needs min_periods <= window)
    adv = (dollar_vol
           .rolling(adv_window, min_periods=min(adv_window, max(5, adv_window // 4)))
           .mean().shift(1))

    tradable = (
        prices.ge(min_price)
        & adv.ge(min_adv_usd)
        & returns.notna()
    )
    # never allow trading on a name whose return is missing that day
    tradable &= returns.notna()

    bench = (df.groupby("DlyCalDt")[["vwretd", "ewretd", "sprtrn"]]
               .first().sort_index())

    delist_cols = ["PERMNO", "DlyCalDt", "DelActionType", "DelStatusType",
                   "DelPaymentType", "Ticker", "SICCD", "DlyPrc"]
    last = (df.sort_values("DlyCalDt")
              .groupby("PERMNO", as_index=False)[delist_cols[1:]].last())
    last = last.rename(columns={"DlyCalDt": "last_date"})

    meta = (df.sort_values("DlyCalDt")
              .groupby("PERMNO", as_index=False)
              .agg(first_date=("DlyCalDt", "min"), last_date=("DlyCalDt", "max"),
                   ticker=("Ticker", "last"), cusip=("CUSIP", "last"),
                   siccd=("SICCD", "last"), exch=("PrimaryExch", "last")))

    return CRSPPanel(
        dates=pd.DatetimeIndex(returns.index),
        permnos=pd.Index(returns.columns, name="permno"),
        returns=returns,
        prices=prices,
        volume=volume,
        shares=shares,
        market_cap=market_cap,
        tradable=tradable.fillna(False),
        adv_usd=adv,
        benchmark=bench,
        delisting=last,
        siccd=siccd,
        meta=meta,
    )


def month_end_sessions(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading session of each calendar month (for monthly rebalancing)."""
    d = pd.DatetimeIndex(dates).sort_values()
    s = pd.Series(d, index=d)
    return pd.DatetimeIndex(s.groupby(d.to_period("M")).max().values)
