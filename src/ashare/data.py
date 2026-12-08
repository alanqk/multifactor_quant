"""Load the A-share inputs and turn them into aligned wide panels.

The rule keeps a security's identity stable across code changes: prices and
adjustment factors are matched on the *original* code first, then deduplicated
on the unified code.  When one security/date has both an old and a new code, the
row whose original code already equals the unified code wins; otherwise the
smallest original code is kept.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ashare.schema import COLUMNS, FLOW_ITEMS, STOCK_ITEMS

DEFAULT_ROOT = Path("data/ashare")


@dataclass
class AshareData:
    """Wide, code-unified panels indexed by the trading calendar."""

    calendar: pd.DatetimeIndex
    close: pd.DataFrame
    preclose: pd.DataFrame
    adj: pd.DataFrame
    volume: pd.DataFrame
    limit_up: pd.DataFrame
    limit_down: pd.DataFrame
    status: pd.DataFrame
    total_mv: pd.DataFrame
    securities: pd.DataFrame
    industry: pd.DataFrame
    financials: pd.DataFrame
    dividends: pd.DataFrame
    returns: pd.DataFrame          # daily total return, NaN when no valid quote
    adj_price: pd.DataFrame        # close * adj_factor


def _read(root: Path, name: str, dtype=None, **kwargs) -> pd.DataFrame:
    base = root / name
    for suffix in (".parquet", ".csv"):
        path = base.with_suffix(suffix)
        if path.is_file():
            if suffix == ".parquet":
                return pd.read_parquet(path, **kwargs)
            return pd.read_csv(path, encoding="utf-8-sig", dtype=dtype, **kwargs)
    raise FileNotFoundError(
        f"missing input {name}.parquet/.csv under {root}; see docs/ashare/README.md "
        "for the column contract and the download sources"
    )


def _as_date(df: pd.DataFrame, col: str) -> pd.DataFrame:
    df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def code_mapping(changes: pd.DataFrame) -> dict[str, str]:
    """Resolve code-change chains (A -> B -> C) to the final code."""
    changes = changes.dropna(subset=["old_code", "new_code"])
    mapping = dict(zip(changes["old_code"].astype(str), changes["new_code"].astype(str)))
    for _ in range(6):
        moved = {k: mapping.get(v, v) for k, v in mapping.items()}
        if moved == mapping:
            break
        mapping = moved
    return mapping


def unify_codes(frame: pd.DataFrame, changes: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Map old codes to the current code and deduplicate one row per (date, code)."""
    frame = frame.copy()
    mapping = code_mapping(changes)
    original = frame["code"].astype(str)
    frame["code"] = original.map(lambda c: mapping.get(c, c))
    frame["_original"] = original
    frame["_primary"] = (frame["_original"] == frame["code"]).astype(int)
    frame = frame.sort_values([date_col, "code", "_primary", "_original"],
                              ascending=[True, True, False, True], kind="mergesort")
    frame = frame.drop_duplicates([date_col, "code"], keep="first")
    return frame.drop(columns=["_original", "_primary"])


def _unify_securities(sec: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    """One row per security identity, preferring the record already on the new code."""
    sec = sec.copy()
    mapping = code_mapping(changes)
    original = sec["code"].astype(str)
    sec["code"] = original.map(lambda c: mapping.get(c, c))
    sec["_primary"] = (original == sec["code"]).astype(int)
    sec = sec.sort_values(["code", "_primary", "list_date"],
                          ascending=[True, False, True], kind="mergesort")
    sec = sec.drop_duplicates("code", keep="first")
    return sec.drop(columns=["_primary"])


def _wide(frame: pd.DataFrame, column: str, calendar: pd.DatetimeIndex,
          aggfunc: str = "last") -> pd.DataFrame:
    wide = frame.pivot_table(index="date", columns="code", values=column,
                             aggfunc=aggfunc)
    wide = wide.reindex(calendar)
    return wide.sort_index(axis=1)


def _valid(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    return close.gt(0) & volume.gt(0)


def _daily_returns(adj_price: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    """Close-to-close total return against the previous *valid* quote."""
    prev = adj_price.ffill().shift(1)
    ret = adj_price / prev - 1.0
    ret = ret.where(valid & prev.gt(0))
    return ret.replace([np.inf, -np.inf], np.nan)


def load(root: str | Path = DEFAULT_ROOT, *, start: str | None = None,
         end: str | None = None, verbose: bool = False) -> AshareData:
    """Read the seven inputs, unify codes and build the wide panels."""
    root = Path(root)
    calendar = _read(root, "calendar")
    calendar.columns = [str(c).lower() for c in calendar.columns]
    cal = pd.DatetimeIndex(pd.to_datetime(calendar["date"]).dropna().drop_duplicates().sort_values())

    code_dtype = {"code": str}
    changes = _read(root, "code_changes", dtype={"old_code": str, "new_code": str})
    mapping = code_mapping(changes)
    daily = unify_codes(_as_date(_read(root, "daily", dtype=code_dtype), "date"), changes)
    mv = unify_codes(_as_date(_read(root, "market_cap", dtype=code_dtype), "date"), changes)
    securities = _unify_securities(_as_date(_read(root, "securities", dtype=code_dtype),
                                            "list_date"), changes)
    securities["delist_date"] = pd.to_datetime(securities.get("delist_date"), errors="coerce")
    industry = _as_date(_read(root, "industry", dtype=code_dtype), "in_date")
    industry["out_date"] = pd.to_datetime(industry["out_date"], errors="coerce")
    financials = _as_date(_read(root, "financials", dtype=code_dtype), "report_period")
    financials["announce_date"] = pd.to_datetime(financials["announce_date"], errors="coerce")
    dividends = _as_date(_read(root, "dividends", dtype=code_dtype), "ex_date")
    for frame in (industry, financials, dividends):
        frame["code"] = frame["code"].astype(str).map(lambda c: mapping.get(c, c))

    if start is not None or end is not None:
        lo = pd.Timestamp(start) if start else cal[0]
        hi = pd.Timestamp(end) if end else cal[-1]
        cal = cal[(cal >= lo) & (cal <= hi)]
        daily = daily[daily["date"].isin(cal)]
        mv = mv[mv["date"].isin(cal)]

    close = _wide(daily, "close", cal)
    preclose = _wide(daily, "preclose", cal)
    adj = _wide(daily, "adj_factor", cal)
    volume = _wide(daily, "volume", cal)
    # Several limit records for one security/date: the strictest boundary wins.
    limit_up = _wide(daily, "limit_up", cal, "min") if "limit_up" in daily else pd.DataFrame(np.nan, index=cal, columns=close.columns)
    limit_down = _wide(daily, "limit_down", cal, "max") if "limit_down" in daily else pd.DataFrame(np.nan, index=cal, columns=close.columns)
    if "status" in daily:
        lo = _wide(daily, "status", cal, "min")
        hi = _wide(daily, "status", cal, "max")
        # Conflicting status codes for one security/date are treated as unknown.
        status = lo.where(lo == hi)
    else:
        status = pd.DataFrame(np.nan, index=cal, columns=close.columns)
    total_mv = _wide(mv, "total_mv", cal)

    adj_price = close * adj
    valid = _valid(close, volume)
    returns = _daily_returns(adj_price, valid)

    if verbose:
        print(f"[ashare] {len(cal):,} sessions x {close.shape[1]:,} codes "
              f"({cal[0].date()}..{cal[-1].date()})", file=sys.stderr)
    return AshareData(
        calendar=cal, close=close, preclose=preclose, adj=adj, volume=volume,
        limit_up=limit_up, limit_down=limit_down, status=status, total_mv=total_mv,
        securities=securities, industry=industry, financials=financials,
        dividends=dividends, returns=returns, adj_price=adj_price,
    )


def monthly_returns(daily: pd.DataFrame) -> pd.DataFrame:
    """Compound valid daily returns per calendar month; all-missing months stay NaN.

    The index is the month's last *observed* session so it lines up with
    :func:`month_ends` (the calendar month end is not a trading day).
    """
    if daily.empty:
        return daily
    grp = daily.index.to_period("M")
    monthly = (1.0 + daily).groupby(grp).prod(min_count=1) - 1.0
    last = pd.Series(daily.index, index=daily.index).groupby(grp).max()
    monthly.index = pd.DatetimeIndex(last.reindex(monthly.index).to_numpy())
    return monthly


def month_ends(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last available session inside each calendar month (confirmed months only)."""
    if len(calendar) == 0:
        return calendar
    s = pd.Series(calendar, index=calendar)
    return pd.DatetimeIndex(s.groupby(calendar.to_period("M")).max().values)


def validate(frame: pd.DataFrame, name: str) -> None:
    """Fail fast on a missing contract column."""
    missing = [c for c in COLUMNS[name] if c not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


__all__ = ["AshareData", "load", "monthly_returns", "month_ends", "validate",
           "code_mapping", "unify_codes", "DEFAULT_ROOT", "FLOW_ITEMS", "STOCK_ITEMS"]
