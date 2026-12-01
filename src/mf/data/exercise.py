"""Reference series shipped with the factor-exercise workbook.

The exercise data is not part of the CRSP/Compustat load: SPY and the one-month
T-bill come from the ``基准`` sheet of ``因子练习_原始数据.xlsx`` (the guide takes
them from Kenneth French's library).  Both are monthly decimal returns indexed
by month-end, so they line up with :func:`mf.backtest.sleeves.monthly_from_daily`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

#: searched in order; the exercise folder is where the workbook usually lives
CANDIDATES = (
    Path(r"D:\work\量化投资\因子练习_原始数据.xlsx"),
    Path("data/raw/因子练习_原始数据.xlsx"),
    Path(r"D:\work\量化投资\因子练习_答案版.xlsx"),
)


def find_workbook(path: str | Path | None = None) -> Path | None:
    """First existing exercise workbook, or ``None``."""
    if path is not None:
        p = Path(path)
        return p if p.exists() else None
    for p in CANDIDATES:
        if p.exists():
            return p
    return None


def load_benchmarks(
    path: str | Path | None = None,
) -> tuple[pd.Series, pd.Series]:
    """``(rf, spy)`` monthly returns indexed by month-end.

    ``rf`` is the one-month T-bill return, ``spy`` the S&P 500 ETF total return.
    Missing columns come back empty rather than raising, so a backtest can still
    run with ``rf = 0``.
    """
    empty = (pd.Series(dtype=float, name="rf"), pd.Series(dtype=float, name="spy"))
    p = find_workbook(path)
    if p is None:
        return empty
    df = pd.read_excel(p, sheet_name="基准", header=None, skiprows=4, usecols=[0, 1, 2])
    df.columns = ["month", "spy", "rf"]
    df = df.dropna(subset=["month"])
    idx = pd.to_datetime(df["month"].astype(str).str.strip(), format="%Y-%m",
                         errors="coerce")
    keep = idx.notna()
    df = df.loc[keep].copy()
    df.index = (pd.DatetimeIndex(idx[keep]).to_period("M")
                .to_timestamp(how="end").normalize())
    rf = pd.to_numeric(df["rf"], errors="coerce").rename("rf")
    spy = pd.to_numeric(df["spy"], errors="coerce").rename("spy")
    return rf, spy
