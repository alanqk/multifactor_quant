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

#: fallback for the workbook's ``基准`` sheet: Kenneth French's monthly ``RF``
FF5_PARQUET = Path("data/raw/french/ff5.parquet")


def find_workbook(path: str | Path | None = None) -> Path | None:
    """First existing exercise workbook, or ``None``."""
    if path is not None:
        p = Path(path)
        return p if p.exists() else None
    for p in CANDIDATES:
        if p.exists():
            return p
    return None


def french_risk_free(ff5_path: str | Path | None = None) -> pd.Series:
    """Monthly one-month T-bill return from Kenneth French's FF5 file.

    The exercise workbook takes its ``基准`` sheet from the same library, so this
    is the same series when the workbook is not on the machine.
    """
    p = Path(ff5_path) if ff5_path else FF5_PARQUET
    if not p.is_file():
        return pd.Series(dtype=float, name="rf")
    rf = pd.to_numeric(pd.read_parquet(p, columns=["RF"])["RF"], errors="coerce").dropna()
    rf.index = (pd.DatetimeIndex(rf.index).to_period("M")
                .to_timestamp(how="end").normalize())
    return rf.rename("rf")


def load_benchmarks(
    path: str | Path | None = None,
) -> tuple[pd.Series, pd.Series]:
    """``(rf, spy)`` monthly returns indexed by month-end.

    ``rf`` is the one-month T-bill return, ``spy`` the S&P 500 ETF total return.
    Missing columns come back empty rather than raising, so a backtest can still
    run with ``rf = 0``.  When the workbook is missing, ``rf`` falls back to the
    Fama-French ``RF`` series (same source, ``spy`` stays empty).
    """
    empty = (pd.Series(dtype=float, name="rf"), pd.Series(dtype=float, name="spy"))
    p = find_workbook(path)
    if p is None:
        return french_risk_free(), empty[1]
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
