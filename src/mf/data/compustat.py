"""Compustat North America fundamentals (annual ``comp.funda`` / quarterly ``comp.fundq``).

The two raw files available here are *snapshots*, not the live WRDS tables:

    data/raw/ccm/data.dta                              comp.funda  (Stata, 981 vars, 1950-2024)
    data/raw/compustat 数据库/Comp_Quarterly*.csv.zip   comp.fundq  (CSV, 679 vars, 1961-2026Q1)

Both are heavy, so loaders work off a cached parquet projection.

Cleaning rules (verified against the raw data):

* ``indfmt == 'INDL'``      - FS statements use a different template
* ``final == 'Y'`` / ``finalq == 'Y'`` - the rest are identifier-only stub rows
  (no balance sheet, ``rdq`` missing for 98.6% of them)
* ``curcd == 'USD'``        - the files mix USD and CAD
* primary-key de-duplication

Point in time: the quarterly file carries ``rdq`` (the day the filing hit the
wire), populated for ~99% of rows from 2000 onward but only 60-77% before, so
:func:`asof_panel` falls back to ``datadate + fallback_lag_days``.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_RAW = Path("data/raw")
DEFAULT_PROCESSED = Path("data/processed")

# ---------------------------------------------------------------- columns ---

ANNUAL_COLUMNS = [
    "gvkey", "datadate", "fyear", "fyr", "indfmt", "consol", "popsrc", "datafmt",
    "tic", "cusip", "conm", "curcd", "fic", "costat", "exchg", "sic", "naics",
    "gsector", "gind", "fdate", "pdate", "final", "upd", "src", "ipodate", "dldte",
    "at", "ceq", "seq", "lt", "lct", "act", "che", "invt", "rect", "ppent",
    "gdwl", "intan", "txditc", "pstk", "wcap", "xacc",
    "sale", "revt", "ni", "ib", "cogs", "xsga", "xrd", "dp", "txt",
    "oibdp", "oiadp", "gp", "epsfx", "ibcom", "mib",
    "oancf", "ivncf", "fincf", "capx", "dv", "dvt", "dvc", "dvp",
    "sstk", "prstkc",
    "csho", "prcc_f", "mkvalt", "emp", "ajex",
]

QUARTERLY_COLUMNS = [
    "gvkey", "datadate", "fyearq", "fqtr", "fyr", "indfmt", "consol", "datafmt",
    "tic", "cusip", "conm", "curcdq", "fic", "costat", "exchg", "sic", "naics",
    "gsector", "gind", "rp", "finalq", "updq", "srcq",
    "rdq", "fdateq", "pdateq", "apdedateq",
    "atq", "ceqq", "seqq", "ltq", "lctq", "actq", "cheq", "invtq", "rectq",
    "ppentq", "gdwlq", "intanq", "txditcq", "pstkq", "wcapq", "xaccq",
    "saleq", "revtq", "niq", "ibq", "cogsq", "xsgaq", "xrdq", "dpq", "txtq",
    # xintq (interest expense) and the two debt lines feed the quality factor's
    # safety dimension; a cache built before they were listed has no interest
    # coverage at all, so the column list is part of the factor definition
    "xintq", "dlttq", "dlcq", "oibdpq", "oiadpq", "epsfxq", "ibcomq", "mibq",
    "oancfy", "capxy",
    "cshoq", "prccq", "prchq", "prclq", "prcpq", "mkvaltq", "dvpq", "dvy",
]

_QUARTER_STR_COLS = {
    "gvkey", "tic", "cusip", "conm", "curcdq", "indfmt", "consol", "datafmt",
    "fic", "costat", "gsector", "gind", "sic", "naics", "finalq", "rp",
}
_QUARTER_DATE_COLS = ["datadate", "rdq", "fdateq", "pdateq", "apdedateq"]


def _find(raw: Path, pattern: str) -> Path:
    hits = sorted(raw.rglob(pattern))
    if not hits:
        raise FileNotFoundError(f"no file matching {pattern!r} under {raw}")
    return hits[0]


def _zip_csv_header(zip_path: Path) -> list[str]:
    with zipfile.ZipFile(zip_path) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        with z.open(name) as f:
            return f.readline().decode("utf-8", errors="replace").strip().split(",")


# ------------------------------------------------------------ cache build ---

def build_quarterly_cache(
    zip_path: str | Path | None = None,
    out_path: str | Path | None = None,
    raw_dir: str | Path = DEFAULT_RAW,
    processed_dir: str | Path = DEFAULT_PROCESSED,
    force: bool = False,
    chunksize: int = 200_000,
) -> Path:
    """Stream the 4.25 GB ``comp.fundq`` CSV out of its zip into parquet."""
    raw = Path(raw_dir)
    out = Path(out_path) if out_path else Path(processed_dir) / "compq.parquet"
    if out.exists() and not force:
        return out

    zp = Path(zip_path) if zip_path else _find(raw, "Comp_Quarter*.csv.zip")
    header = _zip_csv_header(zp)
    cols = [c for c in QUARTERLY_COLUMNS if c in header]
    dtype = {c: "string" for c in cols if c in _QUARTER_STR_COLS}

    import pyarrow as pa
    import pyarrow.parquet as pq

    out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    with zipfile.ZipFile(zp) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        with z.open(name) as f:
            stream = io.TextIOWrapper(f, encoding="utf-8", errors="replace")
            reader = pd.read_csv(stream, usecols=cols, dtype=dtype,
                                 chunksize=chunksize, low_memory=False)
            for chunk in reader:
                for c in chunk.columns:
                    if c in _QUARTER_DATE_COLS:
                        chunk[c] = pd.to_datetime(chunk[c], errors="coerce")
                    elif c in _QUARTER_STR_COLS:
                        chunk[c] = chunk[c].astype("string")
                    else:
                        chunk[c] = pd.to_numeric(chunk[c], errors="coerce").astype("float64")
                table = pa.Table.from_pandas(chunk[cols], preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(out, table.schema, compression="snappy")
                writer.write_table(table)
    if writer is not None:
        writer.close()
    return out


# ---------------------------------------------------------------- loading ---

def _clean_annual(df: pd.DataFrame) -> pd.DataFrame:
    out = df[df["indfmt"] == "INDL"]
    out = out[out["final"] == "Y"]
    out = out[out["curcd"] == "USD"]
    out = out[out["at"].notna()]
    out = out.sort_values(["gvkey", "datadate"]).drop_duplicates(
        ["gvkey", "datadate"], keep="last")
    return out.reset_index(drop=True)


def _clean_quarterly(df: pd.DataFrame) -> pd.DataFrame:
    out = df[df["finalq"] == "Y"]
    out = out[out["curcdq"] == "USD"]
    out = out[out["atq"].notna()]
    out = out.sort_values(["gvkey", "datadate"]).drop_duplicates(
        ["gvkey", "fyearq", "fqtr"], keep="last")
    return out.reset_index(drop=True)


def load_annual(
    path: str | Path | None = None,
    raw_dir: str | Path = DEFAULT_RAW,
    clean: bool = True,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Load ``comp.funda`` (Stata dump under ``data/raw/ccm``)."""
    p = Path(path) if path else _find(Path(raw_dir), "**/ccm/*.dta")
    reader = pd.io.stata.StataReader(p)
    reader._ensure_open()
    have = [c for c in (columns or ANNUAL_COLUMNS) if c in reader._varlist]
    df = pd.read_stata(p, columns=have, convert_categoricals=False, convert_dates=True)
    df["gvkey"] = df["gvkey"].astype("string").str.zfill(6)
    return _clean_annual(df) if clean else df


def load_quarterly(
    path: str | Path | None = None,
    raw_dir: str | Path = DEFAULT_RAW,
    processed_dir: str | Path = DEFAULT_PROCESSED,
    clean: bool = True,
) -> pd.DataFrame:
    """Load ``comp.fundq`` from the cached parquet (building it if needed)."""
    p = Path(path) if path else Path(processed_dir) / "compq.parquet"
    if not p.exists():
        p = build_quarterly_cache(raw_dir=raw_dir, processed_dir=processed_dir)
    df = pd.read_parquet(p)
    df["gvkey"] = df["gvkey"].astype("string").str.zfill(6)
    return _clean_quarterly(df) if clean else df


# ------------------------------------------------------------ PIT as-of ----

def asof_panel(
    fundamentals: pd.DataFrame,
    dates: pd.DatetimeIndex,
    fields: list[str],
    key: str = "gvkey",
    avail_col: str = "rdq",
    fallback_lag_days: int = 180,
    report_period_col: str = "datadate",
    keys: pd.Index | None = None,
    min_lag_days: int = 0,
) -> dict[str, pd.DataFrame]:
    """Forward-fill fundamentals onto ``dates`` using the *availability* date.

    ``avail_col`` is when the market could first see the number (``rdq`` for
    quarterly, ``fdate`` for annual); ``report_period_col`` is what the
    statement describes.  Missing availability dates fall back to
    ``report_period + fallback_lag_days`` so pre-2000 data is not dropped.
    Availability dates earlier than ``report_period + min_lag_days`` are data
    errors (538 quarterly rows have ``rdq < datadate``) and get the fallback too.

    Returns ``{field: DataFrame(index=dates, columns=keys)}``.
    """
    # datetime64[ns] everywhere: merge_asof refuses to touch other resolutions
    dates = pd.DatetimeIndex(dates).as_unit("ns")
    keys = pd.Index(keys) if keys is not None else pd.Index(
        fundamentals[key].dropna().unique())

    empty = {f: pd.DataFrame(np.nan, index=dates, columns=keys, dtype=float) for f in fields}
    if fundamentals.empty or len(keys) == 0 or len(dates) == 0:
        return empty

    df = fundamentals.copy()
    df[report_period_col] = pd.to_datetime(
        df[report_period_col], errors="coerce").astype("datetime64[ns]")
    if avail_col and avail_col in df.columns:
        avail = pd.to_datetime(df[avail_col], errors="coerce").astype("datetime64[ns]")
    else:
        avail = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    earliest = df[report_period_col] + pd.Timedelta(days=min_lag_days)
    avail = avail.where(avail >= earliest)          # drop impossible (early) dates
    df["_avail"] = avail.fillna(
        df[report_period_col] + pd.Timedelta(days=fallback_lag_days)
    ).astype("datetime64[ns]")
    df = df[df["_avail"].notna()]

    # integer company codes keep merge_asof happy across pandas string dtypes
    key_index = pd.Index(keys)
    df["_k"] = key_index.get_indexer(df[key].astype("object"))
    df = df[df["_k"] >= 0]

    keep = [key, "_k", "_avail"] + [f for f in fields if f in df.columns]
    df = df[keep].sort_values(["_avail", "_k"], kind="mergesort")

    left = pd.DataFrame({
        "date": np.repeat(dates.values, len(key_index)),
        "_k": np.tile(np.arange(len(key_index)), len(dates)),
    })

    merged = pd.merge_asof(
        left, df, left_on="date", right_on="_avail", by="_k",
        direction="backward", allow_exact_matches=True,
    )

    out: dict[str, pd.DataFrame] = {}
    for f in fields:
        if f not in merged.columns:
            out[f] = empty[f]
            continue
        wide = merged.pivot(index="date", columns="_k", values=f)
        wide = wide.reindex(index=dates, columns=range(len(key_index)))
        wide.columns = key_index
        out[f] = wide.astype("float64")
    return out


# -------------------------------------------------------------- governance --

def quality_report(
    df: pd.DataFrame,
    freq: str = "Q",
    key: str = "gvkey",
    period_col: str = "datadate",
) -> pd.DataFrame:
    """Per-year sanity table; wire it into a gate before running a backtest."""
    quarterly = freq.upper().startswith("Q")
    asset_col = "atq" if quarterly else "at"
    equity_col = "ceqq" if quarterly else "ceq"

    work = df.copy()
    work["_y"] = pd.to_datetime(work[period_col], errors="coerce").dt.year
    g = work.groupby("_y")

    rep = pd.DataFrame({
        "rows": g.size(),
        "firms": g[key].nunique(),
        "asset_cov": g[asset_col].apply(lambda s: round(s.notna().mean(), 3)),
    })
    if equity_col in work.columns:
        rep["neg_equity"] = g[equity_col].apply(
            lambda s: round((s.dropna() <= 0).mean(), 3) if s.notna().any() else np.nan)
    if "rdq" in work.columns:
        rep["rdq_cov"] = g["rdq"].apply(lambda s: round(s.notna().mean(), 3))
    return rep


def month_end_dates(start: str | pd.Timestamp, end: str | pd.Timestamp,
                    trading_days: pd.DatetimeIndex | None = None) -> pd.DatetimeIndex:
    """Calendar month ends, optionally snapped to the last available session."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if trading_days is None:
        return pd.date_range(start, end, freq="ME")
    td = pd.DatetimeIndex(trading_days).sort_values()
    td = td[(td >= start) & (td <= end)]
    s = pd.Series(td, index=td)
    return pd.DatetimeIndex(s.groupby(td.to_period("M")).max().values)
