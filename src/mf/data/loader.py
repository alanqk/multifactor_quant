"""Load and align Sharadar sample tables into research panels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mf.data.compustat import load_quarterly
from mf.data.crsp import DEFAULT_PARQUET as CRSP_PARQUET
from mf.data.crsp import load_crsp
from mf.data.industry import map_sic, sic_to_division, sic_to_ff48
from mf.data.link import attach_permno, build_ccm_link, build_cusip_link


@dataclass
class MarketData:
    prices: pd.DataFrame          # sharadar: long; crsp: wide true close (dashboard only)
    fundamentals: pd.DataFrame    # long, sharadar-SF1-shaped whatever the source
    tickers: pd.DataFrame         # reference
    close: pd.DataFrame           # wide, split/dividend adjusted (factor input)
    volume: pd.DataFrame
    returns: pd.DataFrame
    sector: pd.DataFrame | pd.Series | None  # PIT panel (date x name) or static Series
    market_cap: pd.DataFrame | None = None   # wide PIT market cap, if the source has one
    benchmark: pd.DataFrame | None = None    # wide index returns (vwretd/ewretd/sprtrn), CRSP only
    source: str = "sharadar"
    start: pd.Timestamp | None = None        # first date to actually trade (warmup before it)
    diagnostics: dict | None = None


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ("date", "calendardate", "reportperiod", "lastupdated", "firstpricedate", "lastpricedate"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


_CRSP_NAMES = Path("data/processed/crsp_names.parquet")


def _company_names() -> dict[int, str]:
    """``permno -> issuer name`` (``IssuerNm``) extracted from the raw CRSP file."""
    p = _CRSP_NAMES
    if not p.is_file():
        return {}
    frame = pd.read_parquet(p)
    return {int(permno): str(name) for permno, name in zip(frame["permno"], frame["name"])}


def load_sharadar(raw_dir: str | Path) -> MarketData:
    raw = Path(raw_dir)
    sep_path = raw / "SEP.csv"
    sf1_path = raw / "SF1.csv"
    tick_path = raw / "TICKERS.csv"

    if not sep_path.exists():
        raise FileNotFoundError(f"Missing {sep_path}; run scripts/download_sharadar_sample.py")

    prices = _read_csv(sep_path)
    # Prefer total-return style closeadj for factor returns
    px_col = "closeadj" if "closeadj" in prices.columns and prices["closeadj"].notna().any() else "close"
    prices = prices.sort_values(["ticker", "date"])
    close = prices.pivot(index="date", columns="ticker", values=px_col).sort_index()
    volume = prices.pivot(index="date", columns="ticker", values="volume").sort_index()
    returns = close.pct_change()

    fundamentals = _read_csv(sf1_path) if sf1_path.exists() else pd.DataFrame()
    tickers = _read_csv(tick_path) if tick_path.exists() else pd.DataFrame()

    sector = None
    if not tickers.empty:
        # Prefer GICS-like sector; fall back to sicsector / famaindustry
        for col in ("sector", "sicsector", "famaindustry", "industry"):
            if col in tickers.columns and tickers[col].notna().any():
                sector = tickers.drop_duplicates("ticker").set_index("ticker")[col]
                break

    return MarketData(
        prices=prices,
        fundamentals=fundamentals,
        tickers=tickers,
        close=close,
        volume=volume,
        returns=returns,
        sector=sector,
    )


def asof_fundamental_panel(
    fundamentals: pd.DataFrame,
    dates: pd.DatetimeIndex,
    tickers: list[str],
    fields: list[str],
    dimension: str = "ART",
) -> dict[str, pd.DataFrame]:
    """Point-in-time merge: on each date use latest fundamental with fund.date <= date.

    ``fund.date`` is the availability / filing date (Sharadar ``date`` = filing date,
    Compustat ``rdq`` = report date), never the period end.

    Implemented with one ``searchsorted`` per company instead of a ``reindex`` per
    company *and* field, which matters at 9k names x 3k dates x 10 fields.
    """
    dates = pd.DatetimeIndex(dates).as_unit("ns")
    tickers = list(tickers)
    empty = {f: pd.DataFrame(np.nan, index=dates, columns=tickers, dtype=float)
             for f in fields}
    if fundamentals is None or fundamentals.empty or not len(tickers) or not len(dates):
        return empty

    f = fundamentals
    if "dimension" in f.columns:
        f = f[f["dimension"] == dimension]
    f = f[f["ticker"].isin(tickers)].dropna(subset=["date"])
    present = [c for c in fields if c in f.columns]
    if f.empty or not present:
        return empty
    if f.duplicated(["ticker", "date"]).any():
        raise ValueError(
            "duplicate (ticker, date) rows in fundamentals; PIT alignment is ambiguous"
        )

    f = f.sort_values(["ticker", "date"], kind="mergesort")
    position = {t: i for i, t in enumerate(tickers)}
    dn = dates.to_numpy()
    mats = {c: np.full((len(dates), len(tickers)), np.nan) for c in present}

    for t, g in f.groupby("ticker", sort=False):
        pos = position.get(t)
        if pos is None:
            continue
        avail = pd.DatetimeIndex(g["date"]).as_unit("ns").to_numpy()
        idx = np.searchsorted(avail, dn, side="right") - 1
        ok = idx >= 0
        take = np.clip(idx, 0, len(avail) - 1)
        vals = g[present].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float64")
        for j, c in enumerate(present):
            mats[c][:, pos] = np.where(ok, vals[take, j], np.nan)

    out: dict[str, pd.DataFrame] = {}
    for c in fields:
        out[c] = pd.DataFrame(mats[c], index=dates, columns=tickers) if c in mats else empty[c]
    return out


# ------------------------------------------------------- CRSP + Compustat ---

def sic_to_sector(sic):
    """Four-digit SIC -> 10 coarse divisions (back-compat alias for the old name)."""
    return sic_to_division(sic)


#: Compustat ``gsector`` (2-digit GICS sector code) -> sector name.  GICS splits
#: what SIC lumps together: semiconductors, software and hardware all sit in
#: 45 Information Technology, while telecom/media sit in 50.
GICS_SECTORS = {
    "10": "energy",
    "15": "materials",
    "20": "industrials",
    "25": "consumer_discretionary",
    "30": "consumer_staples",
    "35": "health_care",
    "40": "financials",
    "45": "information_technology",
    "50": "communication_services",
    "55": "utilities",
    "60": "real_estate",
}


def gics_to_sector(code: pd.Series) -> pd.Series:
    """Two-digit GICS sector code -> sector name (unknown codes stay NaN)."""
    key = (code.astype("string").str.strip().str.replace(r"\.0$", "", regex=True))
    return key.map(GICS_SECTORS).astype("object")


def sector_at(sector, dt: pd.Timestamp) -> pd.Series | None:
    """Sector labels as of ``dt`` for either a PIT panel or a static Series.

    A DataFrame is treated as a date-indexed panel (already forward-filled), so
    ``sector_at(sector, dt)`` returns the latest known classification on or
    before ``dt``.  A Series is a static mapping returned unchanged.
    """
    if sector is None:
        return None
    if isinstance(sector, pd.DataFrame):
        if dt in sector.index:
            return sector.loc[dt]
        prior = sector.loc[:dt]
        if prior.empty:
            return None
        return prior.iloc[-1]
    return sector


def latest_sector(sector) -> pd.Series | None:
    """Static per-name sector labels (the last row of a panel) for display only."""
    if sector is None:
        return None
    if isinstance(sector, pd.DataFrame):
        return sector.iloc[-1] if len(sector) else None
    return sector


def _ttm(frame: pd.DataFrame, cols: list[str], quarters: int = 4) -> pd.DataFrame:
    """Trailing-twelve-month sums per company, indexed like ``frame``."""
    roll = (
        frame.groupby("gvkey")[cols]
        .rolling(quarters, min_periods=quarters)
        .sum()
        .reset_index(level=0, drop=True)
    )
    return roll.add_suffix("_ttm")


def _build_link(
    fundamentals: pd.DataFrame,
    *,
    crsp_path: str | Path | None,
    overlap_days: int,
    source: str = "auto",
    verbose: bool = False,
):
    """CCM link table when the export exists, CUSIP heuristic otherwise."""
    src = str(source).lower()
    if src not in ("auto", "ccm", "cusip"):
        raise ValueError(f"unknown link_source: {source!r}")
    if src in ("auto", "ccm"):
        try:
            return build_ccm_link(fundamentals, verbose=verbose)
        except FileNotFoundError:
            if src == "ccm":
                raise
            if verbose:
                print("[loader] CCM link table not found; using CUSIP matching")
    return build_cusip_link(
        fundamentals,
        parquet=crsp_path or CRSP_PARQUET,
        min_overlap_days=overlap_days,
    )


def load_crsp_compustat(
    crsp_path: str | Path | None = None,
    compustat_path: str | Path | None = None,
    *,
    start: str | pd.Timestamp = "2016-01-01",
    end: str | pd.Timestamp = "2025-12-31",
    warmup_days: int = 550,
    link_overlap_days: int = 30,
    ttm_quarters: int = 4,
    fallback_lag_days: int = 180,
    sector_scheme: str = "gics",
    link_source: str = "auto",
    verbose: bool = False,
) -> MarketData:
    """CRSP daily prices + Compustat quarterly fundamentals, keyed on ``permno``.

    Everything downstream sees the same ``MarketData`` contract as the Sharadar
    loader: ``close`` is a split/dividend adjusted price panel (built by
    compounding CRSP ``DlyRet``, because ``DlyPrc`` jumps on splits), and
    ``fundamentals`` is a filing-date-indexed long frame with Sharadar field
    names (``netinc``, ``equity``, ``revenue``, ``ebitda``, ``gp``, ``assets``,
    ``ebit``, ``intexp``, ``marketcap``, ``netdebt``).

    Flow items are TTM sums; stock items are period-end values.  ``start`` is the
    first tradeable date — earlier rows exist only to warm up the 12-month
    windows, so slice the panels on ``MarketData.start`` before backtesting.

    ``sector_scheme`` picks the industry tag used for the sector cap and the
    industry-neutral low-vol factor.  ``division`` (10 SIC divisions) and
    ``ff48`` (Fama-French 48 industries) are built from the daily CRSP ``SICCD``
    panel and are point-in-time.  ``gics`` (Compustat ``gsector``, 11 sectors)
    uses the *latest* code per name and is NOT point-in-time.

    ``link_source`` selects the gvkey -> permno bridge: ``auto`` (CCM export if
    present, otherwise the CUSIP heuristic), ``ccm`` (require the CCM table) or
    ``cusip`` (force the heuristic).
    """
    start_ts = pd.Timestamp(start)
    panel = load_crsp(
        crsp_path,
        start=start_ts - pd.Timedelta(days=warmup_days),
        end=pd.Timestamp(end),
        min_price=0.0,
        min_adv_usd=0.0,
        verbose=verbose,
    )
    returns = panel.returns
    prices = panel.prices

    adj = (1.0 + returns.fillna(0.0)).cumprod().mul(100.0)
    adj = adj.where(prices.notna() | returns.notna())

    q = load_quarterly(compustat_path)
    link = _build_link(
        q,
        crsp_path=crsp_path,
        overlap_days=link_overlap_days,
        source=link_source,
        verbose=verbose,
    )
    f = attach_permno(q, link.pairs)
    f = f[f["permno"].notna()].copy()
    f["permno"] = f["permno"].astype("int64")
    f = f.sort_values(["gvkey", "datadate"], kind="mergesort")

    f["gp_q"] = f["saleq"] - f["cogsq"]
    flows = ["niq", "saleq", "cogsq", "oibdpq", "oiadpq", "gp_q"]
    if "xintq" in f.columns:
        flows.append("xintq")
    f = pd.concat([f, _ttm(f, flows, ttm_quarters)], axis=1)

    # availability: report date, but never before the period end it describes
    avail = f["rdq"].where(f["rdq"] >= f["datadate"])
    avail = avail.fillna(f["datadate"] + pd.Timedelta(days=fallback_lag_days))

    fundamentals = pd.DataFrame({
        "ticker": f["permno"],
        "date": avail,
        "dimension": "ART",
        "netinc": f["niq_ttm"],
        "revenue": f["saleq_ttm"],
        "ebitda": f["oibdpq_ttm"],
        "gp": f["gp_q_ttm"],
        "ebit": f["oiadpq_ttm"],
        "intexp": f["xintq_ttm"] if "xintq_ttm" in f.columns else np.nan,
        "assets": f["atq"],
        "equity": f["ceqq"],
        "netdebt": f["ltq"].fillna(0.0) - f["cheq"].fillna(0.0),
        "leverage": f["ltq"] / f["atq"],
        # gross debt (long-term + current) so a missing interest line can be
        # told apart from "no debt at all" when scoring interest coverage
        "debt": ((f["dlttq"].fillna(0.0) + f["dlcq"].fillna(0.0))
                 if {"dlttq", "dlcq"} <= set(f.columns) else np.nan),
        "marketcap": f["mkvaltq"],
    })
    fundamentals = fundamentals[fundamentals["date"].notna()]
    # a 10-K and its Q4 usually share one report date; keep the later period
    fundamentals = (fundamentals.drop_duplicates(["ticker", "date"], keep="last")
                    .reset_index(drop=True))

    meta = panel.meta.set_index("PERMNO")
    meta.index = meta.index.astype("int64")
    gics_share = 0.0
    sector_pit = False
    if sector_scheme in ("division", "ff48"):
        # Point-in-time: map the full daily SICCD panel (already forward-filled),
        # so each date sees the industry the name carried *then*, not today's tag.
        sector = map_sic(panel.siccd, sector_scheme)
        sector = sector.reindex(columns=adj.columns)
        sector_pit = True
    elif sector_scheme == "gics":
        # Compustat stamps gsector on each quarterly row; use the latest code per
        # permno (a *current* classification, not a time series) and fall back to
        # the SIC division for names Compustat never tagged.  NOT point-in-time.
        base = sic_to_division(meta["siccd"])
        gics = (f.dropna(subset=["gsector"]).sort_values("datadate")
                .groupby("permno")["gsector"].last())
        gics = gics_to_sector(gics)
        gics.index = gics.index.astype("int64")
        tag = gics.reindex(base.index)
        gics_share = float(tag.notna().mean()) if len(tag) else 0.0
        sector = tag.combine_first(base)
        sector = sector.reindex(pd.Index(adj.columns))
    else:
        raise ValueError(f"unknown sector_scheme: {sector_scheme!r}")

    # the dashboard keys everything on the column label (permno); keep the last
    # known ticker as ``sym`` and use the issuer name (``IssuerNm``) as ``name``
    names = _company_names()
    tickers = pd.DataFrame({
        "ticker": meta.index.astype("int64").astype(str),
        "name": meta.index.map(names).fillna("").astype("string"),
        "sym": meta["ticker"].astype("string").fillna(""),
        "exch": meta["exch"].astype("string").fillna(""),
    }).reset_index(drop=True)

    if isinstance(sector, pd.DataFrame):
        n_sectors = int(pd.Series(sector.to_numpy(dtype=object).ravel()).nunique(dropna=True))
        cov = float(sector.notna().to_numpy().mean())
    else:
        n_sectors = int(sector.nunique(dropna=True))
        cov = float(sector.notna().mean())
    diagnostics = {
        "days": int(adj.shape[0]),
        "permnos": int(adj.shape[1]),
        "fund_rows": int(len(fundamentals)),
        "fund_permnos": int(fundamentals["ticker"].nunique()),
        "link": link.diagnostics,
        "warmup_start": str(adj.index.min().date()) if len(adj) else None,
        "sector_scheme": sector_scheme,
        "sector_pit": sector_pit,
        "sector_coverage": cov,
        "sector_gics_share": gics_share,
        "sectors": n_sectors,
    }
    if verbose:
        print(f"[loader] {adj.shape[0]} days x {adj.shape[1]} permnos, "
              f"{len(fundamentals):,} PIT fundamental rows, "
              f"{diagnostics['fund_permnos']:,} linked permnos")

    return MarketData(
        prices=prices,
        fundamentals=fundamentals,
        tickers=tickers,
        close=adj,
        volume=panel.volume,
        returns=returns,
        sector=sector,
        market_cap=panel.market_cap,
        benchmark=panel.benchmark,
        source="crsp",
        start=start_ts,
        diagnostics=diagnostics,
    )
