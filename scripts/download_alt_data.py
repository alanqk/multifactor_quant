#!/usr/bin/env python3
"""Download free tier-2 risk-indicator series outside FRED/Cboe-indices.

Sources (all public, no API key):
- OFR Financial Stress Index (US Treasury OFR), daily:
  https://www.financialresearch.gov/financial-stress-index/data/fsi.csv
- Cboe historical Put/Call ratios (total / index / equity), daily 2006-11 .. 2019-10:
  https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/{totalpc,indexpc,equitypc}.csv
  (Cboe stopped updating these public CSVs in Oct 2019; the live daily page only
  shows the current snapshot.)
- EPU: US news-based Economic Policy Uncertainty index, monthly:
  https://www.policyuncertainty.com/media/US_Policy_Uncertainty_Data.csv
- GPR: Geopolitical Risk index, daily (1985-):
  https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls
- CFTC Commitments of Traders - Traders in Financial Futures (TFF), yearly zips:
  https://www.cftc.gov/files/dea/history/fut_fin_txt_{year}.zip
  saved for the E-mini S&P 500 and S&P 500 Consolidated contracts.
- FINRA margin statistics, monthly (xlsx):
  https://www.finra.org/sites/default/files/2021-03/margin-statistics.xlsx

``xlrd`` is needed for the GPR .xls file (only used at refresh time).
Outputs land in ``data/market/``; backtests stay offline.
"""

from __future__ import annotations

import csv
import io
import time
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
import xlrd  # noqa: F401  (engine for the GPR .xls)

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "market"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
START = "2010-01-01"
CFTC_YEARS = range(2014, 2026)
CFTC_TARGETS = (
    "E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE",
    "S&P 500 Consolidated - CHICAGO MERCANTILE EXCHANGE",
)


def fetch(url: str, attempts: int = 3, timeout: int = 60) -> bytes:
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            req = Request(url, headers={"User-Agent": UA})
            with urlopen(req, timeout=timeout) as response:
                return response.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(f"  attempt {attempt}/{attempts} failed: {exc}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"download failed: {url}") from last


def ofr() -> None:
    frame = pd.read_csv(io.BytesIO(fetch("https://www.financialresearch.gov/financial-stress-index/data/fsi.csv")))
    frame = frame.rename(columns={"Date": "date"})
    frame = frame[frame["date"] >= START].reset_index(drop=True)
    frame.to_csv(DEST / "OFR_FSI.csv", index=False)
    print(f"wrote data/market/OFR_FSI.csv ({len(frame)} rows, {frame['date'].iloc[0]} -> {frame['date'].iloc[-1]})")


def putcall() -> None:
    for name in ("totalpc", "indexpc", "equitypc"):
        text = fetch(f"https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/{name}.csv").decode("utf-8", "ignore")
        lines = text.splitlines()
        header_at = next(i for i, line in enumerate(lines) if line.strip().upper().startswith("DATE,"))
        reader = csv.DictReader(io.StringIO("\n".join(lines[header_at:])))
        rows = []
        for row in reader:
            day = row["DATE"].strip()
            try:
                parsed = pd.to_datetime(day, format="%m/%d/%Y")
            except ValueError:
                parsed = pd.to_datetime(day)
            rows.append((parsed.strftime("%Y-%m-%d"), row["CALLS" if "CALLS" in row else "CALL"],
                         row["PUTS" if "PUTS" in row else "PUT"], row["P/C Ratio"]))
        frame = pd.DataFrame(rows, columns=["date", "calls", "puts", "pc_ratio"])
        frame = frame[frame["date"] >= START]
        frame.to_csv(DEST / f"putcall_{name[:-2]}.csv", index=False)
        print(f"wrote data/market/putcall_{name[:-2]}.csv ({len(frame)} rows, "
              f"{frame['date'].iloc[0]} -> {frame['date'].iloc[-1]})")


def epu() -> None:
    frame = pd.read_csv(io.BytesIO(fetch("https://www.policyuncertainty.com/media/US_Policy_Uncertainty_Data.csv")))
    frame["date"] = pd.to_datetime(dict(year=frame["Year"], month=frame["Month"], day=1)).dt.strftime("%Y-%m-%d")
    out = frame[["date", "News_Based_Policy_Uncert_Index"]].rename(columns={"News_Based_Policy_Uncert_Index": "value"})
    out = out[out["date"] >= START]
    out.to_csv(DEST / "EPU_US.csv", index=False)
    print(f"wrote data/market/EPU_US.csv ({len(out)} rows, {out['date'].iloc[0]} -> {out['date'].iloc[-1]})")


def gpr() -> None:
    raw = fetch("https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls")
    frame = pd.read_excel(io.BytesIO(raw), engine="xlrd")
    out = pd.DataFrame({"date": pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d"),
                        "gprd": frame["GPRD"], "gprd_ma30": frame["GPRD_MA30"]})
    out = out[out["date"] >= START].drop_duplicates("date").sort_values("date")
    out.to_csv(DEST / "GPR_daily.csv", index=False)
    print(f"wrote data/market/GPR_daily.csv ({len(out)} rows, {out['date'].iloc[0]} -> {out['date'].iloc[-1]})")


def cftc() -> None:
    keep_cols = ["Report_Date_as_YYYY-MM-DD", "Open_Interest_All",
                 "Dealer_Positions_Long_All", "Dealer_Positions_Short_All",
                 "Asset_Mgr_Positions_Long_All", "Asset_Mgr_Positions_Short_All",
                 "Lev_Money_Positions_Long_All", "Lev_Money_Positions_Short_All",
                 "Lev_Money_Positions_Spread_All",
                 "Other_Rept_Positions_Long_All", "Other_Rept_Positions_Short_All",
                 "NonRept_Positions_Long_All", "NonRept_Positions_Short_All"]
    frames = []
    for year in CFTC_YEARS:
        raw = fetch(f"https://www.cftc.gov/files/dea/history/fut_fin_txt_{year}.zip")
        zf = zipfile.ZipFile(io.BytesIO(raw))
        text = zf.read(zf.namelist()[0]).decode("latin-1")
        reader = csv.DictReader(io.StringIO(text))
        found = {}
        for row in reader:
            name = row["Market_and_Exchange_Names"].strip()
            if name in CFTC_TARGETS:
                found.setdefault(name, []).append(row)
        for name in CFTC_TARGETS:
            rows = found.get(name, [])
            print(f"  {year} {name[:28]:28s} rows={len(rows)}")
            if rows:
                df = pd.DataFrame(rows)
                df["market"] = name
                frames.append(df[["market"] + keep_cols])
    out = pd.concat(frames, ignore_index=True)
    for col in out.columns:
        if col not in ("market", "Report_Date_as_YYYY-MM-DD"):
            out[col] = pd.to_numeric(out[col].astype(str).str.replace(",", "").str.strip(), errors="coerce")
    out = out.rename(columns={"Report_Date_as_YYYY-MM-DD": "date"}).sort_values(["market", "date"])
    out.to_csv(DEST / "CFTC_SP500.csv", index=False)
    print(f"wrote data/market/CFTC_SP500.csv ({len(out)} rows, {out['date'].min()} -> {out['date'].max()})")


def finra() -> None:
    raw = fetch("https://www.finra.org/sites/default/files/2021-03/margin-statistics.xlsx")
    frame = pd.read_excel(io.BytesIO(raw), sheet_name=0)
    frame.columns = ["month", "debit_margin", "free_credit_cash", "free_credit_margin"]
    frame["date"] = pd.to_datetime(frame["month"] + "-01").dt.strftime("%Y-%m-%d")
    out = frame[["date", "debit_margin", "free_credit_cash", "free_credit_margin"]]
    out = out[out["date"] >= "1997-01-01"].sort_values("date")
    out.to_csv(DEST / "FINRA_margin.csv", index=False)
    print(f"wrote data/market/FINRA_margin.csv ({len(out)} rows, {out['date'].iloc[0]} -> {out['date'].iloc[-1]})")


def main() -> None:
    print("OFR FSI ...")
    ofr()
    print("Cboe Put/Call ...")
    putcall()
    print("EPU ...")
    epu()
    print("GPR ...")
    gpr()
    print("CFTC TFF ...")
    cftc()
    print("FINRA margin ...")
    finra()


if __name__ == "__main__":
    main()
