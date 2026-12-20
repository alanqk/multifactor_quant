#!/usr/bin/env python3
"""Download FRED series used by the risk-guide exploration.

Requires a free FRED API key in the environment variable ``FRED_API_KEY``
(register at https://fred.stlouisfed.org/docs/api/api_key.html).  The key is
never written to disk.  Output: one ``date,value`` CSV per series in
``data/market/fred/``, covering 2014-01-01 .. 2025-12-31 (2015 is warm-up for
the 2016-2025 experiment sample).

Note: FRED observations are the latest revised vintage, not real-time ALFRED
vintages; see the experiment note about publication lags.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "market" / "fred"
START, END = "2014-01-01", "2025-12-31"
API = "https://api.stlouisfed.org/fred/series/observations"

SERIES = {
    # growth
    "T10Y3M": "10y-3m Treasury spread",
    "T10Y2Y": "10y-2y Treasury spread",
    "ICSA": "initial jobless claims, weekly",
    "CCSA": "continuing jobless claims, weekly",
    "PAYEMS": "nonfarm payrolls, monthly",
    "UNRATE": "unemployment rate, monthly",
    "SAHMREALTIME": "Sahm rule indicator, real-time",
    "TEMPHELPS": "temporary help services employment",
    "AWHMAN": "average weekly hours, manufacturing",
    "NEWORDER": "core capital goods orders",
    "HOUST": "housing starts",
    "PERMIT": "building permits",
    "RSAFS": "retail sales",
    "CFNAI": "Chicago Fed national activity index",
    "GDPC1": "real GDP, quarterly",
    "UMCSENT": "University of Michigan consumer sentiment",
    # inflation and rates
    "CPIAUCSL": "CPI, monthly",
    "CPILFESL": "core CPI, monthly",
    "PCEPI": "PCE price index, monthly",
    "PCEPILFE": "core PCE price index, monthly",
    "PPIFIS": "PPI final demand, monthly",
    "T10YIE": "10y breakeven inflation",
    "T5YIFR": "5y5y forward inflation expectation",
    "DCOILWTICO": "WTI crude oil, daily",
    "DFF": "effective fed funds rate, daily",
    "DGS2": "2y Treasury yield, daily",
    "DGS10": "10y Treasury yield, daily",
    "DFII10": "10y real yield (TIPS), daily",
    # credit
    "BAMLH0A0HYM2": "ICE BofA US high yield OAS",
    "BAMLH0A3HYC": "ICE BofA CCC & lower OAS",
    "BAMLC0A0CM": "ICE BofA US corporate (IG) OAS",
    "BAA10Y": "Moody's Baa minus 10y Treasury spread",
    "BAA": "Moody's seasoned Baa corporate yield",
    # liquidity
    "NFCI": "Chicago Fed national financial conditions index, weekly",
    "ANFCI": "Chicago Fed adjusted NFCI, weekly",
    "STLFSI4": "St. Louis Fed financial stress index, weekly",
    "DTWEXBGS": "nominal broad US dollar index, daily",
    "SOFR": "secured overnight financing rate, daily",
    "WALCL": "Fed total assets, weekly",
    "RRPONTSYD": "overnight reverse repo, daily",
    "WRESBAL": "bank reserves, weekly",
    "WTREGEN": "Treasury general account, weekly",
    "M2SL": "M2 money stock, monthly",
    "DRTSCILM": "SLOOS: banks tightening C&I loan standards, quarterly",
    "BUSLOANS": "commercial and industrial loans, monthly",
    "DRCCLACBS": "credit card delinquency rate, quarterly",
    # volatility (full history, for experiments only)
    "VIXCLS": "Cboe VIX close, full history",
}


def pull(series_id: str, key: str, attempts: int = 3) -> list[tuple[str, str]]:
    query = urlencode({
        "series_id": series_id, "api_key": key, "file_type": "json",
        "observation_start": START, "observation_end": END, "sort_order": "asc",
    })
    url = f"{API}?{query}"
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(url, timeout=45) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if "observations" not in payload:
                raise RuntimeError(str(payload)[:200])
            return [(o["date"], o["value"]) for o in payload["observations"]]
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(f"  {series_id}: attempt {attempt}/{attempts} failed: {exc}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"FRED {series_id}: {last}")


def main() -> None:
    key = os.environ.get("FRED_API_KEY", "").strip()
    if not key:
        sys.exit("set FRED_API_KEY in the environment first")
    DEST.mkdir(parents=True, exist_ok=True)
    failures = []
    for series_id, desc in SERIES.items():
        try:
            rows = pull(series_id, key)
        except Exception as exc:  # noqa: BLE001
            failures.append((series_id, str(exc)[:100]))
            print(f"FAIL {series_id}: {exc}")
            continue
        obs = [(d, v) for d, v in rows if v not in (".", "")]
        path = DEST / f"{series_id}.csv"
        path.write_text("date,value\n" + "\n".join(f"{d},{v}" for d, v in obs) + "\n",
                        encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}  n={len(obs)}  {obs[0][0]} -> {obs[-1][0]}  ({desc})")
        time.sleep(0.35)
    if failures:
        print("\nfailed series:")
        for sid, msg in failures:
            print(f"  {sid}: {msg}")


if __name__ == "__main__":
    main()
