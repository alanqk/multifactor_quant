#!/usr/bin/env python3
"""Refresh the free daily market series that sit outside the CRSP panel.

Two sources are reachable from this environment without a paid subscription:

- Cboe index histories (VIX3M, VIX9D, VVIX, SKEW):
  https://cdn.cboe.com/api/global/us_indices/daily_prices/<NAME>_History.csv
- U.S. Treasury daily par yield curve (3 Mo, 2 Yr, 10 Yr), one CSV per year:
  https://home.treasury.gov/resource-center/data-chart-center/interest-rates/
  daily-treasury-rates.csv/<year>/all?type=daily_treasury_yield_curve

FRED's ``fredgraph.csv`` endpoint was also tried: from this network the host
answers HTTP 403 (or drops the connection through the proxy), and
``api.stlouisfed.org`` requires a registered API key.  The FRED-only series
(HY OAS, NFCI, macro releases, ...) are therefore not downloaded here; the
high-yield-vs-Treasury price proxy is built from HYG/IEF, which are already in
``data/processed/crsp/daily_slim.parquet``.

Run this only to extend/refresh the CSV files in ``data/market/``; backtests
stay offline.
"""

from __future__ import annotations

import csv
import io
import time
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "market"
START = "2014-01-01"

CBOE = {
    "VIX3M": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
    "VIX9D": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX9D_History.csv",
    "VVIX": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VVIX_History.csv",
    "SKEW": "https://cdn.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv",
}
TREASURY = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)
TREASURY_YEARS = range(2014, datetime.today().year + 1)
TREASURY_COLS = {"3 Mo": "y3m", "2 Yr": "y2y", "10 Yr": "y10y"}


def _fetch(url: str, attempts: int = 3, timeout: int = 60) -> str:
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(req, timeout=timeout) as response:
                return response.read().decode("utf-8")
        except Exception as exc:  # noqa: BLE001 - retry any transport error
            last = exc
            print(f"  attempt {attempt}/{attempts} failed: {exc}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"download failed: {url}") from last


def _cboe() -> None:
    for name, url in CBOE.items():
        text = _fetch(url)
        headers = [h.strip() for h in text.splitlines()[0].split(",")]
        close_col = "CLOSE" if "CLOSE" in headers else headers[-1]
        rows = []
        for row in csv.DictReader(io.StringIO(text)):
            day = datetime.strptime(row["DATE"].strip(), "%m/%d/%Y").date()
            if day.isoformat() < START:
                continue
            rows.append((day.isoformat(), f"{float(row[close_col]):.4f}"))
        if not rows:
            raise SystemExit(f"Cboe {name}: no rows on or after {START}")
        rows.sort()
        path = DEST / f"{name}.csv"
        path.write_text("date,close\n" + "\n".join(f"{d},{c}" for d, c in rows) + "\n",
                        encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows, {rows[0][0]} -> {rows[-1][0]})")


def _treasury() -> None:
    by_date: dict[str, dict[str, float]] = {}
    for year in TREASURY_YEARS:
        text = _fetch(TREASURY.format(year=year))
        reader = csv.DictReader(io.StringIO(text))
        for row in reader:
            day = datetime.strptime(row["Date"].strip(), "%m/%d/%Y").date()
            if day.isoformat() < START:
                continue
            rec = by_date.setdefault(day.isoformat(), {})
            for src, dst in TREASURY_COLS.items():
                val = (row.get(src) or "").strip()
                if val:
                    rec[dst] = float(val)
        print(f"  treasury {year}: {len(by_date)} dates so far")
    rows = sorted(by_date.items())
    path = DEST / "UST_yields.csv"
    lines = ["date,y3m,y2y,y10y"]
    for day, rec in rows:
        lines.append(",".join([day] + [f"{rec[k]:.2f}" if k in rec else "" for k in ("y3m", "y2y", "y10y")]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows, {rows[0][0]} -> {rows[-1][0]})")


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    print("Cboe index histories ...")
    _cboe()
    print("U.S. Treasury yield curve ...")
    _treasury()


if __name__ == "__main__":
    main()
