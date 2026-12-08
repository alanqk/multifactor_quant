"""Deterministic synthetic A-share inputs for the ``ashare`` tests.

The generator is deliberately small but keeps every column of the contract, so
``ashare.data.load`` and the whole signal chain can run without vendor data.
It is *not* a market simulator: prices are a random walk, only the bookkeeping
and the point-in-time plumbing are exercised.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BOARD_BY_PREFIX = {"00": "main", "60": "main", "30": "gem", "68": "star"}


def _codes(n: int) -> list[str]:
    out = []
    for i in range(n):
        if i % 17 == 0:
            out.append(f"30{i:04d}")
        elif i % 23 == 0:
            out.append(f"68{i:04d}")
        else:
            out.append(f"00{i:04d}")
    return out


def make_dataset(root: str | Path, n_codes: int = 60, start: str = "2014-01-02",
                 end: str = "2019-12-31", seed: int = 7,
                 vol: float = 0.022) -> Path:
    """Write the seven parquet-free CSV inputs and return the directory."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    calendar = pd.bdate_range(start, end)
    codes = _codes(n_codes)
    n_days, n = len(calendar), len(codes)

    rets = rng.normal(0.0004, vol, (n_days, n))
    close = 10.0 * np.exp(np.cumsum(rets, axis=0))
    close = np.round(close, 2)
    preclose = np.vstack([close[0], close[:-1]])
    adj = np.ones_like(close)
    volume = rng.integers(10_000, 1_000_000, (n_days, n)).astype(float)
    status = np.zeros((n_days, n), dtype=int)

    long = pd.DataFrame({
        "date": np.repeat(calendar.to_numpy(), n),
        "code": np.tile(np.array(codes), n_days),
        "close": close.ravel(),
        "preclose": preclose.ravel(),
        "adj_factor": adj.ravel(),
        "volume": volume.ravel(),
        "limit_up": np.round(preclose.ravel() * 1.1, 2),
        "limit_down": np.round(preclose.ravel() * 0.9, 2),
        "status": status.ravel(),
    })
    long.to_csv(root / "daily.csv", index=False, encoding="utf-8-sig")

    mv = 1_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, (n_days, n)), axis=0))
    pd.DataFrame({
        "date": np.repeat(calendar.to_numpy(), n),
        "code": np.tile(np.array(codes), n_days),
        "total_mv": mv.ravel(),
    }).to_csv(root / "market_cap.csv", index=False, encoding="utf-8-sig")

    list_dates = ["2010-01-04"] * n
    delist_dates = [""] * n
    for i in range(0, n, 19):
        list_dates[i] = "2016-03-01"
    for i in range(5, n, 29):
        delist_dates[i] = "2018-06-15"
    pd.DataFrame({
        "code": codes,
        "list_date": list_dates,
        "delist_date": delist_dates,
        "board": [BOARD_BY_PREFIX.get(c[:2], "main") for c in codes],
        "is_b_share": 0,
        "is_cdr": 0,
    }).to_csv(root / "securities.csv", index=False, encoding="utf-8-sig")

    change = pd.DataFrame({"old_code": ["000099"], "new_code": ["000098"],
                           "effective_date": ["2017-01-03"]})
    change.to_csv(root / "code_changes.csv", index=False, encoding="utf-8-sig")

    sectors = ["银行", "医药", "电子", "化工", "机械"]
    pd.DataFrame({
        "code": codes,
        "sw_l1": [sectors[i % len(sectors)] for i in range(n)],
        "in_date": ["2010-01-04"] * n,
        "out_date": [""] * n,
    }).to_csv(root / "industry.csv", index=False, encoding="utf-8-sig")

    periods = pd.date_range("2011-03-31", end, freq="QE")
    fin_rows = []
    for j, code in enumerate(codes):
        ni, rev, asset, equity = 50.0, 500.0, 2_000.0, 1_000.0
        for k, p in enumerate(periods):
            grow = 1.0 + 0.01 * ((j + k) % 5) + 0.02
            ni, rev = ni * grow, rev * grow
            asset, equity = asset * 1.01, equity * 1.01
            extra = max(0.0, ni * 0.02)
            announce = p + pd.Timedelta(days=45 if p.month != 12 else 100)
            fin_rows.append({
                "code": code, "report_period": p.date(), "announce_date": announce.date(),
                "version": 1, "ni": ni, "extra_item": extra, "revenue": rev,
                "total_revenue": rev * 1.05, "cost": rev * 0.6,
                "ocf": ni * 0.8, "asset": asset, "equity": equity,
            })
    pd.DataFrame(fin_rows).to_csv(root / "financials.csv", index=False,
                                  encoding="utf-8-sig")

    div_rows = []
    for j, code in enumerate(codes):
        if j % 3:
            continue
        for year in range(2014, 2020):
            ex = pd.Timestamp(f"{year}-06-20")
            if ex > pd.Timestamp(end):
                continue
            div_rows.append({
                "code": code, "ex_date": ex.date(),
                "announce_date": (ex - pd.Timedelta(days=10)).date(),
                "cash_total": 5.0 + j,
            })
    pd.DataFrame(div_rows).to_csv(root / "dividends.csv", index=False,
                                  encoding="utf-8-sig")

    pd.DataFrame({"date": calendar}).to_csv(root / "calendar.csv", index=False,
                                            encoding="utf-8-sig")
    return root
