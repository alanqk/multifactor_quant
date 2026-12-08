"""End-to-end smoke test of the A-share chain on the synthetic fixture."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_ashare  # noqa: E402
from ashare_fixture import make_dataset  # noqa: E402


def test_pipeline_end_to_end(tmp_path):
    root = make_dataset(tmp_path / "data", n_codes=90)
    out = tmp_path / "reports"
    code = run_ashare.main([
        "--root", str(root), "--out", str(out),
        "--signal-start", "2016-01-29", "--start", "2016-02-01",
    ])
    assert code == 0

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["full"]["vol"] > 0
    assert summary["risk"]["cagr"] == summary["full"]["cagr"] or \
        summary["risk"]["vol"] <= summary["full"]["vol"] + 1e-9

    daily = pd.read_csv(out / "daily_full.csv", encoding="utf-8-sig")
    assert (daily["nav"].iloc[-1] - 1.0).__abs__() > 1e-6
    assert daily["cash"].min() >= -1e-9
    assert daily["stock_weight"].max() <= 1.0 + 1e-6
    assert (daily["cash"] + daily["stock_weight"] * 0 >= 0).all()

    holdings = pd.read_csv(out / "holdings.csv", encoding="utf-8-sig")
    per_month = holdings.groupby("signal_date")["code"].count()
    assert per_month.max() == 20 and per_month.min() == 20

    monthly = pd.read_csv(out / "monthly.csv", encoding="utf-8-sig")
    assert {"s0", "momentum_cut", "sync_cut", "candidates"} <= set(monthly.columns)
    assert monthly.loc[monthly["formal"], "candidates"].min() >= 20

    weights = pd.read_csv(out / "weights.csv", encoding="utf-8-sig")
    executed = monthly[monthly["exec_date"].notna()]
    assert len(weights) == len(executed)


def test_risk_account_delevers_when_volatility_is_high(tmp_path):
    root = make_dataset(tmp_path / "data", n_codes=90, vol=0.05)
    out = tmp_path / "reports"
    code = run_ashare.main([
        "--root", str(root), "--out", str(out),
        "--signal-start", "2016-01-29", "--start", "2016-02-01",
    ])
    assert code == 0
    exposure = pd.read_csv(out / "exposure.csv", encoding="utf-8-sig")
    assert exposure["q_next"].min() < 1.0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["risk"]["vol"] < summary["full"]["vol"]
    assert summary["mean_exposure"] < 1.0
