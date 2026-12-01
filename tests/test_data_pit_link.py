"""Tests for the data layer: PIT availability and the CUSIP gvkey<->permno link.

Both pieces are easy to get subtly wrong in ways that only show up as a
backtest that "works": a number leaking into the panel before its filing date,
or a CUSIP matching the wrong permno.
"""

from __future__ import annotations

import pandas as pd
import pytest

from mf.data.compustat import asof_panel
from mf.data.link import attach_permno, build_cusip_link, normalize_cusip

DATES = pd.date_range("2020-01-31", "2021-06-30", freq="ME")


def _fundq(rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["gvkey", "cusip", "datadate", "rdq", "niq"])
    df["datadate"] = pd.to_datetime(df["datadate"])
    df["rdq"] = pd.to_datetime(df["rdq"])
    return df


def _crsp_map(rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["PERMNO", "CUSIP8", "first_date", "last_date", "n_days"])
    df["first_date"] = pd.to_datetime(df["first_date"])
    df["last_date"] = pd.to_datetime(df["last_date"])
    return df


# --------------------------------------------------------------------- PIT ---

def test_pit_uses_filing_date_not_report_period() -> None:
    f = _fundq([("000001", "AAA11111", "2020-03-31", "2020-04-20", 1.0)])
    panel = asof_panel(f, DATES, ["niq"], keys=pd.Index(["000001"]))
    niq = panel["niq"]["000001"]

    assert pd.isna(niq.loc["2020-03-31"])        # period end: not public yet
    assert niq.loc["2020-04-30"] == 1.0          # first month end after rdq
    assert niq.loc["2021-06-30"] == 1.0          # forward filled


def test_pit_falls_back_when_rdq_missing() -> None:
    f = _fundq([("000001", "AAA11111", "2020-03-31", None, 2.0)])
    panel = asof_panel(f, DATES, ["niq"], keys=pd.Index(["000001"]),
                       fallback_lag_days=180)
    niq = panel["niq"]["000001"]

    assert pd.isna(niq.loc["2020-08-31"])        # 2020-03-31 + 180d = 2020-09-27
    assert niq.loc["2020-09-30"] == 2.0


def test_pit_rejects_rdq_before_period_end() -> None:
    f = _fundq([("000001", "AAA11111", "2020-03-31", "2020-03-01", 3.0)])
    panel = asof_panel(f, DATES, ["niq"], keys=pd.Index(["000001"]),
                       fallback_lag_days=180)

    assert pd.isna(panel["niq"]["000001"].loc["2020-04-30"])
    assert panel["niq"]["000001"].loc["2020-09-30"] == 3.0


def test_pit_shifts_by_company() -> None:
    f = _fundq([
        ("000001", "AAA11111", "2020-03-31", "2020-04-10", 1.0),
        ("000002", "BBB22222", "2020-03-31", "2020-06-10", 9.0),
    ])
    panel = asof_panel(f, DATES, ["niq"], keys=pd.Index(["000001", "000002"]))
    niq = panel["niq"]

    assert niq.loc["2020-04-30", "000001"] == 1.0
    assert pd.isna(niq.loc["2020-04-30", "000002"])
    assert niq.loc["2020-06-30", "000002"] == 9.0


# -------------------------------------------------------------------- link ---

def test_normalize_cusip_strips_check_digit_and_noise() -> None:
    s = pd.Series([" 037833100 ", "30231g10", "594918-10"])
    assert list(normalize_cusip(s)) == ["03783310", "30231G10", "59491810"]


def test_link_scores_overlap_and_extends_over_restated_cusip() -> None:
    # permno 10002 carries an old CUSIP (1990-2014) and the current one (2015),
    # while 10001 held the same current CUSIP back in 2000 -> a reuse, not us.
    cmap = _crsp_map([
        (10001, "AAA11111", "2000-01-03", "2000-12-29", 250),
        (10002, "OLD22222", "1990-01-02", "2014-12-31", 6000),
        (10002, "AAA11111", "2015-01-02", "2015-12-31", 250),
    ])
    f = _fundq([
        ("000001", "AAA11111", "2015-03-31", "2015-05-01", 1.0),
        ("000001", "AAA11111", "2015-06-30", "2015-08-01", 2.0),
        ("000001", "AAA11111", "2015-09-30", "2015-11-01", 3.0),
    ])

    res = build_cusip_link(f, crsp_map=cmap, min_overlap_days=30)
    assert len(res.pairs) == 1
    row = res.pairs.iloc[0]
    assert row["permno"] == 10002                    # overlap only with the 2015 segment
    assert row["confidence"] == "high"
    assert row["valid_from"] == pd.Timestamp("1990-01-02")   # extended back over the old CUSIP
    assert row["valid_to"] == pd.Timestamp("2015-12-31")
    assert row["n_crsp_segments"] == 2
    assert res.diagnostics["links_extended"] == 1
    assert len(res.unmatched_gvkey) == 0


def test_link_gives_each_segment_to_one_gvkey() -> None:
    cmap = _crsp_map([(10003, "BBB33333", "2000-01-03", "2002-12-31", 700)])
    f = _fundq([
        ("000001", "BBB33333", "2000-06-30", "2000-08-01", 1.0),   # best overlap
        ("000001", "BBB33333", "2001-06-30", "2001-08-01", 2.0),
        ("000002", "BBB33333", "2002-09-30", "2002-11-01", 3.0),   # CUSIP reuse
        ("000002", "BBB33333", "2002-12-31", "2003-02-01", 4.0),
    ])

    res = build_cusip_link(f, crsp_map=cmap, min_overlap_days=5)
    assert list(res.pairs["gvkey"]) == ["000001"]
    assert res.diagnostics["segment_conflicts"] == 1
    assert list(res.unmatched_gvkey) == ["000002"]


def test_link_drops_pairs_below_min_overlap() -> None:
    cmap = _crsp_map([(10004, "CCC44444", "1990-01-02", "1990-06-29", 120)])
    f = _fundq([("000001", "CCC44444", "2005-03-31", "2005-05-01", 1.0)])

    res = build_cusip_link(f, crsp_map=cmap, min_overlap_days=30)
    assert res.pairs.empty
    assert list(res.unmatched_gvkey) == ["000001"]
    assert res.diagnostics["gvkey_matched"] == 0


def test_issuer_prefix_recovers_a_restated_cusip() -> None:
    # Compustat keeps only the current CUSIP: issuer prefix DDD444 unchanged,
    # 8-digit code differs.  One permno carries the issuer -> unambiguous.
    cmap = _crsp_map([(10010, "DDD44410", "2000-01-03", "2024-12-31", 6000)])
    f = _fundq([
        ("000001", "DDD44420", "2020-03-31", "2020-05-01", 1.0),
        ("000001", "DDD44420", "2020-06-30", "2020-08-01", 2.0),
    ])

    res = build_cusip_link(f, crsp_map=cmap, min_overlap_days=30)
    assert len(res.pairs) == 1
    row = res.pairs.iloc[0]
    assert row["permno"] == 10010
    assert row["match"] == "cusip6"
    assert row["confidence"] == "medium"          # weaker evidence than an exact match
    assert row["valid_from"] == pd.Timestamp("2000-01-03")
    assert res.diagnostics["issuer_links"] == 1
    assert len(res.unmatched_gvkey) == 0


def test_issuer_fallback_skips_share_classes() -> None:
    # two share classes share the issuer prefix: the fundamentals are issuer
    # level, so picking one class would be a guess -> leave it unmatched
    cmap = _crsp_map([
        (10011, "EEE55510", "2005-01-03", "2024-12-31", 5000),
        (10012, "EEE55520", "2005-01-03", "2024-12-31", 5000),
    ])
    f = _fundq([("000009", "EEE55530", "2020-03-31", "2020-05-01", 1.0)])

    res = build_cusip_link(f, crsp_map=cmap, min_overlap_days=30)
    assert res.pairs.empty
    assert res.diagnostics["issuer_links"] == 0
    assert list(res.unmatched_gvkey) == ["000009"]


def test_issuer_fallback_can_be_disabled() -> None:
    cmap = _crsp_map([(10013, "FFF66610", "2000-01-03", "2024-12-31", 6000)])
    f = _fundq([("000001", "FFF66620", "2020-03-31", "2020-05-01", 1.0)])

    res = build_cusip_link(f, crsp_map=cmap, min_overlap_days=30,
                           issuer_fallback=False)
    assert res.pairs.empty
    assert list(res.unmatched_gvkey) == ["000001"]


def test_issuer_match_never_steals_an_already_linked_permno() -> None:
    # 000002's exact CUSIP matches permno 10014; 000001 shares the issuer prefix
    # but can only be matched to an unclaimed permno
    cmap = _crsp_map([
        (10014, "GGG77710", "2000-01-03", "2024-12-31", 6000),
        (10015, "GGG77790", "2000-01-03", "2024-12-31", 6000),
    ])
    f = _fundq([
        ("000002", "GGG77790", "2020-03-31", "2020-05-01", 1.0),
        ("000002", "GGG77790", "2020-06-30", "2020-08-01", 1.5),
        ("000001", "GGG77720", "2020-03-31", "2020-05-01", 2.0),
        ("000001", "GGG77720", "2020-06-30", "2020-08-01", 2.5),
    ])

    res = build_cusip_link(f, crsp_map=cmap, min_overlap_days=30)
    # two permnos on the prefix -> ambiguous, no issuer link at all
    assert list(res.pairs["gvkey"]) == ["000002"]
    assert list(res.unmatched_gvkey) == ["000001"]


def test_attach_permno_is_a_left_join() -> None:
    pairs = pd.DataFrame({"gvkey": ["000001"], "permno": [10001]})
    f = _fundq([
        ("000001", "AAA11111", "2020-03-31", "2020-05-01", 1.0),
        ("000002", "BBB22222", "2020-03-31", "2020-05-01", 2.0),
    ])

    out = attach_permno(f, pairs)
    assert len(out) == 2
    assert out["permno"].tolist()[0] == 10001
    assert pd.isna(out["permno"].iloc[1])
