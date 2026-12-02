"""CCM (``ccmxpf_linktable``) reader: open-ended links, type filters, intervals."""

from __future__ import annotations

import pandas as pd
import pytest

from mf.data.link import attach_permno, build_ccm_link, load_ccm_link

CCM_HEADER = "gvkey,conm,LINKPRIM,LIID,LINKTYPE,LPERMNO,LPERMCO,LINKDT,LINKENDDT\n"


def _write_ccm(tmp_path, rows: list[str]):
    path = tmp_path / "ccm.csv"
    path.write_text(CCM_HEADER + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_linkenddt_e_is_open_ended(tmp_path):
    p = _write_ccm(tmp_path, ["001000,APPLE INC,P,01,LC,14593,1,1980-12-12,E"])
    pairs = load_ccm_link(p)

    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert row["permno"] == 14593
    assert row["valid_from"] == pd.Timestamp("1980-12-12")
    # open-ended: any far-future sentinel inside datetime64[ns] is fine, the exact
    # value is an implementation detail (9999-12-31 would overflow)
    assert row["valid_to"] > pd.Timestamp("2100-01-01")
    assert row["confidence"] == "high"
    assert row["match"] == "ccm"


def test_rows_without_permno_and_secondary_types_are_dropped(tmp_path):
    p = _write_ccm(tmp_path, [
        "001000,A,P,00X,NU,,,1961-01-01,1970-09-29",       # no permno (NU)
        "001000,A,C,01,LS,10002,2,1971-01-01,1980-01-01",  # LS: not a usable link
        "001000,A,P,01,LU,10001,1,1970-11-13,E",           # keep: LU is fine
    ])
    pairs = load_ccm_link(p)

    assert pairs["permno"].tolist() == [10001]
    assert pairs["confidence"].tolist() == ["medium"]      # LU, not LC
    assert pairs["valid_to"].iloc[0] > pd.Timestamp("2100-01-01")


def test_lc_p_wins_when_the_same_interval_appears_twice(tmp_path):
    p = _write_ccm(tmp_path, [
        "001000,A,C,01,LU,10001,1,2000-01-01,E",
        "001000,A,P,01,LC,10001,1,2000-01-01,E",
    ])
    pairs = load_ccm_link(p)

    assert len(pairs) == 1
    assert pairs["confidence"].iloc[0] == "high"


def test_build_ccm_link_reports_coverage(tmp_path):
    p = _write_ccm(tmp_path, ["001000,A,P,01,LC,10001,1,1990-01-01,E"])
    f = pd.DataFrame({"gvkey": ["001000", "002000"], "datadate": pd.to_datetime(
        ["1995-12-31", "1995-12-31"])})

    res = build_ccm_link(f, path=p)
    assert res.diagnostics["source"] == "ccm"
    assert res.diagnostics["gvkey_total"] == 2
    assert res.diagnostics["gvkey_matched"] == 1
    assert list(res.unmatched_gvkey) == ["002000"]


def test_attach_permno_respects_link_intervals(tmp_path):
    # one gvkey, two permnos over time (merger / re-incorporation)
    p = _write_ccm(tmp_path, [
        "001000,OLD,P,01,LC,10001,1,1990-01-01,2000-12-31",
        "001000,NEW,P,02,LC,10002,2,2001-01-01,E",
    ])
    pairs = load_ccm_link(p)
    f = pd.DataFrame({"gvkey": ["001000", "001000", "001000"],
                      "datadate": pd.to_datetime(["1995-12-31", "2010-12-31", "1989-06-30"])})

    out = attach_permno(f, pairs)
    assert out["permno"].tolist() == [10001, 10002, 10001]   # last one: nearest link


def test_attach_permno_without_windows_keeps_the_old_join():
    pairs = pd.DataFrame({"gvkey": ["000001"], "permno": [10001]})
    f = pd.DataFrame({"gvkey": ["000001", "000002"], "datadate": pd.to_datetime(
        ["2020-03-31", "2020-03-31"])})

    out = attach_permno(f, pairs)
    assert out["permno"].tolist()[0] == 10001
    assert pd.isna(out["permno"].iloc[1])


def test_load_ccm_link_rejects_a_foreign_csv(tmp_path):
    path = tmp_path / "not_ccm.csv"
    path.write_text("gvkey,permno\n001000,10001\n", encoding="utf-8")

    with pytest.raises(ValueError, match="not a CCM link table"):
        load_ccm_link(path)
