"""Tests for SIC -> industry classification (division + Fama-French 48)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mf.data.industry import map_sic, sic_to_division, sic_to_ff48


def test_division_maps_four_digit_sic_to_ten_divisions():
    assert sic_to_division(pd.Series([3711])).iloc[0] == "manufacturing_heavy"
    assert sic_to_division(pd.Series([7372])).iloc[0] == "services"
    assert sic_to_division(pd.Series([2834])).iloc[0] == "manufacturing_light"
    assert sic_to_division(pd.Series([6000])).iloc[0] == "finance"
    assert sic_to_division(pd.Series([1300])).iloc[0] == "mining"


def test_ff48_splits_granular_industries():
    # semiconductors (3674) and software (7372) are distinct in FF48,
    # unlike the 10 divisions which lump every 7000-8999 name into "services".
    assert sic_to_ff48(pd.Series([7372])).iloc[0] == "business_services"
    assert sic_to_ff48(pd.Series([7373])).iloc[0] == "computers"
    assert sic_to_ff48(pd.Series([2834])).iloc[0] == "pharma"
    assert sic_to_ff48(pd.Series([3711])).iloc[0] == "autos_trucks"
    assert sic_to_ff48(pd.Series([2080])).iloc[0] == "beer_liquor"
    assert sic_to_ff48(pd.Series([6000])).iloc[0] == "banking"


def test_ff48_unclassified_sic_falls_into_other():
    # 4950-4999 sits outside utilities (4900-4942) and communication (4800-4899).
    assert sic_to_ff48(pd.Series([4990])).iloc[0] == "other"


def test_missing_sic_stays_nan():
    out = sic_to_ff48(pd.Series([np.nan, 3711.0]))
    assert pd.isna(out.iloc[0])
    assert out.iloc[1] == "autos_trucks"


def test_mappers_accept_wide_dataframe_and_keep_shape():
    sic = pd.DataFrame({
        "A": [3711.0, 7372.0],
        "B": [2834.0, np.nan],
    })
    div = sic_to_division(sic)
    ff = sic_to_ff48(sic)
    assert div.shape == sic.shape and ff.shape == sic.shape
    assert div.loc[0, "A"] == "manufacturing_heavy"
    assert ff.loc[1, "A"] == "business_services"
    assert pd.isna(ff.loc[1, "B"])


def test_map_sic_dispatch_and_rejects_gics():
    s = pd.Series([3711])
    assert map_sic(s, "division").iloc[0] == "manufacturing_heavy"
    assert map_sic(s, "ff48").iloc[0] == "autos_trucks"
    try:
        map_sic(s, "gics")
    except ValueError as exc:
        assert "gics" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("gics must not be a SIC scheme")
