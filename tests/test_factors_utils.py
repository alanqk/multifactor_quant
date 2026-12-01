"""Tests for cross-sectional ranking: what ``pct=True`` actually computes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mf.factors.utils import cs_rank


def test_cs_rank_is_average_rank_divided_by_valid_count():
    # 4 distinct values → ranks 1..4 → percentile rank / 4
    df = pd.DataFrame({"A": [4.0], "B": [1.0], "C": [3.0], "D": [2.0]})
    expected = pd.DataFrame({"A": [1.0], "B": [0.25], "C": [0.75], "D": [0.5]})
    pd.testing.assert_frame_equal(cs_rank(df), expected)


def test_ties_share_the_average_rank():
    # all equal → ranks (1+2+3+4)/4 = 2.5 → 2.5/4 = 0.625
    df = pd.DataFrame({"A": [2.0], "B": [2.0], "C": [2.0], "D": [2.0]})
    assert cs_rank(df).iloc[0].tolist() == [0.625] * 4


def test_nan_is_excluded_from_both_numerator_and_denominator():
    df = pd.DataFrame({"A": [3.0], "B": [np.nan], "C": [1.0], "D": [2.0]})
    got = cs_rank(df).iloc[0]
    assert got["A"] == pytest.approx(1.0)  # 3/3
    assert got["D"] == pytest.approx(2 / 3)  # 2/2
    assert got["C"] == pytest.approx(1 / 3)  # 1/1
    assert np.isnan(got["B"])


def test_all_nan_row_stays_nan():
    df = pd.DataFrame({"A": [np.nan, 1.0], "B": [np.nan, 2.0]})
    out = cs_rank(df)
    assert out.iloc[0].isna().all()
    assert out.iloc[1].to_dict() == {"A": 0.5, "B": 1.0}


def test_ascending_false_flips_the_scores():
    df = pd.DataFrame({"A": [4.0], "B": [1.0]})
    assert cs_rank(df, ascending=False).iloc[0].to_dict() == {"A": 0.5, "B": 1.0}


def test_ranking_is_per_row_never_across_rows():
    df = pd.DataFrame(
        {"A": [1.0, 100.0], "B": [2.0, 200.0]}, index=["d1", "d2"]
    )
    out = cs_rank(df)
    assert out.loc["d1"].to_dict() == {"A": 0.5, "B": 1.0}
    assert out.loc["d2"].to_dict() == {"A": 0.5, "B": 1.0}


def test_matches_manual_rank_formula_on_random_panel():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(50, 7)), columns=list("ABCDEFG"))
    manual = df.apply(lambda row: row.rank(pct=True, method="average"), axis=1)
    pd.testing.assert_frame_equal(cs_rank(df), manual)

    out = cs_rank(df)
    assert out.min().min() > 0.0  # 1/N, never exactly 0
    assert out.max().max() == pytest.approx(1.0)
