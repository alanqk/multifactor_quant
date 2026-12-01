"""Tests for the composite score: coverage gate instead of silent renormalisation.

A name with no value score used to get its momentum/low-vol weights rescaled
back to 100%, so missing data scored *better* than a weak signal.  The gate
makes coverage an explicit input.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mf.factors.combine import combine_factors

DATES = pd.to_datetime(["2024-01-31", "2024-02-29"])
NAMES = ["AAA", "BBB", "CCC"]
W3 = {"momentum": 1 / 3, "value": 1 / 3, "low_vol": 1 / 3}


def panel(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame([values] * len(DATES), index=DATES, columns=NAMES)


def factors() -> dict[str, pd.DataFrame]:
    return {
        "momentum": panel([0.9, 0.5, 0.1]),
        "value": panel([np.nan, 0.6, 0.4]),      # AAA has no fundamentals
        "low_vol": panel([0.3, 0.4, 0.7]),
    }


def test_missing_factor_drops_the_name_by_default() -> None:
    out = combine_factors(factors(), W3)

    assert np.isnan(out.loc[DATES[0], "AAA"])
    assert out.loc[DATES[0], "BBB"] == pytest.approx((0.5 + 0.6 + 0.4) / 3)
    assert out.loc[DATES[0], "CCC"] == pytest.approx((0.1 + 0.4 + 0.7) / 3)


def test_renormalisation_is_explicit_opt_in() -> None:
    out = combine_factors(factors(), W3, min_coverage=0.6)

    # AAA averages the two factors it has, not the full weight
    assert out.loc[DATES[0], "AAA"] == pytest.approx((0.9 + 0.3) / 2)
    # names above the gate keep the full-weight average
    assert out.loc[DATES[0], "BBB"] == pytest.approx((0.5 + 0.6 + 0.4) / 3)


def test_coverage_uses_weight_not_factor_count() -> None:
    weights = {"momentum": 0.8, "value": 0.1, "low_vol": 0.1}
    # AAA is missing 10% of the weight only -> allowed at 0.9
    out = combine_factors(factors(), weights, min_coverage=0.9)
    assert out.loc[DATES[0], "AAA"] == pytest.approx((0.9 * 0.8 + 0.3 * 0.1) / 0.9)


def test_wide_coverage_gate_still_needs_some_data() -> None:
    f = factors()
    f["value"] = panel([np.nan, np.nan, np.nan])
    f["low_vol"] = panel([np.nan, np.nan, np.nan])
    out = combine_factors(f, W3, min_coverage=0.5)

    # only momentum survives -> 33% coverage for everybody, all below a 50% gate
    assert out.loc[DATES[0]].isna().all()

    # a 30% gate lets the momentum-only names through, rescaled to full weight
    relaxed = combine_factors(f, W3, min_coverage=0.3)
    assert relaxed.loc[DATES[0], "AAA"] == pytest.approx(0.9)
    assert relaxed.loc[DATES[0], "BBB"] == pytest.approx(0.5)


def test_weights_are_normalised_over_the_configured_keys() -> None:
    f = factors()
    weights = {"momentum": 2.0, "value": 1.0, "low_vol": 1.0}
    # a factor with no weight entry must not be silently averaged in
    f["quality"] = panel([1.0, 1.0, 1.0])
    out = combine_factors(f, weights)

    assert out.loc[DATES[0], "BBB"] == pytest.approx((0.5 * 2 + 0.6 + 0.4) / 4)


def test_invalid_coverage_raises() -> None:
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="min_coverage"):
            combine_factors(factors(), W3, min_coverage=bad)


def test_empty_factor_dict_raises() -> None:
    with pytest.raises(ValueError, match="No factors"):
        combine_factors({})
