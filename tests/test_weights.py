"""Tests for score -> weights: the sector cap must be a selection rule.

Rescaling finished weights keeps the sector *roughly* under the cap, forces the
members below ``1/n`` and dilutes everybody else, so the book stops being equal
weight.  Capping the number of names per sector during selection keeps 1/n.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mf.portfolio.weights import scores_to_weights


def universe(sizes: dict[str, int]) -> tuple[pd.Series, pd.Series]:
    """Descending scores so the first sector always has the best names."""
    labels, sectors, values = [], [], []
    level = 1.0
    for name, count in sizes.items():
        for i in range(count):
            labels.append(f"{name[:2].upper()}{i}")
            sectors.append(name)
            values.append(level - 0.001 * i)
        level -= 0.1
    score = pd.Series(values, index=labels)
    return score, pd.Series(sectors, index=labels)


def tradable_all(score: pd.Series) -> pd.Series:
    return pd.Series(True, index=score.index)


def test_equal_weight_is_exactly_one_over_n() -> None:
    score, sector = universe({"tech": 10, "energy": 10, "utility": 10, "health": 10})
    w = scores_to_weights(score, tradable_all(score), n_names=10,
                          sector=sector, max_sector_weight=0.35)

    assert len(w) == 10
    assert np.allclose(w.to_numpy(), 1 / 10)
    assert w.sum() == pytest.approx(1.0)


def test_sector_cap_limits_names_at_selection_time() -> None:
    score, sector = universe({"tech": 12, "energy": 8, "utility": 8, "health": 8})
    w = scores_to_weights(score, tradable_all(score), n_names=10,
                          sector=sector, max_sector_weight=0.35)

    # 0.35 * 10 = 3.5 -> 3 slots for the top-ranked sector, despite its scores
    assert sum(k.startswith("TE") for k in w.index) == 3
    assert len(w) == 10
    assert np.allclose(w.to_numpy(), 0.1)          # nobody got squashed
    assert w.groupby(sector.reindex(w.index)).sum().max() <= 0.35 + 1e-12


def test_book_stays_short_instead_of_breaking_the_cap() -> None:
    # two sectors only: floor(0.35 * 10) = 3 slots each, so 6 names is the
    # largest book that still respects the sector limit
    score, sector = universe({"tech": 10, "energy": 10})
    w = scores_to_weights(score, tradable_all(score), n_names=10,
                          sector=sector, max_sector_weight=0.35)

    assert len(w) == 6
    assert np.allclose(w.to_numpy(), 1 / 6)


def test_freed_slots_go_to_the_next_candidates() -> None:
    # tech runs out at 4 names, so the remaining slots go to lower-ranked
    # sectors instead of being wasted
    score, sector = universe({"tech": 4, "energy": 30, "utility": 30})
    w = scores_to_weights(score, tradable_all(score), n_names=12,
                          sector=sector, max_sector_weight=0.35)

    assert len(w) == 12
    assert sum(k.startswith("TE") for k in w.index) == 4      # all of them
    assert np.allclose(w.to_numpy(), 1 / 12)


def test_unknown_sector_is_one_bucket() -> None:
    score, sector = universe({"tech": 6, "energy": 6, "utility": 6})
    sector.iloc[:3] = np.nan                                  # TE0..TE2 unnamed
    w = scores_to_weights(score, tradable_all(score), n_names=6,
                          sector=sector, max_sector_weight=0.5)

    # floor(0.5*6)=3 slots each: the unnamed names fill 3, tech 3, the book is
    # closed before energy/utility get a look in
    assert len(w) == 6
    assert set(w.index) == {"TE0", "TE1", "TE2", "TE3", "TE4", "TE5"}


def test_no_sector_metadata_falls_back_to_plain_top_n() -> None:
    score, _ = universe({"tech": 10})
    w = scores_to_weights(score, tradable_all(score), n_names=5)

    assert list(w.index) == ["TE0", "TE1", "TE2", "TE3", "TE4"]
    assert np.allclose(w.to_numpy(), 0.2)


def test_untradable_names_are_excluded_before_selection() -> None:
    score, _ = universe({"tech": 3, "energy": 3})
    tradable = tradable_all(score)
    tradable.loc[["TE0", "TE1", "TE2"]] = False

    w = scores_to_weights(score, tradable, n_names=3)

    assert set(w.index) == {"EN0", "EN1", "EN2"}
    assert np.allclose(w.to_numpy(), 1 / 3)


def test_score_weighting_still_applies_caps() -> None:
    score, sector = universe({"tech": 12, "energy": 8, "utility": 8, "health": 8})
    w = scores_to_weights(score, tradable_all(score), n_names=10,
                          weighting="score", sector=sector,
                          max_sector_weight=0.35, max_name_weight=0.15)

    assert w.sum() == pytest.approx(1.0)
    assert w.max() <= 0.15 + 1e-9
    assert w.groupby(sector.reindex(w.index)).sum().max() <= 0.35 + 1e-9


def test_empty_after_filters_returns_empty_series() -> None:
    score = pd.Series([0.5, 0.4], index=["A", "B"])
    w = scores_to_weights(score, pd.Series(False, index=score.index))

    assert w.empty
