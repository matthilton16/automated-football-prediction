from __future__ import annotations

import math

import pytest

from football_prediction.features.transforms import (
    difference_feature_row,
    expected_score,
    home_minus_away,
    match_result_score,
    momentum_slope_and_projection,
    rolling_mean,
    update_elo,
)


def test_home_minus_away() -> None:
    assert home_minus_away(1.8, 1.1) == pytest.approx(0.7)


def test_elo_increases_after_upset_win() -> None:
    underdog: float = 1400.0
    favourite: float = 1600.0
    expected: float = expected_score(underdog, favourite)
    updated: float = update_elo(underdog, actual_score=1.0, expected_score=expected, k_factor=50.0)
    assert updated > underdog
    assert expected < 0.5


def test_match_result_score() -> None:
    assert match_result_score(2, 1, for_home=True) == 1.0
    assert match_result_score(2, 1, for_home=False) == 0.0
    assert match_result_score(1, 1, for_home=True) == 0.5


def test_momentum_projects_upward_trend() -> None:
    slope: float
    projection: float
    slope, projection = momentum_slope_and_projection(
        values=[1.0, 1.2, 1.4],
        days_from_start=[0.0, 7.0, 14.0],
        days_to_next_match=21.0,
    )
    assert slope > 0.0
    assert projection > 1.4


def test_difference_feature_row() -> None:
    row = difference_feature_row({"xg": 1.6, "rest": 7.0}, {"xg": 1.1, "rest": 3.0})
    assert row["diff_xg"] == pytest.approx(0.5)
    assert row["diff_rest"] == pytest.approx(4.0)


def test_rolling_mean() -> None:
    assert rolling_mean([1.0, 2.0, 3.0]) == pytest.approx(2.0)


def test_momentum_requires_two_points() -> None:
    with pytest.raises(ValueError):
        momentum_slope_and_projection([1.0], [0.0], 7.0)
