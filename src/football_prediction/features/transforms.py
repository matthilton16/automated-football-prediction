"""Thesis feature transforms: home-minus-away, Elo, and momentum."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def home_minus_away(home_value: float, away_value: float) -> float:
    """Represent a match as the difference the thesis found most predictive."""
    return home_value - away_value


def update_elo(
    rating: float,
    actual_score: float,
    expected_score: float,
    k_factor: float,
) -> float:
    """Elo update used by the thesis: R' = R + K * (S - E).

    `actual_score` is 1 / 0.5 / 0 for a match result, or a normalised
    statistic when rating teams on xG / VAEP-style metrics.
    `expected_score` is the logistic expectation against the opponent.
    """
    return rating + k_factor * (actual_score - expected_score)


def expected_score(rating: float, opponent_rating: float) -> float:
    exponent: float = (opponent_rating - rating) / 400.0
    return 1.0 / (1.0 + 10.0 ** exponent)


def match_result_score(home_goals: int, away_goals: int, for_home: bool) -> float:
    if home_goals > away_goals:
        return 1.0 if for_home else 0.0
    if home_goals < away_goals:
        return 0.0 if for_home else 1.0
    return 0.5


def momentum_slope_and_projection(
    values: Sequence[float],
    days_from_start: Sequence[float],
    days_to_next_match: float,
) -> Tuple[float, float]:
    """Fit statistic ~ days and return (slope, projected next value).

    The thesis plots a lookback window of a metric (e.g. xG) against days
    since the first match in that window, fits a line, and uses both the
    slope (trend) and the line's prediction at the upcoming kickoff.
    """
    if len(values) != len(days_from_start):
        raise ValueError("values and days_from_start must be the same length")
    if len(values) < 2:
        raise ValueError("momentum features need at least two lookback matches")

    x: np.ndarray = np.asarray(days_from_start, dtype=float)
    y: np.ndarray = np.asarray(values, dtype=float)
    try:
        slope, intercept = np.polyfit(x, y, deg=1)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Could not fit momentum line") from exc
    projection: float = float(slope * days_to_next_match + intercept)
    return float(slope), projection


def rolling_mean(values: Iterable[float]) -> float:
    series: List[float] = list(values)
    if not series:
        raise ValueError("rolling mean requires at least one value")
    return float(np.mean(np.asarray(series, dtype=float)))


def difference_feature_row(
    home_features: Dict[str, float],
    away_features: Dict[str, float],
) -> Dict[str, float]:
    if home_features.keys() != away_features.keys():
        raise ValueError("home and away feature keys must match")
    return {
        f"diff_{name}": home_minus_away(home_features[name], away_features[name])
        for name in home_features
    }
