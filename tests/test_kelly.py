from __future__ import annotations

import math

import pytest

from football_prediction.betting.kelly import (
    decide_bet,
    expected_value,
    implied_probabilities,
    kelly_fraction,
)


def test_implied_probabilities_remove_vig() -> None:
    home: float
    draw: float
    away: float
    home, draw, away = implied_probabilities(2.0, 3.5, 4.0)
    assert math.isclose(home + draw + away, 1.0, rel_tol=1e-9)
    assert home > draw > away


def test_expected_value_positive_when_model_beats_odds() -> None:
    ev: float = expected_value(model_probability=0.55, decimal_odds=2.10)
    assert ev > 0.0


def test_kelly_fraction_is_zero_without_edge() -> None:
    fraction: float = kelly_fraction(model_probability=0.40, decimal_odds=2.00)
    assert fraction == 0.0


def test_decide_bet_takes_value_side_above_threshold() -> None:
    decision = decide_bet(
        p_home=0.62,
        p_draw=0.22,
        p_away=0.16,
        home_odds=2.10,
        draw_odds=3.40,
        away_odds=4.20,
        ev_threshold=0.05,
        unit_stake=1.0,
        kelly_fraction_cap=0.05,
    )
    assert decision.should_bet is True
    assert decision.selection == "H"
    assert decision.stake > 0.0


def test_decide_bet_skips_below_ev_threshold() -> None:
    decision = decide_bet(
        p_home=0.48,
        p_draw=0.28,
        p_away=0.24,
        home_odds=2.05,
        draw_odds=3.40,
        away_odds=3.80,
        ev_threshold=0.05,
        unit_stake=1.0,
        kelly_fraction_cap=0.05,
    )
    assert decision.should_bet is False


def test_invalid_odds_raise() -> None:
    with pytest.raises(ValueError):
        implied_probabilities(1.0, 3.0, 4.0)
