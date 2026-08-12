"""Kelly staking and expected-value filters from the thesis betting chapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Selection = Literal["H", "D", "A"]


@dataclass(frozen=True)
class BetDecision:
    selection: Selection
    decimal_odds: float
    model_probability: float
    expected_value: float
    kelly_fraction: float
    stake: float
    should_bet: bool
    reason: str


def implied_probabilities(
    home_odds: float,
    draw_odds: float,
    away_odds: float,
) -> tuple[float, float, float]:
    """De-vig bookmaker odds into a probability triple.

    Inverse odds overstate true probability because of the overround (vig).
    Dividing each inverse by the sum of inverses removes that margin so the
    three probabilities add to 1.0 — the thesis benchmark for log-loss.
    """
    if min(home_odds, draw_odds, away_odds) <= 1.0:
        raise ValueError("Decimal odds must be greater than 1.0")
    inverse_home: float = 1.0 / home_odds
    inverse_draw: float = 1.0 / draw_odds
    inverse_away: float = 1.0 / away_odds
    overround: float = inverse_home + inverse_draw + inverse_away
    return inverse_home / overround, inverse_draw / overround, inverse_away / overround


def expected_value(model_probability: float, decimal_odds: float) -> float:
    """EV = p * odds - 1. Positive means the market underprices this outcome."""
    if not 0.0 <= model_probability <= 1.0:
        raise ValueError("model_probability must be in [0, 1]")
    if decimal_odds <= 1.0:
        raise ValueError("Decimal odds must be greater than 1.0")
    return model_probability * decimal_odds - 1.0


def kelly_fraction(model_probability: float, decimal_odds: float) -> float:
    """Full Kelly: f* = (b*p - q) / b, with b = odds - 1 and q = 1 - p.

    Negative f* means no edge. The thesis then stakes `unit * f*` rather
    than a growing bankroll, which is equivalent to resetting the bank
    after every bet so ROI is comparable across matches.
    """
    if not 0.0 <= model_probability <= 1.0:
        raise ValueError("model_probability must be in [0, 1]")
    if decimal_odds <= 1.0:
        raise ValueError("Decimal odds must be greater than 1.0")
    net_odds: float = decimal_odds - 1.0
    lose_probability: float = 1.0 - model_probability
    fraction: float = (net_odds * model_probability - lose_probability) / net_odds
    return max(fraction, 0.0)


def decide_bet(
    p_home: float,
    p_draw: float,
    p_away: float,
    home_odds: float,
    draw_odds: float,
    away_odds: float,
    ev_threshold: float,
    unit_stake: float,
    kelly_fraction_cap: float,
) -> BetDecision:
    """Take the highest-EV 1X2 selection if it clears the thesis threshold."""
    candidates: list[tuple[Selection, float, float]] = [
        ("H", p_home, home_odds),
        ("D", p_draw, draw_odds),
        ("A", p_away, away_odds),
    ]
    best_selection: Selection
    best_probability: float
    best_odds: float
    best_ev: float
    best_selection, best_probability, best_odds = candidates[0]
    best_ev = expected_value(best_probability, best_odds)
    for selection, probability, odds in candidates[1:]:
        ev: float = expected_value(probability, odds)
        if ev > best_ev:
            best_selection, best_probability, best_odds, best_ev = (
                selection,
                probability,
                odds,
                ev,
            )

    fraction: float = kelly_fraction(best_probability, best_odds)
    capped_fraction: float = min(fraction, kelly_fraction_cap)
    stake: float = unit_stake * capped_fraction
    if best_ev < ev_threshold or capped_fraction <= 0.0:
        return BetDecision(
            selection=best_selection,
            decimal_odds=best_odds,
            model_probability=best_probability,
            expected_value=best_ev,
            kelly_fraction=capped_fraction,
            stake=stake,
            should_bet=False,
            reason="ev_below_threshold" if best_ev < ev_threshold else "no_kelly_edge",
        )
    return BetDecision(
        selection=best_selection,
        decimal_odds=best_odds,
        model_probability=best_probability,
        expected_value=best_ev,
        kelly_fraction=capped_fraction,
        stake=stake,
        should_bet=True,
        reason="value",
    )
