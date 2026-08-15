"""Score unplayed fixtures with a trained 1X2 classifier."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from football_prediction.betting.kelly import BetDecision, decide_bet
from football_prediction.config import AppConfig
from football_prediction.features.market import attach_market_features
from football_prediction.features.panel import upcoming_feature_table
from football_prediction.models.classifier import OutcomeClassifier


def score_upcoming(
    config: AppConfig,
    classifier: OutcomeClassifier,
    history_panel: pd.DataFrame,
    upcoming: pd.DataFrame,
) -> pd.DataFrame:
    """Return one row per fixture the model can score.

    Fixtures are dropped when either side lacks recent Big 5 history (typical
    for newly promoted clubs) or when the classifier needs market features
    and no live odds were attached.
    """
    if upcoming.empty:
        return upcoming.copy()
    with_market: pd.DataFrame = upcoming
    if "pinnacle_home" in upcoming.columns:
        with_market = attach_market_features(upcoming)
    try:
        features: pd.DataFrame = upcoming_feature_table(
            history_panel, with_market, classifier.lookback_matches
        )
    except RuntimeError:
        features = pd.DataFrame(columns=["source_id"])

    needs_market: bool = any(name.startswith("market_") for name in classifier.feature_names)
    scored_ids: set[int] = {int(match_id) for match_id in features["source_id"].tolist()}
    rows: List[Dict[str, object]] = []
    for fixture in upcoming.itertuples(index=False):
        fixture_id: int = int(fixture.source_id)
        if fixture_id not in scored_ids:
            rows.append(
                _blank_record(
                    fixture,
                    "insufficient_history",
                )
            )
    for row in features.itertuples(index=False):
        skip_reason: str = _skip_reason(row, classifier.feature_names, needs_market)
        record: Dict[str, object] = _blank_record(row, skip_reason)
        if skip_reason:
            rows.append(record)
            continue
        try:
            feature_row: Dict[str, float] = {
                name: float(getattr(row, name)) for name in classifier.feature_names
            }
            probabilities: Dict[str, float] = classifier.predict_proba(feature_row)
            decision: BetDecision = decide_bet(
                p_home=probabilities["H"],
                p_draw=probabilities["D"],
                p_away=probabilities["A"],
                home_odds=float(row.home_odds),
                draw_odds=float(row.draw_odds),
                away_odds=float(row.away_odds),
                ev_threshold=config.ev_threshold,
                unit_stake=config.unit_stake,
                kelly_fraction_cap=config.kelly_fraction_cap,
            )
        except Exception as exc:
            record["reason"] = f"predict_failed: {exc}"
            rows.append(record)
            continue
        record.update(
            {
                "p_home": probabilities["H"],
                "p_draw": probabilities["D"],
                "p_away": probabilities["A"],
                "selection": decision.selection,
                "decimal_odds": decision.decimal_odds,
                "expected_value": decision.expected_value,
                "stake": decision.stake,
                "should_bet": decision.should_bet,
                "reason": decision.reason,
            }
        )
        rows.append(record)
    if not rows:
        return _empty_predictions()
    return pd.DataFrame(rows).sort_values("kickoff").reset_index(drop=True)


def _blank_record(row: object, reason: str) -> Dict[str, object]:
    return {
        "source_id": int(row.source_id),
        "league": row.league,
        "season": int(row.season),
        "kickoff": row.kickoff,
        "home_team": row.home_team,
        "away_team": row.away_team,
        "p_home": None,
        "p_draw": None,
        "p_away": None,
        "selection": None,
        "decimal_odds": None,
        "expected_value": None,
        "stake": None,
        "should_bet": False,
        "reason": reason,
    }


def _skip_reason(row: object, feature_names: List[str], needs_market: bool) -> str:
    missing: List[str] = [
        name
        for name in feature_names
        if pd.isna(_optional_float(getattr(row, name, None)))
    ]
    if missing:
        if all(name.startswith("market_") for name in missing):
            return "missing_odds"
        return "missing_features:" + ",".join(missing[:4])
    if needs_market and not _has_usable_odds(row):
        return "missing_odds"
    return ""


def _has_usable_odds(row: object) -> bool:
    home: float = _optional_float(getattr(row, "home_odds", None))
    draw: float = _optional_float(getattr(row, "draw_odds", None))
    away: float = _optional_float(getattr(row, "away_odds", None))
    pin_home: float = _optional_float(getattr(row, "market_pinnacle_home", None))
    if min(home, draw, away) <= 1.0:
        return False
    return pin_home > 0.0


def _optional_float(value: object) -> float:
    try:
        number: float = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")
    if pd.isna(number):
        return float("nan")
    return number


def _empty_predictions() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "source_id",
            "league",
            "season",
            "kickoff",
            "home_team",
            "away_team",
            "p_home",
            "p_draw",
            "p_away",
            "selection",
            "decimal_odds",
            "expected_value",
            "stake",
            "should_bet",
            "reason",
        ]
    )
