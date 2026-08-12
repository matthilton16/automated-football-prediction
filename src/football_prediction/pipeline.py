"""End-to-end match loop: features -> probabilities -> bet -> evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from football_prediction.betting.kelly import BetDecision, decide_bet
from football_prediction.config import AppConfig
from football_prediction.evaluate.metrics import (
    BettingReport,
    ClassificationReport,
    betting_roi,
    classification_metrics,
    settle_pnl,
)
from football_prediction.models.classifier import OutcomeClassifier


@dataclass(frozen=True)
class MatchObservation:
    fixture_id: int
    features: Dict[str, float]
    label: Optional[str]
    home_odds: float
    draw_odds: float
    away_odds: float


@dataclass(frozen=True)
class MatchOutput:
    fixture_id: int
    probabilities: Dict[str, float]
    decision: BetDecision
    pnl: Optional[float]


@dataclass(frozen=True)
class PipelineResult:
    outputs: List[MatchOutput]
    classification: Optional[ClassificationReport]
    betting: Optional[BettingReport]


def run_prediction_loop(
    config: AppConfig,
    classifier: OutcomeClassifier,
    matches: Sequence[MatchObservation],
) -> PipelineResult:
    outputs: List[MatchOutput] = []
    labels: List[str] = []
    probability_rows: List[Dict[str, float]] = []
    stakes: List[float] = []
    pnls: List[float] = []

    for match in matches:
        try:
            probabilities: Dict[str, float] = classifier.predict_proba(match.features)
            decision: BetDecision = decide_bet(
                p_home=probabilities["H"],
                p_draw=probabilities["D"],
                p_away=probabilities["A"],
                home_odds=match.home_odds,
                draw_odds=match.draw_odds,
                away_odds=match.away_odds,
                ev_threshold=config.ev_threshold,
                unit_stake=config.unit_stake,
                kelly_fraction_cap=config.kelly_fraction_cap,
            )
        except Exception as exc:
            raise RuntimeError(f"Pipeline failed on fixture {match.fixture_id}") from exc

        pnl: Optional[float] = None
        if match.label is not None and decision.should_bet:
            pnl = settle_pnl(
                stake=decision.stake,
                decimal_odds=decision.decimal_odds,
                won=decision.selection == match.label,
            )
            stakes.append(decision.stake)
            pnls.append(pnl)
        if match.label is not None:
            labels.append(match.label)
            probability_rows.append(probabilities)

        outputs.append(
            MatchOutput(
                fixture_id=match.fixture_id,
                probabilities=probabilities,
                decision=decision,
                pnl=pnl,
            )
        )

    classification: Optional[ClassificationReport] = None
    betting: Optional[BettingReport] = None
    if labels:
        classification = classification_metrics(labels, probability_rows)
    if stakes:
        betting = betting_roi(stakes, pnls)
    return PipelineResult(outputs=outputs, classification=classification, betting=betting)
