"""Accuracy, log-loss, Brier, and betting ROI — the thesis evaluation set."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, log_loss

from football_prediction.models.classifier import OUTCOME_LABELS


@dataclass(frozen=True)
class ClassificationReport:
    n_matches: int
    accuracy: float
    log_loss: float
    brier: float


@dataclass(frozen=True)
class BettingReport:
    n_bets: int
    stakes: float
    returns: float
    roi: float


def classification_metrics(
    y_true: Sequence[str],
    probability_rows: Sequence[dict[str, float]],
) -> ClassificationReport:
    if len(y_true) != len(probability_rows):
        raise ValueError("y_true and probability_rows must be the same length")
    if not y_true:
        raise ValueError("Cannot evaluate an empty prediction set")
    try:
        ordered_labels: list[str] = sorted(OUTCOME_LABELS)
        y_pred: list[str] = [
            max(row, key=lambda outcome: row[outcome]) for row in probability_rows
        ]
        proba_matrix: np.ndarray = np.asarray(
            [[row[label] for label in ordered_labels] for row in probability_rows],
            dtype=float,
        )
        accuracy: float = float(accuracy_score(list(y_true), y_pred))
        loss: float = float(
            log_loss(list(y_true), proba_matrix, labels=ordered_labels)
        )
        one_hot: np.ndarray = np.asarray(
            [
                [1.0 if label == actual else 0.0 for label in ordered_labels]
                for actual in y_true
            ],
            dtype=float,
        )
        brier: float = float(np.mean(np.sum((proba_matrix - one_hot) ** 2, axis=1)))
    except Exception as exc:
        raise RuntimeError("Failed to compute classification metrics") from exc
    return ClassificationReport(
        n_matches=len(y_true),
        accuracy=accuracy,
        log_loss=loss,
        brier=brier,
    )


def betting_roi(stakes: Sequence[float], pnls: Sequence[float]) -> BettingReport:
    if len(stakes) != len(pnls):
        raise ValueError("stakes and pnls must be the same length")
    stake_total: float = float(np.sum(np.asarray(list(stakes), dtype=float)))
    pnl_total: float = float(np.sum(np.asarray(list(pnls), dtype=float)))
    if stake_total == 0.0:
        raise ValueError("Cannot compute ROI with zero total stake")
    return BettingReport(
        n_bets=len(stakes),
        stakes=stake_total,
        returns=pnl_total,
        roi=pnl_total / stake_total,
    )


def settle_pnl(stake: float, decimal_odds: float, won: bool) -> float:
    if stake < 0.0 or decimal_odds <= 1.0:
        raise ValueError("Invalid stake or odds for settlement")
    if won:
        return stake * (decimal_odds - 1.0)
    return -stake
