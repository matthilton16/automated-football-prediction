"""Train the thesis logistic 1X2 model and evaluate against bookmaker odds."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List

import pandas as pd

from football_prediction.betting.kelly import implied_probabilities
from football_prediction.config import AppConfig
from football_prediction.evaluate.metrics import (
    BettingReport,
    ClassificationReport,
    classification_metrics,
)
from football_prediction.models.classifier import OutcomeClassifier
from football_prediction.pipeline import MatchObservation, run_prediction_loop


FEATURE_PREFIX: str = "diff_"
MARKET_PREFIX: str = "market_"


@dataclass(frozen=True)
class SelectionStep:
    feature: str
    val_log_loss: float


@dataclass(frozen=True)
class TrainResult:
    n_train: int
    n_test: int
    model_log_loss: float
    bookmaker_log_loss: float
    accuracy: float
    brier: float
    n_bets: int
    roi: float
    feature_names: List[str]
    selection_path: List[Dict[str, object]]
    market_slices: Dict[str, Dict[str, object]] = field(default_factory=dict)


def feature_columns(frame: pd.DataFrame) -> List[str]:
    return sorted(
        col
        for col in frame.columns
        if col.startswith(FEATURE_PREFIX) or col.startswith(MARKET_PREFIX)
    )


def split_by_season(
    features: pd.DataFrame,
    test_season: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train: pd.DataFrame = features[features["season"] < test_season].copy()
    test: pd.DataFrame = features[features["season"] == test_season].copy()
    if train.empty or test.empty:
        raise ValueError(
            f"Need matches both before and in test season {test_season}; "
            f"got train={len(train)} test={len(test)}"
        )
    return train, test


def train_classifier(
    train: pd.DataFrame,
    lookback_matches: int,
    feature_names: List[str] | None = None,
    model_name: str = "logistic",
    validation: pd.DataFrame | None = None,
) -> OutcomeClassifier:
    columns: List[str] = feature_names if feature_names is not None else feature_columns(train)
    if not columns:
        raise ValueError("Cannot train without feature columns")
    rows: List[Dict[str, float]] = [
        {name: float(row[name]) for name in columns} for row in train.to_dict(orient="records")
    ]
    labels: List[str] = [str(label) for label in train["result"].tolist()]
    eval_rows: List[Dict[str, float]] | None = None
    eval_labels: List[str] | None = None
    if validation is not None and not validation.empty:
        eval_rows = [
            {name: float(row[name]) for name in columns}
            for row in validation.to_dict(orient="records")
        ]
        eval_labels = [str(label) for label in validation["result"].tolist()]
    classifier: OutcomeClassifier = OutcomeClassifier.create(
        lookback_matches=lookback_matches, model_name=model_name
    )
    classifier.fit(
        rows,
        labels,
        feature_names=columns,
        eval_rows=eval_rows,
        eval_labels=eval_labels,
    )
    return classifier


def classifier_log_loss(classifier: OutcomeClassifier, frame: pd.DataFrame) -> float:
    rows: List[Dict[str, float]] = [
        {name: float(getattr(row, name)) for name in classifier.feature_names}
        for row in frame.itertuples(index=False)
    ]
    labels: List[str] = [str(label) for label in frame["result"].tolist()]
    probabilities: List[Dict[str, float]] = classifier.predict_proba_many(rows)
    return classification_metrics(labels, probabilities).log_loss


def forward_select(
    train: pd.DataFrame,
    lookback_matches: int,
    val_season: int | None = None,
    min_delta: float = 1e-4,
) -> tuple[List[str], List[SelectionStep]]:
    """Greedy add-one-feature search on a later training season's log-loss.

    The holdout test season is never used. `val_season` defaults to the last
    season inside `train`, so 2018-22 fit / 2023 select / 2024 test.
    """
    resolved_val: int = int(train["season"].max()) if val_season is None else val_season
    inner, validation = split_by_season(train, test_season=resolved_val)
    remaining: List[str] = feature_columns(train)
    selected: List[str] = []
    best_loss: float = float("inf")
    path: List[SelectionStep] = []

    while remaining:
        scored: List[tuple[float, str]] = []
        for name in remaining:
            trial_names: List[str] = selected + [name]
            try:
                trial: OutcomeClassifier = train_classifier(
                    inner, lookback_matches, trial_names
                )
                loss: float = classifier_log_loss(trial, validation)
            except Exception:
                continue
            scored.append((loss, name))
        if not scored:
            break
        scored.sort()
        candidate_loss, candidate = scored[0]
        if candidate_loss >= best_loss - min_delta:
            break
        selected.append(candidate)
        remaining.remove(candidate)
        best_loss = candidate_loss
        path.append(SelectionStep(feature=candidate, val_log_loss=candidate_loss))
        print(f"  + {candidate}  val_logloss={candidate_loss:.4f}", flush=True)

    if not selected:
        raise RuntimeError("Forward selection did not keep any features")
    return selected, path


def bookmaker_probability_rows(frame: pd.DataFrame) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for row in frame.itertuples(index=False):
        home, draw, away = implied_probabilities(
            float(row.home_odds), float(row.draw_odds), float(row.away_odds)
        )
        rows.append({"H": home, "D": draw, "A": away})
    return rows


def evaluate_split(
    config: AppConfig,
    classifier: OutcomeClassifier,
    test: pd.DataFrame,
) -> tuple[ClassificationReport, ClassificationReport, BettingReport | None]:
    columns: List[str] = classifier.feature_names
    observations: List[MatchObservation] = []
    for row in test.itertuples(index=False):
        features: Dict[str, float] = {name: float(getattr(row, name)) for name in columns}
        observations.append(
            MatchObservation(
                fixture_id=int(row.source_id),
                features=features,
                label=str(row.result),
                home_odds=float(row.home_odds),
                draw_odds=float(row.draw_odds),
                away_odds=float(row.away_odds),
            )
        )
    pipeline = run_prediction_loop(config, classifier, observations)
    if pipeline.classification is None:
        raise RuntimeError("Evaluation produced no classification metrics")
    bookie: ClassificationReport = classification_metrics(
        [str(label) for label in test["result"].tolist()],
        bookmaker_probability_rows(test),
    )
    return pipeline.classification, bookie, pipeline.betting


def evaluate_market_slices(
    config: AppConfig,
    classifier: OutcomeClassifier,
    test: pd.DataFrame,
) -> Dict[str, Dict[str, object]]:
    """Hold-out metrics split by whether Pinnacle, Avg, or Bet365 priced the row.

    football-data.co.uk dropped Pinnacle after January 2026. The all-season
    log-loss mixes a fair sharp-book test with a consensus-odds proxy.
    """
    if "odds_source" not in test.columns:
        return {}
    slices: Dict[str, Dict[str, object]] = {}
    for source, group in test.groupby("odds_source", sort=True):
        label: str = str(source)
        if label in {"", "nan", "missing"} or len(group) < 20:
            continue
        try:
            model_metrics, bookie_metrics, betting = evaluate_split(
                config, classifier, group
            )
        except Exception:
            continue
        slices[label] = {
            "n_test": int(len(group)),
            "model_log_loss": model_metrics.log_loss,
            "bookmaker_log_loss": bookie_metrics.log_loss,
            "accuracy": model_metrics.accuracy,
            "n_bets": betting.n_bets if betting is not None else 0,
            "roi": betting.roi if betting is not None else 0.0,
        }
    return slices


def save_metrics(result: TrainResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
