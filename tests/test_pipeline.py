from __future__ import annotations

import pytest

from football_prediction.config import AppConfig
from football_prediction.evaluate.metrics import classification_metrics, settle_pnl
from football_prediction.models.classifier import OutcomeClassifier
from football_prediction.pipeline import MatchObservation, run_prediction_loop


def _config() -> AppConfig:
    return AppConfig(
        sportmonks_api_token="",
        sportmonks_base_url="https://api.sportmonks.com/v3/football",
        database_url="postgresql://football:football@localhost:5432/football_prediction",
        league_ids=[8],
        lookback_matches=7,
        elo_k=50.0,
        ev_threshold=0.05,
        kelly_fraction_cap=0.05,
        unit_stake=1.0,
    )


def test_classifier_learns_home_advantage_signal() -> None:
    train_rows = [{"diff_xg": 1.2, "diff_elo": 80.0} for _ in range(20)] + [
        {"diff_xg": -1.1, "diff_elo": -70.0} for _ in range(20)
    ]
    labels = ["H"] * 20 + ["A"] * 20
    classifier = OutcomeClassifier.create(lookback_matches=7)
    classifier.fit(train_rows, labels)
    home_probs = classifier.predict_proba({"diff_xg": 1.3, "diff_elo": 90.0})
    away_probs = classifier.predict_proba({"diff_xg": -1.2, "diff_elo": -80.0})
    assert home_probs["H"] > home_probs["A"]
    assert away_probs["A"] > away_probs["H"]
    assert abs(sum(home_probs.values()) - 1.0) < 1e-6


def test_classification_metrics_and_pipeline() -> None:
    train_rows = [{"diff_xg": 1.0} for _ in range(12)] + [{"diff_xg": -1.0} for _ in range(12)]
    labels = ["H"] * 12 + ["A"] * 12
    classifier = OutcomeClassifier.create()
    classifier.fit(train_rows, labels)

    matches = [
        MatchObservation(
            fixture_id=1,
            features={"diff_xg": 1.2},
            label="H",
            home_odds=1.80,
            draw_odds=3.60,
            away_odds=4.50,
        ),
        MatchObservation(
            fixture_id=2,
            features={"diff_xg": -1.1},
            label="A",
            home_odds=2.90,
            draw_odds=3.30,
            away_odds=2.40,
        ),
    ]
    result = run_prediction_loop(_config(), classifier, matches)
    assert result.classification is not None
    assert result.classification.n_matches == 2
    assert 0.0 <= result.classification.accuracy <= 1.0


def test_settle_pnl() -> None:
    assert settle_pnl(stake=1.0, decimal_odds=2.0, won=True) == 1.0
    assert settle_pnl(stake=1.0, decimal_odds=2.0, won=False) == -1.0


def test_catboost_learns_home_advantage_signal() -> None:
    pytest.importorskip("catboost")
    train_rows = [{"diff_xg": 1.2, "diff_elo": 80.0} for _ in range(24)] + [
        {"diff_xg": -1.1, "diff_elo": -70.0} for _ in range(24)
    ]
    labels = ["H"] * 24 + ["A"] * 24
    eval_rows = [{"diff_xg": 1.0, "diff_elo": 60.0} for _ in range(8)] + [
        {"diff_xg": -1.0, "diff_elo": -60.0} for _ in range(8)
    ]
    eval_labels = ["H"] * 8 + ["A"] * 8
    classifier = OutcomeClassifier.create(lookback_matches=7, model_name="catboost")
    classifier.fit(
        train_rows,
        labels,
        eval_rows=eval_rows,
        eval_labels=eval_labels,
    )
    home_probs = classifier.predict_proba({"diff_xg": 1.3, "diff_elo": 90.0})
    away_probs = classifier.predict_proba({"diff_xg": -1.2, "diff_elo": -80.0})
    assert home_probs["H"] > home_probs["A"]
    assert away_probs["A"] > away_probs["H"]
