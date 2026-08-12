"""Multinomial logistic regression for 1X2 outcomes.

The thesis compared Naive Bayes, SVM, Random Forest, XGBoost, logistic
regression, and a neural net. Logistic regression won on log-loss, which
matters more than raw accuracy for betting because Kelly/EV need calibrated
probabilities. We start there and can swap estimators later.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

OUTCOME_LABELS: List[str] = ["H", "D", "A"]


@dataclass
class OutcomeClassifier:
    lookback_matches: int
    scaler: StandardScaler
    model: LogisticRegression
    feature_names: List[str]

    @classmethod
    def create(cls, lookback_matches: int = 7) -> "OutcomeClassifier":
        return cls(
            lookback_matches=lookback_matches,
            scaler=StandardScaler(),
            model=LogisticRegression(
                solver="lbfgs",
                max_iter=1000,
                C=1.0,
            ),
            feature_names=[],
        )

    def fit(
        self,
        feature_rows: Sequence[Dict[str, float]],
        labels: Sequence[str],
    ) -> None:
        if not feature_rows:
            raise ValueError("Cannot train on an empty feature matrix")
        if len(feature_rows) != len(labels):
            raise ValueError("feature_rows and labels must be the same length")
        self.feature_names = sorted(feature_rows[0].keys())
        try:
            matrix: np.ndarray = self._to_matrix(feature_rows)
            y: np.ndarray = np.asarray(list(labels))
            scaled: np.ndarray = self.scaler.fit_transform(matrix)
            self.model.fit(scaled, y)
        except Exception as exc:
            raise RuntimeError("Failed to train logistic regression") from exc

    def predict_proba(self, feature_row: Dict[str, float]) -> Dict[str, float]:
        try:
            matrix: np.ndarray = self._to_matrix([feature_row])
            scaled: np.ndarray = self.scaler.transform(matrix)
            probabilities: np.ndarray = self.model.predict_proba(scaled)[0]
        except Exception as exc:
            raise RuntimeError("Failed to generate match probabilities") from exc
        class_to_prob: Dict[str, float] = {
            label: float(prob)
            for label, prob in zip(self.model.classes_, probabilities)
        }
        return {label: class_to_prob.get(label, 0.0) for label in OUTCOME_LABELS}

    def _to_matrix(self, feature_rows: Sequence[Dict[str, float]]) -> np.ndarray:
        rows: List[List[float]] = []
        for row in feature_rows:
            try:
                rows.append([float(row[name]) for name in self.feature_names])
            except KeyError as exc:
                raise ValueError(f"Missing feature {exc}") from exc
        return np.asarray(rows, dtype=float)
