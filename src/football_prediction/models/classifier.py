"""1X2 probability models.

The thesis compared Naive Bayes, SVM, Random Forest, XGBoost, logistic
regression, and a neural net. Logistic regression won on log-loss, which
matters more than raw accuracy for betting because Kelly/EV need calibrated
probabilities. CatBoost is available as a nonlinear check on the same features.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

OUTCOME_LABELS: List[str] = ["H", "D", "A"]
SUPPORTED_MODELS: tuple[str, ...] = ("logistic", "catboost")


def _build_estimator(model_name: str) -> tuple[Any, bool, bool]:
    if model_name == "logistic":
        return (
            LogisticRegression(solver="lbfgs", max_iter=1000, C=1.0),
            True,
            False,
        )
    if model_name == "catboost":
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ImportError(
                "CatBoost is not installed. Run: pip install catboost"
            ) from exc
        return (
            CatBoostClassifier(
                loss_function="MultiClass",
                eval_metric="MultiClass",
                iterations=1000,
                depth=4,
                learning_rate=0.05,
                l2_leaf_reg=8.0,
                random_seed=42,
                od_type="Iter",
                od_wait=50,
                verbose=False,
                allow_writing_files=False,
            ),
            False,
            True,
        )
    raise ValueError(f"Unknown model {model_name}; choose from {SUPPORTED_MODELS}")


@dataclass
class OutcomeClassifier:
    lookback_matches: int
    scaler: StandardScaler
    model: Any
    feature_names: List[str]
    model_name: str = "logistic"
    scale_features: bool = True
    early_stopping: bool = False

    @classmethod
    def create(
        cls, lookback_matches: int = 7, model_name: str = "logistic"
    ) -> "OutcomeClassifier":
        estimator, scale_features, early_stopping = _build_estimator(model_name)
        return cls(
            lookback_matches=lookback_matches,
            scaler=StandardScaler(),
            model=estimator,
            feature_names=[],
            model_name=model_name,
            scale_features=scale_features,
            early_stopping=early_stopping,
        )

    def fit(
        self,
        feature_rows: Sequence[Dict[str, float]],
        labels: Sequence[str],
        feature_names: Sequence[str] | None = None,
        eval_rows: Sequence[Dict[str, float]] | None = None,
        eval_labels: Sequence[str] | None = None,
    ) -> None:
        if not feature_rows:
            raise ValueError("Cannot train on an empty feature matrix")
        if len(feature_rows) != len(labels):
            raise ValueError("feature_rows and labels must be the same length")
        self.feature_names = (
            list(feature_names) if feature_names is not None else sorted(feature_rows[0].keys())
        )
        try:
            matrix: np.ndarray = self._to_matrix(feature_rows)
            y: np.ndarray = np.asarray(list(labels))
            train_x: np.ndarray = (
                self.scaler.fit_transform(matrix) if self.scale_features else matrix
            )
            if not self.scale_features:
                self.scaler.fit(matrix)
            if (
                self.early_stopping
                and eval_rows is not None
                and eval_labels is not None
                and len(eval_rows) > 0
            ):
                eval_matrix: np.ndarray = self._to_matrix(eval_rows)
                eval_x: np.ndarray = (
                    self.scaler.transform(eval_matrix) if self.scale_features else eval_matrix
                )
                self.model.fit(
                    train_x,
                    y,
                    eval_set=(eval_x, np.asarray(list(eval_labels))),
                    use_best_model=True,
                )
            else:
                self.model.fit(train_x, y)
        except Exception as exc:
            raise RuntimeError(f"Failed to train {self.model_name}") from exc

    def predict_proba(self, feature_row: Dict[str, float]) -> Dict[str, float]:
        return self.predict_proba_many([feature_row])[0]

    def predict_proba_many(
        self, feature_rows: Sequence[Dict[str, float]]
    ) -> List[Dict[str, float]]:
        try:
            matrix: np.ndarray = self._to_matrix(feature_rows)
            scaled: np.ndarray = (
                self.scaler.transform(matrix) if self.scale_features else matrix
            )
            probability_matrix: np.ndarray = self.model.predict_proba(scaled)
        except Exception as exc:
            raise RuntimeError("Failed to generate match probabilities") from exc
        rows: List[Dict[str, float]] = []
        for probabilities in probability_matrix:
            class_to_prob: Dict[str, float] = {
                str(label): float(prob)
                for label, prob in zip(self.model.classes_, probabilities)
            }
            rows.append({label: class_to_prob.get(label, 0.0) for label in OUTCOME_LABELS})
        return rows

    def _to_matrix(self, feature_rows: Sequence[Dict[str, float]]) -> np.ndarray:
        rows: List[List[float]] = []
        for row in feature_rows:
            try:
                rows.append([float(row[name]) for name in self.feature_names])
            except KeyError as exc:
                raise ValueError(f"Missing feature {exc}") from exc
        return np.asarray(rows, dtype=float)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "OutcomeClassifier":
        try:
            loaded: object = joblib.load(path)
        except Exception as exc:
            raise RuntimeError(f"Could not load classifier from {path}") from exc
        if not isinstance(loaded, cls):
            raise RuntimeError(f"Unexpected object loaded from {path}")
        return loaded

