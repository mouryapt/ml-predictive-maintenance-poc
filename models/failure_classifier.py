"""
Equipment Failure Classifier
Random Forest multi-class classifier predicting NORMAL / WARNING / CRITICAL
operating status from multivariate sensor feature vectors.
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score


STATUS_LABELS = {0: "NORMAL", 1: "WARNING", 2: "CRITICAL"}


class FailureClassifier:
    """
    Random Forest classifier for equipment health status.
    Supports fit, predict, probability estimates, and evaluation metrics.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 2,
        class_weight: str = "balanced",
        random_state: int = 42,
    ):
        self._model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            random_state=random_state,
        )
        self._scaler = StandardScaler()
        self._fitted = False
        self._feature_importances: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FailureClassifier":
        """Train the classifier."""
        if len(X) == 0:
            raise ValueError("Training data cannot be empty")
        X_scaled = self._scaler.fit_transform(X)
        self._model.fit(X_scaled, y)
        self._feature_importances = self._model.feature_importances_
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels (0=NORMAL, 1=WARNING, 2=CRITICAL)."""
        self._check_fitted()
        return self._model.predict(self._scaler.transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities for each sample."""
        self._check_fitted()
        return self._model.predict_proba(self._scaler.transform(X))

    def predict_status(self, X: np.ndarray) -> List[str]:
        """Return human-readable status labels."""
        return [STATUS_LABELS[int(p)] for p in self.predict(X)]

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Return precision, recall, F1 (macro-averaged)."""
        self._check_fitted()
        y_pred = self.predict(X)
        return {
            "f1_macro": float(f1_score(y, y_pred, average="macro", zero_division=0)),
            "precision_macro": float(precision_score(y, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y, y_pred, average="macro", zero_division=0)),
            "accuracy": float(np.mean(y == y_pred)),
        }

    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> np.ndarray:
        """Return CV F1-macro scores."""
        X_scaled = self._scaler.fit_transform(X)
        return cross_val_score(self._model, X_scaled, y, cv=cv, scoring="f1_macro")

    def top_features(self, feature_names: List[str], top_n: int = 5) -> List[Tuple[str, float]]:
        """Return top N most important features."""
        self._check_fitted()
        if len(feature_names) != len(self._feature_importances):
            raise ValueError("feature_names length must match number of features")
        ranked = sorted(
            zip(feature_names, self._feature_importances),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_n]

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("FailureClassifier must be fitted before prediction.")

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def n_classes(self) -> int:
        if not self._fitted:
            return 0
        return len(self._model.classes_)
