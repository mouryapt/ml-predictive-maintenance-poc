"""
Anomaly Detection — Isolation Forest
Unsupervised anomaly detection on multivariate sensor data.
Suitable for detecting novel failure modes not seen in training data.
"""
import numpy as np
from typing import List, Optional, Tuple
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class AnomalyDetector:
    """
    Isolation Forest anomaly detector for sensor data streams.
    Returns anomaly scores and binary anomaly flags.
    """

    def __init__(
        self,
        contamination: float = 0.1,
        n_estimators: int = 100,
        random_state: int = 42,
    ):
        self.contamination = contamination
        self._model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state,
        )
        self._scaler = StandardScaler()
        self._fitted = False
        self._threshold: Optional[float] = None

    def fit(self, X: np.ndarray) -> "AnomalyDetector":
        """Fit on normal operating data."""
        X_scaled = self._scaler.fit_transform(X)
        self._model.fit(X_scaled)
        self._fitted = True
        # Compute threshold as the 5th percentile of training scores
        scores = self._model.score_samples(X_scaled)
        self._threshold = float(np.percentile(scores, 5))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomaly labels.
        Returns array of 1 (normal) / -1 (anomaly) — sklearn convention.
        """
        self._check_fitted()
        X_scaled = self._scaler.transform(X)
        return self._model.predict(X_scaled)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Return anomaly scores (lower = more anomalous).
        """
        self._check_fitted()
        X_scaled = self._scaler.transform(X)
        return self._model.score_samples(X_scaled)

    def is_anomaly(self, X: np.ndarray) -> np.ndarray:
        """Return boolean array: True where anomaly detected."""
        return self.predict(X) == -1

    def anomaly_rate(self, X: np.ndarray) -> float:
        """Return fraction of samples classified as anomalies."""
        return float(np.mean(self.is_anomaly(X)))

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("AnomalyDetector must be fitted before prediction. Call fit() first.")

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def threshold(self) -> Optional[float]:
        return self._threshold
