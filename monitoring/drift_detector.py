"""
Model Monitoring — Feature and Prediction Drift Detection
Uses Population Stability Index (PSI) to detect distribution drift
between training (reference) and production (current) data.
"""
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class DriftResult:
    feature_name: str
    psi_score: float
    status: str       # "stable", "warning", "critical"
    reference_mean: float
    current_mean: float

    @property
    def is_drifted(self) -> bool:
        return self.status in ("warning", "critical")


class DriftDetector:
    """
    Population Stability Index (PSI) drift detector.
    PSI thresholds:
        < 0.1  → stable (no significant drift)
        0.1-0.25 → warning (moderate drift, investigate)
        > 0.25 → critical (significant drift, retrain model)
    """

    PSI_WARNING = 0.1
    PSI_CRITICAL = 0.25
    N_BINS = 10

    def __init__(self, feature_names: Optional[List[str]] = None):
        self._reference: Optional[np.ndarray] = None
        self._feature_names = feature_names or []
        self._bin_edges: Optional[List[np.ndarray]] = None

    def fit_reference(self, X: np.ndarray) -> "DriftDetector":
        """Store reference distribution (training data)."""
        self._reference = X.copy()
        n_features = X.shape[1] if X.ndim > 1 else 1
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self._bin_edges = []
        for i in range(X.shape[1]):
            edges = np.histogram_bin_edges(X[:, i], bins=self.N_BINS)
            self._bin_edges.append(edges)
        return self

    def compute_psi(self, reference_col: np.ndarray, current_col: np.ndarray) -> float:
        """Compute PSI for a single feature."""
        bins = np.histogram_bin_edges(
            np.concatenate([reference_col, current_col]), bins=self.N_BINS
        )
        ref_freq, _ = np.histogram(reference_col, bins=bins)
        cur_freq, _ = np.histogram(current_col, bins=bins)

        # Avoid division by zero / log(0)
        ref_pct = ref_freq / len(reference_col)
        cur_pct = cur_freq / len(current_col)
        ref_pct = np.where(ref_pct == 0, 1e-6, ref_pct)
        cur_pct = np.where(cur_pct == 0, 1e-6, cur_pct)

        psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
        return float(psi)

    def detect(self, X_current: np.ndarray) -> List[DriftResult]:
        """
        Compare current distribution to reference.
        Returns DriftResult for each feature.
        """
        if self._reference is None:
            raise RuntimeError("fit_reference() must be called before detect()")

        ref = self._reference if self._reference.ndim > 1 else self._reference.reshape(-1, 1)
        cur = X_current if X_current.ndim > 1 else X_current.reshape(-1, 1)

        n_features = ref.shape[1]
        names = (
            self._feature_names
            if len(self._feature_names) == n_features
            else [f"feature_{i}" for i in range(n_features)]
        )

        results = []
        for i in range(n_features):
            psi = self.compute_psi(ref[:, i], cur[:, i])
            if psi < self.PSI_WARNING:
                status = "stable"
            elif psi < self.PSI_CRITICAL:
                status = "warning"
            else:
                status = "critical"
            results.append(
                DriftResult(
                    feature_name=names[i],
                    psi_score=psi,
                    status=status,
                    reference_mean=float(np.mean(ref[:, i])),
                    current_mean=float(np.mean(cur[:, i])),
                )
            )
        return results

    def summary(self, X_current: np.ndarray) -> Dict[str, object]:
        results = self.detect(X_current)
        drifted = [r for r in results if r.is_drifted]
        return {
            "total_features": len(results),
            "drifted_features": len(drifted),
            "max_psi": max(r.psi_score for r in results),
            "overall_status": "critical" if any(r.status == "critical" for r in results)
            else "warning" if drifted else "stable",
            "details": results,
        }
