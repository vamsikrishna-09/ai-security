"""
Unsupervised Anomaly Detection Engine (Isolation Forest & Score Calibration).
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
from src.config import MODEL_DIR

class NetworkAnomalyDetector:
    """
    Unsupervised Anomaly Detector using Isolation Forest.
    Calibrates continuous anomaly scores from 0.0 (strictly normal baseline)
    to 100.0 (extreme behavioral anomaly).
    """

    def __init__(self, contamination: float = 0.05, n_estimators: int = 150):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=42,
            n_jobs=-1
        )
        self.scaler = MinMaxScaler(feature_range=(0.0, 100.0))
        self.is_fitted = False
        self.feature_names: List[str] = []

    def fit(self, X: np.ndarray, feature_names: Optional[List[str]] = None):
        """Fits Isolation Forest primarily on baseline normal traffic."""
        self.model.fit(X)
        raw_scores = -self.model.score_samples(X)  # Higher raw_score = more anomalous
        self.scaler.fit(raw_scores.reshape(-1, 1))
        if feature_names:
            self.feature_names = feature_names
        self.is_fitted = True
        return self

    def predict_anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Returns anomaly scores calibrated from 0.0 to 100.0."""
        if not self.is_fitted:
            raise RuntimeError("Anomaly Detector is not fitted yet.")
        raw_scores = -self.model.score_samples(X)
        calibrated_scores = self.scaler.transform(raw_scores.reshape(-1, 1)).flatten()
        return np.clip(calibrated_scores, 0.0, 100.0)

    def explain_anomaly(self, x_single: np.ndarray, feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Explains feature contribution to anomalous score by inspecting feature deviations
        relative to tree split depths or absolute mean deviations.
        """
        if feature_names is None:
            feature_names = self.feature_names if self.feature_names else [f"feature_{i}" for i in range(len(x_single))]

        score = float(self.predict_anomaly_score(x_single.reshape(1, -1))[0])
        
        # Approximate feature deviation magnitude
        abs_vals = np.abs(x_single)
        top_indices = np.argsort(abs_vals)[::-1][:5]

        top_contributors = [
            {"feature": feature_names[idx], "value": float(x_single[idx]), "deviation": float(abs_vals[idx])}
            for idx in top_indices if idx < len(feature_names)
        ]

        return {
            "anomaly_score": round(score, 2),
            "is_anomalous": score >= 50.0,
            "top_contributing_features": top_contributors,
            "interpretation": (
                f"Behavioral Anomaly Score: {score:.1f}/100. "
                + ("Significant network pattern deviation detected." if score >= 50.0 else "Normal baseline behavior.")
            )
        }

    def save(self, filepath: str = str(MODEL_DIR / "anomaly_detector.joblib")):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @staticmethod
    def load(filepath: str = str(MODEL_DIR / "anomaly_detector.joblib")) -> "NetworkAnomalyDetector":
        return joblib.load(filepath)
