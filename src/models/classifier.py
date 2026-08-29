"""
Supervised Intrusion Classifier Engine (Binary & Multiclass).
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

# Try importing Gradient Boosting frameworks if available
try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from src.config import MODEL_DIR, ATTACK_CLASSES

class SOCTreatClassifier:
    """
    Wrapper for binary and multiclass threat detection models.
    Supports Baselines (Logistic Regression, Decision Tree), Classical (Random Forest, MLP),
    and Gradient Boosted Trees (LightGBM, XGBoost).
    """

    def __init__(self, model_type: str = "lightgbm", is_multiclass: bool = False):
        self.model_type = model_type.lower()
        self.is_multiclass = is_multiclass
        self.model = self._build_model()
        self.classes_ = None

    def _build_model(self):
        if self.model_type == "logistic_regression":
            return LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)
        elif self.model_type == "decision_tree":
            return DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=42)
        elif self.model_type == "random_forest":
            return RandomForestClassifier(n_estimators=100, max_depth=15, class_weight="balanced", n_jobs=-1, random_state=42)
        elif self.model_type == "mlp":
            return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42)
        elif self.model_type == "lightgbm":
            if HAS_LGBM:
                objective = "multiclass" if self.is_multiclass else "binary"
                return lgb.LGBMClassifier(
                    n_estimators=120, learning_rate=0.08, max_depth=8,
                    objective=objective, class_weight="balanced", random_state=42, verbose=-1
                )
            else:
                return RandomForestClassifier(n_estimators=100, max_depth=15, class_weight="balanced", random_state=42)
        elif self.model_type == "xgboost":
            if HAS_XGB:
                objective = "multi:softprob" if self.is_multiclass else "binary:logistic"
                return xgb.XGBClassifier(
                    n_estimators=100, learning_rate=0.08, max_depth=6,
                    objective=objective, random_state=42
                )
            else:
                return RandomForestClassifier(n_estimators=100, max_depth=15, class_weight="balanced", random_state=42)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        self.classes_ = getattr(self.model, "classes_", np.unique(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        else:
            preds = self.predict(X)
            if self.is_multiclass:
                num_classes = len(np.unique(preds))
                one_hot = np.zeros((len(preds), num_classes))
                for i, p in enumerate(preds):
                    one_hot[i, p] = 1.0
                return one_hot
            else:
                return np.vstack([1 - preds, preds]).T

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @staticmethod
    def load(filepath: str) -> "SOCTreatClassifier":
        return joblib.load(filepath)
