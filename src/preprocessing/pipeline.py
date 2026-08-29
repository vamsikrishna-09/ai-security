"""
Preprocessing Pipeline Module for Telemetry Encoding & Scaling.
"""

import os
import joblib
import pandas as pd
import numpy as np
from typing import Tuple, List, Optional
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from src.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, MODEL_DIR
from src.features.engineer import NetworkFeatureEngineer

class SOCPreprocessingPipeline:
    """
    Production Preprocessing Pipeline.
    Fits feature engineers, categorical encoders, and scalers strictly on training data
    to eliminate data leakage.
    """

    def __init__(self):
        self.feature_engineer = NetworkFeatureEngineer()
        self.encoder: Optional[OneHotEncoder] = None
        self.scaler: Optional[StandardScaler] = None
        self.numerical_cols: List[str] = []
        self.categorical_cols: List[str] = CATEGORICAL_FEATURES
        self.feature_names: List[str] = []
        self.is_fitted: bool = False

    def fit(self, X: pd.DataFrame, y=None):
        X_engineered = self.feature_engineer.fit_transform(X)
        
        # Determine columns
        self.numerical_cols = [
            c for c in X_engineered.columns
            if c not in self.categorical_cols and c not in ["attack_cat", "label", "id"]
        ]

        # Fit Encoder
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.encoder.fit(X_engineered[self.categorical_cols])

        # Encode categorical to get full column list
        encoded_cat_names = list(self.encoder.get_feature_names_out(self.categorical_cols))

        # Fit Scaler
        self.scaler = StandardScaler()
        self.scaler.fit(X_engineered[self.numerical_cols])

        self.feature_names = self.numerical_cols + encoded_cat_names
        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Pipeline is not fitted yet. Call fit() first.")
        
        X_engineered = self.feature_engineer.transform(X)
        
        # Numerical scaling
        X_num = self.scaler.transform(X_engineered[self.numerical_cols].fillna(0.0))
        
        # Categorical encoding
        X_cat = self.encoder.transform(X_engineered[self.categorical_cols].fillna("-"))

        # Combine
        return np.hstack([X_num, X_cat])

    def fit_transform(self, X: pd.DataFrame, y=None) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def get_feature_names(self) -> List[str]:
        return self.feature_names

    def save(self, filepath: str = str(MODEL_DIR / "preprocessor.joblib")):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @staticmethod
    def load(filepath: str = str(MODEL_DIR / "preprocessor.joblib")) -> "SOCPreprocessingPipeline":
        return joblib.load(filepath)
