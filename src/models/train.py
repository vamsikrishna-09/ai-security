"""
Master Master Model Training and Artifact Serialization Script.
Trains Baseline Models, Supervised LightGBM/Random Forest, Anomaly Isolation Forest,
evaluates all models, and serializes trained pipeline artifacts to disk.
"""

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import logging
import joblib
import pandas as pd
import numpy as np
from src.config import MODEL_DIR, PROCESSED_DATA_DIR, ATTACK_CLASSES

from src.preprocessing.dataset import UNSWNB15DataLoader
from src.preprocessing.pipeline import SOCPreprocessingPipeline
from src.models.classifier import SOCTreatClassifier
from src.anomaly.detector import NetworkAnomalyDetector
from src.models.evaluate import evaluate_classifier_performance, print_evaluation_comparison

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def train_and_evaluate_all():
    logger.info("=== Phase 1: Ingesting UNSW-NB15 Dataset ===")
    loader = UNSWNB15DataLoader()
    train_df, test_df = loader.download_or_load()

    stats = loader.get_dataset_stats(train_df)
    logger.info(f"Dataset stats: {stats['total_rows']} rows, {stats['null_count']} nulls")
    logger.info(f"Attack category distribution: {stats['attack_category_distribution']}")

    logger.info("=== Phase 2: Preprocessing & Feature Engineering ===")
    pipeline = SOCPreprocessingPipeline()
    X_train = pipeline.fit_transform(train_df)
    X_test = pipeline.transform(test_df)

    y_train_bin = train_df["label"].values
    y_test_bin = test_df["label"].values

    # Encode multiclass labels 0..9
    cat_map = {cat: idx for idx, cat in enumerate(ATTACK_CLASSES)}
    y_train_multi = train_df["attack_cat"].map(lambda c: cat_map.get(c, 0)).values
    y_test_multi = test_df["attack_cat"].map(lambda c: cat_map.get(c, 0)).values

    pipeline.save()
    logger.info(f"Saved preprocessing pipeline to {MODEL_DIR / 'preprocessor.joblib'}")

    logger.info("=== Phase 3: Training & Evaluating Classifier Models ===")
    models_to_evaluate = [
        ("logistic_regression", "Logistic Regression (Baseline)"),
        ("decision_tree", "Decision Tree (Baseline)"),
        ("random_forest", "Random Forest (Classical)"),
        ("mlp", "MLP Neural Network"),
        ("lightgbm", "LightGBM (Ensemble SOTA)")
    ]

    metrics_results = []
    trained_models = {}

    for model_key, model_name in models_to_evaluate:
        logger.info(f"Training {model_name}...")
        clf = SOCTreatClassifier(model_type=model_key, is_multiclass=False)
        clf.fit(X_train, y_train_bin)
        
        metrics = evaluate_classifier_performance(clf, X_test, y_test_bin, model_name=model_name, is_multiclass=False)
        metrics_results.append(metrics)
        trained_models[model_key] = clf
        logger.info(f"{model_name} -> F1: {metrics['F1-Score']:.4f}, Accuracy: {metrics['Accuracy']:.4f}, FPR: {metrics['FPR']:.4f}")

    eval_df = print_evaluation_comparison(metrics_results)
    logger.info("\n" + eval_df.to_string())

    # Select best binary model and save
    best_clf = trained_models["lightgbm"]
    best_clf.save(str(MODEL_DIR / "threat_classifier_binary.joblib"))

    # Train Multiclass Model
    logger.info("Training Multiclass Threat Classifier (10 Classes)...")
    multi_clf = SOCTreatClassifier(model_type="lightgbm", is_multiclass=True)
    multi_clf.fit(X_train, y_train_multi)
    multi_clf.save(str(MODEL_DIR / "threat_classifier_multiclass.joblib"))
    logger.info(f"Saved Multiclass model to {MODEL_DIR / 'threat_classifier_multiclass.joblib'}")

    logger.info("=== Phase 4: Training Unsupervised Anomaly Detector ===")
    anomaly_detector = NetworkAnomalyDetector()
    # Fit primarily on normal samples in train
    normal_mask = (y_train_bin == 0)
    X_normal = X_train[normal_mask] if np.sum(normal_mask) > 100 else X_train
    anomaly_detector.fit(X_normal, feature_names=pipeline.get_feature_names())
    anomaly_detector.save()
    logger.info(f"Saved Anomaly Detector to {MODEL_DIR / 'anomaly_detector.joblib'}")

    logger.info("=== All Models Successfully Trained & Serialized ===")
    return eval_df

if __name__ == "__main__":
    train_and_evaluate_all()
