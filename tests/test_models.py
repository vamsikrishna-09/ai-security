"""
Pytest Test Suite for ML Classifier & Anomaly Detector.
"""

import numpy as np
from src.models.classifier import SOCTreatClassifier
from src.anomaly.detector import NetworkAnomalyDetector

def test_classifier_binary():
    X_train = np.random.randn(100, 15)
    y_train = np.random.choice([0, 1], size=100)
    
    clf = SOCTreatClassifier(model_type="random_forest", is_multiclass=False)
    clf.fit(X_train, y_train)
    
    preds = clf.predict(X_train)
    probs = clf.predict_proba(X_train)

    assert len(preds) == 100
    assert probs.shape == (100, 2)

def test_anomaly_detector():
    X_normal = np.random.randn(200, 10)
    X_test = np.random.randn(20, 10)
    
    detector = NetworkAnomalyDetector()
    detector.fit(X_normal)
    
    scores = detector.predict_anomaly_score(X_test)
    assert len(scores) == 20
    assert np.all((scores >= 0.0) & (scores <= 100.0))
