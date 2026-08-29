"""
FastAPI Production Application for AI SOC Security Operations Assistant.
"""

import os
import time
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from typing import List, Dict, Any
from api.schemas import (
    TelemetryRecord, PredictionResponse, AnomalyResponse,
    ThreatScoreRequest, CorrelateRequest, IncidentRequest
)
from src.config import MODEL_DIR, ATTACK_CLASSES
from src.preprocessing.pipeline import SOCPreprocessingPipeline
from src.models.classifier import SOCTreatClassifier
from src.anomaly.detector import NetworkAnomalyDetector
from src.scoring.threat_score import ThreatScoringEngine
from src.correlation.engine import AlertCorrelationEngine
from src.explainability.explainer import SOCExplainabilityEngine
from src.summarization.incident_assistant import AIIncidentAssistant

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_models()
    yield

app = FastAPI(
    title="AI-Powered SOC Security Operations Assistant API",
    description="REST API for threat detection, anomaly scoring, alert correlation, SHAP explainability, and AI incident synthesis.",
    version="1.0.0",
    lifespan=lifespan
)

# Global State / Loaded Models
pipeline = None
binary_model = None
multiclass_model = None
anomaly_detector = None
scoring_engine = ThreatScoringEngine()
correlation_engine = AlertCorrelationEngine()
explainability_engine = None
incident_assistant = AIIncidentAssistant()

active_alerts_queue: List[Dict[str, Any]] = []
active_incidents_store: List[Dict[str, Any]] = []

def initialize_models():
    global pipeline, binary_model, multiclass_model, anomaly_detector, explainability_engine
    
    pipe_path = MODEL_DIR / "preprocessor.joblib"
    bin_path = MODEL_DIR / "threat_classifier_binary.joblib"
    multi_path = MODEL_DIR / "threat_classifier_multiclass.joblib"
    anom_path = MODEL_DIR / "anomaly_detector.joblib"

    if os.path.exists(pipe_path) and os.path.exists(bin_path):
        pipeline = SOCPreprocessingPipeline.load(str(pipe_path))
        binary_model = SOCTreatClassifier.load(str(bin_path))
        if os.path.exists(multi_path):
            multiclass_model = SOCTreatClassifier.load(str(multi_path))
        if os.path.exists(anom_path):
            anomaly_detector = NetworkAnomalyDetector.load(str(anom_path))
        explainability_engine = SOCExplainabilityEngine(binary_model, pipeline.get_feature_names())
    else:
        # Train inline if models don't exist yet
        from src.models.train import train_and_evaluate_all
        train_and_evaluate_all()
        pipeline = SOCPreprocessingPipeline.load(str(pipe_path))
        binary_model = SOCTreatClassifier.load(str(bin_path))
        multiclass_model = SOCTreatClassifier.load(str(multi_path))
        anomaly_detector = NetworkAnomalyDetector.load(str(anom_path))
        explainability_engine = SOCExplainabilityEngine(binary_model, pipeline.get_feature_names())

@app.get("/health")
def health():
    return {
        "status": "online",
        "models_loaded": pipeline is not None and binary_model is not None,
        "active_alerts": len(active_alerts_queue),
        "active_incidents": len(active_incidents_store)
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(telemetry: TelemetryRecord):
    if not binary_model or not pipeline:
        raise HTTPException(status_code=500, detail="Models not loaded.")

    data_dict = telemetry.model_dump() if hasattr(telemetry, "model_dump") else telemetry.dict()
    df = pd.DataFrame([data_dict])
    X = pipeline.transform(df)

    # Binary prediction
    bin_pred = int(binary_model.predict(X)[0])
    bin_probs = binary_model.predict_proba(X)[0]
    confidence = float(bin_probs[1] if len(bin_probs) > 1 else bin_probs[0])

    # Multiclass prediction
    attack_cat = "Normal"
    if bin_pred == 1 and multiclass_model:
        multi_pred = int(multiclass_model.predict(X)[0])
        attack_cat = ATTACK_CLASSES[multi_pred] if multi_pred < len(ATTACK_CLASSES) else "Exploits"

    # Anomaly score
    anomaly_score = float(anomaly_detector.predict_anomaly_score(X)[0]) if anomaly_detector else 50.0

    # Threat Score
    threat_info = scoring_engine.calculate_score(
        ml_confidence=confidence,
        anomaly_score=anomaly_score,
        attack_category=attack_cat
    )

    alert_item = data_dict.copy()
    alert_item.update({
        "attack_cat": attack_cat,
        "threat_score": threat_info["threat_score"],
        "risk_level": threat_info["risk_level"],
        "confidence": confidence,
        "timestamp": pd.Timestamp.now()
    })
    active_alerts_queue.append(alert_item)

    return PredictionResponse(
        is_malicious=bin_pred == 1,
        label="Malicious" if bin_pred == 1 else "Normal",
        attack_category=attack_cat,
        confidence=round(confidence, 4),
        threat_score=threat_info["threat_score"],
        risk_level=threat_info["risk_level"],
        anomaly_score=round(anomaly_score, 1)
    )

@app.post("/anomaly", response_model=AnomalyResponse)
def anomaly(telemetry: TelemetryRecord):
    if not anomaly_detector or not pipeline:
        raise HTTPException(status_code=500, detail="Anomaly Detector not loaded.")
    data_dict = telemetry.model_dump() if hasattr(telemetry, "model_dump") else telemetry.dict()
    df = pd.DataFrame([data_dict])
    X = pipeline.transform(df)
    explanation = anomaly_detector.explain_anomaly(X[0], feature_names=pipeline.get_feature_names())
    return AnomalyResponse(**explanation)

@app.post("/score")
def score(req: ThreatScoreRequest):
    return scoring_engine.calculate_score(
        ml_confidence=req.ml_confidence,
        anomaly_score=req.anomaly_score,
        attack_category=req.attack_category,
        asset_criticality=req.asset_criticality,
        correlated_events_count=req.correlated_events_count
    )

@app.post("/correlate")
def correlate(req: CorrelateRequest):
    alerts_to_correlate = req.alerts if req.alerts else active_alerts_queue
    results = correlation_engine.correlate_alerts(alerts_to_correlate)
    global active_incidents_store
    active_incidents_store = results["incidents"]
    return results

@app.post("/incident")
def incident(req: IncidentRequest):
    return incident_assistant.generate_incident_report(req.incident)

@app.get("/alerts")
def get_alerts():
    return {"alerts": active_alerts_queue[-50:]}

@app.get("/incidents")
def get_incidents():
    if not active_incidents_store and active_alerts_queue:
        corr_res = correlation_engine.correlate_alerts(active_alerts_queue)
        return corr_res
    return {"incidents": active_incidents_store}
