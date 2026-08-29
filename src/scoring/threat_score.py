"""
Unified Threat Scoring Engine for Prioritizing Telemetry & Alerts.
"""

from typing import Dict, Any, Optional
from src.config import ATTACK_SEVERITY_WEIGHTS, RISK_THRESHOLDS

class ThreatScoringEngine:
    """
    Computes a unified, normalized Threat Score (0.0 to 100.0) combining:
    1. ML Classification Confidence (0-100)
    2. Unsupervised Anomaly Score (0-100)
    3. Attack Category Severity Weight (0-1)
    4. Asset Criticality Multiplier (0.5 to 1.5)
    5. Correlation / Kill-Chain Multi-stage Boost
    """

    def __init__(
        self,
        w_ml: float = 0.35,
        w_anomaly: float = 0.25,
        w_severity: float = 0.25,
        w_correlation: float = 0.15
    ):
        self.w_ml = w_ml
        self.w_anomaly = w_anomaly
        self.w_severity = w_severity
        self.w_correlation = w_correlation

    def calculate_score(
        self,
        ml_confidence: float,
        anomaly_score: float,
        attack_category: str = "Normal",
        asset_criticality: float = 1.0,
        correlated_events_count: int = 1,
        kill_chain_stage: str = "Single Alert"
    ) -> Dict[str, Any]:
        """
        Calculates unified threat score and returns full risk breakdown.
        ml_confidence: 0.0 to 1.0
        anomaly_score: 0.0 to 100.0
        asset_criticality: 0.5 (low), 1.0 (medium/default), 1.5 (crown jewel)
        """
        # Severity score 0 to 100
        sev_weight = ATTACK_SEVERITY_WEIGHTS.get(attack_category, 0.5)
        severity_score = sev_weight * 100.0

        # ML confidence 0 to 100
        ml_score = ml_confidence * 100.0 if ml_confidence <= 1.0 else ml_confidence

        # Correlation boost (multi-stage attacks boost risk score)
        corr_boost = min((correlated_events_count - 1) * 15.0, 30.0)
        if kill_chain_stage in ["Exploit Attempt", "Exfiltration", "Backdoor Command"]:
            corr_boost += 15.0

        # Weighted raw score
        raw_score = (
            (self.w_ml * ml_score) +
            (self.w_anomaly * anomaly_score) +
            (self.w_severity * severity_score) +
            (self.w_correlation * corr_boost)
        )

        # Asset criticality scaling
        final_score = raw_score * asset_criticality
        final_score = min(max(final_score, 0.0), 100.0)

        # Determine Risk Level Category
        risk_level = "Informational"
        for level, (low, high) in RISK_THRESHOLDS.items():
            if low <= final_score <= high:
                risk_level = level
                break

        return {
            "threat_score": round(final_score, 1),
            "risk_level": risk_level,
            "components": {
                "ml_score": round(ml_score, 1),
                "anomaly_score": round(anomaly_score, 1),
                "severity_score": round(severity_score, 1),
                "correlation_boost": round(corr_boost, 1),
                "asset_criticality": asset_criticality
            },
            "is_prioritized": final_score >= 50.0
        }
