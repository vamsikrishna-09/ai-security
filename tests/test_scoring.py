"""
Pytest Test Suite for Threat Scoring & Alert Correlation.
"""

from datetime import datetime, timedelta
from src.scoring.threat_score import ThreatScoringEngine
from src.correlation.engine import AlertCorrelationEngine

def test_threat_scoring():
    engine = ThreatScoringEngine()
    result = engine.calculate_score(
        ml_confidence=0.95,
        anomaly_score=85.0,
        attack_category="Exploits",
        asset_criticality=1.0,
        correlated_events_count=3
    )

    assert result["threat_score"] >= 75.0
    assert result["risk_level"] in ["High", "Critical"]
    assert result["is_prioritized"] is True

def test_alert_correlation():
    engine = AlertCorrelationEngine(time_window_minutes=15)
    now = datetime.now()
    alerts = [
        {"src_ip": "192.168.1.100", "dst_ip": "10.0.0.5", "attack_cat": "Reconnaissance", "threat_score": 40.0, "timestamp": now},
        {"src_ip": "192.168.1.100", "dst_ip": "10.0.0.5", "attack_cat": "Exploits", "threat_score": 85.0, "timestamp": now + timedelta(minutes=2)},
        {"src_ip": "192.168.1.100", "dst_ip": "10.0.0.5", "attack_cat": "Backdoor", "threat_score": 95.0, "timestamp": now + timedelta(minutes=5)}
    ]

    res = engine.correlate_alerts(alerts)
    assert res["total_raw_alerts"] == 3
    assert res["total_incidents"] == 1
    assert res["alert_reduction_rate"] > 60.0
    inc = res["incidents"][0]
    assert inc["severity"] == "Critical"
    assert len(inc["timeline"]) == 3
