"""
Pytest Test Suite for FastAPI Endpoints.
"""

from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)

def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "online"

def test_score_endpoint():
    with TestClient(app) as client:
        payload = {
            "ml_confidence": 0.9,
            "anomaly_score": 75.0,
            "attack_category": "DoS",
            "asset_criticality": 1.0,
            "correlated_events_count": 2
        }
        response = client.post("/score", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "threat_score" in data
        assert "risk_level" in data

def test_predict_endpoint():
    with TestClient(app) as client:
        payload = {
            "dur": 12.5, "proto": "tcp", "service": "http", "state": "FIN",
            "spkts": 45, "dpkts": 50, "sbytes": 5000, "dbytes": 45000,
            "rate": 120.0, "sttl": 62, "dttl": 60, "sload": 200000.0,
            "dload": 1000000.0, "sloss": 1, "dloss": 2, "sinpkt": 2.0,
            "dinpkt": 2.0, "sjit": 5.0, "djit": 5.0, "swin": 255,
            "stcpb": 50000, "dtcpb": 50000, "dwin": 255, "tcprtt": 0.04,
            "synack": 0.02, "ackdat": 0.02, "smean": 110, "dmean": 900,
            "trans_depth": 1, "response_body_len": 5000, "ct_srv_src": 4,
            "ct_state_ttl": 1, "ct_dst_ltm": 3, "ct_src_dport_ltm": 3,
            "ct_dst_sport_ltm": 3, "ct_dst_src_ltm": 3, "is_ftp_login": 0,
            "ct_ftp_cmd": 0, "ct_flw_http_mthd": 1, "ct_src_ltm": 3,
            "ct_srv_dst": 4, "is_sm_ips_ports": 0
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "is_malicious" in data
        assert "threat_score" in data
        assert "risk_level" in data
        assert "confidence" in data

def test_anomaly_endpoint():
    with TestClient(app) as client:
        payload = {
            "dur": 0.5, "proto": "tcp", "service": "http", "state": "FIN",
            "spkts": 10, "dpkts": 8, "sbytes": 1000, "dbytes": 2000,
            "rate": 50.0, "sttl": 62, "dttl": 60, "sload": 15000.0,
            "dload": 50000.0, "sloss": 0, "dloss": 0, "sinpkt": 5.0,
            "dinpkt": 5.0, "sjit": 10.0, "djit": 10.0, "swin": 255,
            "stcpb": 1000, "dtcpb": 1000, "dwin": 255, "tcprtt": 0.05,
            "synack": 0.02, "ackdat": 0.03, "smean": 120, "dmean": 500,
            "trans_depth": 1, "response_body_len": 2000, "ct_srv_src": 5,
            "ct_state_ttl": 1, "ct_dst_ltm": 5, "ct_src_dport_ltm": 5,
            "ct_dst_sport_ltm": 5, "ct_dst_src_ltm": 5, "is_ftp_login": 0,
            "ct_ftp_cmd": 0, "ct_flw_http_mthd": 1, "ct_src_ltm": 5,
            "ct_srv_dst": 5, "is_sm_ips_ports": 0
        }
        response = client.post("/anomaly", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "anomaly_score" in data
        assert "is_anomalous" in data

def test_correlate_and_incident_endpoints():
    with TestClient(app) as client:
        alerts = [
            {"src_ip": "192.168.1.100", "dst_ip": "10.0.0.5", "attack_cat": "Reconnaissance", "threat_score": 45.0},
            {"src_ip": "192.168.1.100", "dst_ip": "10.0.0.5", "attack_cat": "Exploits", "threat_score": 85.0}
        ]
        corr_resp = client.post("/correlate", json={"alerts": alerts})
        assert corr_resp.status_code == 200
        corr_data = corr_resp.json()
        assert corr_data["total_incidents"] == 1

        inc = corr_data["incidents"][0]
        inc_resp = client.post("/incident", json={"incident": inc})
        assert inc_resp.status_code == 200
        report = inc_resp.json()
        assert "executive_summary" in report
        assert "containment_playbook" in report
        assert len(report["containment_playbook"]) > 0
