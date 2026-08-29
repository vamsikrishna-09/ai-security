"""
Pydantic Schemas for FastAPI Endpoints.
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class TelemetryRecord(BaseModel):
    dur: float = Field(default=0.5, description="Connection duration in seconds")
    proto: str = Field(default="tcp", description="Protocol: tcp, udp, unas, arp, etc.")
    service: str = Field(default="http", description="Service: http, dns, smtp, ftp, ssh, etc.")
    state: str = Field(default="FIN", description="State: FIN, INT, CON, REQ, RST, etc.")
    spkts: int = Field(default=10, description="Source packet count")
    dpkts: int = Field(default=8, description="Destination packet count")
    sbytes: int = Field(default=1200, description="Source bytes")
    dbytes: int = Field(default=4500, description="Destination bytes")
    rate: float = Field(default=50.0, description="Traffic rate")
    sttl: int = Field(default=62, description="Source time to live")
    dttl: int = Field(default=60, description="Destination time to live")
    sload: float = Field(default=15000.0, description="Source bits per second")
    dload: float = Field(default=50000.0, description="Destination bits per second")
    sloss: int = Field(default=0)
    dloss: int = Field(default=0)
    sinpkt: float = Field(default=5.0)
    dinpkt: float = Field(default=5.0)
    sjit: float = Field(default=10.0)
    djit: float = Field(default=10.0)
    swin: int = Field(default=255)
    stcpb: int = Field(default=100000)
    dtcpb: int = Field(default=100000)
    dwin: int = Field(default=255)
    tcprtt: float = Field(default=0.05)
    synack: float = Field(default=0.02)
    ackdat: float = Field(default=0.03)
    smean: int = Field(default=120)
    dmean: int = Field(default=500)
    trans_depth: int = Field(default=1)
    response_body_len: int = Field(default=2000)
    ct_srv_src: int = Field(default=5)
    ct_state_ttl: int = Field(default=1)
    ct_dst_ltm: int = Field(default=5)
    ct_src_dport_ltm: int = Field(default=5)
    ct_dst_sport_ltm: int = Field(default=5)
    ct_dst_src_ltm: int = Field(default=5)
    is_ftp_login: int = Field(default=0)
    ct_ftp_cmd: int = Field(default=0)
    ct_flw_http_mthd: int = Field(default=1)
    ct_src_ltm: int = Field(default=5)
    ct_srv_dst: int = Field(default=5)
    is_sm_ips_ports: int = Field(default=0)
    src_ip: Optional[str] = "192.168.1.105"
    dst_ip: Optional[str] = "10.0.0.5"

class PredictionResponse(BaseModel):
    is_malicious: bool
    label: str
    attack_category: str
    confidence: float
    threat_score: float
    risk_level: str
    anomaly_score: float

class AnomalyResponse(BaseModel):
    anomaly_score: float
    is_anomalous: bool
    top_contributing_features: List[Dict[str, Any]]
    interpretation: str

class ThreatScoreRequest(BaseModel):
    ml_confidence: float = 0.85
    anomaly_score: float = 65.0
    attack_category: str = "Exploits"
    asset_criticality: float = 1.0
    correlated_events_count: int = 3

class CorrelateRequest(BaseModel):
    alerts: List[Dict[str, Any]]

class IncidentRequest(BaseModel):
    incident: Dict[str, Any]
