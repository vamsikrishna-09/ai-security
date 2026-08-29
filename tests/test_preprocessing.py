"""
Pytest Test Suite for Preprocessing & Feature Engineering.
"""

import pandas as pd
import numpy as np
from src.preprocessing.pipeline import SOCPreprocessingPipeline
from src.features.engineer import NetworkFeatureEngineer

def test_feature_engineer():
    engineer = NetworkFeatureEngineer()
    df_raw = pd.DataFrame([{
        "sbytes": 1000, "dbytes": 4000, "spkts": 10, "dpkts": 20,
        "sload": 50000.0, "dload": 200000.0, "smean": 100, "dmean": 200,
        "ct_dst_src_ltm": 5, "ct_srv_dst": 10, "synack": 0.01, "ackdat": 0.02
    }])
    df_eng = engineer.transform(df_raw)
    
    assert "byte_ratio" in df_eng.columns
    assert "packet_ratio" in df_eng.columns
    assert "load_ratio" in df_eng.columns
    assert "connection_density" in df_eng.columns
    assert df_eng["byte_ratio"].iloc[0] == 1000 / (1000 + 4000 + 1)

def test_preprocessing_pipeline_fit_transform():
    pipeline = SOCPreprocessingPipeline()
    df_sample = pd.DataFrame([{
        "dur": 0.5, "proto": "tcp", "service": "http", "state": "FIN",
        "spkts": 10, "dpkts": 8, "sbytes": 1200, "dbytes": 4500, "rate": 50.0,
        "sttl": 62, "dttl": 60, "sload": 15000.0, "dload": 50000.0, "sloss": 0, "dloss": 0,
        "sinpkt": 5.0, "dinpkt": 5.0, "sjit": 10.0, "djit": 10.0, "swin": 255, "stcpb": 1000,
        "dtcpb": 1000, "dwin": 255, "tcprtt": 0.05, "synack": 0.02, "ackdat": 0.03,
        "smean": 120, "dmean": 500, "trans_depth": 1, "response_body_len": 2000,
        "ct_srv_src": 5, "ct_state_ttl": 1, "ct_dst_ltm": 5, "ct_src_dport_ltm": 5,
        "ct_dst_sport_ltm": 5, "ct_dst_src_ltm": 5, "is_ftp_login": 0, "ct_ftp_cmd": 0,
        "ct_flw_http_mthd": 1, "ct_src_ltm": 5, "ct_srv_dst": 5, "is_sm_ips_ports": 0,
        "attack_cat": "Normal", "label": 0
    }])
    X = pipeline.fit_transform(df_sample)
    assert X.shape[0] == 1
    assert X.shape[1] > 20
