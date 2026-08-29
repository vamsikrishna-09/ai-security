"""
Cybersecurity Feature Engineering Engine.
"""

import numpy as np
import pandas as pd
from typing import List

class NetworkFeatureEngineer:
    """
    Computes domain-specific cybersecurity feature transformations derived
    from raw network telemetry (packet counts, byte counts, flow rates, TCP flags).
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # 1. Byte & Packet Ratios (Detects exfiltration or asymmetric scanning)
        sbytes = df["sbytes"] if "sbytes" in df.columns else 0.0
        dbytes = df["dbytes"] if "dbytes" in df.columns else 0.0
        spkts = df["spkts"] if "spkts" in df.columns else 1.0
        dpkts = df["dpkts"] if "dpkts" in df.columns else 1.0

        df["byte_ratio"] = sbytes / (sbytes + dbytes + 1.0)
        df["packet_ratio"] = spkts / (spkts + dpkts + 1.0)
        df["total_bytes"] = sbytes + dbytes
        df["total_pkts"] = spkts + dpkts
        df["bytes_per_pkt"] = (sbytes + dbytes) / (spkts + dpkts + 1.0)

        # 2. Traffic Load & Dynamics
        sload = df["sload"] if "sload" in df.columns else 0.0
        dload = df["dload"] if "dload" in df.columns else 0.0
        df["load_ratio"] = sload / (dload + 1.0)

        smean = df["smean"] if "smean" in df.columns else 0.0
        dmean = df["dmean"] if "dmean" in df.columns else 0.0
        df["mean_pkt_diff"] = np.abs(smean - dmean)

        # 3. Connection Density & State Aggregations
        ct_dst_src = df["ct_dst_src_ltm"] if "ct_dst_src_ltm" in df.columns else 0.0
        ct_srv_dst = df["ct_srv_dst"] if "ct_srv_dst" in df.columns else 0.0
        df["connection_density"] = ct_dst_src / (ct_srv_dst + 1.0)

        # 4. TCP Handshake Setup Latency
        synack = df["synack"] if "synack" in df.columns else 0.0
        ackdat = df["ackdat"] if "ackdat" in df.columns else 0.0
        df["tcp_setup_delay"] = synack + ackdat

        return df

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    @property
    def get_engineered_feature_names(self) -> List[str]:
        return [
            "byte_ratio", "packet_ratio", "total_bytes", "total_pkts",
            "bytes_per_pkt", "load_ratio", "mean_pkt_diff",
            "connection_density", "tcp_setup_delay"
        ]
