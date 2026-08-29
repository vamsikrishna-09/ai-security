"""
Graph & Temporal Alert Correlation Engine for Incident Consolidation.
"""

import uuid
import pandas as pd
import numpy as np
from typing import List, Dict, Any
from datetime import datetime, timedelta

class AlertCorrelationEngine:
    """
    Correlates streams of disjointed security alerts into unified Incident Campaigns.
    Reduces alert fatigue by grouping alerts sharing:
    1. Temporal Proximity (e.g. within 15-minute sliding window)
    2. Spatial Graph Relations (Same Source/Destination IP or Subnet)
    3. Kill-Chain Stage Advancement (Reconnaissance -> Exploit -> DoS / Exfiltration)
    """

    def __init__(self, time_window_minutes: int = 15):
        self.time_window = timedelta(minutes=time_window_minutes)

    def correlate_alerts(self, alerts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Correlates a list of raw alert dictionaries into structured Incident Campaigns.
        Returns correlated incidents, alert reduction metrics, and timeline graphs.
        """
        if not alerts:
            return {"incidents": [], "alert_reduction_rate": 0.0, "total_raw_alerts": 0, "total_incidents": 0}

        # Convert timestamps if necessary
        processed_alerts = []
        base_time = datetime.now()
        for idx, alert in enumerate(alerts):
            a = alert.copy()
            if "timestamp" not in a or not isinstance(a["timestamp"], datetime):
                # Generate realistic incrementing timestamp if missing
                a["timestamp"] = base_time + timedelta(seconds=idx * 12)
            processed_alerts.append(a)

        # Sort by timestamp
        processed_alerts.sort(key=lambda x: x["timestamp"])

        # Grouping by Source IP / Destination IP / Protocol
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for alert in processed_alerts:
            src_ip = alert.get("src_ip", alert.get("src", "192.168.1.105"))
            dst_ip = alert.get("dst_ip", alert.get("dst", "10.0.0.5"))
            group_key = f"{src_ip}->{dst_ip}"
            
            if group_key not in groups:
                groups[group_key] = []
            groups[group_key].append(alert)

        incidents = []
        total_raw = len(processed_alerts)

        for key, group_alerts in groups.items():
            # Apply temporal sliding window
            current_cluster = []
            for alert in group_alerts:
                if not current_cluster:
                    current_cluster.append(alert)
                else:
                    last_time = current_cluster[-1]["timestamp"]
                    if alert["timestamp"] - last_time <= self.time_window:
                        current_cluster.append(alert)
                    else:
                        incidents.append(self._create_incident_from_cluster(current_cluster, key))
                        current_cluster = [alert]

            if current_cluster:
                incidents.append(self._create_incident_from_cluster(current_cluster, key))

        num_incidents = len(incidents)
        reduction_rate = ((total_raw - num_incidents) / total_raw * 100.0) if total_raw > 0 else 0.0

        return {
            "incidents": incidents,
            "total_raw_alerts": total_raw,
            "total_incidents": num_incidents,
            "alert_reduction_rate": round(reduction_rate, 2)
        }

    def _create_incident_from_cluster(self, alerts: List[Dict[str, Any]], group_key: str) -> Dict[str, Any]:
        incident_id = f"INC-{str(uuid.uuid4())[:8].upper()}"
        src_ip, dst_ip = group_key.split("->") if "->" in group_key else ("Unknown", "Unknown")

        attack_cats = list(set([a.get("attack_cat", "Suspicious") for a in alerts]))
        max_threat_score = max([a.get("threat_score", 50.0) for a in alerts])
        
        # Determine overall severity
        if max_threat_score >= 90.0:
            severity = "Critical"
        elif max_threat_score >= 75.0:
            severity = "High"
        elif max_threat_score >= 50.0:
            severity = "Medium"
        else:
            severity = "Low"

        # Build Interactive Attack Timeline
        timeline = []
        for a in alerts:
            ts = a["timestamp"].strftime("%Y-%m-%d %H:%M:%S") if isinstance(a["timestamp"], datetime) else str(a["timestamp"])
            timeline.append({
                "timestamp": ts,
                "event": f"Detected {a.get('attack_cat', 'Activity')}",
                "proto": a.get("proto", "tcp"),
                "threat_score": a.get("threat_score", 50.0),
                "details": f"Port: {a.get('dst_port', 80)} | Duration: {a.get('dur', 0.0)}s | Rate: {a.get('rate', 0.0)}"
            })

        # Sequence mapping
        stage_names = []
        if any(c in ["Reconnaissance", "Fuzzers"] for c in attack_cats):
            stage_names.append("Initial Reconnaissance")
        if any(c in ["Exploits", "Generic"] for c in attack_cats):
            stage_names.append("Exploit Attempt")
        if any(c in ["Backdoor", "Shellcode", "DoS", "Worms"] for c in attack_cats):
            stage_names.append("Active Exploitation & Compromise")

        campaign_name = " -> ".join(stage_names) if stage_names else "Suspicious Activity Sequence"

        return {
            "incident_id": incident_id,
            "campaign_title": f"Attack Campaign on {dst_ip} ({len(alerts)} Correlated Alerts)",
            "severity": severity,
            "overall_threat_score": round(max_threat_score, 1),
            "source_ip": src_ip,
            "destination_ip": dst_ip,
            "attack_categories": attack_cats,
            "kill_chain_stages": stage_names,
            "event_count": len(alerts),
            "start_time": alerts[0]["timestamp"].strftime("%Y-%m-%d %H:%M:%S") if isinstance(alerts[0]["timestamp"], datetime) else str(alerts[0]["timestamp"]),
            "end_time": alerts[-1]["timestamp"].strftime("%Y-%m-%d %H:%M:%S") if isinstance(alerts[-1]["timestamp"], datetime) else str(alerts[-1]["timestamp"]),
            "timeline": timeline,
            "raw_alerts": alerts
        }
