"""
AI Incident Assistant & Playbook Generator (Structured Evidence Synthesis).
"""

from typing import Dict, Any, List

class AIIncidentAssistant:
    """
    Synthesizes multi-source security evidence (telemetry, ML inference, anomaly score, correlation timeline)
    into structured, actionable SOC Incident Reports and defensive containment playbooks.
    """

    MITRE_ATTACK_MAPPING = {
        "Reconnaissance": {"id": "T1046", "name": "Network Service Discovery", "tactic": "Reconnaissance"},
        "Exploits": {"id": "T1190", "name": "Exploit Public-Facing Application", "tactic": "Initial Access"},
        "DoS": {"id": "T1498", "name": "Network Denial of Service", "tactic": "Impact"},
        "Backdoor": {"id": "T1059", "name": "Command and Scripting Interpreter", "tactic": "Execution"},
        "Shellcode": {"id": "T1055", "name": "Process Injection", "tactic": "Defense Evasion"},
        "Fuzzers": {"id": "T1595", "name": "Active Scanning", "tactic": "Reconnaissance"},
        "Generic": {"id": "T1203", "name": "Exploitation for Client Execution", "tactic": "Execution"},
        "Analysis": {"id": "T1592", "name": "Gather Victim Host Information", "tactic": "Reconnaissance"},
        "Worms": {"id": "T1080", "name": "Taint Shared Content", "tactic": "Lateral Movement"}
    }

    def generate_incident_report(self, incident: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generates structured AI Incident Report separating:
        1. Observed Telemetry (Raw Facts)
        2. Model Inference (AI Predictions)
        3. Defensive Recommendations (Playbooks)
        """
        inc_id = incident.get("incident_id", "INC-001")
        severity = incident.get("severity", "Medium")
        score = incident.get("overall_threat_score", 65.0)
        src_ip = incident.get("source_ip", "192.168.1.105")
        dst_ip = incident.get("destination_ip", "10.0.0.5")
        attack_cats = incident.get("attack_categories", ["Generic"])
        timeline = incident.get("timeline", [])

        primary_attack = attack_cats[0] if attack_cats else "Generic"
        mitre_info = self.MITRE_ATTACK_MAPPING.get(primary_attack, {"id": "T1059", "name": "Generic Exploitation", "tactic": "Execution"})

        # 1. Executive Summary
        exec_summary = (
            f"Incident {inc_id} ({severity} Risk, Score {score}/100): "
            f"Detected multi-stage {primary_attack} campaign originating from {src_ip} targeting asset {dst_ip}. "
            f"Correlated {len(timeline)} sequential security events spanning kill-chain stages."
        )

        # 2. What Happened (Plain-English)
        what_happened = (
            f"Between {incident.get('start_time', 'N/A')} and {incident.get('end_time', 'N/A')}, host {src_ip} "
            f"initiated high-frequency network requests against target {dst_ip}. "
            f"Machine learning classification and anomaly detection identified patterns associated with {', '.join(attack_cats)}. "
            f"Threat score elevated to {score}/100 due to persistent connection density and abnormal protocol state transitions."
        )

        # 3. Evidence Matrix
        observed_evidence = [
            f"Source IP: {src_ip} | Destination IP: {dst_ip}",
            f"Total Correlated Events: {len(timeline)}",
            f"Target Subnet Activity: {incident.get('campaign_title', 'Multi-stage Campaign')}"
        ]

        model_inferences = [
            f"Multiclass Classification: {primary_attack} (Severity Weight: {score/100:.2f})",
            f"Unified Threat Score: {score}/100 [{severity} Triage Category]",
            f"MITRE ATT&CK Mapping: {mitre_info['id']} - {mitre_info['name']} ({mitre_info['tactic']})"
        ]

        # 4. Investigation Steps
        investigation_steps = [
            f"1. Extract PCAP capture for target host {dst_ip} around timestamps {incident.get('start_time', 'N/A')}.",
            f"2. Inspect host security logs on {dst_ip} for unauthorized process creation or shell spawn.",
            f"3. Verify netflow logs from firewall for outbound connections initiated by {dst_ip} to suspicious external IPs.",
            f"4. Query Threat Intelligence feeds for IP reputation of {src_ip}."
        ]

        # 5. Recommended Containment Playbook
        containment_playbook = [
            f"1. Apply temporary firewall drop rule for source IP {src_ip} on perimeter gateway.",
            f"2. Isolate target asset {dst_ip} to triage VLAN to prevent lateral movement.",
            f"3. Terminate active TCP sessions associated with target ports.",
            f"4. Initiate full endpoint EDR scan on target system {dst_ip}."
        ]

        return {
            "incident_id": inc_id,
            "title": f"Incident Report: {inc_id} - {primary_attack} on {dst_ip}",
            "severity": severity,
            "threat_score": score,
            "executive_summary": exec_summary,
            "what_happened": what_happened,
            "affected_assets": [dst_ip, src_ip],
            "mitre_attack": mitre_info,
            "evidence": {
                "observed_telemetry": observed_evidence,
                "model_inferences": model_inferences
            },
            "investigation_checklist": investigation_steps,
            "containment_playbook": containment_playbook
        }
