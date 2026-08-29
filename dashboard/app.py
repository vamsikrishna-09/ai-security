"""
Main Interactive Streamlit SOC Analyst Assistant Dashboard.
"""

import sys
import os
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.config import ATTACK_CLASSES, MODEL_DIR
from src.preprocessing.dataset import UNSWNB15DataLoader
from src.preprocessing.pipeline import SOCPreprocessingPipeline
from src.models.classifier import SOCTreatClassifier
from src.anomaly.detector import NetworkAnomalyDetector
from src.scoring.threat_score import ThreatScoringEngine
from src.correlation.engine import AlertCorrelationEngine
from src.clustering.clusterer import BehavioralClusterer
from src.explainability.explainer import SOCExplainabilityEngine
from src.summarization.incident_assistant import AIIncidentAssistant
from dashboard.styles import DARK_SOC_CSS
from dashboard.components import (
    create_threat_gauge, create_attack_category_pie,
    create_pca_cluster_scatter, create_shap_bar_chart
)

st.set_page_config(
    page_title="AI SOC Security Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(DARK_SOC_CSS, unsafe_allow_html=True)

@st.cache_resource
def load_all_artifacts():
    loader = UNSWNB15DataLoader()
    train_df, test_df = loader.download_or_load()

    pipe_path = MODEL_DIR / "preprocessor.joblib"
    bin_path = MODEL_DIR / "threat_classifier_binary.joblib"
    multi_path = MODEL_DIR / "threat_classifier_multiclass.joblib"
    anom_path = MODEL_DIR / "anomaly_detector.joblib"

    if not (os.path.exists(pipe_path) and os.path.exists(bin_path)):
        from src.models.train import train_and_evaluate_all
        train_and_evaluate_all()

    pipeline = SOCPreprocessingPipeline.load(str(pipe_path))
    binary_clf = SOCTreatClassifier.load(str(bin_path))
    multi_clf = SOCTreatClassifier.load(str(multi_path)) if os.path.exists(multi_path) else None
    anomaly_det = NetworkAnomalyDetector.load(str(anom_path)) if os.path.exists(anom_path) else None

    explainer = SOCExplainabilityEngine(binary_clf, pipeline.get_feature_names())
    scoring_engine = ThreatScoringEngine()
    correlation_engine = AlertCorrelationEngine()
    clusterer = BehavioralClusterer()
    incident_assistant = AIIncidentAssistant()

    return {
        "train_df": train_df,
        "test_df": test_df,
        "pipeline": pipeline,
        "binary_clf": binary_clf,
        "multi_clf": multi_clf,
        "anomaly_det": anomaly_det,
        "explainer": explainer,
        "scoring_engine": scoring_engine,
        "correlation_engine": correlation_engine,
        "clusterer": clusterer,
        "incident_assistant": incident_assistant
    }

art = load_all_artifacts()

# Generate initial baseline alerts batch from test dataset
if "raw_alerts" not in st.session_state:
    sample_df = art["test_df"].head(120).copy()
    X_sample = art["pipeline"].transform(sample_df)

    bin_preds = art["binary_clf"].predict(X_sample)
    bin_probs = art["binary_clf"].predict_proba(X_sample)
    
    alerts = []
    base_time = datetime.now() - timedelta(hours=2)

    for i in range(len(sample_df)):
        row = sample_df.iloc[i]
        is_mal = int(bin_preds[i])
        prob = float(bin_probs[i][1] if len(bin_probs[i]) > 1 else bin_probs[i][0])
        
        cat = str(row.get("attack_cat", "Normal"))
        if is_mal and art["multi_clf"]:
            m_pred = int(art["multi_clf"].predict(X_sample[i:i+1])[0])
            cat = ATTACK_CLASSES[m_pred] if m_pred < len(ATTACK_CLASSES) else "Exploits"

        anom_score = float(art["anomaly_det"].predict_anomaly_score(X_sample[i:i+1])[0]) if art["anomaly_det"] else 50.0

        threat = art["scoring_engine"].calculate_score(
            ml_confidence=prob, anomaly_score=anom_score, attack_category=cat
        )

        alerts.append({
            "alert_id": f"ALT-{1000+i}",
            "timestamp": base_time + timedelta(seconds=i * 45),
            "src_ip": f"192.168.1.{100 + (i % 15)}",
            "dst_ip": f"10.0.0.{5 + (i % 5)}",
            "proto": str(row.get("proto", "tcp")),
            "service": str(row.get("service", "http")),
            "dur": float(row.get("dur", 0.5)),
            "sbytes": int(row.get("sbytes", 500)),
            "dbytes": int(row.get("dbytes", 2000)),
            "rate": float(row.get("rate", 50.0)),
            "attack_cat": cat,
            "is_malicious": is_mal == 1,
            "confidence": round(prob, 3),
            "anomaly_score": round(anom_score, 1),
            "threat_score": threat["threat_score"],
            "risk_level": threat["risk_level"],
            "raw_feature_vector": X_sample[i]
        })

    st.session_state["raw_alerts"] = alerts
    st.session_state["correlated_incidents"] = art["correlation_engine"].correlate_alerts(alerts)

# Header Title
st.title("🛡️ AI SOC Security Operations Assistant")
st.caption("Human-in-the-Loop Network Intrusion Detection, Alert Correlation, SHAP Explainability & Incident Synthesis")

# Sidebar Controls
st.sidebar.image("https://img.icons8.com/shield-with-a-check-mark", width=64)
st.sidebar.header("SOC Operator Controls")
active_tab = st.sidebar.radio(
    "Navigation Views",
    [
        "📊 SOC Overview HUD",
        "🚨 Alert Queue & Triage",
        "🕵️ Incident Campaign View",
        "🔬 Explainability Studio",
        "🌌 Behavioral Clustering",
        "⚡ Stream Simulator"
    ]
)

alerts = st.session_state["raw_alerts"]
incidents = st.session_state["correlated_incidents"]

# ==================== VIEW 1: SOC OVERVIEW ====================
if active_tab == "📊 SOC Overview HUD":
    st.header("Security Operations Center — Overview")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    total_raw = len(alerts)
    crit_count = sum(1 for a in alerts if a["risk_level"] == "Critical")
    high_count = sum(1 for a in alerts if a["risk_level"] == "High")
    med_count = sum(1 for a in alerts if a["risk_level"] == "Medium")
    num_incidents = incidents.get("total_incidents", 0)

    col1.metric("Total Raw Events", total_raw)
    col2.metric("Critical Alerts", crit_count, delta=f"{crit_count/total_raw*100:.1f}%", delta_color="inverse")
    col3.metric("High-Risk Alerts", high_count)
    col4.metric("Medium Alerts", med_count)
    col5.metric("Active Incidents", num_incidents, delta=f"-{incidents.get('alert_reduction_rate', 0)}% Noise", delta_color="normal")

    st.markdown("---")
    g_col, p_col = st.columns([1, 1])

    with g_col:
        avg_score = np.mean([a["threat_score"] for a in alerts]) if alerts else 0.0
        st.plotly_chart(create_threat_gauge(avg_score, title="Average SOC Threat Posture"), use_container_width=True)

    with p_col:
        df_alerts = pd.DataFrame(alerts)
        st.plotly_chart(create_attack_category_pie(df_alerts), use_container_width=True)

    st.subheader("Alert Reduction & Noise Cancellation Metric")
    st.info(
        f"**Alert Fatigue Reduction Rate**: **{incidents.get('alert_reduction_rate', 0)}%**\n\n"
        f"Raw Events Ingested: **{total_raw}** ➡️ Correlated Into **{num_incidents}** Actionable Incident Campaigns."
    )

# ==================== VIEW 2: ALERT QUEUE ====================
elif active_tab == "🚨 Alert Queue & Triage":
    st.header("Active Alert Queue & Triage Table")
    
    # Filter controls
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        sel_severity = st.multiselect("Filter by Severity", ["Critical", "High", "Medium", "Low", "Informational"], default=["Critical", "High", "Medium"])
    with f_col2:
        sel_cat = st.multiselect("Filter by Attack Category", list(set(a["attack_cat"] for a in alerts)), default=list(set(a["attack_cat"] for a in alerts)))
    with f_col3:
        min_score = st.slider("Min Threat Score", 0.0, 100.0, 25.0)

    filtered_alerts = [
        a for a in alerts
        if a["risk_level"] in sel_severity and a["attack_cat"] in sel_cat and a["threat_score"] >= min_score
    ]

    st.markdown(f"**Showing {len(filtered_alerts)} of {len(alerts)} alerts**")
    
    df_disp = pd.DataFrame(filtered_alerts)[
        ["alert_id", "timestamp", "src_ip", "dst_ip", "proto", "attack_cat", "risk_level", "threat_score", "confidence", "anomaly_score"]
    ]
    st.dataframe(df_disp, use_container_width=True)

# ==================== VIEW 3: INCIDENT CAMPAIGNS ====================
elif active_tab == "🕵️ Incident Campaign View":
    st.header("Correlated Incident Campaigns & Attack Timelines")
    
    inc_list = incidents.get("incidents", [])
    if not inc_list:
        st.warning("No correlated incidents found.")
    else:
        selected_inc_id = st.selectbox("Select Incident Campaign to Investigate", [i["incident_id"] for i in inc_list])
        inc_data = next((i for i in inc_list if i["incident_id"] == selected_inc_id), inc_list[0])

        ic1, ic2, ic3 = st.columns(3)
        ic1.metric("Incident Severity", inc_data["severity"])
        ic2.metric("Overall Threat Score", f"{inc_data['overall_threat_score']}/100")
        ic3.metric("Correlated Alerts", inc_data["event_count"])

        st.subheader("Interactive Attack Timeline")
        for step in inc_data["timeline"]:
            st.markdown(f"⏱️ **{step['timestamp']}** — `{step['event']}` | Threat Score: **{step['threat_score']}** | Details: {step['details']}")

        st.markdown("---")
        st.subheader("🤖 AI Incident Assistant Synthesis")
        report = art["incident_assistant"].generate_incident_report(inc_data)

        st.markdown(f"### {report['title']}")
        st.markdown(f"**Executive Summary**: {report['executive_summary']}")
        st.markdown(f"**What Happened**: {report['what_happened']}")

        c_exp1, c_exp2 = st.columns(2)
        with c_exp1:
            st.markdown("#### 📋 Observed Evidence")
            for item in report["evidence"]["observed_telemetry"]:
                st.markdown(f"- {item}")
        with c_exp2:
            st.markdown("#### 🔍 AI Model Inferences")
            for item in report["evidence"]["model_inferences"]:
                st.markdown(f"- {item}")

        st.markdown("#### 🛡️ Actionable Defensive Containment Playbook")
        for step in report["containment_playbook"]:
            st.markdown(f"✅ {step}")

# ==================== VIEW 4: EXPLAINABILITY STUDIO ====================
elif active_tab == "🔬 Explainability Studio":
    st.header("Explainable AI (SHAP & SOC Evidence)")
    
    alert_ids = [a["alert_id"] for a in alerts]
    sel_aid = st.selectbox("Select Alert to Explain", alert_ids)
    alert_obj = next(a for a in alerts if a["alert_id"] == sel_aid)

    x_vec = alert_obj["raw_feature_vector"]
    cat = alert_obj["attack_cat"]
    conf = alert_obj["confidence"]

    explanation = art["explainer"].explain_sample(x_vec, prediction_label=cat, confidence=conf)

    st.subheader(f"Prediction: {cat} (Confidence: {conf*100:.1f}%)")
    st.info(f"**SOC Explanation**: {explanation['soc_explanation']}")

    st.plotly_chart(create_shap_bar_chart(explanation["top_drivers"]), use_container_width=True)

# ==================== VIEW 5: BEHAVIORAL CLUSTERING ====================
elif active_tab == "🌌 Behavioral Clustering":
    st.header("Unsupervised Behavioral Clustering & Threat Hunting")
    
    X_mat = np.array([a["raw_feature_vector"] for a in alerts])
    cats = [a["attack_cat"] for a in alerts]

    res = art["clusterer"].fit_transform(X_mat, labels_true=cats)

    st.markdown(f"**2D PCA Variance Explained**: **{res['pca_explained_variance_pct']}%** | Outliers Detected: **{res['outliers_count']}**")
    st.plotly_chart(create_pca_cluster_scatter(res["scatter_points"]), use_container_width=True)

# ==================== VIEW 6: STREAM SIMULATOR ====================
elif active_tab == "⚡ Stream Simulator":
    st.header("Real-Time Telemetry Stream Replay Simulator")
    st.write("Simulate real-time incoming network telemetry events and observe live correlation.")

    if st.button("🚀 Stream New Telemetry Events Batch"):
        sample_batch = art["test_df"].sample(15).copy()
        X_b = art["pipeline"].transform(sample_batch)
        b_preds = art["binary_clf"].predict(X_b)
        b_probs = art["binary_clf"].predict_proba(X_b)

        new_items = []
        now = datetime.now()
        for idx in range(len(sample_batch)):
            row = sample_batch.iloc[idx]
            is_m = int(b_preds[idx])
            pr = float(b_probs[idx][1] if len(b_probs[idx]) > 1 else b_probs[idx][0])
            cat = str(row.get("attack_cat", "Normal"))
            if is_m and art["multi_clf"]:
                mp = int(art["multi_clf"].predict(X_b[idx:idx+1])[0])
                cat = ATTACK_CLASSES[mp] if mp < len(ATTACK_CLASSES) else "Exploits"

            anom = float(art["anomaly_det"].predict_anomaly_score(X_b[idx:idx+1])[0]) if art["anomaly_det"] else 50.0
            t_info = art["scoring_engine"].calculate_score(ml_confidence=pr, anomaly_score=anom, attack_category=cat)

            new_items.append({
                "alert_id": f"ALT-LIVE-{len(alerts)+idx}",
                "timestamp": now + timedelta(seconds=idx * 5),
                "src_ip": "192.168.1.105",
                "dst_ip": "10.0.0.5",
                "proto": str(row.get("proto", "tcp")),
                "service": str(row.get("service", "http")),
                "dur": float(row.get("dur", 0.5)),
                "sbytes": int(row.get("sbytes", 500)),
                "dbytes": int(row.get("dbytes", 2000)),
                "rate": float(row.get("rate", 50.0)),
                "attack_cat": cat,
                "is_malicious": is_m == 1,
                "confidence": round(pr, 3),
                "anomaly_score": round(anom, 1),
                "threat_score": t_info["threat_score"],
                "risk_level": t_info["risk_level"],
                "raw_feature_vector": X_b[idx]
            })

        st.session_state["raw_alerts"].extend(new_items)
        st.session_state["correlated_incidents"] = art["correlation_engine"].correlate_alerts(st.session_state["raw_alerts"])
        st.success(f"Streamed {len(new_items)} new live network events into SOC Pipeline!")
        st.rerun()
