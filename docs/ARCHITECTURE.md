# Deep Technical Architecture — AI SOC Security Operations Assistant

## Overview
The AI SOC Assistant is a multi-tier threat detection, alert correlation, explainability, and incident response architecture designed to convert thousands of raw network telemetry streams into a concise set of prioritized, explainable security incident campaigns.

---

## Technical Pipeline Components

```
Telemetry Ingestion ──► Feature Engineering ──► Ensemble Classifiers + Isolation Forest
                                                          │
                                                          ▼
Incident Assistant ◄── Explainability (SHAP) ◄── Alert Correlation & Threat Scoring Engine (0-100)
        │
        ▼
Streamlit SOC Analyst Dashboard & FastAPI REST Interface
```

### 1. Telemetry Preprocessing & Feature Engineering
- **Encoding & Scaling**: Frequency/One-Hot encoding for network protocols (`proto`), services (`service`), and TCP connection states (`state`). Robust standardization fitted strictly on training telemetry to eliminate data leakage.
- **Cybersecurity Derived Metrics**:
  - `byte_ratio`: Payload asymmetry ratio ($\frac{sbytes}{sbytes + dbytes + 1}$)
  - `packet_ratio`: Packet directional asymmetry ($\frac{spkts}{spkts + dpkts + 1}$)
  - `load_ratio`: Flow transmission load ratio ($\frac{sload}{dload + 1}$)
  - `connection_density`: Target host multi-connection density ($\frac{ct\_dst\_src\_ltm}{ct\_srv\_dst + 1}$)
  - `tcp_setup_delay`: SYN-ACK latency sum (`synack + ackdat`)

### 2. Dual AI Detection Engine
- **Supervised Multi-class Classification**: Gradient Boosted Trees (LightGBM/XGBoost) and Random Forest trained on 10 UNSW-NB15 attack categories (Normal, Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoor, Shellcode, Worms).
- **Unsupervised Anomaly Detection**: Isolation Forest scoring continuous behavioral deviations from 0.0 to 100.0.

### 3. Unified Threat Scoring Engine
Normalized 0–100 unified threat score formula:
$$\text{ThreatScore} = \min\left(100.0, \, \left(w_1 \cdot \text{ML\_Score} + w_2 \cdot \text{Anomaly\_Score} + w_3 \cdot \text{Severity} + w_4 \cdot \text{Correlation\_Boost}\right) \times \text{Asset\_Criticality}\right)$$

### 4. Graph & Temporal Alert Correlation Engine
- **Sliding Window**: Correlates alerts across 15-minute temporal sliding windows.
- **Spatial Subnet Graph**: Links events sharing Source IP, Target IP, or Subnet.
- **Alert Fatigue Reduction**: Achieves $>80\%$ reduction in raw alerts.

### 5. SHAP & Natural Language Explainability
- Exact Shapley value attributions via TreeExplainer.
- Domain-specific narrative conversion translating raw metrics into clear SOC evidence.
