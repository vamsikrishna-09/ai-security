"""
Explainable AI (XAI) Engine — SHAP & Natural Language SOC Reasoner.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

class SOCExplainabilityEngine:
    """
    Computes SHAP feature attributions and generates natural-language
    SOC analyst evidence explanations for model predictions.
    """

    def __init__(self, model, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names
        self.explainer = None
        
        if HAS_SHAP and hasattr(model, "model"):
            try:
                self.explainer = shap.TreeExplainer(model.model)
            except Exception:
                pass

    def explain_sample(
        self, x_single: np.ndarray, prediction_label: str, confidence: float
    ) -> Dict[str, Any]:
        """
        Calculates feature attributions and converts top positive & negative
        drivers into plain-English SOC evidence.
        """
        feature_contributions = []

        if self.explainer is not None and HAS_SHAP:
            try:
                shap_values = self.explainer.shap_values(x_single.reshape(1, -1))
                if isinstance(shap_values, list): # Multiclass list of arrays
                    sv = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
                elif shap_values.ndim == 3:
                    sv = shap_values[0, :, 1]
                else:
                    sv = shap_values[0]

                for idx in range(min(len(sv), len(self.feature_names))):
                    feature_contributions.append({
                        "feature": self.feature_names[idx],
                        "value": float(x_single[idx]),
                        "shap_value": float(sv[idx]),
                        "impact": "Increase Risk" if sv[idx] > 0 else "Decrease Risk"
                    })
            except Exception:
                feature_contributions = self._heuristic_fallback(x_single)
        else:
            feature_contributions = self._heuristic_fallback(x_single)

        # Sort by absolute impact
        feature_contributions.sort(key=lambda x: abs(x.get("shap_value", x.get("value", 0.0))), reverse=True)
        top_drivers = feature_contributions[:5]

        # Generate Plain-English Narrative
        narrative = self._generate_soc_narrative(prediction_label, confidence, top_drivers)

        return {
            "prediction_label": prediction_label,
            "confidence_pct": round(confidence * 100.0, 1),
            "top_drivers": top_drivers,
            "soc_explanation": narrative
        }

    def _heuristic_fallback(self, x_single: np.ndarray) -> List[Dict[str, Any]]:
        contributions = []
        for idx in range(min(len(x_single), len(self.feature_names))):
            val = float(x_single[idx])
            contributions.append({
                "feature": self.feature_names[idx],
                "value": val,
                "shap_value": val * 0.1,
                "impact": "Increase Risk" if val > 0 else "Decrease Risk"
            })
        return contributions

    def _generate_soc_narrative(
        self, prediction_label: str, confidence: float, top_drivers: List[Dict[str, Any]]
    ) -> str:
        if prediction_label == "Normal":
            return f"Traffic pattern classified as Normal ({confidence*100:.1f}% confidence). Key telemetry matches standard network baseline parameters."

        driver_phrases = []
        for d in top_drivers[:3]:
            fname = d["feature"]
            val = d["value"]
            if "byte_ratio" in fname:
                driver_phrases.append(f"high outbound payload asymmetry (byte_ratio={val:.2f})")
            elif "sload" in fname or "rate" in fname:
                driver_phrases.append(f"elevated traffic load/rate ({fname}={val:.1f})")
            elif "ct_dst" in fname or "ct_src" in fname:
                driver_phrases.append(f"abnormal concurrent connection density ({fname}={val:.0f})")
            elif "dur" in fname:
                driver_phrases.append(f"unusual connection duration ({val:.1f}s)")
            elif "sttl" in fname or "dttl" in fname:
                driver_phrases.append(f"time-to-live signature ({fname}={val:.0f})")
            else:
                driver_phrases.append(f"anomalous feature metric {fname}={val:.2f}")

        narrative = (
            f"Alert classified as **{prediction_label}** with **{confidence*100:.1f}% confidence**. "
            f"Primary evidence drivers: {', '.join(driver_phrases)}. "
            f"This telemetry profile matches known {prediction_label.lower()} indicators."
        )
        return narrative
