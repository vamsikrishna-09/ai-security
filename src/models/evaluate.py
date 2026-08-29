"""
Evaluation Metrics & Latency Profiling Engine for Machine Learning Detection Models.
"""

import time
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, precision_recall_curve, auc, confusion_matrix,
    classification_report
)

def evaluate_classifier_performance(
    model, X_test: np.ndarray, y_test: np.ndarray, model_name: str = "Model", is_multiclass: bool = False
) -> Dict[str, Any]:
    """
    Computes comprehensive cybersecurity evaluation metrics:
    Accuracy, Precision, Recall, F1, Macro-F1, Weighted-F1, ROC-AUC, PR-AUC,
    False Positive Rate (FPR), False Negative Rate (FNR), and Inference Latency.
    """
    start_time = time.time()
    y_pred = model.predict(X_test)
    end_time = time.time()
    
    latency_ms = ((end_time - start_time) / len(X_test)) * 1000.0 if len(X_test) > 0 else 0.0

    # Probabilities if supported
    y_prob = None
    if hasattr(model, "predict_proba"):
        try:
            y_prob = model.predict_proba(X_test)
        except Exception:
            pass

    acc = accuracy_score(y_test, y_pred)

    if not is_multiclass:
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        macro_f1 = f1
        weighted_f1 = f1
        
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        roc_auc = 0.0
        pr_auc = 0.0
        if y_prob is not None:
            prob_pos = y_prob[:, 1] if y_prob.ndim == 2 and y_prob.shape[1] > 1 else y_prob
            try:
                roc_auc = roc_auc_score(y_test, prob_pos)
                precision_pts, recall_pts, _ = precision_recall_curve(y_test, prob_pos)
                pr_auc = auc(recall_pts, precision_pts)
            except Exception:
                pass
    else:
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1
        
        cm = confusion_matrix(y_test, y_pred)
        # Multiclass macro FPR/FNR
        fp_sum = cm.sum(axis=0) - np.diag(cm)
        fn_sum = cm.sum(axis=1) - np.diag(cm)
        tp_sum = np.diag(cm)
        tn_sum = cm.sum() - (fp_sum + fn_sum + tp_sum)
        
        fpr = np.mean(fp_sum / (fp_sum + tn_sum + 1e-6))
        fnr = np.mean(fn_sum / (fn_sum + tp_sum + 1e-6))

        roc_auc = 0.0
        pr_auc = 0.0
        if y_prob is not None:
            try:
                roc_auc = roc_auc_score(y_test, y_prob, multi_class="ovr")
            except Exception:
                pass

    return {
        "Model": model_name,
        "Accuracy": float(acc),
        "Precision": float(prec),
        "Recall": float(rec),
        "F1-Score": float(f1),
        "Macro-F1": float(macro_f1),
        "Weighted-F1": float(weighted_f1),
        "ROC-AUC": float(roc_auc),
        "PR-AUC": float(pr_auc),
        "FPR": float(fpr),
        "FNR": float(fnr),
        "Latency_ms_per_sample": float(latency_ms),
        "Confusion_Matrix": cm.tolist() if hasattr(cm, "tolist") else []
    }

def print_evaluation_comparison(metrics_list: List[Dict[str, Any]]) -> pd.DataFrame:
    """Formats evaluation metrics into a clean, comparative DataFrame."""
    df = pd.DataFrame(metrics_list)
    cols = ["Model", "Accuracy", "Precision", "Recall", "Macro-F1", "Weighted-F1", "ROC-AUC", "FPR", "FNR", "Latency_ms_per_sample"]
    present_cols = [c for c in cols if c in df.columns]
    return df[present_cols]
