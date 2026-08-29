"""
Reusable Plotly Visualization Components for Streamlit Dashboard.
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from typing import List, Dict, Any

def create_threat_gauge(score: float, title: str = "Unified Threat Gauge"):
    """Renders a gauge chart for threat score (0-100)."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'color': "#58a6ff", 'size': 18}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#c9d1d9"},
            'bar': {'color': "#38bdf8"},
            'bgcolor': "#161b22",
            'steps': [
                {'range': [0, 25], 'color': "#1e293b"},
                {'range': [25, 50], 'color': "#14532d"},
                {'range': [50, 75], 'color': "#713f12"},
                {'range': [75, 90], 'color': "#7c2d12"},
                {'range': [90, 100], 'color': "#7f1d1d"}
            ]
        }
    ))
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font={'color': "#c9d1d9"}, height=240, margin=dict(l=10, r=10, t=30, b=10))
    return fig

def create_attack_category_pie(df_alerts: pd.DataFrame):
    """Renders attack category distribution pie chart."""
    if df_alerts.empty or "attack_cat" not in df_alerts.columns:
        fig = px.pie(title="No Alerts Data")
        return fig

    counts = df_alerts["attack_cat"].value_counts().reset_index()
    counts.columns = ["Attack Category", "Count"]

    fig = px.pie(
        counts, names="Attack Category", values="Count",
        title="Detected Attack Categories",
        color_discrete_sequence=px.colors.sequential.Darkmint
    )
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color': "#c9d1d9"}, height=280)
    return fig

def create_pca_cluster_scatter(scatter_points: List[Dict[str, Any]]):
    """Renders 2D PCA/UMAP behavioral scatter plot."""
    if not scatter_points:
        return px.scatter(title="No Clustering Data")

    df = pd.DataFrame(scatter_points)
    fig = px.scatter(
        df, x="x", y="y", color="kmeans_cluster", symbol="is_outlier",
        hover_data=["true_category", "is_outlier"],
        title="Behavioral Telemetry Clusters (2D PCA Projection)",
        color_continuous_scale=px.colors.sequential.Viridis
    )
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#161b22', font={'color': "#c9d1d9"}, height=400)
    return fig

def create_shap_bar_chart(top_drivers: List[Dict[str, Any]]):
    """Renders SHAP feature attribution bar chart."""
    if not top_drivers:
        return px.bar(title="No Attribution Data")

    df = pd.DataFrame(top_drivers)
    df["shap_val"] = df.get("shap_value", df["value"])

    fig = px.bar(
        df, x="shap_val", y="feature", orientation="h",
        color="impact",
        title="Top Feature Contributions (SHAP Values)",
        color_discrete_map={"Increase Risk": "#ef4444", "Decrease Risk": "#22c55e"}
    )
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#161b22', font={'color': "#c9d1d9"}, height=320)
    return fig
