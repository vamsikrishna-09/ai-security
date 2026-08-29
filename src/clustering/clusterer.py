"""
Unsupervised Behavioral Clustering & Dimensionality Reduction Engine.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA

class BehavioralClusterer:
    """
    Groups network events into behavioral clusters using K-Means / DBSCAN
    and generates 2D PCA projections for interactive threat hunting visualization.
    """

    def __init__(self, n_clusters: int = 5, eps: float = 2.5, min_samples: int = 5):
        self.n_clusters = n_clusters
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        self.pca = PCA(n_components=2, random_state=42)
        self.is_fitted = False

    def fit_transform(self, X: np.ndarray, labels_true: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Fits K-Means and PCA, returning cluster assignments and 2D coordinates.
        """
        # PCA 2D Projection
        coords_2d = self.pca.fit_transform(X)

        # KMeans Clustering
        kmeans_labels = self.kmeans.fit_predict(X)

        # DBSCAN Outlier Detection (-1 indicates noise / anomalous outlier)
        dbscan_labels = self.dbscan.fit_predict(X)

        self.is_fitted = True

        scatter_data = []
        for i in range(len(X)):
            scatter_data.append({
                "x": float(coords_2d[i, 0]),
                "y": float(coords_2d[i, 1]),
                "kmeans_cluster": int(kmeans_labels[i]),
                "is_outlier": bool(dbscan_labels[i] == -1),
                "true_category": labels_true[i] if labels_true and i < len(labels_true) else "Unknown"
            })

        explained_var = float(np.sum(self.pca.explained_variance_ratio_)) * 100.0

        return {
            "scatter_points": scatter_data,
            "pca_explained_variance_pct": round(explained_var, 2),
            "n_kmeans_clusters": self.n_clusters,
            "outliers_count": int(np.sum(dbscan_labels == -1)),
            "cluster_summary": self._summarize_clusters(kmeans_labels, labels_true)
        }

    def _summarize_clusters(self, cluster_ids: np.ndarray, labels_true: Optional[List[str]]) -> List[Dict[str, Any]]:
        summary = []
        df_temp = pd.DataFrame({
            "cluster": cluster_ids,
            "category": labels_true if labels_true else ["Unknown"] * len(cluster_ids)
        })

        for cid in range(self.n_clusters):
            c_df = df_temp[df_temp["cluster"] == cid]
            top_cats = c_df["category"].value_counts().head(3).to_dict()
            summary.append({
                "cluster_id": cid,
                "size": len(c_df),
                "dominant_behavior": top_cats
            })

        return summary
