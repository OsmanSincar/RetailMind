"""RFM segmentation: K-Means and DBSCAN on a common transformed space."""
from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SEED = 42
RFM_FEATURES = ["Recency", "Frequency", "Monetary"]


def transform_rfm(rfm: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    values = rfm[RFM_FEATURES].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("RFM features must be finite and positive.")
    scaler = StandardScaler()
    return scaler.fit_transform(np.log1p(values)), scaler


def cluster_metrics(x: np.ndarray, labels: np.ndarray) -> dict:
    """Return null metrics and an explicit reason for an invalid population."""
    n = len(labels)
    count = len(np.unique(labels))
    result = {"samples": n, "clusters": count, "silhouette": None, "davies_bouldin": None}
    if not 2 <= count < n:
        return {**result, "status": "undefined: requires 2 to n-1 clusters"}
    with config_context(working_memory=128):
        result["silhouette"] = float(silhouette_score(x, labels))
        result["davies_bouldin"] = float(davies_bouldin_score(x, labels))
    return {**result, "status": "valid"}


def segment_name(row: pd.Series, thresholds: dict[str, float]) -> tuple[str, str]:
    """Business interpretation based on original RFM medians, not cluster IDs."""
    low_recency = row["MedianRecency"] <= thresholds["recency_p50"]
    dormant = row["MedianRecency"] >= thresholds["recency_p75"]
    high = row["MedianFrequency"] >= thresholds["frequency_p75"] and row["MedianMonetary"] >= thresholds["monetary_p75"]
    repeat = row["MedianFrequency"] > thresholds["frequency_p50"] and row["MedianMonetary"] >= thresholds["monetary_p50"]
    if high:
        return ("High-value active", "Retention and loyalty offers") if low_recency else ("High-value at risk", "Prioritize eligible retention outreach")
    if repeat:
        return ("Established repeat", "Relevant repeat-purchase and cross-sell offers") if not dormant else ("Lapsed repeat", "Investigate win-back opportunities")
    if low_recency:
        return "Recent low-engagement", "Encourage a second purchase or relevant discovery"
    if dormant:
        return "Dormant low-engagement", "Low-cost reactivation experiments; avoid over-contact"
    if row["MedianFrequency"] < thresholds["frequency_p50"]:
        return "Cooling one-time buyers", "Test a relevant return-purchase message"
    return "Occasional repeat buyers", "Test relevant engagement without assuming loyalty"


def profile_clusters(rfm: pd.DataFrame, algorithm: str, labels: np.ndarray, thresholds: dict[str, float]) -> pd.DataFrame:
    profiles = (
        rfm.assign(ClusterID=labels)
        .groupby("ClusterID", as_index=False, sort=True)
        .agg(
            Customers=("CustomerID", "size"),
            MedianRecency=("Recency", "median"),
            MedianFrequency=("Frequency", "median"),
            MedianMonetary=("Monetary", "median"),
            TotalMonetary=("Monetary", "sum"),
        )
    )
    if algorithm == "DBSCAN":
        profiles["IsNoise"] = profiles["ClusterID"].eq(-1)
    else:
        profiles["IsNoise"] = False
    profiles.insert(0, "Algorithm", algorithm)
    profiles["CustomerShare"] = profiles["Customers"] / len(rfm)
    profiles["MonetaryShare"] = profiles["TotalMonetary"] / rfm["Monetary"].sum()
    interpretations = [
        ("Density noise", "Review as unclustered; not automatically an anomaly or fraud")
        if row["IsNoise"] else segment_name(row, thresholds)
        for _, row in profiles.iterrows()
    ]
    profiles["SegmentName"] = [item[0] for item in interpretations]
    profiles["BusinessAction"] = [item[1] for item in interpretations]
    return profiles


def segment_customers(rfm: pd.DataFrame, x: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if len(rfm) != len(x):
        raise ValueError("RFM row count does not match transformed features.")
    thresholds = {
        "recency_p50": float(rfm["Recency"].quantile(.5)),
        "recency_p75": float(rfm["Recency"].quantile(.75)),
        "frequency_p50": float(rfm["Frequency"].quantile(.5)),
        "frequency_p75": float(rfm["Frequency"].quantile(.75)),
        "monetary_p50": float(rfm["Monetary"].quantile(.5)),
        "monetary_p75": float(rfm["Monetary"].quantile(.75)),
    }
    started = perf_counter()
    km = KMeans(n_clusters=4, n_init=10, random_state=SEED)
    k_labels = km.fit_predict(x)
    k_seconds = perf_counter() - started

    # The 90th percentile of the 10-neighbor distance (including self) is a
    # single pre-specified density scale; no score-based hyperparameter search.
    started = perf_counter()
    min_samples = 10
    distances = NearestNeighbors(n_neighbors=min_samples, n_jobs=1).fit(x).kneighbors(x)[0][:, -1]
    eps = float(np.quantile(distances, .90))
    db_labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=1).fit_predict(x)
    db_seconds = perf_counter() - started

    included = db_labels != -1
    k_profile = profile_clusters(rfm, "K-Means", k_labels, thresholds)
    d_profile = profile_clusters(rfm, "DBSCAN", db_labels, thresholds)
    profiles = pd.concat([k_profile, d_profile], ignore_index=True)
    assignments = rfm.copy()
    assignments["KMeansCluster"] = k_labels
    assignments["KMeansSegment"] = assignments["KMeansCluster"].map(k_profile.set_index("ClusterID")["SegmentName"])
    assignments["DBSCANCluster"] = db_labels
    assignments["DBSCANNoise"] = ~included
    assignments["DBSCANSegment"] = assignments["DBSCANCluster"].map(d_profile.set_index("ClusterID")["SegmentName"])
    summary = {
        "transformation": "log1p(Recency, Frequency, Monetary), then StandardScaler fitted on all RFM customers",
        "feature_order": RFM_FEATURES,
        "seed": SEED,
        "customers": len(rfm),
        "profile_thresholds": thresholds,
        "kmeans": {
            "parameters": {"n_clusters": 4, "n_init": 10, "random_state": SEED},
            "fit_seconds": round(k_seconds, 6),
            "all_customers": cluster_metrics(x, k_labels),
            "dbscan_non_noise_customers": cluster_metrics(x[included], k_labels[included]),
            "coverage": 1.0,
            "noise_customers": 0,
        },
        "dbscan": {
            "parameters": {"eps": eps, "eps_rule": "90th percentile of 10-neighbor distances (including self)", "min_samples": min_samples},
            "fit_and_eps_seconds": round(db_seconds, 6),
            "non_noise_customers": cluster_metrics(x[included], db_labels[included]),
            "coverage": float(included.mean()),
            "noise_customers": int((~included).sum()),
            "noise_share": float((~included).mean()),
        },
        "comparison_note": "DBSCAN native metrics exclude noise. Compare its non-noise metrics with K-Means on the exact same included customers, not just K-Means full-coverage scores.",
    }
    return assignments, profiles, summary

