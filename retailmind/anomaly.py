"""Unsupervised RFM outlier screening (not fraud classification)."""
from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from retailmind.segmentation import RFM_FEATURES, SEED


def detect_anomalies(rfm: pd.DataFrame, x: np.ndarray) -> tuple[pd.DataFrame, dict]:
    if len(rfm) != len(x):
        raise ValueError("RFM row count does not match transformed features.")
    started = perf_counter()
    model = IsolationForest(n_estimators=200, contamination=.02, random_state=SEED, n_jobs=1)
    model.fit(x)
    predictions = model.predict(x)
    abnormality = -model.score_samples(x)
    decision = model.decision_function(x)
    elapsed = perf_counter() - started
    result = rfm.copy()
    result["AnomalyScore"] = abnormality
    result["DecisionScore"] = decision
    result["IsAnomaly"] = predictions == -1
    # Descriptive feature context only; not an Isolation Forest feature attribution.
    extreme = np.abs(x).argmax(axis=1)
    result["LargestDeviationFeature"] = [RFM_FEATURES[index] for index in extreme]
    result["LargestDeviationZ"] = x[np.arange(len(x)), extreme]
    result = result.sort_values(["AnomalyScore", "CustomerID"], ascending=[False, True]).reset_index(drop=True)
    result.insert(0, "AnomalyRank", np.arange(1, len(result) + 1))
    flagged = result.loc[result["IsAnomaly"]]
    normal = result.loc[~result["IsAnomaly"]]
    summary = {
        "algorithm": "Isolation Forest",
        "parameters": {"n_estimators": 200, "contamination": .02, "random_state": SEED, "n_jobs": 1},
        "feature_order": RFM_FEATURES,
        "score_definition": "AnomalyScore = negative sklearn score_samples: higher is more unusual; DecisionScore < 0 is flagged.",
        "threshold_score": float(-model.offset_),
        "fit_and_score_seconds": round(elapsed, 6),
        "customers": len(result),
        "flagged_customers": len(flagged),
        "flagged_share": float(len(flagged) / len(result)),
        "flagged_rfm_medians": {key: float(value) for key, value in flagged[RFM_FEATURES].median().items()},
        "other_rfm_medians": {key: float(value) for key, value in normal[RFM_FEATURES].median().items()},
        "top_anomalies": flagged.head(10)[["CustomerID", *RFM_FEATURES, "AnomalyScore", "LargestDeviationFeature", "LargestDeviationZ"]].to_dict(orient="records"),
        "limitations": "Contamination is an assumed 2% screening/review budget, not observed fraud prevalence. RFM anomalies, including legitimate wholesale or dormant customers, are not verified fraud. LargestDeviationFeature is descriptive, not a model attribution.",
    }
    return result, summary

