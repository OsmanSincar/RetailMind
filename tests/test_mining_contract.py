"""Critical validation of Task 002 outputs against the actual Task 001 data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from retailmind.association import compare_tables
from retailmind.segmentation import RFM_FEATURES, cluster_metrics, transform_rfm
from retailmind.source import sha256_file

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MINING = PROCESSED / "mining"


@pytest.fixture(scope="module")
def data():
    names = ("customer_segments", "segment_profiles", "frequent_itemsets", "association_rules", "customer_anomalies")
    result = {name: pd.read_parquet(MINING / f"{name}.parquet") for name in names}
    result["summary"] = json.loads((ROOT / "reports" / "mining_summary.json").read_text(encoding="utf-8"))
    result["rfm"] = pd.read_parquet(PROCESSED / "rfm.parquet")
    result["basket"] = pd.read_parquet(PROCESSED / "invoice_items.parquet")
    return result


def test_mining_source_and_output_identity(data):
    summary = data["summary"]
    assert summary["task001_inputs_unchanged"]
    assert summary["seed"] == 42
    for name, checksum in summary["input_sha256"].items():
        assert sha256_file(PROCESSED / f"{name}.parquet") == checksum
    for name, metadata in summary["outputs"].items():
        assert sha256_file(MINING / f"{name}.parquet") == metadata["sha256"]
        assert len(data[name]) == metadata["rows"]


def test_transformed_rfm_and_assignments(data):
    segments, rfm = data["customer_segments"], data["rfm"]
    assert len(segments) == len(rfm)
    assert segments["CustomerID"].is_unique
    assert segments["KMeansCluster"].nunique() == 4
    assert (segments["DBSCANNoise"] == segments["DBSCANCluster"].eq(-1)).all()
    assert segments[["KMeansSegment", "DBSCANSegment"]].notna().all().all()
    pd.testing.assert_frame_equal(
        segments[["CustomerID", *RFM_FEATURES]].sort_values("CustomerID").reset_index(drop=True),
        rfm[["CustomerID", *RFM_FEATURES]].sort_values("CustomerID").reset_index(drop=True),
        check_dtype=False,
    )
    x, _ = transform_rfm(segments)
    assert np.isfinite(x).all()
    np.testing.assert_allclose(x.mean(axis=0), np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(x.std(axis=0), np.ones(3), atol=1e-12)


def test_profiles_reconcile_and_noise_reported(data):
    segments, profiles = data["customer_segments"], data["segment_profiles"]
    summary = data["summary"]["segmentation"]
    for algorithm in ("K-Means", "DBSCAN"):
        rows = profiles.loc[profiles["Algorithm"].eq(algorithm)]
        assert rows["Customers"].sum() == len(segments)
        assert np.isclose(rows["TotalMonetary"].sum(), segments["Monetary"].sum())
        assert np.isclose(rows["CustomerShare"].sum(), 1.0)
    count = int(segments["DBSCANNoise"].sum())
    assert count == summary["dbscan"]["noise_customers"]
    assert count == profiles.loc[profiles["IsNoise"], "Customers"].sum()
    assert np.isclose(summary["dbscan"]["coverage"], (len(segments) - count) / len(segments))


def test_segmentation_metrics_on_correct_populations(data):
    segments = data["customer_segments"]
    x, _ = transform_rfm(segments)
    valid = ~segments["DBSCANNoise"].to_numpy()
    summary = data["summary"]["segmentation"]
    results = [
        (summary["kmeans"]["all_customers"], cluster_metrics(x, segments["KMeansCluster"].to_numpy())),
        (summary["kmeans"]["dbscan_non_noise_customers"], cluster_metrics(x[valid], segments.loc[valid, "KMeansCluster"].to_numpy())),
        (summary["dbscan"]["non_noise_customers"], cluster_metrics(x[valid], segments.loc[valid, "DBSCANCluster"].to_numpy())),
    ]
    for reported, actual in results:
        assert reported["samples"] == actual["samples"]
        assert reported["clusters"] == actual["clusters"]
        assert reported["status"] == actual["status"]
        for key in ("silhouette", "davies_bouldin"):
            if actual[key] is None:
                assert reported[key] is None
            else:
                assert np.isclose(reported[key], actual[key])


def test_association_algorithm_equivalence(data):
    items, rules = data["frequent_itemsets"], data["association_rules"]
    summary = data["summary"]["association"]
    assert not items.empty and not rules.empty
    a, b = items.loc[items["Algorithm"].eq("Apriori")], items.loc[items["Algorithm"].eq("FP-Growth")]
    x, y = rules.loc[rules["Algorithm"].eq("Apriori")], rules.loc[rules["Algorithm"].eq("FP-Growth")]
    assert compare_tables(a, b, ["Items"], ["Support"])["identical_within_tolerance"]
    assert compare_tables(x, y, ["Antecedents", "Consequents"], ["Support", "Confidence", "Lift"])["identical_within_tolerance"]
    assert summary["itemset_comparison"]["identical_within_tolerance"]
    assert summary["rule_comparison"]["identical_within_tolerance"]
    for algorithm in ("Apriori", "FP-Growth"):
        assert len(items.loc[items["Algorithm"].eq(algorithm)]) == summary["algorithms"][algorithm]["itemset_count"]
        assert len(rules.loc[rules["Algorithm"].eq(algorithm)]) == summary["algorithms"][algorithm]["rule_count"]


def test_association_metric_thresholds_and_formula(data):
    rules, items = data["association_rules"], data["frequent_itemsets"]
    parameters = data["summary"]["association"]["parameters"]
    assert items["Support"].ge(parameters["min_support"] - 1e-12).all()
    assert items["ItemCount"].le(parameters["max_len"]).all()
    assert rules["Support"].ge(parameters["min_support"] - 1e-12).all()
    assert rules["Confidence"].ge(parameters["min_confidence"] - 1e-12).all()
    assert rules["Lift"].ge(parameters["min_lift"] - 1e-12).all()
    np.testing.assert_allclose(rules["Confidence"], rules["Support"] / rules["AntecedentSupport"])
    np.testing.assert_allclose(rules["Lift"], rules["Confidence"] / rules["ConsequentSupport"])


def test_rule_support_from_real_invoices(data):
    rules = data["association_rules"]
    top = rules.loc[rules["Algorithm"].eq("FP-Growth")].sort_values("Lift", ascending=False).iloc[0]
    basket = data["basket"]
    total = basket["InvoiceNo"].nunique()

    def matching_invoices(items):
        selected = basket.loc[basket["StockCode"].isin(items)]
        matches = selected.groupby("InvoiceNo")["StockCode"].nunique()
        return set(matches.index[matches.eq(len(items))])

    left = matching_invoices(top["Antecedents"])
    right = matching_invoices(top["Consequents"])
    both = left & right
    assert len(both) == top["SupportCount"]
    assert total == data["summary"]["association"]["matrix"]["invoices"]
    assert np.isclose(top["Support"], len(both) / total)
    assert np.isclose(top["Confidence"], len(both) / len(left))
    assert np.isclose(top["Lift"], (len(both) / len(left)) / (len(right) / total))


def test_anomaly_scores_and_review_budget(data):
    anomalies, rfm = data["customer_anomalies"], data["rfm"]
    summary = data["summary"]["anomaly"]
    assert len(anomalies) == len(rfm)
    assert anomalies["CustomerID"].is_unique
    assert set(anomalies["CustomerID"]) == set(rfm["CustomerID"])
    assert np.isfinite(anomalies[["AnomalyScore", "DecisionScore", "LargestDeviationZ"]]).all().all()
    assert anomalies["AnomalyScore"].is_monotonic_decreasing
    assert anomalies["AnomalyRank"].tolist() == list(range(1, len(anomalies) + 1))
    assert (anomalies["IsAnomaly"] == anomalies["DecisionScore"].lt(0)).all()
    assert summary["flagged_customers"] == anomalies["IsAnomaly"].sum()
    assert abs(summary["flagged_share"] - summary["parameters"]["contamination"]) <= 1 / len(anomalies)
    assert anomalies["LargestDeviationFeature"].isin(RFM_FEATURES).all()
    assert "not verified fraud" in summary["limitations"]

