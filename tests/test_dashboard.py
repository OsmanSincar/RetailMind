"""Streamlit application and interaction checks against persisted real data."""
from pathlib import Path
from io import BytesIO
import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from retailmind.dashboard.data import csv_bytes
from retailmind.source import sha256_file

ROOT = Path(__file__).resolve().parents[1]
MINE = ROOT / "data" / "processed" / "mining"
PAGES = [
    "Executive Overview", "Customer Segmentation", "Market Basket Analysis",
    "Anomaly Detection", "Methodology & Model Performance",
]


@pytest.fixture
def panel():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    return app


def choose(app, page):
    app.radio(key="navigation").set_value(page).run()
    assert not app.exception
    return app


def test_all_five_pages_and_exports(panel):
    expected_charts = [2, 3, 1, 3, 1]
    for page, charts in zip(PAGES, expected_charts):
        choose(panel, page)
        assert len(panel.metric) == 4
        assert len(panel.get("plotly_chart")) == charts
        assert len(panel.get("download_button")) >= 1


def test_segment_algorithm_and_noise_filter(panel):
    choose(panel, "Customer Segmentation")
    panel.selectbox(key="segment_algorithm").set_value("DBSCAN").run()
    assert not panel.exception
    summary = json.loads((ROOT / "reports" / "mining_summary.json").read_text(encoding="utf-8"))
    count = summary["segmentation"]["dbscan"]["noise_customers"]
    panel.multiselect(key="segments_DBSCAN").set_value([-1]).run()
    assert not panel.exception
    assert int(panel.metric[0].value.replace(",", "")) == count
    assert panel.metric[1].value == "0"


def test_market_algorithm_search_and_empty_result(panel):
    choose(panel, "Market Basket Analysis")
    panel.selectbox(key="basket_algorithm").set_value("FP-Growth").run()
    assert not panel.exception
    source = pd.read_parquet(MINE / "association_rules.parquet")
    expected = source.loc[source["Algorithm"].eq("FP-Growth")]
    assert int(panel.metric[0].value.replace(",", "")) == len(expected)
    query = "PINK REGENCY TEACUP"
    expected_count = sum(query.casefold() in " ".join([*row.AntecedentDescriptions, *row.ConsequentDescriptions]).casefold() for row in expected.itertuples())
    panel.text_input(key="basket_search").set_value(query).run()
    assert not panel.exception
    assert int(panel.metric[0].value.replace(",", "")) == expected_count
    panel.text_input(key="basket_search").set_value("!!!NO-MATCH-RETAILMIND!!!").run()
    assert not panel.exception
    assert panel.metric[0].value == "0"
    assert panel.info


def test_anomaly_population_and_customer_search(panel):
    choose(panel, "Anomaly Detection")
    source = pd.read_parquet(MINE / "customer_anomalies.parquet")
    target = source.loc[~source["IsAnomaly"]].iloc[0]
    panel.selectbox(key="anomaly_population").set_value("All customers").run()
    panel.text_input(key="anomaly_query").set_value(str(target["CustomerID"])).run()
    assert not panel.exception
    table = panel.dataframe[0].value
    assert str(target["CustomerID"]) in table["CustomerID"].astype(str).tolist()
    assert "Other customers" in table["Review status"].values
    assert any("not fraud detection" in warning.value for warning in panel.warning)


def test_direct_page_link_and_csv_export():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    app.query_params["page"] = "market-basket-analysis"
    app.run()
    assert not app.exception
    assert app.radio(key="navigation").value == "Market Basket Analysis"
    original = pd.read_csv(ROOT / "reports" / "monthly_sales.csv")
    result = pd.read_csv(BytesIO(csv_bytes(original)))
    pd.testing.assert_frame_equal(original, result)


def test_dashboard_leaves_analysis_artifacts_unchanged():
    summary = json.loads((ROOT / "reports" / "mining_summary.json").read_text(encoding="utf-8"))
    for name, digest in summary["input_sha256"].items():
        assert sha256_file(ROOT / "data" / "processed" / f"{name}.parquet") == digest
    for name, metadata in summary["outputs"].items():
        assert sha256_file(MINE / f"{name}.parquet") == metadata["sha256"]

