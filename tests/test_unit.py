"""Small deterministic unit fixtures only; never used in analysis or the dashboard."""
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from retailmind.association import build_sparse_baskets
from retailmind.dashboard.data import csv_bytes
from retailmind.segmentation import cluster_metrics, transform_rfm
from retailmind.source import workbook_member


def test_workbook_member_validates_zip_structure(tmp_path):
    archive = tmp_path / "fixture.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("nested/Online Retail.xlsx", b"unit-test placeholder")
    assert workbook_member(archive) == "nested/Online Retail.xlsx"
    with ZipFile(archive, "a") as z:
        z.writestr("another/Online Retail.xlsx", b"duplicate")
    with pytest.raises(ValueError, match="exactly one"):
        workbook_member(archive)


def test_invalid_cluster_metric_is_explicit():
    result = cluster_metrics(np.zeros((3, 3)), np.zeros(3, dtype=int))
    assert result["silhouette"] is None and result["davies_bouldin"] is None
    assert result["status"].startswith("undefined")


def test_transform_rejects_nonpositive_rfm():
    with pytest.raises(ValueError, match="finite and positive"):
        transform_rfm(pd.DataFrame({"Recency": [0], "Frequency": [1], "Monetary": [2]}))


def test_sparse_support_preserves_invoice_denominator():
    pairs = pd.DataFrame({"InvoiceNo": ["A", "B", "C"], "StockCode": ["X", "X", "Y"]})
    matrix, info = build_sparse_baskets(pairs, min_support=0.5)
    assert matrix.shape == (3, 1)
    assert matrix.index.tolist() == ["A", "B", "C"]
    assert matrix.columns.tolist() == ["X"]
    assert info["invoices"] == 3 and info["empty_after_filter_invoices"] == 1
    assert matrix["X"].sum() / len(matrix) == pytest.approx(2 / 3)


def test_csv_export_preserves_unicode_and_columns():
    original = pd.DataFrame({"label": ["café, cup"], "quantity": [2]})
    pd.testing.assert_frame_equal(pd.read_csv(BytesIO(csv_bytes(original))), original)
