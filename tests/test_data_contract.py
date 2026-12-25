"""Critical validation tests using real processed UCI Online Retail data.

Pytest collects these unittest-compatible tests; unittest is also available
for offline environments without pytest.
"""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from retailmind.prepare import build_invoice_items, build_rfm
from retailmind.source import EXPECTED_ROWS, sha256_file, workbook_member

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


class DataContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        required = [DATA / "processed" / f"{name}.parquet" for name in ("sales", "adjustments", "rfm", "invoice_items")]
        report = ROOT / "reports" / "data_quality.json"
        if not all(path.is_file() for path in [*required, report]):
            raise RuntimeError("Missing outputs. Run python -m retailmind.pipeline first.")
        cls.sales, cls.adjustments, cls.rfm, cls.basket = [pd.read_parquet(path) for path in required]
        cls.audit = json.loads(report.read_text(encoding="utf-8"))

    def test_source_identity(self):
        archive = DATA / "raw" / "online_retail.zip"
        self.assertTrue(workbook_member(archive).endswith("Online Retail.xlsx"))
        self.assertEqual(self.audit["source"]["sha256"], sha256_file(archive))
        self.assertEqual(self.audit["raw_rows"], EXPECTED_ROWS)

    def test_cleaning_waterfall(self):
        audit = self.audit
        self.assertEqual(audit["raw_rows"] - audit["raw_exact_duplicates"] - audit["additional_normalized_duplicates"], audit["deduplicated_rows"])
        waterfall = audit["exclusive_dedup_waterfall"]
        self.assertEqual(sum(waterfall.values()), audit["deduplicated_rows"])
        self.assertEqual(len(self.sales), waterfall["positive_sales"])
        self.assertEqual(len(self.adjustments), waterfall["cancellation_or_negative_quantity"])

    def test_sales_contract(self):
        sales = self.sales
        self.assertTrue(sales[["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice"]].notna().all().all())
        self.assertTrue(sales["Quantity"].gt(0).all() and sales["UnitPrice"].gt(0).all())
        self.assertFalse(sales["InvoiceNo"].str.startswith("C").any())
        self.assertFalse(sales.duplicated().any())
        np.testing.assert_allclose(sales["LineTotal"], sales["Quantity"] * sales["UnitPrice"])

    def test_adjustment_contract(self):
        adjustments = self.adjustments
        self.assertTrue((adjustments["IsCancellation"] | adjustments["IsNegativeQuantity"]).all())
        self.assertTrue((adjustments["IsCancellation"] == adjustments["InvoiceNo"].str.startswith("C")).all())
        self.assertTrue((adjustments["IsNegativeQuantity"] == adjustments["Quantity"].lt(0)).all())

    def test_unidentified_sales_retained(self):
        self.assertEqual(self.sales["CustomerID"].isna().sum(), self.audit["positive_sales_missing_customer_id"])
        self.assertTrue(self.sales["CustomerID"].isna().any())
        self.assertTrue(self.rfm["CustomerID"].notna().all())

    def test_rfm_contract(self):
        sales, rfm = self.sales, self.rfm
        self.assertTrue(rfm["CustomerID"].is_unique)
        self.assertTrue(rfm[["Recency", "Frequency", "Monetary"]].gt(0).all().all())
        orders = sales.loc[sales["IsMerchandise"] & sales["CustomerID"].notna()]
        self.assertTrue(np.isclose(rfm["Monetary"].sum(), orders["LineTotal"].sum()))
        self.assertEqual(rfm["Frequency"].sum(), orders[["CustomerID", "InvoiceNo"]].drop_duplicates().shape[0])
        expected, _ = build_rfm(sales)
        pd.testing.assert_frame_equal(rfm, expected, check_dtype=False)

    def test_invoice_product_contract(self):
        sales, basket = self.sales, self.basket
        self.assertFalse(basket.duplicated(["InvoiceNo", "StockCode"]).any())
        self.assertTrue(basket["Quantity"].gt(0).all())
        self.assertEqual(basket["Quantity"].sum(), sales.loc[sales["IsMerchandise"], "Quantity"].sum())
        pd.testing.assert_frame_equal(basket, build_invoice_items(sales), check_dtype=False)

