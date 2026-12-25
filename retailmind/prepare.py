"""Cleaning and feature extraction with explicit analytical populations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from retailmind.source import COLUMNS, TEXT_COLUMNS

MERCHANDISE_PATTERN = r"\d{5}[A-Z]*"


def flag_rows(frame: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "cancelled_invoice": frame["InvoiceNo"].str.upper().str.startswith("C", na=False),
        "negative_quantity": frame["Quantity"].lt(0).fillna(False),
        "zero_quantity": frame["Quantity"].eq(0).fillna(False),
        "zero_unit_price": frame["UnitPrice"].eq(0).fillna(False),
        "negative_unit_price": frame["UnitPrice"].lt(0).fillna(False),
        "missing_customer_id": frame["CustomerID"].isna(),
    }


def prepare_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if list(raw.columns) != COLUMNS:
        raise ValueError("Unexpected input schema")
    raw_flags = flag_rows(raw)
    audit = {
        "raw_rows": len(raw),
        "raw_missing_by_column": {key: int(value) for key, value in raw.isna().sum().items()},
        "raw_exact_duplicates": int(raw.duplicated().sum()),
        "raw_flags_overlapping": {key: int(value.sum()) for key, value in raw_flags.items()},
        "raw_cancel_and_negative_quantity": int((raw_flags["cancelled_invoice"] & raw_flags["negative_quantity"]).sum()),
    }
    frame = raw.drop_duplicates().copy()
    for column in TEXT_COLUMNS:
        frame[column] = frame[column].astype("string").str.strip().replace("", pd.NA)
    frame["InvoiceNo"] = frame["InvoiceNo"].str.upper()
    frame["StockCode"] = frame["StockCode"].str.upper()
    frame["CustomerID"] = frame["CustomerID"].str.replace(r"\.0+$", "", regex=True)
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], errors="coerce")
    frame["Quantity"] = pd.to_numeric(frame["Quantity"], errors="coerce")
    frame["UnitPrice"] = pd.to_numeric(frame["UnitPrice"], errors="coerce")
    audit["additional_normalized_duplicates"] = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().copy()
    audit["deduplicated_rows"] = len(frame)
    audit["normalized_missing_by_column"] = {key: int(value) for key, value in frame.isna().sum().items()}

    flags = flag_rows(frame)
    audit["deduplicated_flags_overlapping"] = {key: int(value.sum()) for key, value in flags.items()}
    audit["deduplicated_cancel_and_negative_quantity"] = int((flags["cancelled_invoice"] & flags["negative_quantity"]).sum())
    essential = ["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice"]
    invalid = frame[essential].isna().any(axis=1)
    invalid |= ~np.isfinite(frame["Quantity"]) | ~np.isfinite(frame["UnitPrice"])
    invalid |= frame["Quantity"].mod(1).ne(0).fillna(True)
    adjustment = ~invalid & (flags["cancelled_invoice"] | flags["negative_quantity"])
    nonpositive = ~invalid & ~adjustment & (frame["Quantity"].le(0) | frame["UnitPrice"].le(0))
    sale = ~(invalid | adjustment | nonpositive)

    sales = frame.loc[sale].copy()
    sales["Quantity"] = sales["Quantity"].astype("int64")
    sales["LineTotal"] = sales["Quantity"] * sales["UnitPrice"]
    sales["IsMerchandise"] = sales["StockCode"].str.fullmatch(MERCHANDISE_PATTERN, na=False).astype(bool)
    adjustments = frame.loc[adjustment].copy()
    adjustments["Quantity"] = adjustments["Quantity"].astype("int64")
    adjustments["LineTotal"] = adjustments["Quantity"] * adjustments["UnitPrice"]
    adjustments["IsCancellation"] = flags["cancelled_invoice"].loc[adjustments.index].astype(bool)
    adjustments["IsNegativeQuantity"] = flags["negative_quantity"].loc[adjustments.index].astype(bool)

    audit["exclusive_dedup_waterfall"] = {
        "invalid_required_fields": int(invalid.sum()),
        "cancellation_or_negative_quantity": int(adjustment.sum()),
        "other_nonpositive_quantity_or_price": int(nonpositive.sum()),
        "positive_sales": len(sales),
    }
    audit["positive_sales_missing_customer_id"] = int(sales["CustomerID"].isna().sum())
    audit["positive_sales_missing_description"] = int(sales["Description"].isna().sum())
    audit["positive_sales_nonmerchandise_rows"] = int((~sales["IsMerchandise"]).sum())
    audit["positive_sales_known_customer_merchandise_rows"] = int((sales["IsMerchandise"] & sales["CustomerID"].notna()).sum())
    negative_price_positive = adjustments["IsNegativeQuantity"] & adjustments["UnitPrice"].gt(0)
    audit["negative_quantity_positive_price_rows"] = int(negative_price_positive.sum())
    audit["negative_quantity_positive_price_value_gbp"] = round(float(-adjustments.loc[negative_price_positive, "LineTotal"].sum()), 2)
    return sales.reset_index(drop=True), adjustments.reset_index(drop=True), audit


def build_rfm(sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """RFM on identified customers' positive merchandise purchases only."""
    orders = sales.loc[sales["IsMerchandise"] & sales["CustomerID"].notna()]
    if orders.empty:
        raise ValueError("No identified merchandise purchasers for RFM")
    snapshot = sales["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = orders.groupby("CustomerID", sort=True).agg(
        LastPurchase=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("LineTotal", "sum"),
    ).reset_index()
    rfm["Recency"] = (snapshot - rfm["LastPurchase"].dt.normalize()).dt.days
    return rfm[["CustomerID", "Recency", "Frequency", "Monetary", "LastPurchase"]], snapshot


def build_invoice_items(sales: pd.DataFrame) -> pd.DataFrame:
    """Sparse long-format product presence/quantity per invoice (all customers)."""
    return sales.loc[sales["IsMerchandise"]].groupby(
        ["InvoiceNo", "StockCode"], sort=True, as_index=False,
    ).agg(Quantity=("Quantity", "sum"))

