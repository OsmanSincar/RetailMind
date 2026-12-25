"""Cache and present analysis artifacts without importing any mining algorithms."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
MINING = ROOT / "data" / "processed" / "mining"
REQUIRED = [
    REPORTS / name for name in ("eda_summary.json", "data_quality.json", "mining_summary.json", "monthly_sales.csv", "country_sales.csv", "product_sales.csv")
] + [
    MINING / f"{name}.parquet" for name in ("customer_segments", "segment_profiles", "association_rules", "customer_anomalies", "frequent_itemsets")
]


def fingerprint(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_mtime_ns, info.st_size


@st.cache_data(show_spinner=False, max_entries=32)
def _json(path: str, signature: tuple[int, int]) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False, max_entries=32)
def _csv(path: str, signature: tuple[int, int]) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False, max_entries=32)
def _parquet(path: str, signature: tuple[int, int]) -> pd.DataFrame:
    return pd.read_parquet(path)


def report_json(name: str) -> dict:
    path = REPORTS / f"{name}.json"
    return _json(str(path), fingerprint(path))


def report_csv(name: str) -> pd.DataFrame:
    path = REPORTS / f"{name}.csv"
    return _csv(str(path), fingerprint(path))


def mining_table(name: str) -> pd.DataFrame:
    path = MINING / f"{name}.parquet"
    return _parquet(str(path), fingerprint(path))


@st.cache_data(show_spinner=False, max_entries=8)
def _rule_view(path: str, signature: tuple[int, int]) -> pd.DataFrame:
    raw = _parquet(path, signature)
    result = raw.copy()
    result["If purchased"] = raw["AntecedentDescriptions"].map(lambda values: " + ".join(map(str, values)))
    result["Also purchased"] = raw["ConsequentDescriptions"].map(lambda values: " + ".join(map(str, values)))
    result["Antecedent codes"] = raw["Antecedents"].map(lambda values: " + ".join(map(str, values)))
    result["Consequent codes"] = raw["Consequents"].map(lambda values: " + ".join(map(str, values)))
    result["Support (%)"] = raw["Support"] * 100
    result["Confidence (%)"] = raw["Confidence"] * 100
    result["Search"] = (result["If purchased"] + " " + result["Also purchased"] + " " + result["Antecedent codes"] + " " + result["Consequent codes"]).str.casefold()
    result["Single antecedent"] = raw["Antecedents"].map(len).eq(1)
    return result


def rules_view() -> pd.DataFrame:
    path = MINING / "association_rules.parquet"
    return _rule_view(str(path), fingerprint(path))


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8-sig")

