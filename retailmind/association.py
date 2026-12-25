"""Sparse market-basket mining and a like-for-like Apriori/FP-Growth benchmark."""
from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from scipy.sparse import csr_matrix

ITEMSET_COLUMNS = ["Algorithm", "Items", "Descriptions", "ItemCount", "Support", "SupportCount"]
RULE_COLUMNS = [
    "Algorithm", "Antecedents", "Consequents", "AntecedentDescriptions", "ConsequentDescriptions",
    "Support", "SupportCount", "Confidence", "Lift", "AntecedentSupport", "ConsequentSupport", "Leverage",
]


def build_sparse_baskets(basket: pd.DataFrame, min_support: float) -> tuple[pd.DataFrame, dict]:
    if not 0 < min_support <= 1:
        raise ValueError("min_support must be in (0, 1].")
    if basket.empty or basket[["InvoiceNo", "StockCode"]].isna().any().any():
        raise ValueError("Missing or empty basket IDs.")
    if basket.duplicated(["InvoiceNo", "StockCode"]).any():
        raise ValueError("Expected unique invoice-product pairs from preparation pipeline.")
    invoices = pd.Index(sorted(basket["InvoiceNo"].unique()), name="InvoiceNo")
    counts = basket.groupby("StockCode").size()
    # Infrequent singletons cannot appear in a frequent itemset. Preserve
    # every original invoice row, including baskets made empty by filtering.
    items = pd.Index(sorted(counts.index[counts / len(invoices) >= min_support]), name="StockCode")
    filtered = basket.loc[basket["StockCode"].isin(items)]
    row = invoices.get_indexer(filtered["InvoiceNo"])
    col = items.get_indexer(filtered["StockCode"])
    sparse = csr_matrix((np.ones(len(filtered), dtype=bool), (row, col)), shape=(len(invoices), len(items)), dtype=bool)
    frame = pd.DataFrame.sparse.from_spmatrix(sparse, index=invoices, columns=items)
    buffers = sparse.data.nbytes + sparse.indices.nbytes + sparse.indptr.nbytes
    return frame, {
        "invoices": len(invoices),
        "original_products": len(counts),
        "eligible_products": len(items),
        "original_pairs": len(basket),
        "retained_pairs": int(sparse.nnz),
        "empty_after_filter_invoices": int((sparse.getnnz(axis=1) == 0).sum()),
        "sparse_csr_bytes": int(buffers),
        "sparse_dataframe_bytes_including_index": int(frame.memory_usage(deep=True).sum()),
        "dense_unfiltered_bool_bytes_theoretical": len(invoices) * len(counts),
        "dense_filtered_bool_bytes_theoretical": len(invoices) * len(items),
        "density_after_filter": float(sparse.nnz / (len(invoices) * len(items))) if len(items) else 0.0,
        "memory_note": "CSR buffer bytes and pandas sparse frame memory are input storage measurements, not process peak memory.",
    }


def format_itemsets(raw: pd.DataFrame, algorithm: str, descriptions: dict, invoice_count: int) -> pd.DataFrame:
    rows = []
    for row in raw.itertuples(index=False):
        keys = sorted(row.itemsets)
        rows.append({
            "Algorithm": algorithm,
            "Items": keys,
            "Descriptions": [descriptions.get(code, code) for code in keys],
            "ItemCount": len(keys),
            "Support": float(row.support),
            "SupportCount": round(float(row.support) * invoice_count),
        })
    rows.sort(key=lambda row: (row["ItemCount"], tuple(row["Items"])))
    return pd.DataFrame(rows, columns=ITEMSET_COLUMNS)


def format_rules(raw: pd.DataFrame, algorithm: str, descriptions: dict, invoice_count: int) -> pd.DataFrame:
    rows = []
    for row in raw.to_dict(orient="records"):
        antecedents, consequents = sorted(row["antecedents"]), sorted(row["consequents"])
        rows.append({
            "Algorithm": algorithm,
            "Antecedents": antecedents,
            "Consequents": consequents,
            "AntecedentDescriptions": [descriptions.get(code, code) for code in antecedents],
            "ConsequentDescriptions": [descriptions.get(code, code) for code in consequents],
            "Support": float(row["support"]),
            "SupportCount": round(float(row["support"]) * invoice_count),
            "Confidence": float(row["confidence"]),
            "Lift": float(row["lift"]),
            "AntecedentSupport": float(row["antecedent support"]),
            "ConsequentSupport": float(row["consequent support"]),
            "Leverage": float(row["leverage"]),
        })
    rows.sort(key=lambda row: (-row["Lift"], -row["Confidence"], -row["Support"], tuple(row["Antecedents"]), tuple(row["Consequents"])))
    return pd.DataFrame(rows, columns=RULE_COLUMNS)


def compare_tables(first: pd.DataFrame, second: pd.DataFrame, key_columns: list[str], metrics: list[str]) -> dict:
    def index(table):
        return {tuple(tuple(row[col]) for col in key_columns): [float(row[name]) for name in metrics] for row in table.to_dict(orient="records")}

    a, b = index(first), index(second)
    shared = a.keys() & b.keys()
    mismatches = sum(not np.allclose(a[key], b[key], rtol=1e-10, atol=1e-12) for key in shared)
    max_diffs = {
        metric: max((abs(a[key][i] - b[key][i]) for key in shared), default=0.0)
        for i, metric in enumerate(metrics)
    }
    return {
        "identical_within_tolerance": a.keys() == b.keys() and mismatches == 0,
        "shared": len(shared),
        "apriori_only": len(a.keys() - b.keys()),
        "fpgrowth_only": len(b.keys() - a.keys()),
        "shared_metric_mismatches": mismatches,
        "max_absolute_differences": max_diffs,
        "comparison_tolerance": {"rtol": 1e-10, "atol": 1e-12},
    }


def mine_baskets(
    basket: pd.DataFrame,
    descriptions: dict[str, str],
    min_support: float = .02,
    min_confidence: float = .4,
    min_lift: float = 1.0,
    max_len: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if not 0 < min_confidence <= 1 or min_lift < 0 or not 2 <= max_len <= 4:
        raise ValueError("Invalid mining thresholds or max_len; allowed max_len is 2-4.")
    started = perf_counter()
    matrix, matrix_stats = build_sparse_baskets(basket, min_support)
    prep_seconds = perf_counter() - started
    stats = {}
    tables, rule_tables = [], []
    for algorithm, function, options in [
        ("Apriori", apriori, {"low_memory": True}),
        ("FP-Growth", fpgrowth, {}),
    ]:
        started = perf_counter()
        if matrix.shape[1]:
            raw = function(matrix, min_support=min_support, use_colnames=True, max_len=max_len, **options)
        else:
            raw = pd.DataFrame(columns=["support", "itemsets"])
        mining_seconds = perf_counter() - started
        started = perf_counter()
        if not raw.empty and raw["itemsets"].map(len).max() >= 2:
            rules = association_rules(raw, metric="confidence", min_threshold=min_confidence)
            rules = rules.loc[rules["lift"].ge(min_lift)]
        else:
            rules = pd.DataFrame()
        rule_seconds = perf_counter() - started
        item_table = format_itemsets(raw, algorithm, descriptions, matrix_stats["invoices"])
        rule_table = format_rules(rules, algorithm, descriptions, matrix_stats["invoices"])
        tables.append(item_table)
        rule_tables.append(rule_table)
        stats[algorithm] = {
            "itemset_count": len(item_table),
            "pair_count": int(item_table["ItemCount"].eq(2).sum()),
            "triple_count": int(item_table["ItemCount"].eq(3).sum()),
            "rule_count": len(rule_table),
            "itemset_seconds": round(mining_seconds, 6),
            "rule_seconds": round(rule_seconds, 6),
            "total_algorithm_seconds": round(mining_seconds + rule_seconds, 6),
            "implementation_options": options,
        }

    itemsets = pd.concat(tables, ignore_index=True)
    rule_frame = pd.concat(rule_tables, ignore_index=True)
    fp_rules = rule_tables[1]
    fp_itemsets = tables[1]
    strongest = fp_rules.head(10)
    frequent_pairs = fp_itemsets.loc[fp_itemsets["ItemCount"].eq(2)].sort_values("Support", ascending=False, kind="stable").head(10)
    summary = {
        "parameters": {"min_support": min_support, "min_confidence": min_confidence, "min_lift": min_lift, "max_len": max_len},
        "matrix_preparation_seconds": round(prep_seconds, 6),
        "matrix": matrix_stats,
        "algorithms": stats,
        "itemset_comparison": compare_tables(tables[0], tables[1], ["Items"], ["Support"]),
        "rule_comparison": compare_tables(rule_tables[0], rule_tables[1], ["Antecedents", "Consequents"], ["Support", "Confidence", "Lift"]),
        "top_rules_by_lift": strongest.to_dict(orient="records"),
        "top_pairs_by_support": frequent_pairs.to_dict(orient="records"),
        "benchmark_note": "Identical sparse input, support threshold, max itemset length and rule filters; Apriori low_memory=True limits candidate memory. Timings are one sequential local run, excluding shared matrix preparation and result formatting.",
        "rule_note": "Support uses all original merchandise invoices, even after singleton filtering. Associations are observational, not causal.",
    }
    return itemsets, rule_frame, summary

