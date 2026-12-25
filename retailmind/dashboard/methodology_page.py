"""Provenance, cleaning and saved model performance."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from retailmind.dashboard.basket_page import benchmark_table
from retailmind.dashboard.charts import chart
from retailmind.dashboard.data import csv_bytes
from retailmind.dashboard.segmentation_page import comparison_frame, comparison_table
from retailmind.dashboard.style import TEAL, NAVY, MUTED, heading


def render(eda: dict, quality: dict, mining: dict) -> None:
    heading("Methodology & Model Performance", "Data lineage, reproducible analytical decisions and the limits of an unsupervised retail analysis.")
    metrics = st.columns(4)
    metrics[0].metric("Original rows", f'{quality["raw_rows"]:,}')
    metrics[1].metric("Exact duplicates", f'{quality["raw_exact_duplicates"]:,}')
    metrics[2].metric("Positive sales rows", f'{eda["positive_sales_rows"]:,}')
    metrics[3].metric("Mining runtime", f'{mining["runtime_seconds"]:.2f} s')
    waterfall = quality["exclusive_dedup_waterfall"]
    duplicates = quality["raw_exact_duplicates"] + quality["additional_normalized_duplicates"]
    steps = pd.DataFrame({
        "Step": ["Original rows", "Duplicates removed", "Invalid required fields", "Cancellation / negative qty", "Other non-positive rows", "Positive sales"],
        "Rows": [quality["raw_rows"], -duplicates, -waterfall["invalid_required_fields"], -waterfall["cancellation_or_negative_quantity"], -waterfall["other_nonpositive_quantity_or_price"], waterfall["positive_sales"]],
    })
    left, right = st.columns([1.5, 1])
    with left:
        with st.container(border=True):
            st.subheader("Data cleaning waterfall")
            st.caption("Exclusive row-accounting steps; all counts reconcile with the original source.")
            fig = go.Figure(go.Waterfall(
                x=steps["Step"], y=[*steps["Rows"].iloc[:-1], 0], measure=["absolute", "relative", "relative", "relative", "relative", "total"],
                text=[f"{number:,}" for number in steps["Rows"]], textposition="outside",
                decreasing=dict(marker_color="#C57D6A"), increasing=dict(marker_color=TEAL),
                totals=dict(marker_color=NAVY), connector=dict(line=dict(color="#A5B5C1")),
                hovertemplate="%{x}<br>%{text} rows<extra></extra>",
            ))
            fig.update_yaxes(tickformat="~s", range=[0, quality["raw_rows"] * 1.14])
            fig.update_xaxes(tickangle=-22)
            chart(fig, "methodology_waterfall", height=330, legend=False)
            st.download_button("Download cleaning steps CSV", csv_bytes(steps), "cleaning_steps.csv", "text/csv", key="methodology_download", on_click="ignore")
    with right:
        with st.container(border=True):
            st.subheader("Source and scope")
            st.markdown("**UCI Online Retail** · Daqing Chen (2015)  \n[Dataset and citation](https://doi.org/10.24432/C5BW33) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)")
            st.write(f"Observed sales: {eda['observed_first_sale'][:10]} to {eda['observed_last_sale'][:10]}")
            st.write(f"RFM snapshot: {eda['rfm_snapshot']}")
            st.write(f"Source workbook read with {quality['excel_reader'].replace('_', ' / ')}.")
            missing = pd.DataFrame([{"Missing field": key, "Rows": value} for key, value in quality["raw_missing_by_column"].items() if value])
            st.dataframe(missing, hide_index=True, width="stretch", key="methodology_missing")
            st.caption("Customer IDs missing from source data remain in sales and basket totals, but are excluded from RFM. Cancellation and negative-quantity lines are retained separately.")
            st.caption(f'Source SHA-256: {quality["source"]["sha256"][:16]}…')
    with st.container(border=True):
        st.subheader("RFM segmentation methodology")
        st.write("Recency is days since the last observed positive merchandise purchase; frequency counts distinct invoices; monetary sums positive merchandise spend in GBP. All three features use log1p and StandardScaler. K-Means uses four clusters and seed 42; DBSCAN uses a 10-neighbour density rule.")
        comparison_table(mining, key="methodology_segmentation")
        st.download_button("Download cluster metrics CSV", csv_bytes(comparison_frame(mining)), "cluster_metrics.csv", "text/csv", key="methodology_cluster_download", on_click="ignore")
    with st.container(border=True):
        st.subheader("Association mining methodology")
        association = mining["association"]
        params = association["parameters"]
        st.write(f"Both algorithms use minimum support {params['min_support']:.0%}, confidence {params['min_confidence']:.0%}, lift {params['min_lift']:.2f}, and itemsets of up to {params['max_len']} products. Infrequent singleton products are pruned, but all original invoices remain in the support denominator.")
        matrix = association["matrix"]
        st.caption(f'{matrix["invoices"]:,} invoices × {matrix["eligible_products"]:,} eligible products; CSR input buffers {matrix["sparse_csr_bytes"] / 1e6:.2f} MB. This is sparse input storage, not measured peak process memory.')
        benchmark_table(mining, key="methodology_benchmark")
    with st.container(border=True):
        st.subheader("Isolation Forest and limitations")
        anomaly = mining["anomaly"]
        params = anomaly["parameters"]
        st.write(f"Isolation Forest uses {params['n_estimators']} estimators, seed {params['random_state']}, and a {params['contamination']:.0%} assumed review budget. {anomaly['flagged_customers']:,} customers were flagged, not verified as fraud.")
        st.markdown(
            "- Gross positive sales and RFM monetary are not net revenue or lifetime value.\n"
            "- The data covers one historical online retailer; present-day or causal claims are not supported.\n"
            "- Merchandise is identified with a documented StockCode-format heuristic.\n"
            "- Segment descriptions are based on observed medians; no customer intent or ground truth is inferred.\n"
            "- Benchmark timings depend on implementation, input, thresholds and hardware; model quality is unsupervised."
        )
        st.caption(f'Task 001 input integrity: {"verified unchanged" if mining["task001_inputs_unchanged"] else "not verified"}. Dashboard reads saved artifacts and never refits models.')

