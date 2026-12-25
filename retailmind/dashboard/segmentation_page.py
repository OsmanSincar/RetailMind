"""Interactive customer segmentation and model comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from retailmind.dashboard.charts import chart
from retailmind.dashboard.data import csv_bytes, mining_table
from retailmind.dashboard.style import COLORS, MUTED, NAVY, TEAL, compact_money, heading, money


def comparison_frame(summary: dict) -> pd.DataFrame:
    s = summary["segmentation"]
    records = [
        ("K-Means", "All RFM customers", s["kmeans"]["all_customers"], 0),
        ("K-Means", "Matched DBSCAN subset", s["kmeans"]["dbscan_non_noise_customers"], 0),
        ("DBSCAN", "Non-noise customers", s["dbscan"]["non_noise_customers"], s["dbscan"]["noise_customers"]),
    ]
    return pd.DataFrame([
        {"Algorithm": method, "Evaluation population": population, "Customers": metric["samples"],
         "Clusters": metric["clusters"], "Silhouette": metric["silhouette"], "Davies-Bouldin": metric["davies_bouldin"],
         "Coverage (%)": 100 * metric["samples"] / s["customers"], "Algorithm noise": noise, "Status": metric["status"]}
        for method, population, metric, noise in records
    ])


def comparison_table(summary: dict, key: str = "segment_comparison") -> None:
    st.dataframe(
        comparison_frame(summary), hide_index=True, width="stretch", key=key,
        column_config={
            "Silhouette": st.column_config.NumberColumn(format="%.4f"),
            "Davies-Bouldin": st.column_config.NumberColumn(format="%.4f"),
            "Coverage (%)": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.caption("Silhouette: higher is better. Davies-Bouldin: lower is better. DBSCAN noise is excluded from its scores; compare the two matched-subset rows for a like-for-like comparison.")


def render(mining: dict) -> None:
    heading("Customer Segmentation", "Explore RFM customer groups and compare clustering quality on a common feature space.")
    assignments = mining_table("customer_segments")
    profiles = mining_table("segment_profiles")
    controls = st.columns([1, 2.1])
    with controls[0]:
        algorithm = st.selectbox("Clustering algorithm", ["K-Means", "DBSCAN"], key="segment_algorithm")
    current = profiles.loc[profiles["Algorithm"].eq(algorithm)].sort_values("ClusterID").copy()
    label = {int(row.ClusterID): f'{"Noise" if row.IsNoise else f"Cluster {row.ClusterID}"} · {row.SegmentName}' for row in current.itertuples()}
    with controls[1]:
        selected = st.multiselect("Segments", list(label), default=list(label), format_func=lambda value: label[value], key=f"segments_{algorithm}")
    key_column = "KMeansCluster" if algorithm == "K-Means" else "DBSCANCluster"
    view = assignments.loc[assignments[key_column].isin(selected)].copy()
    view["Segment"] = view[key_column].map(label)
    profile_view = current.loc[current["ClusterID"].isin(selected)].copy()
    profile_view["Segment"] = profile_view["ClusterID"].map(label)
    metrics = st.columns(4)
    metrics[0].metric("Customers in view", f"{len(view):,}")
    metrics[1].metric("Segments in view", f'{int((~profile_view["IsNoise"]).sum()):,}')
    metrics[2].metric("Gross merchandise spend", compact_money(view["Monetary"].sum()))
    metrics[3].metric("DBSCAN noise", f'{mining["segmentation"]["dbscan"]["noise_customers"]:,}', help="Noise in the full DBSCAN solution, regardless of the selected algorithm or filter.")
    if view.empty:
        st.info("Select one or more segments to explore customers.")
    else:
        cmap = {label[i]: (MUTED if i == -1 else COLORS[i % len(COLORS)]) for i in label}
        left, right = st.columns([1.55, 1])
        with left:
            with st.container(border=True):
                st.subheader("RFM customer map")
                st.caption("Recency vs. monetary value · size represents invoice frequency")
                fig = px.scatter(
                    view, x="Recency", y="Monetary", color="Segment", size="Frequency",
                    color_discrete_map=cmap, size_max=13, log_y=True, render_mode="svg",
                    hover_data={"CustomerID": True, "Frequency": True, "Recency": True, "Monetary": ":,.2f", "Segment": True},
                    labels={"Recency": "Recency (days)", "Monetary": "Monetary value (GBP, log scale)"},
                )
                fig.update_traces(marker=dict(opacity=.65, line=dict(width=0)))
                fig.update_yaxes(tickprefix="£")
                chart(fig, "segments_map", height=348, legend=True)
        with right:
            with st.container(border=True):
                st.subheader("Customer and spend mix")
                st.caption("Percentage of the full RFM population and monetary value")
                ordered = profile_view.sort_values("MonetaryShare")
                fig = go.Figure()
                fig.add_bar(y=ordered["Segment"], x=ordered["CustomerShare"] * 100, orientation="h", name="Customers", marker_color=NAVY, hovertemplate="%{y}<br>%{x:.2f}% of customers<extra></extra>")
                fig.add_bar(y=ordered["Segment"], x=ordered["MonetaryShare"] * 100, orientation="h", name="Spend", marker_color=TEAL, hovertemplate="%{y}<br>%{x:.2f}% of spend<extra></extra>")
                fig.update_layout(barmode="group")
                fig.update_xaxes(ticksuffix="%", range=[0, max(100 * max(ordered["CustomerShare"].max(), ordered["MonetaryShare"].max()) * 1.12, 10)])
                fig.update_yaxes(title=None)
                chart(fig, "segments_mix", height=348, legend=True)

        distribution, details = st.columns([1, 1.45])
        with distribution:
            with st.container(border=True):
                st.subheader("RFM distribution")
                dimension = st.selectbox("Feature", ["Recency", "Frequency", "Monetary"], key="rfm_feature")
                values = view[dimension].astype(float)
                axis = "Recency (days)" if dimension == "Recency" else ("Frequency (log10 invoices)" if dimension == "Frequency" else "Monetary (log10 GBP)")
                plot_values = values if dimension == "Recency" else np.log10(values)
                fig = px.histogram(pd.DataFrame({axis: plot_values}), x=axis, nbins=30, color_discrete_sequence=[TEAL])
                fig.update_yaxes(title="Customers")
                chart(fig, "segments_distribution", height=238)
        with details:
            with st.container(border=True):
                st.subheader("Segment profiles")
                table = profile_view[["Segment", "Customers", "MedianRecency", "MedianFrequency", "MedianMonetary", "MonetaryShare", "BusinessAction"]].copy()
                table["MonetaryShare"] *= 100
                table.columns = ["Segment", "Customers", "Median recency", "Median frequency", "Median spend (GBP)", "Spend share (%)", "Business interpretation"]
                st.dataframe(table, hide_index=True, width="stretch", height=267, key="segments_profiles",
                             column_config={"Median spend (GBP)": st.column_config.NumberColumn(format="£%.2f"), "Spend share (%)": st.column_config.NumberColumn(format="%.2f")})
                st.download_button("Download selected customers CSV", csv_bytes(view.drop(columns="Segment")), "customer_segments.csv", "text/csv", key="segments_download", on_click="ignore")
    with st.container(border=True):
        st.subheader("Model performance")
        comparison_table(mining)

