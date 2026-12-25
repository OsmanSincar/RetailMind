"""Anomaly screening using persisted Isolation Forest results."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from retailmind.dashboard.charts import chart
from retailmind.dashboard.data import csv_bytes, mining_table
from retailmind.dashboard.style import AMBER, NAVY, MUTED, compact_money, heading


def render(mining: dict) -> None:
    heading("Anomaly Detection", "Examine unusual RFM behaviour flagged by the unsupervised Isolation Forest model.")
    summary = mining["anomaly"]
    frame = mining_table("customer_anomalies")
    frame["Review status"] = frame["IsAnomaly"].map({True: "Flagged for review", False: "Other customers"})
    st.warning("Unsupervised anomaly screening, not fraud detection. The dataset has no verified fraud labels; unusual customers may include legitimate wholesalers, frequent purchasers or other atypical shoppers.")
    metrics = st.columns(4)
    metrics[0].metric("Customers screened", f'{summary["customers"]:,}')
    metrics[1].metric("Flagged for review", f'{summary["flagged_customers"]:,}')
    metrics[2].metric("Review share", f'{summary["flagged_share"]:.2%}')
    metrics[3].metric("Flagged median spend", compact_money(summary["flagged_rfm_medians"]["Monetary"]))
    palette = {"Other customers": NAVY, "Flagged for review": AMBER}
    left, right = st.columns([1.15, 1])
    with left:
        with st.container(border=True):
            st.subheader("Anomaly score distribution")
            st.caption("Higher scores indicate more unusual observed RFM behaviour")
            fig = px.histogram(frame, x="AnomalyScore", color="Review status", nbins=44, barmode="overlay",
                               color_discrete_map=palette, opacity=.82, labels={"AnomalyScore": "Anomaly score"})
            fig.add_vline(x=summary["threshold_score"], line_dash="dash", line_color="#9C6D35",
                          annotation_text=f'Review threshold {summary["threshold_score"]:.3f}', annotation_position="top left")
            fig.update_yaxes(title="Customers")
            chart(fig, "anomaly_score_distribution", height=305, legend=True)
    with right:
        with st.container(border=True):
            st.subheader("Spending comparison")
            st.caption("Median positive merchandise spend, not net customer value")
            data = pd.DataFrame({"Group": ["Other customers", "Flagged for review"],
                                 "Median spend": [summary["other_rfm_medians"]["Monetary"], summary["flagged_rfm_medians"]["Monetary"]]})
            fig = px.bar(data, x="Group", y="Median spend", color="Group", color_discrete_map=palette, text_auto=".3s")
            fig.update_yaxes(tickprefix="£", tickformat="~s", title=None)
            fig.update_xaxes(title=None)
            fig.update_traces(hovertemplate="%{x}<br>£%{y:,.2f}<extra></extra>")
            chart(fig, "anomaly_spending", height=305, legend=False)
    with st.container(border=True):
        st.subheader("Score versus customer spend")
        st.caption("All screened customers · monetary value shown on a logarithmic scale")
        fig = px.scatter(frame, x="Monetary", y="AnomalyScore", color="Review status", log_x=True, render_mode="svg",
                         color_discrete_map=palette, hover_data=["CustomerID", "Recency", "Frequency"],
                         labels={"Monetary": "Monetary value (GBP, log scale)", "AnomalyScore": "Anomaly score"})
        fig.update_traces(marker=dict(size=5, opacity=.64, line=dict(width=0)))
        fig.update_xaxes(tickprefix="£")
        fig.add_hline(y=summary["threshold_score"], line_dash="dash", line_color=AMBER)
        chart(fig, "anomaly_scatter", height=310, legend=True)
    with st.container(border=True):
        controls = st.columns([1.3, 1.3, 1])
        with controls[0]:
            population = st.selectbox("Customer population", ["Flagged only", "All customers"], key="anomaly_population")
        with controls[1]:
            query = st.text_input("Customer ID", placeholder="Search by ID", key="anomaly_query")
        with controls[2]:
            top_n = st.selectbox("Rows shown", [25, 50, 100, 250], index=1, key="anomaly_limit")
        filtered = frame.loc[frame["IsAnomaly"]].copy() if population == "Flagged only" else frame.copy()
        if query.strip():
            filtered = filtered.loc[filtered["CustomerID"].str.contains(query.strip(), regex=False, na=False)]
        st.subheader("Customer review queue")
        st.caption(f"Showing {min(len(filtered), top_n):,} of {len(filtered):,} matching customers, ranked by score. CSV includes all matching customers.")
        table = filtered[["AnomalyRank", "CustomerID", "Recency", "Frequency", "Monetary", "AnomalyScore", "DecisionScore", "Review status", "LargestDeviationFeature", "LargestDeviationZ"]]
        st.dataframe(table.head(top_n), hide_index=True, width="stretch", height=310, key="anomaly_table",
                     column_config={"Monetary": st.column_config.NumberColumn("Monetary (GBP)", format="£%.2f"),
                                    "AnomalyScore": st.column_config.NumberColumn("Anomaly score", format="%.4f"),
                                    "DecisionScore": st.column_config.NumberColumn("Decision score", format="%.4f"),
                                    "LargestDeviationZ": st.column_config.NumberColumn("Largest feature z", format="%.2f")})
        st.download_button("Download review CSV", csv_bytes(table), "customer_anomalies.csv", "text/csv", key="anomaly_download", on_click="ignore", disabled=filtered.empty)
        st.caption("Largest feature deviation is descriptive context, not model feature attribution. The 2% contamination setting is an assumed review budget.")

