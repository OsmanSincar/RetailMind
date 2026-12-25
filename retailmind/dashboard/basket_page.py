"""Filterable saved association rules and item recommendations."""
from __future__ import annotations

import math
import pandas as pd
import plotly.express as px
import streamlit as st

from retailmind.dashboard.charts import chart
from retailmind.dashboard.data import csv_bytes, rules_view
from retailmind.dashboard.style import TEAL, NAVY, heading

RULE_TABLE = ["If purchased", "Also purchased", "Support (%)", "Confidence (%)", "Lift", "SupportCount", "Antecedent codes", "Consequent codes"]


def benchmark_frame(mining: dict) -> pd.DataFrame:
    algorithms = mining["association"]["algorithms"]
    return pd.DataFrame([
        {"Algorithm": name, "Frequent itemsets": metrics["itemset_count"], "Pairs": metrics["pair_count"], "Triples": metrics["triple_count"], "Rules": metrics["rule_count"],
         "Itemset time (s)": metrics["itemset_seconds"], "Rule time (s)": metrics["rule_seconds"], "Total time (s)": metrics["total_algorithm_seconds"]}
        for name, metrics in algorithms.items()
    ])


def benchmark_table(mining: dict, key: str = "basket_benchmark") -> None:
    st.dataframe(benchmark_frame(mining), hide_index=True, width="stretch", key=key,
                 column_config={name: st.column_config.NumberColumn(format="%.3f") for name in ("Itemset time (s)", "Rule time (s)", "Total time (s)")})
    comparison = mining["association"]
    if comparison["itemset_comparison"]["identical_within_tolerance"] and comparison["rule_comparison"]["identical_within_tolerance"]:
        st.caption("Both algorithms produced the same itemsets and rules, with matching support, confidence and lift. Timings are from the saved local benchmark, not a universal ranking.")
    else:
        st.warning("The saved comparison found differences; consult mining_summary.json before interpreting algorithm outputs.")


def render(mining: dict) -> None:
    heading("Market Basket Analysis", "Explore product co-purchase patterns and evidence-based cross-sell candidates.")
    rules = rules_view()
    association = mining["association"]
    parameters = association["parameters"]
    filters = st.columns([1, 1.3, 1.3, 1.3])
    with filters[0]:
        algorithm = st.selectbox("Algorithm", ["Apriori", "FP-Growth"], key="basket_algorithm")
    base = rules.loc[rules["Algorithm"].eq(algorithm)].copy()
    support_min = float(parameters["min_support"] * 100)
    confidence_min = float(parameters["min_confidence"] * 100)
    lift_min = float(parameters["min_lift"])
    with filters[1]:
        support = st.slider("Minimum support (%)", min_value=support_min, max_value=max(support_min + .1, math.ceil(float(base["Support (%)"].max()) * 10) / 10 + .1) if not base.empty else 100.0, value=support_min, step=0.1, key="basket_support")
    with filters[2]:
        confidence = st.slider("Minimum confidence (%)", min_value=confidence_min, max_value=100.0, value=confidence_min, step=1.0, key="basket_confidence")
    with filters[3]:
        lift = st.slider("Minimum lift", min_value=lift_min, max_value=max(lift_min + .1, float(base["Lift"].max()) + .1 if not base.empty else 20.0), value=lift_min, step=.1, key="basket_lift")
    search = st.text_input("Search products or stock codes", placeholder="e.g. Regency, jumbo bag, 22698", key="basket_search")
    view = base.loc[(base["Support (%)"] >= support - 1e-10) & (base["Confidence (%)"] >= confidence - 1e-10) & (base["Lift"] >= lift - 1e-10)]
    if search.strip():
        view = view.loc[view["Search"].str.contains(search.strip().casefold(), regex=False, na=False)]
    view = view.sort_values(["Lift", "Confidence", "Support"], ascending=False)
    metrics = st.columns(4)
    metrics[0].metric("Rules matching filters", f"{len(view):,}")
    metrics[1].metric("Merchandise invoices", f'{association["matrix"]["invoices"]:,}')
    metrics[2].metric("Highest lift in view", f'{view["Lift"].max():.2f}×' if not view.empty else "—")
    metrics[3].metric("Median confidence", f'{view["Confidence"].median():.1%}' if not view.empty else "—")
    left, right = st.columns([1.45, 1])
    with left:
        with st.container(border=True):
            st.subheader("Rule landscape")
            st.caption("Support and confidence with lift encoded by colour")
            if view.empty:
                st.info("No rules satisfy these filters. Lower the thresholds or clear the search.")
            else:
                fig = px.scatter(
                    view, x="Support (%)", y="Confidence (%)", color="Lift", size="SupportCount", size_max=22,
                    color_continuous_scale=["#D6E9E7", TEAL, NAVY], custom_data=["If purchased", "Also purchased", "Lift", "SupportCount"],
                )
                fig.update_traces(marker=dict(opacity=.83, line=dict(width=.5, color="white")),
                                  hovertemplate="If: %{customdata[0]}<br>Then: %{customdata[1]}<br>Support %{x:.2f}%<br>Confidence %{y:.2f}%<br>Lift %{customdata[2]:.2f}×<br>Invoices %{customdata[3]:,}<extra></extra>")
                fig.update_xaxes(ticksuffix="%")
                fig.update_yaxes(ticksuffix="%")
                chart(fig, "basket_landscape", height=338)
    with right:
        with st.container(border=True):
            st.subheader("Product recommendations")
            st.caption("Single-product antecedents from the selected algorithm. Current rule filters apply.")
            single = base.loc[base["Single antecedent"]].drop_duplicates("Antecedent codes")
            products = dict(zip(single["Antecedent codes"], single["If purchased"]))
            if products:
                product = st.selectbox("When a customer purchases", list(products), format_func=lambda code: products[code], key=f"basket_product_{algorithm}")
                recommendations = view.loc[(view["Single antecedent"]) & view["Antecedent codes"].eq(product)].head(6)
                if recommendations.empty:
                    st.info("No recommendations for this product under the active filters.")
                else:
                    rec = recommendations[["Also purchased", "Confidence (%)", "Lift", "SupportCount"]].copy()
                    rec.columns = ["Suggested co-purchase", "Confidence (%)", "Lift", "Invoices"]
                    st.dataframe(rec, hide_index=True, width="stretch", height=240, key="basket_recommendations",
                                 column_config={"Confidence (%)": st.column_config.NumberColumn(format="%.2f"), "Lift": st.column_config.NumberColumn(format="%.2f")})
                    st.caption("Co-occurrence is observational; recommendations do not imply causality or guaranteed purchases.")
            else:
                st.info("No saved single-product rules are available.")
    with st.container(border=True):
        st.subheader("Association rules")
        visible = view[RULE_TABLE].rename(columns={"SupportCount": "Invoices"})
        st.dataframe(
            visible, hide_index=True, width="stretch", height=300, key="basket_rules",
            column_config={name: st.column_config.NumberColumn(format="%.2f") for name in ("Support (%)", "Confidence (%)", "Lift")},
        )
        st.download_button("Download filtered rules CSV", csv_bytes(visible), "association_rules.csv", "text/csv", key="basket_download", on_click="ignore", disabled=view.empty)
        st.caption(f'Support uses all {association["matrix"]["invoices"]:,} original merchandise invoices. The dashboard filters already-mined rules; it does not remine the data.')
    with st.container(border=True):
        st.subheader("Algorithm benchmark")
        benchmark_table(mining)

