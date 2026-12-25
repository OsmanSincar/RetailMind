"""Executive overview using the saved EDA and mining summaries."""
from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from retailmind.dashboard.charts import chart
from retailmind.dashboard.data import csv_bytes, report_csv
from retailmind.dashboard.style import TEAL, NAVY, compact_money, finding, heading, money


def render(eda: dict, quality: dict, mining: dict) -> None:
    heading("Executive Overview", "Sales performance and customer purchase behaviour across the UCI Online Retail observation period.")
    metrics = st.columns(4)
    metrics[0].metric("Gross positive sales", compact_money(eda["gross_sales_gbp"]), help=f'{money(eda["gross_sales_gbp"])} across positive sales, not accounting net revenue.')
    metrics[1].metric("Sales invoices", f'{eda["positive_sales_invoices"]:,}')
    metrics[2].metric("RFM customers", f'{eda["rfm_customers"]:,}', help="Identified customers with positive merchandise purchases.")
    metrics[3].metric("Markets", f'{eda["countries"]:,}')
    monthly = report_csv("monthly_sales")
    countries = report_csv("country_sales")
    left, right = st.columns([1.55, 1])
    with left:
        with st.container(border=True):
            st.subheader("Revenue trend")
            st.caption("Monthly gross positive sales · GBP")
            fig = go.Figure(go.Scatter(
                x=monthly["Month"], y=monthly["GrossSalesGBP"], mode="lines+markers",
                line=dict(color=TEAL, width=3), marker=dict(size=7, color=TEAL),
                fill="tozeroy", fillcolor="rgba(8,127,120,.10)",
                customdata=monthly["Invoices"],
                hovertemplate="%{x}<br>Gross sales: £%{y:,.2f}<br>Invoices: %{customdata:,}<extra></extra>",
            ))
            fig.update_yaxes(tickprefix="£", tickformat="~s", rangemode="tozero")
            fig.update_xaxes(type="category", tickangle=-36, title=None)
            chart(fig, "overview_monthly", height=315)
            st.caption("December 2011 is a partial month; gross sales exclude cancellations and non-positive lines.")
            st.download_button("Download monthly sales CSV", csv_bytes(monthly), "monthly_sales.csv", "text/csv", key="overview_monthly_download", on_click="ignore")
    with right:
        with st.container(border=True):
            st.subheader("Top sales markets")
            st.caption("Top eight countries by gross positive sales")
            market = countries.head(8).sort_values("GrossSalesGBP")
            fig = px.bar(market, x="GrossSalesGBP", y="Country", orientation="h", color_discrete_sequence=[NAVY], custom_data=["Invoices"])
            fig.update_traces(hovertemplate="%{y}<br>Gross sales: £%{x:,.2f}<br>Invoices: %{customdata[0]:,}<extra></extra>")
            fig.update_xaxes(tickprefix="£", tickformat="~s", title=None)
            fig.update_yaxes(title=None)
            chart(fig, "overview_countries", height=315)
            st.caption(f'{eda["countries"]} markets in the full positive-sales population.')
            st.download_button("Download country sales CSV", csv_bytes(countries), "country_sales.csv", "text/csv", key="overview_country_download", on_click="ignore")

    st.subheader("Commercial insights")
    high_value = max((p for p in mining["segment_profiles"] if p["Algorithm"] == "K-Means"), key=lambda p: p["MonetaryShare"])
    association = mining["association"]
    strongest = association["top_rules_by_lift"][0] if association["top_rules_by_lift"] else None
    insights = st.columns(3)
    with insights[0]:
        finding("Spend concentration", f'{high_value["MonetaryShare"]:.1%} of spend', f'{high_value["Customers"]:,} {high_value["SegmentName"].lower()} customers account for this share of RFM merchandise spend.')
    with insights[1]:
        finding("Leading country", f'{eda["top_country_gross_sales_gbp"] / eda["gross_sales_gbp"]:.1%} of sales', f'{eda["top_country"]} contributes {compact_money(eda["top_country_gross_sales_gbp"])} in gross positive sales.')
    with insights[2]:
        if strongest:
            finding("Strongest basket rule", f'{strongest["Lift"]:.2f}× lift', f'Observed co-purchase rule across {strongest["SupportCount"]:,} invoices; {strongest["Confidence"]:.1%} confidence.')
        else:
            finding("Basket rules", "No rules", "No saved rules met the configured thresholds.")
    st.caption(f'{quality["raw_rows"]:,} original rows · {eda["positive_sales_rows"]:,} positive sales rows · {eda["basket_invoices"]:,} merchandise baskets. Source: UCI Online Retail, CC BY 4.0.')

