"""RetailMind BI dashboard. Run: streamlit run app.py"""
from __future__ import annotations

import streamlit as st

from retailmind.dashboard import anomaly_page, basket_page, methodology_page, overview, segmentation_page
from retailmind.dashboard.data import REQUIRED, report_json
from retailmind.dashboard.style import apply_style

PAGES = {
    "executive-overview": "Executive Overview",
    "customer-segmentation": "Customer Segmentation",
    "market-basket-analysis": "Market Basket Analysis",
    "anomaly-detection": "Anomaly Detection",
    "methodology-model-performance": "Methodology & Model Performance",
}

st.set_page_config(page_title="RetailMind | Retail intelligence", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
apply_style()
missing = [path.name for path in REQUIRED if not path.is_file()]
if missing:
    st.error("Analysis artifacts are missing. Run the data preparation and mining commands first.")
    st.code("python -m retailmind.pipeline\npython -m retailmind.mining", language="bash")
    st.caption("Missing: " + ", ".join(missing))
    st.stop()
eda = report_json("eda_summary")
quality = report_json("data_quality")
mining = report_json("mining_summary")

slugs, titles = list(PAGES), list(PAGES.values())
requested = st.query_params.get("page", slugs[0])
default_index = slugs.index(requested) if requested in slugs else 0
with st.sidebar:
    st.markdown('<div class="rm-brand">Retail<strong>Mind</strong></div><div class="rm-sidebar-sub">Retail intelligence platform</div>', unsafe_allow_html=True)
    page = st.radio("Analysis pages", titles, index=default_index, key="navigation", label_visibility="collapsed")
    st.markdown(f'<div class="rm-sidebar-info"><strong>OBSERVATION PERIOD</strong><br>{eda["observed_first_sale"][:10]} — {eda["observed_last_sale"][:10]}<br><br><strong>DATA SOURCE</strong><br>UCI Online Retail · GBP</div>', unsafe_allow_html=True)
    st.markdown("[Dataset & attribution](https://archive.ics.uci.edu/dataset/352/online+retail)")
selected_slug = slugs[titles.index(page)]
if requested != selected_slug:
    st.query_params["page"] = selected_slug

if selected_slug == "executive-overview":
    overview.render(eda, quality, mining)
elif selected_slug == "customer-segmentation":
    segmentation_page.render(mining)
elif selected_slug == "market-basket-analysis":
    basket_page.render(mining)
elif selected_slug == "anomaly-detection":
    anomaly_page.render(mining)
elif selected_slug == "methodology-model-performance":
    methodology_page.render(eda, quality, mining)

