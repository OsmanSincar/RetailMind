"""Exploratory analysis and self-contained Plotly report."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px


def money(value: float) -> float:
    return round(float(value), 2)


def build_eda(
    sales: pd.DataFrame,
    adjustments: pd.DataFrame,
    rfm: pd.DataFrame,
    basket: pd.DataFrame,
    snapshot: pd.Timestamp,
    reports_dir: Path,
) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    products = sales.loc[sales["IsMerchandise"]]
    monthly = (
        sales.assign(Month=sales["InvoiceDate"].dt.to_period("M").astype(str))
        .groupby("Month", as_index=False)
        .agg(GrossSalesGBP=("LineTotal", "sum"), Invoices=("InvoiceNo", "nunique"), Units=("Quantity", "sum"))
        .sort_values("Month")
    )
    countries = (
        sales.assign(Country=sales["Country"].fillna("Unknown"))
        .groupby("Country", as_index=False)
        .agg(GrossSalesGBP=("LineTotal", "sum"), Invoices=("InvoiceNo", "nunique"))
        .sort_values("GrossSalesGBP", ascending=False)
    )
    labels = products.dropna(subset=["Description"]).drop_duplicates("StockCode", keep="last").set_index("StockCode")["Description"]
    popular = (
        products.groupby("StockCode", as_index=False)
        .agg(GrossSalesGBP=("LineTotal", "sum"), Invoices=("InvoiceNo", "nunique"), Units=("Quantity", "sum"))
        .sort_values("GrossSalesGBP", ascending=False)
    )
    popular.insert(1, "Description", popular["StockCode"].map(labels).fillna("Unknown"))
    for name, table in (("monthly_sales", monthly), ("country_sales", countries), ("product_sales", popular)):
        table.to_csv(reports_dir / f"{name}.csv", index=False, float_format="%.6f")

    basket_sizes = basket.groupby("InvoiceNo").size()
    summary = {
        "population": "deduplicated positive-price positive-quantity non-cancelled sales",
        "observed_first_sale": str(sales["InvoiceDate"].min()),
        "observed_last_sale": str(sales["InvoiceDate"].max()),
        "positive_sales_rows": len(sales),
        "gross_sales_gbp": money(sales["LineTotal"].sum()),
        "gross_merchandise_sales_gbp": money(products["LineTotal"].sum()),
        "positive_sales_invoices": int(sales["InvoiceNo"].nunique()),
        "identified_customers": int(sales["CustomerID"].nunique()),
        "countries": int(sales["Country"].nunique()),
        "merchandise_products": int(products["StockCode"].nunique()),
        "units": int(sales["Quantity"].sum()),
        "adjustment_rows": len(adjustments),
        "adjustment_invoices": int(adjustments["InvoiceNo"].nunique()),
        "rfm_snapshot": snapshot.date().isoformat(),
        "rfm_customers": len(rfm),
        "rfm_total_monetary_gbp": money(rfm["Monetary"].sum()),
        "rfm_median_recency_days": float(rfm["Recency"].median()),
        "rfm_median_frequency": float(rfm["Frequency"].median()),
        "rfm_median_monetary_gbp": money(rfm["Monetary"].median()),
        "basket_invoices": int(basket["InvoiceNo"].nunique()),
        "basket_products": int(basket["StockCode"].nunique()),
        "basket_invoice_product_pairs": len(basket),
        "basket_median_distinct_products": float(basket_sizes.median()),
        "basket_single_item_invoices": int(basket_sizes.eq(1).sum()),
        "largest_positive_line_total_gbp": money(sales["LineTotal"].max()),
        "largest_positive_line_quantity": int(sales["Quantity"].max()),
        "top_month": monthly.loc[monthly["GrossSalesGBP"].idxmax(), "Month"],
        "top_country": countries.iloc[0]["Country"],
        "top_country_gross_sales_gbp": money(countries.iloc[0]["GrossSalesGBP"]),
        "top_merchandise_product": str(popular.iloc[0]["StockCode"]),
        "top_merchandise_description": str(popular.iloc[0]["Description"]),
        "notes": [
            "First/last months may be partial; the source ends in early December 2011.",
            "Gross positive sales are not accounting net revenue; refunds/adjustments are stored separately.",
            "Missing CustomerID does not exclude rows from sales or baskets.",
            "No upper-tail outliers are removed; inspect unusual orders before modelling.",
            "Merchandise is a documented StockCode-format heuristic, not an authoritative product category.",
        ],
    }

    figures = [
        px.line(monthly, x="Month", y="GrossSalesGBP", markers=True, title="Monthly gross sales (GBP)"),
        px.bar(countries.head(10).sort_values("GrossSalesGBP"), x="GrossSalesGBP", y="Country", orientation="h", title="Top 10 countries by gross sales"),
        px.bar(popular.head(10).sort_values("GrossSalesGBP"), x="GrossSalesGBP", y="Description", orientation="h", title="Top 10 merchandise products by gross sales"),
        px.histogram(rfm, x="Recency", nbins=24, title="Customer recency (days)"),
        px.histogram(basket_sizes.rename("DistinctProducts").reset_index(), x="DistinctProducts", log_y=True, title="Basket size distribution (log count)"),
    ]
    for figure in figures:
        figure.update_layout(template="plotly_white", margin=dict(l=30, r=30, t=65, b=30), height=460)
    fragments = [fig.to_html(full_html=False, include_plotlyjs=(index == 0), config={"responsive": True}) for index, fig in enumerate(figures)]
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RetailMind | Exploratory analysis</title>
<style>body{{background:#f4f6f9;color:#172638;font:16px system-ui;margin:0}}main{{max-width:1180px;margin:auto;padding:28px}}header{{margin-bottom:20px}}h1{{font-size:32px;margin:0 0 8px}}.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}}.stat,.panel{{background:white;border:1px solid #dce3ed;border-radius:14px;padding:16px;margin-bottom:12px}}.stat b{{display:block;font-size:25px;margin-top:8px}}.muted{{color:#546579}}.charts{{display:grid;gap:12px}}@media(min-width:900px){{.charts{{grid-template-columns:1fr 1fr}}.charts .panel:first-child{{grid-column:span 2}}}}</style>
</head><body><main><header><h1>RetailMind · Exploratory analysis</h1><p class="muted">UCI Online Retail | Positive sales, not net revenue</p></header>
<div class="stats">
<div class="stat">Gross sales (GBP)<b>£{summary['gross_sales_gbp']:,.2f}</b></div>
<div class="stat">Sales invoices<b>{summary['positive_sales_invoices']:,}</b></div>
<div class="stat">RFM customers<b>{summary['rfm_customers']:,}</b></div>
<div class="stat">Basket products<b>{summary['basket_products']:,}</b></div>
</div><div class="panel muted">Positive-price, positive-quantity, non-cancelled deduplicated sales. RFM uses identified merchandise purchasers only. Return/cancellation adjustments are separate; the last month is partial.</div>
<div class="charts">{''.join('<section class="panel">'+fragment+'</section>' for fragment in fragments)}</div>
<p class="muted">Source: Daqing Chen (2015), UCI Online Retail, CC BY 4.0. DOI: 10.24432/C5BW33.</p></main></body></html>"""
    (reports_dir / "eda.html").write_text(html, encoding="utf-8")
    (reports_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary

