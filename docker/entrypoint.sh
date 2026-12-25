#!/bin/sh
set -eu

# Explicit commands (e.g. tests or manual refreshes) bypass startup preparation.
if [ "${1:-serve}" != "serve" ]; then
    exec "$@"
fi

missing() {
    for path in "$@"; do
        [ -s "$path" ] || return 0
    done
    return 1
}

rebuilt=0
if missing data/processed/sales.parquet data/processed/adjustments.parquet \
    data/processed/rfm.parquet data/processed/invoice_items.parquet \
    reports/data_quality.json reports/eda_summary.json reports/monthly_sales.csv \
    reports/country_sales.csv reports/product_sales.csv; then
    python -m retailmind.pipeline
    rebuilt=1
fi
if [ "$rebuilt" -eq 1 ] || missing data/processed/mining/customer_segments.parquet \
    data/processed/mining/segment_profiles.parquet data/processed/mining/frequent_itemsets.parquet \
    data/processed/mining/association_rules.parquet data/processed/mining/customer_anomalies.parquet \
    reports/mining_summary.json; then
    python -m retailmind.mining
fi
exec python -m streamlit run app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true
