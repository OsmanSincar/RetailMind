# RetailMind

**Retail analytics and unsupervised data mining | Python 3.12 | Streamlit | Plotly**

RetailMind transforms the official UCI Online Retail transactions into a reproducible, decision-support BI dashboard. It separates positive sales from adjustments, profiles customers, identifies co-purchase patterns, and prioritizes unusual customer behavior for review. It does not claim to predict sales or detect verified fraud.

![Executive Overview](docs/screenshots/executive-overview.png)

| Gross positive sales | Sales invoices | RFM customers | Markets |
| ---: | ---: | ---: | ---: |
| £10.64M | 19,960 | 4,334 | 38 |

## Architecture

```mermaid
flowchart LR
    UCI[Official UCI ZIP] --> P[Preparation and quality audit]
    P --> S[Sales and adjustments Parquet]
    P --> R[RFM and invoice-product Parquet]
    P --> E[EDA JSON and CSV reports]
    R --> M[Mining engine]
    M --> A[Segmentation, rules and anomaly Parquet]
    M --> Q[Model metrics JSON]
    S --> E
    E --> D[Streamlit and Plotly BI dashboard]
    A --> D
    Q --> D
```

The preparation and mining stages run as independent Python commands. The dashboard is a read-only consumer of cached persisted artifacts: it never retrains models in response to navigation, filtering or export. Docker Compose starts the stages only when required artifacts are missing.

## Quick start

### Docker (one command)

With Docker Engine/Desktop running, from the repository root:

```bash
docker compose up --build
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). On the first run, the entrypoint downloads the official dataset and builds the preparation and mining artifacts before serving the dashboard. The `data/` and `reports/` bind mounts retain them between container runs; subsequent starts reuse complete outputs. The first run requires internet access to UCI and the dependency registries. If UCI is unavailable, manually download the official ZIP to `data/raw/online_retail.zip`. Stop with `docker compose down` (the local data and reports are retained).

### Local Python

Requires Python 3.12. Create a fresh isolated virtual environment (do not enable system site packages).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m retailmind.pipeline
.\.venv\Scripts\python.exe -m retailmind.mining
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

On macOS/Linux, use `.venv/bin/python` instead. Direct dependency versions are pinned to the tested local versions; pip resolves their transitive dependencies.

By default, the pipeline downloads and caches the official [UCI Online Retail ZIP](https://archive.ics.uci.edu/static/public/352/online%2Bretail.zip). If downloading is unavailable, save that ZIP as `data/raw/online_retail.zip` and rerun. The pipeline checks the archive, expected workbook, column names and 541,909 data rows. It records the downloaded archive's SHA-256 in the generated audit.

Offline fallback: if openpyxl is missing, the pipeline can read the fixed original UCI workbook with a limited standard-library XLSX reader. The audit records the reader used. When pytest is unavailable, run `python -m unittest discover -s tests -p test_data_contract.py -v`. Install the full requirements for the normal workflow.

Use `--force-download` to refresh the archive or `--archive PATH` to specify an existing official ZIP.

## Data preparation policy

- Read original Excel transactions, preserving invoice/customer/product IDs as strings.
- Count missing values and exact duplicate rows before normalization. Normalize identifiers and trim text, then record any additional normalized duplicates.
- Keep deduplicated rows with non-null essential fields, positive integer quantity, positive finite unit price and invoice numbers not starting with C as **positive sales**. Gross positive sales are not net accounting revenue.
- Preserve valid cancellation and negative-quantity lines separately in **adjustments**. These flags overlap; negative stock adjustments are not automatically verified customer refunds. No artificial matching to purchase invoices is performed.
- Rows with invalid required fields, or other non-positive quantity/price, are excluded from the analytical sales population and counted in an exclusive cleaning waterfall.
- Keep missing CustomerID in sales/market baskets; it does not represent an invented customer. RFM requires an identified customer. Missing descriptions/countries are not invented.
- Use a documented merchandise heuristic: stock code consists of five digits followed by zero or more uppercase letters. This excludes common service/administrative codes (e.g. POST, D, M); it may exclude legitimate exceptions. All positive sales, including non-merchandise, remain in sales.
- Do not remove large positive transactions solely because they are outliers.

## Outputs

Generated files are excluded from Git to keep the repository lightweight and reproducible.

| File | Contents |
| --- | --- |
| `data/processed/sales.parquet` | Positive sales, LineTotal in GBP, merchandise flag |
| `data/processed/adjustments.parquet` | Cancellation/negative-quantity lines and both flags |
| `data/processed/rfm.parquet` | One row per identified merchandise customer |
| `data/processed/invoice_items.parquet` | Unique InvoiceNo–StockCode pairs with summed quantity |
| `reports/data_quality.json` | Raw/normalized quality, exclusive cleaning waterfall, source hash |
| `reports/eda_summary.json` | Measured dates, counts, gross sales, RFM and basket indicators |
| `reports/monthly_sales.csv` | Monthly sales, invoice counts and quantities |
| `reports/country_sales.csv` | Country-level metrics |
| `reports/product_sales.csv` | Merchandise-product metrics |
| `reports/eda.html` | Offline interactive Plotly exploratory report |

**RFM definition:** recency is calendar days since last positive merchandise purchase, measured from the day after the last observed positive sale; frequency counts distinct invoices; monetary is the sum of positive merchandise spend (GBP), excluding returns. This is gross purchase behavior, not net customer lifetime value.

**Basket definition:** merchandise purchases grouped at InvoiceNo–StockCode granularity across all invoices, including unidentified customers; quantity is summed, and presence is represented by the unique invoice–item pair. Single-item invoices are retained for accurate support denominators.

The report uses the actual UCI observation period. Monthly comparisons should treat partial months accordingly.

## Tests and continuous integration

```bash
# Works on a fresh clone without the dataset:
python -m pytest -q -m "not real_data"

# Official dataset required (run preparation and mining first):
python -m pytest -q -m real_data

# Full suite after generating artifacts:
python -m pytest -q
```

The 21 original integration tests require the real UCI dataset and generated artifacts (7 preparation, 8 mining, 6 dashboard). Five additional dataset-independent unit tests cover ZIP structure validation, undefined metric handling, invalid RFM values, sparse support denominators and Unicode CSV round-trips. Their miniature fixtures are test-only, not analytical data. The CI workflow runs both categories on Python 3.12 in separate jobs; the offline job also builds the Docker image and reruns offline tests inside it. The integration job downloads UCI from its official source, runs the 21 real-data tests, starts the Compose dashboard, checks its HTTP health endpoint, and runs the six dashboard tests again inside the running container. It fails visibly if any stage fails.

For a manual data refresh in Docker, stop the app and run:

```bash
docker compose run --rm app python -m retailmind.pipeline --force-download
docker compose run --rm app python -m retailmind.mining
docker compose up
```

## Data source and attribution

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33.

Dataset page: https://archive.ics.uci.edu/dataset/352/online+retail

The dataset is licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The RetailMind source code is licensed separately under the [MIT License](LICENSE); MIT does not relicense the dataset. See [DATASET.md](DATASET.md) for citation and modifications. The cleaning and derived analytical outputs are transformations of the original data, not an official UCI publication. The repository does not include the original dataset.

## Stage 1 measured results

The following results were produced from the original UCI ZIP in the first local run, rather than synthetic data.

| Metric | Value |
| --- | ---: |
| Original transaction rows | 541,909 |
| Exact duplicate rows | 5,268 |
| Deduplicated positive sales rows | 524,878 |
| Cancellation/negative-quantity adjustments | 10,587 |
| Other non-positive rows excluded | 1,176 |
| Positive sales invoices | 19,960 |
| Identified merchandise customers (RFM) | 4,334 |
| Merchandise basket invoices | 19,773 |
| Unique invoice-product pairs | 517,254 |
| Gross positive sales (GBP) | 10,642,110.80 |

The normal pandas/openpyxl pipeline reproduced the measured results from the cached official ZIP. The release validation rebuilt artifacts in a separate directory to preserve the dashboard's original outputs. The dataset spans 1 December 2010 to 9 December 2011; the last recorded month is partial.

## Stage 2 — Data mining engine

Run with python -m retailmind.mining after Stage 1. It reads the four Stage 1 Parquet files, records their SHA-256 digests, and verifies that they were not modified. The random seed is 42.

### Methodology

- **Segmentation:** log1p transform each original RFM feature and standardize on the same population. K-Means uses 4 clusters and 10 initializations, with no score-based hyperparameter search. DBSCAN uses min_samples=10 and epsilon equal to the 90th percentile of each customer's 10-neighbor distance (including self). DBSCAN noise is excluded from its silhouette and Davies-Bouldin measurements. K-Means is scored both on all customers and on the exact DBSCAN non-noise subset, enabling a like-for-like comparison alongside coverage. Profile names and business actions are descriptive interpretations of original feature medians relative to population quantiles, not verified purchasing propensities.
- **Association mining:** sparse Boolean invoice-product presence, prefilter singleton support without dropping any invoice from the support denominator. Apriori and FP-Growth both use minimum support 0.02, minimum confidence 0.40, minimum lift 1.00, and maximum itemset size 3. Apriori uses low-memory candidate generation; the benchmark records itemset and rule generation wall time separately. Optional CLI flags: --min-support, --min-confidence, --min-lift and --max-len (2 to 4). Support is the fraction of all 19,773 merchandise invoices containing an itemset; confidence is conditional co-occurrence; lift compares it with the consequent's overall occurrence. Rules are associations, not causal effects.
- **Anomaly screening:** Isolation Forest on the same scaled RFM features with 200 estimators, random seed 42 and contamination 0.02. Higher AnomalyScore is more unusual; a negative DecisionScore is flagged. The 2% contamination is an assumed review budget, not observed fraud prevalence. The largest standardized feature deviation only provides descriptive context and is not a model feature attribution. No fraud labels, accuracy, or confirmed fraud claims are made.

### Stage 2 outputs

| File (under data/processed/mining/) | Contents |
| --- | --- |
| customer_segments.parquet | RFM plus both algorithms' customer-level assignments and noise flag |
| segment_profiles.parquet | Cluster counts, original-feature medians, monetary shares and interpretations |
| frequent_itemsets.parquet | Both algorithms' itemsets, descriptions, support and counts |
| association_rules.parquet | Both algorithms' directed rules, support, confidence, lift, and leverage |
| customer_anomalies.parquet | RFM, anomaly score, decision score, flag and rank |

reports/mining_summary.json contains algorithm parameters, metrics, model comparison, top real rules, anomaly context, input and output hashes, runtime and library versions. The local reproducibility check recorded byte-identical mining Parquet files across two independent runs. All outputs feed the Streamlit dashboard. Itemsets/rules contain separate rows for each algorithm; choose one algorithm for non-duplicated business presentation.

### Stage 2 measured results (real UCI data)

| Segmentation method / evaluation population | Customers | Clusters | Silhouette (higher) | Davies-Bouldin (lower) |
| --- | ---: | ---: | ---: | ---: |
| K-Means - all | 4,334 | 4 | 0.3361 | 1.0177 |
| K-Means - matching non-noise subset | 4,121 | 4 | 0.3459 | 1.0034 |
| DBSCAN - non-noise | 4,121 | 3 | 0.1787 | 1.6844 |

DBSCAN excluded 213 customers (4.91%); K-Means covers all records and scored better on the identical non-noise subset in this configuration. Its silhouette is still modest. The 699 high-value active customers (16.13%) account for 64.38% of gross merchandise spend within the RFM population.

| Algorithm | Frequent itemsets | Rules | Itemset + rule generation (s; final run) |
| --- | ---: | ---: | ---: |
| Apriori | 395 | 132 | 0.562 |
| FP-Growth | 395 | 132 | 1.674 |

Both algorithms found exactly the same itemsets and rules, with zero observed differences in support, confidence or lift. There are 90 frequent pairs and 3 frequent triples. The sparse matrix retains all 19,773 invoices, filtering 3,791 products down to 302 eligible singletons. Its CSR buffers use 1,071,461 bytes versus 5,971,446 theoretical bytes for a filtered dense Boolean matrix; this is input storage, not peak process memory.

- Most frequent product pair: JUMBO BAG PINK POLKADOT + JUMBO BAG RED RETROSPOT (825 invoices, 4.17% support).
- Highest-lift rule: PINK REGENCY TEACUP AND SAUCER -> GREEN REGENCY TEACUP AND SAUCER + ROSES REGENCY TEACUP AND SAUCER (2.74% support, 70.72% confidence, 18.23 lift).
- Isolation Forest flagged 87 customers (2.01%) for review. Their median monetary value was GBP 17,256.85, versus GBP 646.92 for other customers. These are unexplained outliers, not confirmed fraud.

Final mining runtime: 4.427 seconds. All five Parquet outputs were byte-identical in two independent runs. All original Stage 1 data artifact hashes matched. The original preparation and mining checks passed (15 tests). Benchmark timing depends on hardware, sample, thresholds and implementation; it is not a universal performance ranking. A Windows joblib physical-core detection warning fell back to the logical-core count; there were no failed mining algorithms or tests in the final run.

## Stage 3 — Interactive BI dashboard

Run the data preparation and mining commands once, then launch:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open http://127.0.0.1:8501 in a local browser.

| Page | Features |
| --- | --- |
| Executive Overview | Gross sales KPIs, monthly trend, markets, commercial insights and CSV |
| Customer Segmentation | Algorithm/segment filters, RFM scatter and distributions, profile shares and matched-sample performance |
| Market Basket Analysis | Product search, support/confidence/lift filters, co-purchase recommendations, CSV and algorithm benchmark |
| Anomaly Detection | Score distribution, spend comparison, ranked filterable review queue, explicit non-fraud disclaimer |
| Methodology & Model Performance | Dataset attribution, reconciliation waterfall, algorithm parameters, comparable metrics and limitations |

The dashboard uses a custom English-language BI theme and Plotly charts. Its presentation layer reads the saved Parquet/JSON/CSV artifacts via Streamlit cache_data with file timestamp and size keys. It does not train or rerun mining algorithms when navigating or changing filters. CSV downloads contain the current filtered rows and report values.

**Verification:** 21/21 tests passed (7 preparation, 8 mining and 6 dashboard tests). All five pages executed without exceptions in AppTest and rendered in the running Streamlit app in Chrome. Filters, empty states, customer search, direct navigation and CSV serialization were verified in AppTest; the downloaded monthly sales and cleaning steps CSVs also matched their source reports. The first cleaning CSV attempt failed in Chrome, but downloading again after revisiting the page succeeded. All screenshots below are actual captures of the running application (1920 × 911), not mockups.

### Dashboard gallery

| Customer Segmentation | Market Basket Analysis |
| --- | --- |
| ![Customer Segmentation](docs/screenshots/customer-segmentation.png) | ![Market Basket Analysis](docs/screenshots/market-basket-analysis.png) |

| Anomaly Detection | Methodology & Model Performance |
| --- | --- |
| ![Anomaly Detection](docs/screenshots/anomaly-detection.png) | ![Methodology and Model Performance](docs/screenshots/methodology-model-performance.png) |

View the [full-resolution screenshots](docs/screenshots/).

## Known limitations

- The historical data describes one UK-based online retailer, with most sales from the United Kingdom. It is not representative of all retailers or current consumer behavior.
- Gross positive sales exclude adjustments and are not net revenue or profit; cancellations are retained separately without matching to original invoices. Missing customer IDs are excluded from RFM, not sales or baskets.
- The merchandise StockCode heuristic can omit legitimate exceptions. Partial periods should not be compared as complete months.
- K-Means has modest silhouette quality; DBSCAN's metrics exclude noise. Segment names are descriptive, not independently validated customer preferences.
- Association rules describe observed co-occurrence, not causality or guaranteed recommendation performance; threshold and maximum itemset length restrict coverage.
- Isolation Forest has no verified fraud labels. Its 2% contamination parameter defines a review budget, not fraud prevalence.
- Timing and floating-point outputs can vary by platform, library versions and CPU threading. Direct dependencies are pinned; generated data and reports are not committed.

## License

[MIT](LICENSE) for the project source code. The UCI Online Retail dataset is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and is not bundled in this repository.
