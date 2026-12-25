"""Run Task 002 with: python -m retailmind.mining"""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import logging
from pathlib import Path
from time import perf_counter

import pandas as pd

from retailmind.anomaly import detect_anomalies
from retailmind.association import mine_baskets
from retailmind.segmentation import SEED, segment_customers, transform_rfm
from retailmind.source import sha256_file

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("retailmind.mining")
INPUTS = ("sales", "adjustments", "rfm", "invoice_items")


def save_parquet(frame: pd.DataFrame, path: Path) -> dict:
    temporary = path.with_suffix(".parquet.tmp")
    try:
        frame.to_parquet(temporary, engine="pyarrow", compression="snappy", index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"rows": len(frame), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def run(
    data_dir: Path,
    reports_dir: Path,
    min_support: float = .02,
    min_confidence: float = .4,
    min_lift: float = 1.0,
    max_len: int = 3,
) -> dict:
    started = perf_counter()
    processed = data_dir / "processed"
    inputs = {name: processed / f"{name}.parquet" for name in INPUTS}
    if not all(path.is_file() for path in inputs.values()):
        raise FileNotFoundError("Run python -m retailmind.pipeline first to generate Task 001 outputs.")
    hashes = {name: sha256_file(path) for name, path in inputs.items()}
    rfm = pd.read_parquet(inputs["rfm"]).sort_values("CustomerID").reset_index(drop=True)
    basket = pd.read_parquet(inputs["invoice_items"])
    sales = pd.read_parquet(inputs["sales"], columns=["StockCode", "Description", "InvoiceDate", "IsMerchandise"])
    descriptions = (
        sales.loc[sales["IsMerchandise"] & sales["Description"].notna()]
        .sort_values("InvoiceDate", kind="stable")
        .drop_duplicates("StockCode", keep="last")
        .set_index("StockCode")["Description"].to_dict()
    )
    del sales
    x, scaler = transform_rfm(rfm)
    LOG.info("Segmenting %s real RFM customers", f"{len(rfm):,}")
    segments, profiles, segmentation = segment_customers(rfm, x)
    segmentation["scaling"] = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
    LOG.info("K-Means clusters: %d; DBSCAN clusters: %d; noise: %d",
             segmentation["kmeans"]["all_customers"]["clusters"], segmentation["dbscan"]["non_noise_customers"]["clusters"],
             segmentation["dbscan"]["noise_customers"])

    LOG.info("Mining %s real invoice-product pairs with Apriori and FP-Growth", f"{len(basket):,}")
    itemsets, rules, association = mine_baskets(basket, descriptions, min_support, min_confidence, min_lift, max_len)
    LOG.info("Itemset equality: %s; rule equality: %s",
             association["itemset_comparison"]["identical_within_tolerance"],
             association["rule_comparison"]["identical_within_tolerance"])

    LOG.info("Running Isolation Forest")
    anomalies, anomaly_summary = detect_anomalies(rfm, x)
    LOG.info("Flagged %d customers for review", anomaly_summary["flagged_customers"])

    output_dir = processed / "mining"
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, frame in (
        ("customer_segments", segments), ("segment_profiles", profiles),
        ("frequent_itemsets", itemsets), ("association_rules", rules),
        ("customer_anomalies", anomalies),
    ):
        outputs[name] = save_parquet(frame, output_dir / f"{name}.parquet")
        LOG.info("Saved %s (%s rows)", name, f"{len(frame):,}")
    unchanged = all(sha256_file(path) == hashes[name] for name, path in inputs.items())
    if not unchanged:
        raise RuntimeError("Task 001 input artifacts changed during mining.")
    summary = {
        "stage": "TASK-002",
        "seed": SEED,
        "input_sha256": hashes,
        "task001_inputs_unchanged": unchanged,
        "library_versions": {name: version(name) for name in ("pandas", "numpy", "scikit-learn", "mlxtend", "scipy", "pyarrow")},
        "segmentation": segmentation,
        "segment_profiles": profiles.to_dict(orient="records"),
        "association": association,
        "anomaly": anomaly_summary,
        "outputs": outputs,
        "runtime_seconds": round(perf_counter() - started, 3),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / "mining_summary.json"
    temporary = path.with_suffix(".json.tmp")
    try:
        temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    LOG.info("Mining complete in %.3f seconds", summary["runtime_seconds"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="RetailMind customer segmentation, association rules and anomaly detection")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--min-support", type=float, default=.02)
    parser.add_argument("--min-confidence", type=float, default=.4)
    parser.add_argument("--min-lift", type=float, default=1.0)
    parser.add_argument("--max-len", type=int, default=3)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        result = run(args.data_dir, args.reports_dir, args.min_support, args.min_confidence, args.min_lift, args.max_len)
    except Exception as exc:
        parser.exit(1, f"Mining failed: {exc}\n")
    print(json.dumps({
        "segmentation": result["segmentation"],
        "association_benchmark": result["association"]["algorithms"],
        "itemset_comparison": result["association"]["itemset_comparison"],
        "rule_comparison": result["association"]["rule_comparison"],
        "anomaly_customers": result["anomaly"]["flagged_customers"],
        "runtime_seconds": result["runtime_seconds"],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

