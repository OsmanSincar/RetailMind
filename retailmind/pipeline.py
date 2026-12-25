"""Run with: python -m retailmind.pipeline"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

from retailmind.eda import build_eda
from retailmind.prepare import build_invoice_items, build_rfm, prepare_transactions
from retailmind.source import DATASET_PAGE, DATASET_URL, download_archive, read_online_retail, sha256_file

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("retailmind")


def run(data_dir: Path, reports_dir: Path, archive_path: Path | None = None, force: bool = False) -> dict:
    start = perf_counter()
    archive = download_archive(archive_path or data_dir / "raw" / "online_retail.zip", force)
    LOG.info("Reading %s (%.2f MB)", archive, archive.stat().st_size / 1e6)
    raw = read_online_retail(archive)
    LOG.info("Read %s rows", f"{len(raw):,}")
    sales, adjustments, audit = prepare_transactions(raw)
    audit["excel_reader"] = raw.attrs.get("excel_reader", "unknown")
    del raw
    rfm, snapshot = build_rfm(sales)
    basket = build_invoice_items(sales)
    if sum(audit["exclusive_dedup_waterfall"].values()) != audit["deduplicated_rows"]:
        raise RuntimeError("Cleaning waterfall does not reconcile.")
    if sales.empty or adjustments.empty or rfm.empty or basket.empty:
        raise RuntimeError("Unexpected empty analytical population.")
    processed = data_dir / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    for name, frame in (("sales", sales), ("adjustments", adjustments), ("rfm", rfm), ("invoice_items", basket)):
        path = processed / f"{name}.parquet"
        temporary = path.with_suffix(".parquet.tmp")
        try:
            frame.to_parquet(temporary, engine="pyarrow", compression="snappy", index=False)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        LOG.info("Saved %s (%s rows, %.2f MB)", path, f"{len(frame):,}", path.stat().st_size / 1e6)
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary = build_eda(sales, adjustments, rfm, basket, snapshot, reports_dir)
    audit["source"] = {
        "dataset_page": DATASET_PAGE,
        "download_url": DATASET_URL,
        "sha256": sha256_file(archive),
        "size_bytes": archive.stat().st_size,
        "license": "CC BY 4.0",
    }
    audit["runtime_seconds"] = round(perf_counter() - start, 2)
    (reports_dir / "data_quality.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    LOG.info("Pipeline completed in %.2f seconds", audit["runtime_seconds"])
    return {"quality": audit, "eda": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="RetailMind UCI Online Retail preparation pipeline")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--archive", type=Path, help="Use a local official UCI ZIP")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        result = run(args.data_dir, args.reports_dir, args.archive, args.force_download)
    except Exception as exc:
        parser.exit(1, f"Pipeline failed: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

