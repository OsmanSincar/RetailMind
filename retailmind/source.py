"""Official UCI data acquisition and schema checks."""
from __future__ import annotations

import hashlib
from io import BytesIO
import shutil
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd

DATASET_URL = "https://archive.ics.uci.edu/static/public/352/online%2Bretail.zip"
DATASET_PAGE = "https://archive.ics.uci.edu/dataset/352/online+retail"
EXPECTED_ROWS = 541_909
WORKBOOK_NAME = "Online Retail.xlsx"
COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
    "UnitPrice", "CustomerID", "Country",
]
TEXT_COLUMNS = ["InvoiceNo", "StockCode", "Description", "CustomerID", "Country"]


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def workbook_member(path: Path) -> str:
    with ZipFile(path) as archive:
        matches = [name for name in archive.namelist() if Path(name).name == WORKBOOK_NAME]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {WORKBOOK_NAME!r} in {path}.")
        return matches[0]


def download_archive(path: Path, force: bool = False) -> Path:
    """Reuse a local ZIP or download the official source atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        workbook_member(path)
        return path
    partial = path.with_suffix(path.suffix + ".part")
    try:
        request = Request(DATASET_URL, headers={"User-Agent": "RetailMind/1.0"})
        with urlopen(request, timeout=60) as response, partial.open("wb") as file:
            shutil.copyfileobj(response, file)
        workbook_member(partial)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def read_online_retail(path: Path) -> pd.DataFrame:
    member = workbook_member(path)
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        from retailmind.xlsx_fallback import read_uci_workbook
        frame = read_uci_workbook(path, member)
        frame.attrs["excel_reader"] = "stdlib_uci_xlsx_fallback"
    else:
        with ZipFile(path) as archive, BytesIO(archive.read(member)) as workbook:
            frame = pd.read_excel(
                workbook, engine="openpyxl", dtype={name: "string" for name in TEXT_COLUMNS},
                keep_default_na=False, na_values=[""],
            )
        frame.attrs["excel_reader"] = "pandas_openpyxl"
    if list(frame.columns) != COLUMNS or len(frame) != EXPECTED_ROWS:
        raise ValueError(f"Unexpected UCI schema/size: {frame.shape}, columns={list(frame.columns)}")
    return frame

