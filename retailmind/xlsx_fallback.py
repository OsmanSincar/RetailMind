"""Read the fixed UCI workbook offline when openpyxl is unavailable.

This is deliberately limited to the original single-sheet UCI XLSX layout.
Normal installations use pandas/openpyxl, not this fallback.
"""
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pandas as pd

from retailmind.source import COLUMNS, TEXT_COLUMNS

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def read_uci_workbook(archive_path: Path, member: str) -> pd.DataFrame:
    rows = []
    with ZipFile(archive_path) as archive, ZipFile(BytesIO(archive.read(member))) as xlsx:
        workbook = ET.fromstring(xlsx.read("xl/workbook.xml"))
        sheets = workbook.findall(f"{NS}sheets/{NS}sheet")
        if len(sheets) != 1 or sheets[0].get("name") != "Online Retail":
            raise ValueError("Unsupported workbook layout")
        shared = ET.fromstring(xlsx.read("xl/sharedStrings.xml"))
        strings = ["".join(node.text or "" for node in si.iter(f"{NS}t")) for si in shared.findall(f"{NS}si")]
        with xlsx.open("xl/worksheets/sheet1.xml") as sheet:
            for _, element in ET.iterparse(sheet, events=("end",)):
                if element.tag != f"{NS}row":
                    continue
                values = [None] * 8
                for cell in element.findall(f"{NS}c"):
                    ref = cell.get("r", "")
                    if not ref or ref[0] not in "ABCDEFGH" or not ref[1:].isdigit():
                        raise ValueError(f"Unsupported cell reference {ref}")
                    v = cell.findtext(f"{NS}v")
                    if v is None:
                        continue
                    kind = cell.get("t", "n")
                    if kind == "s":
                        value = strings[int(v)]
                    elif kind == "n":
                        value = v
                    else:
                        raise ValueError(f"Unsupported cell type {kind}")
                    values[ord(ref[0]) - ord("A")] = value
                rows.append(values)
                element.clear()
    if not rows or rows[0] != COLUMNS:
        raise ValueError("Unexpected UCI workbook header")
    frame = pd.DataFrame(rows[1:], columns=COLUMNS)
    for column in TEXT_COLUMNS:
        frame[column] = frame[column].replace("", pd.NA).astype("string")
    for column in ("Quantity", "UnitPrice"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["InvoiceDate"] = pd.to_datetime(
        pd.to_numeric(frame["InvoiceDate"], errors="raise"), unit="D", origin="1899-12-30",
    ).dt.round("ms")
    return frame

