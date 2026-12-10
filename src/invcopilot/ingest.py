"""Load raw transaction files (CSV or Excel) into a DataFrame."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Excel export.

    The UCI Online Retail II download is an .xlsx with two sheets (2009-2010 and
    2010-2011); all sheets are stacked into one table. Reading the workbook is slow
    (a minute or two), so save the result as CSV once and reuse that.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        sheets = pd.read_excel(path, sheet_name=None)
        return pd.concat(sheets.values(), ignore_index=True)
    if suffix == ".csv":
        try:
            return pd.read_csv(path)
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="latin-1")
    raise ValueError(f"Unsupported file type: {suffix}")
