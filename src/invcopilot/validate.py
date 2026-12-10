"""Ingest validation and cleaning.

Rule of thumb: a bad file must fail loudly, not quietly produce wrong reorder advice.
Blocking problems raise DataValidationError. Everything dropped during cleaning is counted
in the returned report so you can see exactly what happened to your rows.
"""
from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"]

# Older versions of the UCI file and some exports use different column names.
COLUMN_ALIASES = {
    "InvoiceNo": "Invoice",
    "UnitPrice": "Price",
    "Customer ID": "CustomerID",
}

# Real products start with a 5 digit code (for example 85123A). Codes such as POST, M,
# BANK CHARGES, DOT and gift vouchers are fees or adjustments, not stock.
PRODUCT_CODE_PATTERN = r"^\d{5}"


class DataValidationError(ValueError):
    """Raised when an input file cannot be trusted enough to forecast from."""


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={k: v for k, v in COLUMN_ALIASES.items() if k in df.columns})


def _drop(df: pd.DataFrame, mask: pd.Series, name: str, report: dict) -> pd.DataFrame:
    report[name] = int(mask.sum())
    return df.loc[~mask]


def clean_sales(
    raw: pd.DataFrame,
    *,
    max_bad_date_frac: float = 0.01,
    min_weeks: int = 26,
) -> tuple[pd.DataFrame, dict]:
    """Validate and clean raw transaction lines.

    Returns (clean_dataframe, report). Raises DataValidationError on blocking problems:
    missing columns, too many unparseable dates, nothing left after cleaning, or a date
    range shorter than `min_weeks`.
    """
    df = standardise_columns(raw)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")
    if df.empty:
        raise DataValidationError("Input file has no rows")

    report: dict = {"rows_in": int(len(df))}
    df = df.copy()

    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    bad_dates = df["InvoiceDate"].isna()
    bad_date_frac = float(bad_dates.mean())
    report["bad_dates"] = int(bad_dates.sum())
    if bad_date_frac > max_bad_date_frac:
        raise DataValidationError(
            f"{bad_date_frac:.1%} of InvoiceDate values could not be parsed "
            f"(limit {max_bad_date_frac:.1%})"
        )
    df = df.loc[~bad_dates]

    for col in ("Quantity", "Price"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = _drop(df, df[["Quantity", "Price"]].isna().any(axis=1), "bad_numbers", report)

    df = _drop(df, df["Invoice"].str.startswith("C"), "cancellations", report)
    df = _drop(df, df["Quantity"] <= 0, "non_positive_quantity", report)
    df = _drop(df, df["Price"] <= 0, "non_positive_price", report)
    df = _drop(df, ~df["StockCode"].str.match(PRODUCT_CODE_PATTERN), "non_product_codes", report)
    df = _drop(df, df.duplicated(), "exact_duplicates", report)

    if df.empty:
        raise DataValidationError("No usable rows left after cleaning")

    span_weeks = (df["InvoiceDate"].max() - df["InvoiceDate"].min()).days / 7
    if span_weeks < min_weeks:
        raise DataValidationError(
            f"Only {span_weeks:.0f} weeks of history after cleaning; need at least {min_weeks}"
        )

    report.update(
        rows_out=int(len(df)),
        n_skus=int(df["StockCode"].nunique()),
        date_min=str(df["InvoiceDate"].min().date()),
        date_max=str(df["InvoiceDate"].max().date()),
        span_weeks=round(span_weeks, 1),
    )
    return df.reset_index(drop=True), report
