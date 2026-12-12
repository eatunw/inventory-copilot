"""Ingest validation and cleaning.

Rule of thumb: a bad file must fail loudly, not quietly produce wrong reorder advice.
Blocking problems raise DataValidationError. Everything dropped during cleaning is counted
in the returned report so you can see exactly what happened to your rows.
"""
from __future__ import annotations

from collections import defaultdict, deque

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

DEFAULT_OUTLIER_THRESHOLD = 10_000


class DataValidationError(ValueError):
    """Raised when an input file cannot be trusted enough to forecast from."""


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={k: v for k, v in COLUMN_ALIASES.items() if k in df.columns})


def _clean_customer_id(series: pd.Series) -> pd.Series:
    """Convert float-formatted IDs like 13085.0 into clean strings ('13085'), keeping NaNs."""
    cleaned = series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    cleaned = cleaned.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})
    return cleaned


def _drop(df: pd.DataFrame, mask: pd.Series, name: str, report: dict) -> pd.DataFrame:
    report[name] = int(mask.sum())
    return df.loc[~mask]


def _net_cancellations(
    sales_df: pd.DataFrame,
    cancels_df: pd.DataFrame,
    report: dict,
) -> pd.DataFrame:
    """Match cancellations to prior positive orders on (StockCode, CustomerID, abs(Quantity)).

    Matched pairs are removed from sales_df. Unmatched cancellations are counted and reported.
    """
    if cancels_df.empty or "CustomerID" not in sales_df.columns:
        report["matched_cancellations"] = 0
        report["matched_cancellation_units"] = 0
        report["unmatched_cancellations"] = int(len(cancels_df))
        report["unmatched_cancellation_units"] = int(cancels_df["Quantity"].abs().sum()) if not cancels_df.empty else 0
        return sales_df

    # Index positive orders by (StockCode, CustomerID, Quantity) sorted chronologically
    sales_sorted = sales_df.sort_values("InvoiceDate")
    order_buckets: dict[tuple[str, str, int], deque[tuple[int, pd.Timestamp]]] = defaultdict(deque)

    for idx, row in sales_sorted.iterrows():
        cust = row["CustomerID"]
        if pd.isna(cust):
            continue
        key = (row["StockCode"], str(cust), int(row["Quantity"]))
        order_buckets[key].append((idx, row["InvoiceDate"]))

    matched_order_indices: set[int] = set()
    matched_pairs = 0
    matched_units = 0
    unmatched_count = 0
    unmatched_units = 0

    cancels_sorted = cancels_df.sort_values("InvoiceDate")
    for _, crow in cancels_sorted.iterrows():
        qty = int(abs(crow["Quantity"]))
        cust = crow["CustomerID"]
        if pd.isna(cust):
            unmatched_count += 1
            unmatched_units += qty
            continue

        key = (crow["StockCode"], str(cust), qty)
        bucket = order_buckets.get(key)
        # Earliest unmatched original order occurring at or before the cancellation
        if bucket and bucket[0][1] <= crow["InvoiceDate"]:
            orig_idx, _ = bucket.popleft()
            matched_order_indices.add(orig_idx)
            matched_pairs += 1
            matched_units += qty
        else:
            unmatched_count += 1
            unmatched_units += qty

    report["matched_cancellations"] = matched_pairs
    report["matched_cancellation_units"] = matched_units
    report["unmatched_cancellations"] = unmatched_count
    report["unmatched_cancellation_units"] = unmatched_units

    if matched_order_indices:
        return sales_df.drop(index=list(matched_order_indices))
    return sales_df


def clean_sales(
    raw: pd.DataFrame,
    *,
    max_bad_date_frac: float = 0.01,
    min_weeks: int = 26,
    outlier_threshold: int = DEFAULT_OUTLIER_THRESHOLD,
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
    if "CustomerID" in df.columns:
        df["CustomerID"] = _clean_customer_id(df["CustomerID"])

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

    # Separate cancellations before positive-quantity filtering so we can net matched pairs
    is_cancel = df["Invoice"].str.startswith("C")
    cancels_df = df.loc[is_cancel & (df["Quantity"] < 0) & df["StockCode"].str.match(PRODUCT_CODE_PATTERN)]
    report["cancellations"] = int(is_cancel.sum())
    df = df.loc[~is_cancel]

    df = _drop(df, df["Quantity"] <= 0, "non_positive_quantity", report)
    df = _drop(df, df["Price"] <= 0, "non_positive_price", report)
    df = _drop(df, ~df["StockCode"].str.match(PRODUCT_CODE_PATTERN), "non_product_codes", report)
    df = _drop(df, df.duplicated(), "exact_duplicates", report)

    # Net cancellations against matched original orders
    df = _net_cancellations(df, cancels_df, report)

    if df.empty:
        raise DataValidationError("No usable rows left after cleaning")

    span_weeks = (df["InvoiceDate"].max() - df["InvoiceDate"].min()).days / 7
    if span_weeks < min_weeks:
        raise DataValidationError(
            f"Only {span_weeks:.0f} weeks of history after cleaning; need at least {min_weeks}"
        )

    # Flag large single-line outliers without dropping them silently
    df["is_outlier"] = df["Quantity"] > outlier_threshold
    report["outlier_threshold"] = int(outlier_threshold)
    report["outlier_lines"] = int(df["is_outlier"].sum())
    report["outlier_units"] = int(df.loc[df["is_outlier"], "Quantity"].sum())

    report.update(
        rows_out=int(len(df)),
        n_skus=int(df["StockCode"].nunique()),
        date_min=str(df["InvoiceDate"].min().date()),
        date_max=str(df["InvoiceDate"].max().date()),
        span_weeks=round(span_weeks, 1),
    )
    return df.reset_index(drop=True), report
