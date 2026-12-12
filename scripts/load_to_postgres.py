"""Idempotently load validated sales and weekly demand into Postgres (Supabase).

Usage:
    python scripts/load_to_postgres.py --input data/raw/online_retail_II.xlsx
    python scripts/load_to_postgres.py --input data/raw/online_retail_II.xlsx --force
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import load_dotenv

from invcopilot.features import weekly_demand
from invcopilot.ingest import load_raw
from invcopilot.validate import DataValidationError, clean_sales


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV or Excel transaction file")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Truncate and reload even if this batch_id is already in load_audit",
    )
    args = parser.parse_args()

    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        print("ERROR: DATABASE_URL is not set in environment or .env")
        return 1

    batch_id = f"{args.input.stem}_{file_sha256(args.input)}"

    if not args.force:
        with psycopg.connect(db_url) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT rows_out, loaded_at FROM load_audit WHERE batch_id = %s;", (batch_id,))
                existing = cur.fetchone()
                if existing:
                    cur.execute("SELECT COUNT(*) FROM sales_clean;")
                    sales_count = cur.fetchone()[0]
                    cur.execute("SELECT COUNT(*) FROM weekly_demand;")
                    weekly_count = cur.fetchone()[0]
                    print(
                        f"Batch {batch_id} already loaded at {existing[1]} (rows_out={existing[0]:,}). "
                        f"Skipping (use --force to refresh). "
                        f"Current counts -> sales_clean: {sales_count:,} | weekly_demand: {weekly_count:,}"
                    )
                    return 0

    raw = load_raw(args.input)
    print(f"Loaded {len(raw):,} raw rows from {args.input}")

    try:
        clean, report = clean_sales(raw)
    except DataValidationError as exc:
        print(f"VALIDATION FAILED (no rows written): {exc}")
        return 1

    weekly = weekly_demand(clean)
    weekly_long = (
        weekly.stack()
        .rename("units")
        .reset_index()
        .rename(columns={"StockCode": "stock_code"})
    )
    weekly_long["week"] = pd.to_datetime(weekly_long["week"]).dt.date

    print(f"Validated {len(clean):,} rows | batch_id={batch_id}")

    sales_export = pd.DataFrame(
        {
            "invoice": clean["Invoice"].astype(str),
            "stock_code": clean["StockCode"].astype(str),
            "quantity": clean["Quantity"].astype(int),
            "invoice_date": clean["InvoiceDate"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "price": clean["Price"].astype(float),
            "customer_id": clean["CustomerID"].fillna("") if "CustomerID" in clean.columns else "",
            "country": clean["Country"].fillna("") if "Country" in clean.columns else "",
            "batch_id": batch_id,
        }
    )
    sales_buf = io.StringIO()
    sales_export.to_csv(sales_buf, index=False, header=False)
    sales_buf.seek(0)

    weekly_buf = io.StringIO()
    weekly_long[["week", "stock_code", "units"]].to_csv(weekly_buf, index=False, header=False)
    weekly_buf.seek(0)

    with psycopg.connect(db_url) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("SET LOCAL statement_timeout = 0;")
                cur.execute("TRUNCATE TABLE sales_clean, weekly_demand RESTART IDENTITY;")
                cur.execute("DELETE FROM load_audit WHERE batch_id = %s;", (batch_id,))

                copy_sql = """
                    COPY sales_clean (
                        invoice, stock_code, quantity, invoice_date,
                        price, customer_id, country, batch_id
                    ) FROM STDIN WITH (FORMAT csv, NULL '')
                """
                with cur.copy(copy_sql) as copy:
                    while chunk := sales_buf.read(1 << 20):
                        copy.write(chunk)

                cur.execute("""
                    CREATE TEMP TABLE tmp_weekly (
                        week DATE,
                        stock_code TEXT,
                        units NUMERIC
                    ) ON COMMIT DROP;
                """)
                with cur.copy("COPY tmp_weekly (week, stock_code, units) FROM STDIN WITH (FORMAT csv)") as copy:
                    while chunk := weekly_buf.read(1 << 20):
                        copy.write(chunk)

                cur.execute("""
                    INSERT INTO weekly_demand (week, stock_code, units)
                    SELECT week, stock_code, units FROM tmp_weekly
                    ON CONFLICT (week, stock_code)
                    DO UPDATE SET units = EXCLUDED.units;
                """)

                cur.execute(
                    """
                    INSERT INTO load_audit (batch_id, source_file, rows_in, rows_out, report_json)
                    VALUES (%s, %s, %s, %s, %s::jsonb);
                    """,
                    (
                        batch_id,
                        str(args.input),
                        report["rows_in"],
                        report["rows_out"],
                        json.dumps(report),
                    ),
                )

                cur.execute("SELECT COUNT(*) FROM sales_clean;")
                sales_count = cur.fetchone()[0]
                cur.execute("SELECT COUNT(*) FROM weekly_demand;")
                weekly_count = cur.fetchone()[0]

    print(f"Load complete -> sales_clean: {sales_count:,} rows | weekly_demand: {weekly_count:,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
