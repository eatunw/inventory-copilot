"""Idempotently load validated sales and weekly demand into Postgres (Supabase).

Usage:
    python scripts/load_to_postgres.py --input data/raw/online_retail_II.xlsx
"""
from __future__ import annotations

import argparse
import hashlib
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
    args = parser.parse_args()

    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        print("ERROR: DATABASE_URL is not set in environment or .env")
        return 1

    raw = load_raw(args.input)
    print(f"Loaded {len(raw):,} raw rows from {args.input}")

    # 1. Safe: validate BEFORE touching Postgres
    try:
        clean, report = clean_sales(raw)
    except DataValidationError as exc:
        print(f"VALIDATION FAILED (no rows written): {exc}")
        return 1

    weekly = weekly_demand(clean)
    weekly_long = (
        weekly.stack()
        .reset_index()
        .rename(columns={"level_1": "stock_code", 0: "units"})
    )
    weekly_long["week"] = pd.to_datetime(weekly_long["week"]).dt.date

    batch_id = f"{args.input.stem}_{file_sha256(args.input)}"
    print(f"Validated {len(clean):,} rows | batch_id={batch_id}")

    # Prepare clean rows matching sales_clean columns
    cust_col = "CustomerID" if "CustomerID" in clean.columns else None
    country_col = "Country" if "Country" in clean.columns else None

    sales_rows = zip(
        clean["Invoice"].astype(str),
        clean["StockCode"].astype(str),
        clean["Quantity"].astype(int),
        clean["InvoiceDate"].dt.to_pydatetime(),
        clean["Price"].astype(float),
        clean[cust_col].where(clean[cust_col].notna(), None).astype(object) if cust_col else [None] * len(clean),
        clean[country_col].where(clean[country_col].notna(), None).astype(object) if country_col else [None] * len(clean),
        [batch_id] * len(clean),
    )

    # 2. Atomic, idempotent load via psycopg COPY + ON CONFLICT upsert
    with psycopg.connect(db_url) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                # Clear prior run of this exact file batch if re-run
                cur.execute("DELETE FROM sales_clean WHERE batch_id = %s;", (batch_id,))
                cur.execute("DELETE FROM load_audit WHERE batch_id = %s;", (batch_id,))

                # Stream sales_clean via COPY
                copy_sql = """
                    COPY sales_clean (
                        invoice, stock_code, quantity, invoice_date,
                        price, customer_id, country, batch_id
                    ) FROM STDIN
                """
                with cur.copy(copy_sql) as copy:
                    for row in sales_rows:
                        copy.write_row(row)

                # Stage and upsert weekly_demand
                cur.execute("""
                    CREATE TEMP TABLE tmp_weekly (
                        week DATE,
                        stock_code TEXT,
                        units NUMERIC
                    ) ON COMMIT DROP;
                """)
                with cur.copy("COPY tmp_weekly (week, stock_code, units) FROM STDIN") as copy:
                    for row in weekly_long.itertuples(index=False, name=None):
                        copy.write_row(row)

                cur.execute("""
                    INSERT INTO weekly_demand (week, stock_code, units)
                    SELECT week, stock_code, units FROM tmp_weekly
                    ON CONFLICT (week, stock_code)
                    DO UPDATE SET units = EXCLUDED.units;
                """)

                # Write audit record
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

                # Verify counts inside database
                cur.execute("SELECT COUNT(*) FROM sales_clean;")
                sales_count = cur.fetchone()[0]
                cur.execute("SELECT COUNT(*) FROM weekly_demand;")
                weekly_count = cur.fetchone()[0]

    print(f"Load complete -> sales_clean: {sales_count:,} rows | weekly_demand: {weekly_count:,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
