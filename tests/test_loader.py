import sqlite3
import pandas as pd
import pytest

from invcopilot.features import weekly_demand
from invcopilot.validate import DataValidationError, clean_sales


def _idempotent_sqlite_load(raw: pd.DataFrame, conn: sqlite3.Connection, batch_id: str) -> dict:
    """Reference transactional load mirroring scripts/load_to_postgres.py semantics."""
    clean, report = clean_sales(raw)
    weekly = weekly_demand(clean)
    weekly_long = (
        weekly.stack()
        .rename("units")
        .reset_index()
        .rename(columns={"StockCode": "stock_code"})
    )
    weekly_long["week"] = weekly_long["week"].dt.strftime("%Y-%m-%d")

    with conn:
        conn.execute("DELETE FROM sales_clean;")
        conn.execute("DELETE FROM load_audit WHERE batch_id = ?;", (batch_id,))
        clean.assign(batch_id=batch_id)[["Invoice", "StockCode", "Quantity", "Price", "batch_id"]].to_sql(
            "sales_clean", conn, if_exists="append", index=False
        )
        for row in weekly_long.itertuples(index=False):
            conn.execute(
                """
                INSERT INTO weekly_demand (week, stock_code, units)
                VALUES (?, ?, ?)
                ON CONFLICT(week, stock_code) DO UPDATE SET units = excluded.units;
                """,
                (row.week, row.stock_code, float(row.units)),
            )
        conn.execute(
            "INSERT INTO load_audit (batch_id, rows_out) VALUES (?, ?);",
            (batch_id, report["rows_out"]),
        )
    return report


def _setup_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE sales_clean (Invoice TEXT, StockCode TEXT, Quantity INT, Price REAL, batch_id TEXT);")
    conn.execute("CREATE TABLE weekly_demand (week TEXT, stock_code TEXT, units REAL, PRIMARY KEY (week, stock_code));")
    conn.execute("CREATE TABLE load_audit (batch_id TEXT PRIMARY KEY, rows_out INT);")
    return conn


def test_loader_is_idempotent_on_rerun():
    conn = _setup_db()
    raw = pd.DataFrame(
        {
            "Invoice": ["1", "2", "3"],
            "StockCode": ["10001", "10002", "10001"],
            "Quantity": [4, 6, 8],
            "InvoiceDate": pd.to_datetime(["2024-01-01", "2024-01-15", "2024-08-01"]),
            "Price": [1.0, 2.0, 1.0],
        }
    )
    _idempotent_sqlite_load(raw, conn, "batch_1")
    counts_1 = (
        conn.execute("SELECT COUNT(*) FROM sales_clean").fetchone()[0],
        conn.execute("SELECT COUNT(*) FROM weekly_demand").fetchone()[0],
    )
    _idempotent_sqlite_load(raw, conn, "batch_1")
    counts_2 = (
        conn.execute("SELECT COUNT(*) FROM sales_clean").fetchone()[0],
        conn.execute("SELECT COUNT(*) FROM weekly_demand").fetchone()[0],
    )
    assert counts_1 == counts_2 == (3, 60)


def test_loader_writes_nothing_when_validation_fails():
    conn = _setup_db()
    bad_raw = pd.DataFrame({"Invoice": ["1"], "StockCode": ["10001"]})
    with pytest.raises(DataValidationError):
        _idempotent_sqlite_load(bad_raw, conn, "bad_batch")
    assert conn.execute("SELECT COUNT(*) FROM sales_clean").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM weekly_demand").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM load_audit").fetchone()[0] == 0
