from pathlib import Path
from contextlib import nullcontext

import pandas as pd
import pytest

from invcopilot.db_po import (
    build_draft_po_records,
    record_po_decisions,
    upsert_draft_purchase_orders,
)


class _DummyCursor:
    def __init__(self, log: list[tuple[str, object]]) -> None:
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql: str, params=None) -> None:
        self.log.append(("execute", (sql.strip(), params)))

    def executemany(self, sql: str, params_seq) -> None:
        self.log.append(("executemany", (sql.strip(), list(params_seq))))


class _DummyConn:
    def __init__(self) -> None:
        self.log: list[tuple[str, object]] = []

    def transaction(self):
        return nullcontext()

    def cursor(self):
        return _DummyCursor(self.log)


def _sample_drafts() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "draft_id": "2011-11-07:85123A",
                "snapshot_date": "2011-11-07",
                "stock_code": "85123A",
                "tier": "A",
                "supplier": "SUP-ASIA-DIRECT",
                "lead_time_days": 28,
                "review_weeks": 1,
                "protection_weeks": 5,
                "moq": 100,
                "unit_cost": 1.1831,
                "on_hand": 3458,
                "on_order": 0,
                "net_inventory": 3458,
                "trailing_weekly_mean": 568.46,
                "forecast_demand": 4461.14,
                "safety_stock_method": "empirical_scaled",
                "safety_stock": 5515.04,
                "reorder_point": 9976.18,
                "order_up_to": 9976.18,
                "policy": "TIER_A_LGB_ROP",
                "confidence": "STANDARD",
                "raw_order_qty": 6518.18,
                "recommended_order_qty": 6600,
                "est_po_cost": 7808.46,
                "po_status": "DRAFT_REQUIRES_HUMAN_APPROVAL",
                "requires_human_approval": True,
                "service_level_warning": "UNVERIFIED_ABOVE_1W",
                "is_synthetic": True,
                "reviewer": "",
                "reviewed_at_utc": "",
                "review_note": "",
            }
        ]
    )


def test_schema_sql_contains_po_and_audit_tables():
    sql = Path("sql/schema.sql").read_text(encoding="utf-8")
    assert "CREATE TABLE IF NOT EXISTS draft_purchase_orders" in sql
    assert "CREATE TABLE IF NOT EXISTS po_approval_audit" in sql
    assert "is_synthetic" in sql


def test_upsert_draft_purchase_orders_preserves_prior_decisions_in_sql():
    conn = _DummyConn()
    df = _sample_drafts()
    records = build_draft_po_records(df)
    assert len(records) == 1
    assert records[0][0] == "2011-11-07:85123A"

    n = upsert_draft_purchase_orders(conn, df)
    assert n == 1
    op, (sql, params) = conn.log[0]
    assert op == "executemany"
    assert "ON CONFLICT (draft_id) DO UPDATE SET" in sql
    assert "WHEN draft_purchase_orders.po_status IN ('APPROVED', 'REJECTED')" in sql
    assert len(params) == 1


def test_record_po_decisions_updates_draft_and_inserts_audit_row():
    conn = _DummyConn()
    df = _sample_drafts()
    ts_iso = record_po_decisions(
        conn,
        df,
        action="APPROVED",
        reviewer="emmanuel@inventory-copilot.local",
        review_note="Checked lead time and Q4 ramp",
    )
    assert ts_iso.endswith("Z")
    assert len(conn.log) == 2
    assert "UPDATE draft_purchase_orders" in conn.log[0][1][0]
    assert "INSERT INTO po_approval_audit" in conn.log[1][1][0]
    audit_row = conn.log[1][1][1][0]
    assert audit_row[0] == "2011-11-07:85123A"
    assert audit_row[3] == "APPROVED"
    assert audit_row[4] == "DRAFT_REQUIRES_HUMAN_APPROVAL"
    assert audit_row[5] == "APPROVED"
    assert audit_row[8] == "emmanuel@inventory-copilot.local"


def test_record_po_decisions_rejects_empty_reviewer_or_bad_action():
    conn = _DummyConn()
    df = _sample_drafts()
    with pytest.raises(ValueError, match="reviewer"):
        record_po_decisions(conn, df, action="APPROVED", reviewer="  ")
    with pytest.raises(ValueError, match="action"):
        record_po_decisions(conn, df, action="AUTO_SEND", reviewer="emmanuel")
