"""Supabase / Postgres persistence and immutable approval audit trail for Draft POs."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

PO_SCHEMA_DDL = """
ALTER TABLE supplier_terms ADD COLUMN IF NOT EXISTS is_synthetic BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE stock_levels   ADD COLUMN IF NOT EXISTS is_synthetic BOOLEAN NOT NULL DEFAULT FALSE;

CREATE TABLE IF NOT EXISTS draft_purchase_orders (
    draft_id                TEXT PRIMARY KEY,
    snapshot_date           DATE           NOT NULL,
    stock_code              TEXT           NOT NULL,
    tier                    TEXT           NOT NULL,
    supplier                TEXT           NOT NULL,
    lead_time_days          INTEGER        NOT NULL,
    review_weeks            INTEGER        NOT NULL,
    protection_weeks        INTEGER        NOT NULL,
    moq                     INTEGER        NOT NULL,
    unit_cost               NUMERIC(12,4)  NOT NULL,
    on_hand                 INTEGER        NOT NULL,
    on_order                INTEGER        NOT NULL DEFAULT 0,
    net_inventory           INTEGER        NOT NULL,
    trailing_weekly_mean    NUMERIC(12,4)  NOT NULL,
    forecast_demand         NUMERIC(12,2)  NOT NULL,
    safety_stock_method     TEXT           NOT NULL,
    safety_stock            NUMERIC(12,2)  NOT NULL,
    reorder_point           NUMERIC(12,2)  NOT NULL,
    order_up_to             NUMERIC(12,2)  NOT NULL,
    policy                  TEXT           NOT NULL,
    confidence              TEXT           NOT NULL,
    raw_order_qty           NUMERIC(12,2)  NOT NULL,
    recommended_order_qty   INTEGER        NOT NULL CHECK (recommended_order_qty > 0),
    est_po_cost             NUMERIC(12,2)  NOT NULL,
    po_status               TEXT           NOT NULL DEFAULT 'DRAFT_REQUIRES_HUMAN_APPROVAL',
    requires_human_approval BOOLEAN        NOT NULL DEFAULT TRUE,
    service_level_warning   TEXT           NOT NULL DEFAULT '',
    is_synthetic            BOOLEAN        NOT NULL DEFAULT FALSE,
    reviewer                TEXT           NOT NULL DEFAULT '',
    reviewed_at_utc         TIMESTAMPTZ,
    review_note             TEXT           NOT NULL DEFAULT '',
    updated_at              TIMESTAMPTZ    NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_draft_po_snapshot_status ON draft_purchase_orders (snapshot_date, po_status);

CREATE TABLE IF NOT EXISTS po_approval_audit (
    audit_id              BIGSERIAL     PRIMARY KEY,
    draft_id              TEXT          NOT NULL,
    snapshot_date         DATE          NOT NULL,
    stock_code            TEXT          NOT NULL,
    action                TEXT          NOT NULL CHECK (action IN ('APPROVED', 'REJECTED', 'RESET_TO_DRAFT')),
    previous_status       TEXT,
    new_status            TEXT          NOT NULL,
    recommended_order_qty INTEGER       NOT NULL,
    est_po_cost           NUMERIC(12,2) NOT NULL,
    reviewer              TEXT          NOT NULL,
    review_note           TEXT          NOT NULL DEFAULT '',
    is_synthetic          BOOLEAN       NOT NULL DEFAULT FALSE,
    acted_at              TIMESTAMPTZ   NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_po_audit_draft_id ON po_approval_audit (draft_id, acted_at DESC);
"""


def ensure_po_schema(conn: Any) -> None:
    """Create or migrate supplier_terms, stock_levels, draft_purchase_orders, and po_approval_audit."""
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute(PO_SCHEMA_DDL)


def upsert_supplier_terms(conn: Any, supplier_terms: pd.DataFrame) -> int:
    """Idempotently upsert supplier_terms rows."""
    rows = [
        (
            str(r["stock_code"]),
            str(r["supplier"]),
            int(r["lead_time_days"]),
            int(r["moq"]),
            float(r["unit_cost"]),
            bool(r.get("is_synthetic", False)),
        )
        for _, r in supplier_terms.iterrows()
    ]
    if not rows:
        return 0
    sql = """
        INSERT INTO supplier_terms (stock_code, supplier, lead_time_days, moq, unit_cost, is_synthetic)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (stock_code) DO UPDATE SET
            supplier       = EXCLUDED.supplier,
            lead_time_days = EXCLUDED.lead_time_days,
            moq            = EXCLUDED.moq,
            unit_cost      = EXCLUDED.unit_cost,
            is_synthetic   = EXCLUDED.is_synthetic;
    """
    with conn.transaction():
        with conn.cursor() as cur:
            cur.executemany(sql, rows)
    return len(rows)


def upsert_stock_levels(conn: Any, stock_levels: pd.DataFrame) -> int:
    """Idempotently upsert stock_levels snapshot rows."""
    rows = [
        (
            str(r["snapshot_date"]),
            str(r["stock_code"]),
            int(r["on_hand"]),
            bool(r.get("is_synthetic", False)),
        )
        for _, r in stock_levels.iterrows()
    ]
    if not rows:
        return 0
    sql = """
        INSERT INTO stock_levels (snapshot_date, stock_code, on_hand, is_synthetic)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (snapshot_date, stock_code) DO UPDATE SET
            on_hand      = EXCLUDED.on_hand,
            is_synthetic = EXCLUDED.is_synthetic;
    """
    with conn.transaction():
        with conn.cursor() as cur:
            cur.executemany(sql, rows)
    return len(rows)


def build_draft_po_records(drafts: pd.DataFrame) -> list[tuple[Any, ...]]:
    """Convert draft PO DataFrame rows into deterministic SQL parameter tuples."""
    records: list[tuple[Any, ...]] = []
    for _, r in drafts.iterrows():
        rev_at = str(r.get("reviewed_at_utc", "")).strip()
        rev_at_val = rev_at if rev_at and rev_at.lower() != "nan" else None
        records.append(
            (
                str(r["draft_id"]),
                str(r["snapshot_date"]),
                str(r["stock_code"]),
                str(r["tier"]),
                str(r["supplier"]),
                int(r["lead_time_days"]),
                int(r["review_weeks"]),
                int(r["protection_weeks"]),
                int(r["moq"]),
                float(r["unit_cost"]),
                int(r["on_hand"]),
                int(r["on_order"]),
                int(r["net_inventory"]),
                float(r["trailing_weekly_mean"]),
                float(r["forecast_demand"]),
                str(r["safety_stock_method"]),
                float(r["safety_stock"]),
                float(r["reorder_point"]),
                float(r["order_up_to"]),
                str(r["policy"]),
                str(r["confidence"]),
                float(r["raw_order_qty"]),
                int(r["recommended_order_qty"]),
                float(r["est_po_cost"]),
                str(r["po_status"]),
                bool(r["requires_human_approval"]),
                str(r.get("service_level_warning", "") or ""),
                bool(r.get("is_synthetic", False)),
                str(r.get("reviewer", "") or ""),
                rev_at_val,
                str(r.get("review_note", "") or ""),
            )
        )
    return records


def upsert_draft_purchase_orders(conn: Any, drafts: pd.DataFrame) -> int:
    """Idempotently upsert draft POs by draft_id, preserving existing human APPROVED/REJECTED decisions."""
    records = build_draft_po_records(drafts)
    if not records:
        return 0
    sql = """
        INSERT INTO draft_purchase_orders (
            draft_id, snapshot_date, stock_code, tier, supplier,
            lead_time_days, review_weeks, protection_weeks, moq, unit_cost,
            on_hand, on_order, net_inventory, trailing_weekly_mean, forecast_demand,
            safety_stock_method, safety_stock, reorder_point, order_up_to,
            policy, confidence, raw_order_qty, recommended_order_qty, est_po_cost,
            po_status, requires_human_approval, service_level_warning, is_synthetic,
            reviewer, reviewed_at_utc, review_note
        ) VALUES (
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s, %s, %s
        )
        ON CONFLICT (draft_id) DO UPDATE SET
            tier                    = EXCLUDED.tier,
            supplier                = EXCLUDED.supplier,
            lead_time_days          = EXCLUDED.lead_time_days,
            review_weeks            = EXCLUDED.review_weeks,
            protection_weeks        = EXCLUDED.protection_weeks,
            moq                     = EXCLUDED.moq,
            unit_cost               = EXCLUDED.unit_cost,
            on_hand                 = EXCLUDED.on_hand,
            on_order                = EXCLUDED.on_order,
            net_inventory           = EXCLUDED.net_inventory,
            trailing_weekly_mean    = EXCLUDED.trailing_weekly_mean,
            forecast_demand         = EXCLUDED.forecast_demand,
            safety_stock_method     = EXCLUDED.safety_stock_method,
            safety_stock            = EXCLUDED.safety_stock,
            reorder_point           = EXCLUDED.reorder_point,
            order_up_to             = EXCLUDED.order_up_to,
            policy                  = EXCLUDED.policy,
            confidence              = EXCLUDED.confidence,
            raw_order_qty           = EXCLUDED.raw_order_qty,
            recommended_order_qty   = EXCLUDED.recommended_order_qty,
            est_po_cost             = EXCLUDED.est_po_cost,
            service_level_warning   = EXCLUDED.service_level_warning,
            is_synthetic            = EXCLUDED.is_synthetic,
            po_status               = CASE
                WHEN draft_purchase_orders.po_status IN ('APPROVED', 'REJECTED')
                THEN draft_purchase_orders.po_status
                ELSE EXCLUDED.po_status
            END,
            requires_human_approval = CASE
                WHEN draft_purchase_orders.po_status IN ('APPROVED', 'REJECTED')
                THEN FALSE
                ELSE EXCLUDED.requires_human_approval
            END,
            updated_at              = now();
    """
    with conn.transaction():
        with conn.cursor() as cur:
            cur.executemany(sql, records)
    return len(records)


def record_po_decisions(
    conn: Any,
    rows: pd.DataFrame,
    *,
    action: str,
    reviewer: str,
    review_note: str = "",
    acted_at: datetime | None = None,
) -> str:
    """Atomically update draft_purchase_orders status and insert immutable po_approval_audit rows."""
    if action not in {"APPROVED", "REJECTED", "RESET_TO_DRAFT"}:
        raise ValueError(f"Unsupported PO decision action: {action}")
    if not reviewer or not reviewer.strip():
        raise ValueError("reviewer must be non-empty for audit trail compliance")

    ts = acted_at or datetime.now(timezone.utc)
    ts_iso = ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    new_status = "DRAFT_REQUIRES_HUMAN_APPROVAL" if action == "RESET_TO_DRAFT" else action
    req_approval = action == "RESET_TO_DRAFT"

    if rows.empty:
        return ts_iso

    update_params = []
    audit_params = []
    for _, r in rows.iterrows():
        draft_id = str(r["draft_id"])
        prev_status = str(r.get("po_status", "DRAFT_REQUIRES_HUMAN_APPROVAL"))
        update_params.append(
            (
                new_status,
                req_approval,
                reviewer.strip() if action != "RESET_TO_DRAFT" else "",
                ts if action != "RESET_TO_DRAFT" else None,
                review_note,
                draft_id,
            )
        )
        audit_params.append(
            (
                draft_id,
                str(r["snapshot_date"]),
                str(r["stock_code"]),
                action,
                prev_status,
                new_status,
                int(r["recommended_order_qty"]),
                float(r["est_po_cost"]),
                reviewer.strip(),
                review_note,
                bool(r.get("is_synthetic", False)),
                ts,
            )
        )

    with conn.transaction():
        with conn.cursor() as cur:
            cur.executemany(
                """
                UPDATE draft_purchase_orders
                SET po_status = %s,
                    requires_human_approval = %s,
                    reviewer = %s,
                    reviewed_at_utc = %s,
                    review_note = %s,
                    updated_at = now()
                WHERE draft_id = %s;
                """,
                update_params,
            )
            cur.executemany(
                """
                INSERT INTO po_approval_audit (
                    draft_id, snapshot_date, stock_code, action, previous_status,
                    new_status, recommended_order_qty, est_po_cost, reviewer,
                    review_note, is_synthetic, acted_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                """,
                audit_params,
            )
    return ts_iso


def fetch_draft_purchase_orders(conn: Any, snapshot_date: str | None = None) -> pd.DataFrame:
    """Read draft_purchase_orders from Postgres into a DataFrame."""
    with conn.cursor() as cur:
        if snapshot_date:
            cur.execute(
                """
                SELECT * FROM draft_purchase_orders
                WHERE snapshot_date = %s
                ORDER BY supplier, tier, est_po_cost DESC;
                """,
                (snapshot_date,),
            )
        else:
            cur.execute(
                """
                SELECT * FROM draft_purchase_orders
                ORDER BY snapshot_date DESC, supplier, tier, est_po_cost DESC;
                """
            )
        rows = cur.fetchall()
        cols = [desc[0] for desc in cur.description]
    df = pd.DataFrame(rows, columns=cols)
    if not df.empty:
        df["snapshot_date"] = df["snapshot_date"].astype(str)
        df["reviewed_at_utc"] = df["reviewed_at_utc"].fillna("").astype(str)
    return df


def fetch_po_audit_log(conn: Any, limit: int = 100) -> pd.DataFrame:
    """Read recent human approval/rejection events from po_approval_audit."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT audit_id, draft_id, snapshot_date, stock_code, action,
                   previous_status, new_status, recommended_order_qty, est_po_cost,
                   reviewer, review_note, is_synthetic, acted_at
            FROM po_approval_audit
            ORDER BY audit_id DESC
            LIMIT %s;
            """,
            (int(limit),),
        )
        rows = cur.fetchall()
        cols = [desc[0] for desc in cur.description]
    return pd.DataFrame(rows, columns=cols)
