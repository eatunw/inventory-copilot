-- Inventory Copilot schema (Postgres / Supabase).
-- Day 2 task: run this in the Supabase SQL editor, then write scripts/load_to_postgres.py.

CREATE TABLE IF NOT EXISTS sales_clean (
    id            BIGSERIAL PRIMARY KEY,
    invoice       TEXT        NOT NULL,
    stock_code    TEXT        NOT NULL,
    quantity      INTEGER     NOT NULL CHECK (quantity > 0),
    invoice_date  TIMESTAMP   NOT NULL,
    price         NUMERIC(12,4) NOT NULL CHECK (price > 0),
    customer_id   TEXT,
    country       TEXT,
    batch_id      TEXT        NOT NULL           -- which load put this row here
);
CREATE INDEX IF NOT EXISTS idx_sales_clean_sku_date ON sales_clean (stock_code, invoice_date);

CREATE TABLE IF NOT EXISTS weekly_demand (
    week        DATE    NOT NULL,                -- Monday of the week
    stock_code  TEXT    NOT NULL,
    units       NUMERIC NOT NULL CHECK (units >= 0),
    PRIMARY KEY (week, stock_code)               -- makes reloads idempotent (upsert)
);

CREATE TABLE IF NOT EXISTS load_audit (
    batch_id     TEXT PRIMARY KEY,
    loaded_at    TIMESTAMP NOT NULL DEFAULT now(),
    source_file  TEXT,
    rows_in      INTEGER,
    rows_out     INTEGER,
    report_json  JSONB                           -- the validation report from clean_sales
);

-- Used from Week 2 on (synthetic until a real client provides them).
CREATE TABLE IF NOT EXISTS supplier_terms (
    stock_code     TEXT PRIMARY KEY,
    supplier       TEXT NOT NULL,
    lead_time_days INTEGER NOT NULL CHECK (lead_time_days >= 0),
    moq            INTEGER NOT NULL DEFAULT 1,
    unit_cost      NUMERIC(12,4)
);

CREATE TABLE IF NOT EXISTS stock_levels (
    snapshot_date DATE NOT NULL,
    stock_code    TEXT NOT NULL,
    on_hand       INTEGER NOT NULL,
    PRIMARY KEY (snapshot_date, stock_code)
);

-- Week 2 / Week 3: Synthetic flags, Draft Purchase Orders, and Human Approval Audit Trail.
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
