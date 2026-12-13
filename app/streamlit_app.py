"""Streamlit Draft Purchase Order Review Screen with Supabase / CSV Audit Trail."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

DEFAULT_PO_PATH = Path("reports/week2_draft_purchase_orders.csv")
DEFAULT_AUDIT_PATH = Path("reports/week2_po_approval_audit.csv")


def load_csv_drafts(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    for col, default in [
        ("reviewer", ""),
        ("reviewed_at_utc", ""),
        ("review_note", ""),
    ]:
        if col not in df.columns:
            df[col] = default
    return df


def save_csv_drafts_and_audit(
    df: pd.DataFrame,
    po_path: Path,
    changed_rows: pd.DataFrame,
    *,
    action: str,
    reviewer: str,
    review_note: str,
    acted_at_iso: str,
) -> None:
    po_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(po_path, index=False)

    new_status = "DRAFT_REQUIRES_HUMAN_APPROVAL" if action == "RESET_TO_DRAFT" else action
    audit_entries = []
    for _, r in changed_rows.iterrows():
        audit_entries.append(
            {
                "draft_id": r["draft_id"],
                "snapshot_date": r["snapshot_date"],
                "stock_code": r["stock_code"],
                "action": action,
                "previous_status": r["po_status"],
                "new_status": new_status,
                "recommended_order_qty": int(r["recommended_order_qty"]),
                "est_po_cost": float(r["est_po_cost"]),
                "reviewer": reviewer,
                "review_note": review_note,
                "is_synthetic": bool(r.get("is_synthetic", True)),
                "acted_at": acted_at_iso,
            }
        )
    if audit_entries:
        audit_df = pd.DataFrame(audit_entries)
        write_header = not DEFAULT_AUDIT_PATH.exists()
        audit_df.to_csv(DEFAULT_AUDIT_PATH, mode="a", header=write_header, index=False)


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="Inventory Copilot - Draft PO Review", layout="wide")
    st.title("Inventory Copilot \u2014 Draft Purchase Order Review")

    db_url = os.getenv("DATABASE_URL", "")
    backend_options = (
        ["Supabase Postgres (DATABASE_URL)", "Local CSV"]
        if db_url
        else ["Local CSV", "Supabase Postgres (DATABASE_URL)"]
    )
    backend = st.sidebar.radio("Storage Backend", backend_options, index=0)
    use_db = backend.startswith("Supabase")

    po_path = Path(st.sidebar.text_input("Local Draft PO CSV Path", value=str(DEFAULT_PO_PATH)))
    reviewer = st.sidebar.text_input("Reviewer Name / Email", value="emmanuel@inventory-copilot.local")

    if use_db:
        if not db_url:
            st.error("`DATABASE_URL` is not set in `.env` or environment. Switch to Local CSV or set `DATABASE_URL`.")
            return
        try:
            import psycopg
            from invcopilot.db_po import (
                ensure_po_schema,
                fetch_draft_purchase_orders,
                fetch_po_audit_log,
            )

            with psycopg.connect(db_url) as conn:
                ensure_po_schema(conn)
                df = fetch_draft_purchase_orders(conn)
                audit_df = fetch_po_audit_log(conn, limit=50)
        except Exception as exc:
            st.error(f"Supabase connection error: {exc}")
            return

        if df.empty:
            st.warning(
                "No rows found in `draft_purchase_orders`. Run: "
                "`python scripts/run_week2_demo.py --input data/raw/online_retail_II.xlsx --sync-db`"
            )
            return
    else:
        if not po_path.exists():
            st.error(
                f"Draft PO file not found at `{po_path}`. "
                "Run `python scripts/run_week2_demo.py --input data/raw/online_retail_II.xlsx` first."
            )
            return
        df = load_csv_drafts(po_path)
        audit_df = pd.read_csv(DEFAULT_AUDIT_PATH) if DEFAULT_AUDIT_PATH.exists() else pd.DataFrame()

    # Mandatory Synthetic Data Banner
    is_synth = (
        df["is_synthetic"].astype(str).str.lower().isin(["true", "1"]).any()
        if "is_synthetic" in df.columns
        else True
    )
    if is_synth:
        st.warning(
            "**SYNTHETIC ERP DATA NOTICE:** Demand history comes from the real UCI Online Retail II dataset, "
            "but `supplier_terms` (lead times, MOQs, unit costs) and `stock_levels` (`on_hand`) are **seeded synthetic data** "
            "(`is_synthetic=True`). All PO lines are drafts requiring explicit human approval."
        )

    snapshot_date = df["snapshot_date"].iloc[0] if not df.empty else "N/A"
    st.caption(
        f"Backend: **{backend}** | Snapshot Date: **{snapshot_date}** | Default Safety Stock: `empirical_scaled` (`emp_v1`)"
    )

    # Top KPI summary
    pending_mask = df["po_status"] == "DRAFT_REQUIRES_HUMAN_APPROVAL"
    approved_mask = df["po_status"] == "APPROVED"
    rejected_mask = df["po_status"] == "REJECTED"

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Draft Lines", f"{len(df):,}")
    c2.metric("Pending Approval", f"{int(pending_mask.sum()):,}")
    c3.metric(
        "Approved",
        f"{int(approved_mask.sum()):,}",
        f"\u00a3{df.loc[approved_mask, 'est_po_cost'].astype(float).sum():,.2f}",
    )
    c4.metric("Rejected", f"{int(rejected_mask.sum()):,}")
    c5.metric("Flagged >1w Horizon", f"{int((df['service_level_warning'].astype(str) != '').sum()):,}")

    # Sidebar Filters
    st.sidebar.header("Filter Draft Lines")
    suppliers = ["All"] + sorted(df["supplier"].unique().tolist())
    sel_supplier = st.sidebar.selectbox("Supplier", suppliers)

    tiers = sorted(df["tier"].unique().tolist())
    sel_tiers = st.sidebar.multiselect("ABC Tier", tiers, default=tiers)

    statuses = sorted(df["po_status"].unique().tolist())
    sel_statuses = st.sidebar.multiselect("PO Status", statuses, default=statuses)

    only_warned = st.sidebar.checkbox("Only show >1w service-level warnings", value=False)

    filtered = df.copy()
    if sel_supplier != "All":
        filtered = filtered[filtered["supplier"] == sel_supplier]
    if sel_tiers:
        filtered = filtered[filtered["tier"].isin(sel_tiers)]
    if sel_statuses:
        filtered = filtered[filtered["po_status"].isin(sel_statuses)]
    if only_warned:
        filtered = filtered[filtered["service_level_warning"].astype(str) != ""]

    st.subheader(f"Filtered Draft PO Lines ({len(filtered):,} shown)")

    def _apply_decision(target_rows: pd.DataFrame, action: str, note: str = "") -> None:
        if target_rows.empty:
            return
        if not reviewer.strip():
            st.error("Enter a Reviewer Name / Email in the sidebar before approving or rejecting.")
            return
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        if use_db:
            import psycopg
            from invcopilot.db_po import record_po_decisions

            with psycopg.connect(db_url) as conn:
                record_po_decisions(
                    conn,
                    target_rows,
                    action=action,
                    reviewer=reviewer.strip(),
                    review_note=note,
                    acted_at=now_dt,
                )
        else:
            new_status = "DRAFT_REQUIRES_HUMAN_APPROVAL" if action == "RESET_TO_DRAFT" else action
            idx_mask = df["draft_id"].isin(target_rows["draft_id"])
            df.loc[idx_mask, "po_status"] = new_status
            df.loc[idx_mask, "requires_human_approval"] = action == "RESET_TO_DRAFT"
            df.loc[idx_mask, "reviewer"] = reviewer.strip() if action != "RESET_TO_DRAFT" else ""
            df.loc[idx_mask, "reviewed_at_utc"] = now_iso if action != "RESET_TO_DRAFT" else ""
            df.loc[idx_mask, "review_note"] = note
            save_csv_drafts_and_audit(
                df,
                po_path,
                target_rows,
                action=action,
                reviewer=reviewer.strip(),
                review_note=note,
                acted_at_iso=now_iso,
            )
        st.rerun()

    # Bulk actions on current filtered view
    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("Approve All Filtered Pending"):
        pending_rows = filtered.loc[filtered["po_status"] == "DRAFT_REQUIRES_HUMAN_APPROVAL"]
        _apply_decision(pending_rows, action="APPROVED", note="Bulk approved filtered view")

    if b2.button("Reject All Filtered Pending"):
        pending_rows = filtered.loc[filtered["po_status"] == "DRAFT_REQUIRES_HUMAN_APPROVAL"]
        _apply_decision(pending_rows, action="REJECTED", note="Bulk rejected filtered view")

    display_cols = [
        "draft_id",
        "supplier",
        "stock_code",
        "tier",
        "protection_weeks",
        "on_hand",
        "on_order",
        "forecast_demand",
        "safety_stock",
        "reorder_point",
        "moq",
        "recommended_order_qty",
        "est_po_cost",
        "confidence",
        "po_status",
        "service_level_warning",
        "reviewer",
        "reviewed_at_utc",
    ]
    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)

    # Single-SKU inspection & Approve / Reject controls
    st.divider()
    st.subheader("Inspect & Decide on Individual Draft PO Line")
    if not filtered.empty:
        options = [
            f"{r['draft_id']} | {r['supplier']} | Tier {r['tier']} | Qty {r['recommended_order_qty']} (\u00a3{float(r['est_po_cost']):,.2f}) | {r['po_status']}"
            for _, r in filtered.iterrows()
        ]
        selected_label = st.selectbox("Select Draft PO Line", options)
        selected_draft_id = selected_label.split(" | ")[0]
        single_df = df.loc[df["draft_id"] == selected_draft_id]
        row = single_df.iloc[0]

        m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
        m1.metric("On Hand", int(row["on_hand"]))
        m2.metric("On Order", int(row["on_order"]))
        m3.metric(f"Forecast ({row['protection_weeks']}w)", f"{float(row['forecast_demand']):.1f}")
        m4.metric("Safety Stock", f"{float(row['safety_stock']):.1f}")
        m5.metric("Reorder Point", f"{float(row['reorder_point']):.1f}")
        m6.metric("Suggested Qty", int(row["recommended_order_qty"]), f"MOQ {int(row['moq'])}")
        m7.metric("Est. Cost", f"\u00a3{float(row['est_po_cost']):,.2f}")

        if str(row["service_level_warning"]):
            st.warning(f"**Service-Level Warning:** {row['service_level_warning']}")
        if str(row["confidence"]) == "LOW_CONFIDENCE_MA4":
            st.info("**Confidence Flag:** `LOW_CONFIDENCE_MA4` (Tier B moving-average replenishment policy)")

        note = st.text_input("Optional Review Note", value=str(row.get("review_note", "")), key=f"note_{selected_draft_id}")
        a1, a2, a3, _ = st.columns([1, 1, 1.5, 4])

        if a1.button("Approve PO Line", type="primary"):
            _apply_decision(single_df, action="APPROVED", note=note)

        if a2.button("Reject PO Line"):
            _apply_decision(single_df, action="REJECTED", note=note)

        if a3.button("Reset to Pending Draft"):
            _apply_decision(single_df, action="RESET_TO_DRAFT", note=note)

    # Immutable Approval Audit Trail section
    st.divider()
    st.subheader("Approval Audit Trail (Who Approved / Rejected What & When)")
    if audit_df.empty:
        st.info("No approval or rejection actions recorded yet. Approve or reject a draft PO line above to log an audit event.")
    else:
        st.dataframe(audit_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
