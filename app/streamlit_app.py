"""Streamlit Draft Purchase Order Review Screen (Human-in-the-Loop)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

DEFAULT_PO_PATH = Path("reports/week2_draft_purchase_orders.csv")


def load_drafts(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    for col, default in [
        ("reviewer", ""),
        ("reviewed_at_utc", ""),
        ("review_note", ""),
    ]:
        if col not in df.columns:
            df[col] = default
    return df


def save_drafts(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main() -> None:
    st.set_page_config(page_title="Inventory Copilot — Draft PO Review", layout="wide")
    st.title("Inventory Copilot — Draft Purchase Order Review")

    po_path_str = st.sidebar.text_input("Draft PO CSV Path", value=str(DEFAULT_PO_PATH))
    po_path = Path(po_path_str)
    reviewer = st.sidebar.text_input("Reviewer Name / Email", value="emmanuel@inventory-copilot.local")

    if not po_path.exists():
        st.error(
            f"Draft PO file not found at `{po_path}`. "
            "Run `python scripts/run_week2_demo.py --input data/raw/online_retail_II.xlsx` first."
        )
        return

    df = load_drafts(po_path)

    # Mandatory Synthetic Data Banner
    is_synth = df["is_synthetic"].astype(str).str.lower().isin(["true", "1"]).any() if "is_synthetic" in df.columns else True
    if is_synth:
        st.warning(
            "**SYNTHETIC ERP DATA NOTICE:** Demand history comes from the real UCI Online Retail II dataset, "
            "but `supplier_terms` (lead times, MOQs, unit costs) and `stock_levels` (`on_hand`) are **seeded synthetic data** "
            "(`is_synthetic=True`). All PO lines are drafts requiring explicit human approval."
        )

    snapshot_date = df["snapshot_date"].iloc[0] if not df.empty else "N/A"
    st.caption(f"Snapshot Date: **{snapshot_date}** | Default Safety Stock: `empirical_scaled` (`emp_v1`)")

    # Top KPI summary
    pending_mask = df["po_status"] == "DRAFT_REQUIRES_HUMAN_APPROVAL"
    approved_mask = df["po_status"] == "APPROVED"
    rejected_mask = df["po_status"] == "REJECTED"

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Draft Lines", f"{len(df):,}")
    c2.metric("Pending Approval", f"{int(pending_mask.sum()):,}")
    c3.metric("Approved", f"{int(approved_mask.sum()):,}", f"£{df.loc[approved_mask, 'est_po_cost'].astype(float).sum():,.2f}")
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

    # Bulk actions on current filtered view
    b1, b2, _ = st.columns([1, 1, 4])
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if b1.button("Approve All Filtered Pending"):
        target_ids = filtered.loc[filtered["po_status"] == "DRAFT_REQUIRES_HUMAN_APPROVAL", "draft_id"]
        idx_mask = df["draft_id"].isin(target_ids)
        df.loc[idx_mask, "po_status"] = "APPROVED"
        df.loc[idx_mask, "requires_human_approval"] = False
        df.loc[idx_mask, "reviewer"] = reviewer
        df.loc[idx_mask, "reviewed_at_utc"] = now_iso
        save_drafts(df, po_path)
        st.rerun()

    if b2.button("Reject All Filtered Pending"):
        target_ids = filtered.loc[filtered["po_status"] == "DRAFT_REQUIRES_HUMAN_APPROVAL", "draft_id"]
        idx_mask = df["draft_id"].isin(target_ids)
        df.loc[idx_mask, "po_status"] = "REJECTED"
        df.loc[idx_mask, "requires_human_approval"] = False
        df.loc[idx_mask, "reviewer"] = reviewer
        df.loc[idx_mask, "reviewed_at_utc"] = now_iso
        save_drafts(df, po_path)
        st.rerun()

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
    if filtered.empty:
        st.info("No lines match the current filters.")
        return

    options = [
        f"{r['draft_id']} | {r['supplier']} | Tier {r['tier']} | Qty {r['recommended_order_qty']} (£{float(r['est_po_cost']):,.2f}) | {r['po_status']}"
        for _, r in filtered.iterrows()
    ]
    selected_label = st.selectbox("Select Draft PO Line", options)
    selected_draft_id = selected_label.split(" | ")[0]
    row = df.loc[df["draft_id"] == selected_draft_id].iloc[0]

    m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
    m1.metric("On Hand", int(row["on_hand"]))
    m2.metric("On Order", int(row["on_order"]))
    m3.metric(f"Forecast ({row['protection_weeks']}w)", f"{float(row['forecast_demand']):.1f}")
    m4.metric("Safety Stock", f"{float(row['safety_stock']):.1f}")
    m5.metric("Reorder Point", f"{float(row['reorder_point']):.1f}")
    m6.metric("Suggested Qty", int(row["recommended_order_qty"]), f"MOQ {int(row['moq'])}")
    m7.metric("Est. Cost", f"£{float(row['est_po_cost']):,.2f}")

    if str(row["service_level_warning"]):
        st.warning(f"**Service-Level Warning:** {row['service_level_warning']}")
    if str(row["confidence"]) == "LOW_CONFIDENCE_MA4":
        st.info("**Confidence Flag:** `LOW_CONFIDENCE_MA4` (Tier B moving-average replenishment policy)")

    note = st.text_input("Optional Review Note", value=str(row.get("review_note", "")), key=f"note_{selected_draft_id}")
    a1, a2, a3, _ = st.columns([1, 1, 1.5, 4])
    idx_single = df["draft_id"] == selected_draft_id

    if a1.button("Approve PO Line", type="primary"):
        df.loc[idx_single, "po_status"] = "APPROVED"
        df.loc[idx_single, "requires_human_approval"] = False
        df.loc[idx_single, "reviewer"] = reviewer
        df.loc[idx_single, "reviewed_at_utc"] = now_iso
        df.loc[idx_single, "review_note"] = note
        save_drafts(df, po_path)
        st.rerun()

    if a2.button("Reject PO Line"):
        df.loc[idx_single, "po_status"] = "REJECTED"
        df.loc[idx_single, "requires_human_approval"] = False
        df.loc[idx_single, "reviewer"] = reviewer
        df.loc[idx_single, "reviewed_at_utc"] = now_iso
        df.loc[idx_single, "review_note"] = note
        save_drafts(df, po_path)
        st.rerun()

    if a3.button("Reset to Pending Draft"):
        df.loc[idx_single, "po_status"] = "DRAFT_REQUIRES_HUMAN_APPROVAL"
        df.loc[idx_single, "requires_human_approval"] = True
        df.loc[idx_single, "reviewer"] = ""
        df.loc[idx_single, "reviewed_at_utc"] = ""
        df.loc[idx_single, "review_note"] = note
        save_drafts(df, po_path)
        st.rerun()


if __name__ == "__main__":
    main()
