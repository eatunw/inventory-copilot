"""Deterministic reorder point calculation and draft Purchase Order generation."""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd

from invcopilot.safety_stock import protection_weeks

SafetyStockFn = Callable[[pd.DataFrame], np.ndarray]


def round_up_to_moq(raw_qty: float, moq: int) -> int:
    """Round a positive order quantity up to the supplier's minimum order quantity (MOQ)."""
    if raw_qty <= 0.0:
        return 0
    step = max(int(moq), 1)
    return int(math.ceil(raw_qty / step) * step)


def build_reorder_recommendations(
    *,
    snapshot_date: str,
    skus: list[str],
    tiers: pd.Series,
    trailing_weekly_mean: np.ndarray,
    forecasts_by_horizon: dict[int, np.ndarray],
    safety_stock_by_horizon: dict[int, np.ndarray],
    supplier_terms: pd.DataFrame,
    stock_levels: pd.DataFrame,
    on_order_by_sku: dict[str, int] | None = None,
    review_weeks: int = 1,
    safety_stock_method: str = "empirical_scaled",
    custom_ss_fn: SafetyStockFn | None = None,
    tier_c_min_weeks: float = 2.0,
    tier_c_max_weeks: float = 4.0,
) -> pd.DataFrame:
    """Compute deterministic reorder points and draft PO quantities per SKU.

    - Counts net_inventory = on_hand + on_order so stock already on order is never ordered twice.
    - Tier A: Global LightGBM forecast + swappable safety stock.
    - Tier B: MA4 forecast labeled LOW_CONFIDENCE_MA4 + swappable safety stock.
    - Tier C: Deterministic min/max rule (min_weeks / max_weeks of trailing weekly demand).
    - Every PO line carries a deterministic draft_id ({snapshot_date}:{stock_code}) and
      is marked DRAFT_REQUIRES_HUMAN_APPROVAL.
    - Flags SKUs where protection_weeks > 1 under empirical_scaled because v1 met 95% coverage at 1w only.
    """
    terms = supplier_terms.drop_duplicates(subset=["stock_code"], keep="last").set_index("stock_code").reindex(skus)
    stock = stock_levels.drop_duplicates(subset=["stock_code"], keep="last").set_index("stock_code").reindex(skus)
    tier_arr = tiers.reindex(skus).fillna("C").to_numpy()
    on_order_map = on_order_by_sku or {}

    n_skus = len(skus)
    lead_days = terms["lead_time_days"].fillna(7).to_numpy(dtype=int)
    moqs = np.maximum(terms["moq"].fillna(1).to_numpy(dtype=int), 1)
    unit_costs = terms["unit_cost"].fillna(0.0).to_numpy(dtype=float)
    suppliers = terms["supplier"].fillna("UNKNOWN").to_numpy(dtype=str)
    on_hand = stock["on_hand"].fillna(0).to_numpy(dtype=int)
    on_order = np.array([int(on_order_map.get(s, 0)) for s in skus], dtype=int)

    terms_synth = bool(terms["is_synthetic"].fillna(False).any()) if "is_synthetic" in terms.columns else False
    stock_synth = bool(stock["is_synthetic"].fillna(False).any()) if "is_synthetic" in stock.columns else False
    is_synthetic = terms_synth or stock_synth

    prot_weeks = np.array([protection_weeks(int(d), review_weeks=review_weeks) for d in lead_days], dtype=int)

    fcst_demand = np.zeros(n_skus, dtype=float)
    ss_units = np.zeros(n_skus, dtype=float)

    for i, h in enumerate(prot_weeks):
        h_int = int(h)
        if h_int not in forecasts_by_horizon:
            raise KeyError(f"Missing forecast for protection horizon {h_int}w")
        fcst_demand[i] = float(forecasts_by_horizon[h_int][i])
        if custom_ss_fn is None:
            if h_int not in safety_stock_by_horizon:
                raise KeyError(f"Missing safety stock for protection horizon {h_int}w")
            ss_units[i] = float(safety_stock_by_horizon[h_int][i])

    base_df = pd.DataFrame(
        {
            "draft_id": [f"{snapshot_date}:{s}" for s in skus],
            "snapshot_date": snapshot_date,
            "stock_code": skus,
            "tier": tier_arr,
            "supplier": suppliers,
            "lead_time_days": lead_days,
            "review_weeks": int(review_weeks),
            "protection_weeks": prot_weeks,
            "moq": moqs,
            "unit_cost": unit_costs,
            "on_hand": on_hand,
            "on_order": on_order,
            "net_inventory": on_hand + on_order,
            "trailing_weekly_mean": trailing_weekly_mean,
            "forecast_demand": fcst_demand,
        }
    )

    if custom_ss_fn is not None:
        ss_units = np.maximum(0.0, np.asarray(custom_ss_fn(base_df), dtype=float))

    rop = np.zeros(n_skus, dtype=float)
    order_up_to = np.zeros(n_skus, dtype=float)
    policy = np.empty(n_skus, dtype=object)
    confidence = np.empty(n_skus, dtype=object)

    for i in range(n_skus):
        t = tier_arr[i]
        if t == "C":
            rop[i] = tier_c_min_weeks * trailing_weekly_mean[i]
            order_up_to[i] = tier_c_max_weeks * trailing_weekly_mean[i]
            ss_units[i] = 0.0
            policy[i] = "TIER_C_MIN_MAX"
            confidence[i] = "DETERMINISTIC_MIN_MAX"
        else:
            rop[i] = fcst_demand[i] + ss_units[i]
            order_up_to[i] = rop[i]
            policy[i] = "TIER_A_LGB_ROP" if t == "A" else "TIER_B_MA4_ROP"
            confidence[i] = "STANDARD" if t == "A" else "LOW_CONFIDENCE_MA4"

    net_inv = base_df["net_inventory"].to_numpy(dtype=float)
    trigger = net_inv <= rop
    raw_order = np.where(trigger, np.maximum(0.0, order_up_to - net_inv), 0.0)
    order_qty = np.array([round_up_to_moq(raw_order[i], int(moqs[i])) for i in range(n_skus)], dtype=int)

    warnings = []
    for i in range(n_skus):
        if tier_arr[i] != "C" and safety_stock_method == "empirical_scaled" and prot_weeks[i] > 1:
            warnings.append(
                "UNVERIFIED_ABOVE_1W: v1 95% target met at 1w only (93.3%); 2w-7w achieved 90.1%-92.6%"
            )
        else:
            warnings.append("")

    base_df["safety_stock_method"] = safety_stock_method
    base_df["safety_stock"] = np.round(ss_units, 2)
    base_df["reorder_point"] = np.round(rop, 2)
    base_df["order_up_to"] = np.round(order_up_to, 2)
    base_df["policy"] = policy
    base_df["confidence"] = confidence
    base_df["reorder_triggered"] = trigger
    base_df["raw_order_qty"] = np.round(raw_order, 2)
    base_df["recommended_order_qty"] = order_qty
    base_df["est_po_cost"] = np.round(order_qty * unit_costs, 2)
    base_df["po_status"] = np.where(order_qty > 0, "DRAFT_REQUIRES_HUMAN_APPROVAL", "NO_ORDER")
    base_df["requires_human_approval"] = order_qty > 0
    base_df["service_level_warning"] = warnings
    base_df["is_synthetic"] = is_synthetic
    return base_df


def draft_purchase_orders(
    recommendations: pd.DataFrame,
    existing_drafts: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Filter reorder recommendations to active draft PO lines, deduplicated by draft_id.

    If `existing_drafts` is supplied (e.g., from a previous run), lines with an already-existing
    `draft_id` are updated in place without creating duplicate rows, and any prior human
    decision (`APPROVED` / `REJECTED`) is preserved.
    """
    lines = recommendations.loc[recommendations["recommended_order_qty"] > 0].copy()
    lines = lines.drop_duplicates(subset=["draft_id"], keep="last")

    if existing_drafts is not None and not existing_drafts.empty and "draft_id" in existing_drafts.columns:
        prior = existing_drafts.drop_duplicates(subset=["draft_id"], keep="last").set_index("draft_id")
        if "po_status" in prior.columns:
            decided_mask = lines["draft_id"].isin(
                prior.index[prior["po_status"].isin(["APPROVED", "REJECTED"])]
            )
            if decided_mask.any():
                decided_ids = lines.loc[decided_mask, "draft_id"]
                lines.loc[decided_mask, "po_status"] = prior.loc[decided_ids, "po_status"].to_numpy()
                lines.loc[decided_mask, "requires_human_approval"] = False

    if lines.empty:
        return lines
    lines = lines.sort_values(["supplier", "tier", "est_po_cost"], ascending=[True, True, False]).reset_index(drop=True)
    return lines
