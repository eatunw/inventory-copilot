import numpy as np
import pandas as pd

from invcopilot.reorder import build_reorder_recommendations, draft_purchase_orders, round_up_to_moq


def test_round_up_to_moq():
    assert round_up_to_moq(0.0, 12) == 0
    assert round_up_to_moq(1.0, 12) == 12
    assert round_up_to_moq(12.0, 12) == 12
    assert round_up_to_moq(12.1, 12) == 24


def test_reorder_policies_moq_draft_approval_and_horizon_warning():
    skus = ["SKU_A_1W", "SKU_A_3W", "SKU_B_2W", "SKU_C_MINMAX"]
    tiers = pd.Series(["A", "A", "B", "C"], index=skus)
    tr_mean = np.array([10.0, 10.0, 8.0, 5.0])
    fcsts = {
        1: np.array([10.0, 10.0, 8.0, 5.0]),
        2: np.array([20.0, 20.0, 16.0, 10.0]),
        3: np.array([30.0, 30.0, 24.0, 15.0]),
    }
    ss = {
        1: np.array([5.0, 5.0, 6.0, 0.0]),
        2: np.array([10.0, 10.0, 12.0, 0.0]),
        3: np.array([15.0, 15.0, 18.0, 0.0]),
    }
    supplier_terms = pd.DataFrame(
        {
            "stock_code": skus,
            "supplier": ["SUP1", "SUP1", "SUP2", "SUP2"],
            "lead_time_days": [0, 10, 7, 14],  # +1w review -> 1w, 3w, 2w, 3w
            "moq": [12, 24, 6, 10],
            "unit_cost": [2.0, 3.0, 1.5, 1.0],
        }
    )
    stock_levels = pd.DataFrame(
        {
            "snapshot_date": ["2011-11-07"] * 4,
            "stock_code": skus,
            "on_hand": [10, 20, 25, 8],  # C has 8 <= min(2*5=10), orders up to max(4*5=20) -> raw=12 -> MOQ 20
        }
    )

    rec = build_reorder_recommendations(
        snapshot_date="2011-11-07",
        skus=skus,
        tiers=tiers,
        trailing_weekly_mean=tr_mean,
        forecasts_by_horizon=fcsts,
        safety_stock_by_horizon=ss,
        supplier_terms=supplier_terms,
        stock_levels=stock_levels,
        review_weeks=1,
        safety_stock_method="empirical_scaled",
    )

    # SKU_A_1W: prot=1w, ROP=15, on_hand=10 -> raw=5 -> MOQ 12, NO warning (>1w)
    r0 = rec.iloc[0]
    assert r0["protection_weeks"] == 1
    assert r0["recommended_order_qty"] == 12
    assert r0["service_level_warning"] == ""

    # SKU_A_3W: lead=10d -> ceil(10/7)+1=3w, ROP=45, on_hand=20 -> raw=25 -> MOQ 48, HAS >1w warning
    r1 = rec.iloc[1]
    assert r1["protection_weeks"] == 3
    assert r1["recommended_order_qty"] == 48
    assert "UNVERIFIED_ABOVE_1W" in r1["service_level_warning"]

    # SKU_B_2W: ROP=28, on_hand=25 -> raw=3 -> MOQ 6, LOW_CONFIDENCE_MA4
    r2 = rec.iloc[2]
    assert r2["confidence"] == "LOW_CONFIDENCE_MA4"
    assert r2["recommended_order_qty"] == 6

    # SKU_C_MINMAX: min=10, max=20, on_hand=8 -> raw=12 -> MOQ 20
    r3 = rec.iloc[3]
    assert r3["policy"] == "TIER_C_MIN_MAX"
    assert r3["recommended_order_qty"] == 20

    pos = draft_purchase_orders(rec)
    assert len(pos) == 4
    assert (pos["po_status"] == "DRAFT_REQUIRES_HUMAN_APPROVAL").all()
    assert pos["requires_human_approval"].all()


def test_swappable_custom_safety_stock_fn():
    skus = ["S1"]
    rec = build_reorder_recommendations(
        snapshot_date="2011-11-07",
        skus=skus,
        tiers=pd.Series(["A"], index=skus),
        trailing_weekly_mean=np.array([10.0]),
        forecasts_by_horizon={2: np.array([20.0])},
        safety_stock_by_horizon={},
        supplier_terms=pd.DataFrame(
            {"stock_code": skus, "supplier": ["SUP1"], "lead_time_days": [7], "moq": [1], "unit_cost": [5.0]}
        ),
        stock_levels=pd.DataFrame({"snapshot_date": ["2011-11-07"], "stock_code": skus, "on_hand": [22]}),
        safety_stock_method="zero_buffer",
        custom_ss_fn=lambda df: np.zeros(len(df)),
    )
    assert rec.iloc[0]["safety_stock"] == 0.0
    assert rec.iloc[0]["recommended_order_qty"] == 0
