"""Read-only diagnostic: attribute oracle missed demand (Weeks 7..45) and summarize dead-stock SKUs & GBP."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from invcopilot.features import detect_closed_weeks, origin_tiers, weekly_demand
from invcopilot.ingest import load_raw
from invcopilot.reorder import round_up_to_moq
from invcopilot.replay import build_smooth_matrix, compute_segmented_capped_safety_stock
from invcopilot.safety_stock import generate_calibration_residuals, protection_weeks, trailing_open_stats
from invcopilot.synthetic import make_synthetic_stock_levels, make_synthetic_supplier_terms
from invcopilot.validate import clean_sales


def main() -> int:
    raw = load_raw(Path("data/raw/online_retail_II.xlsx"))
    clean, _ = clean_sales(raw)
    weekly = weekly_demand(clean)
    closed = detect_closed_weeks(weekly)

    skus = list(weekly.columns)
    sku_to_idx = {s: i for i, s in enumerate(skus)}
    n_skus = len(skus)
    values = weekly.to_numpy(dtype=float)
    closed_arr = closed.to_numpy(dtype=bool)
    smooth_matrix = build_smooth_matrix(weekly, closed)

    cal_df = generate_calibration_residuals(
        weekly, closed, horizons=[1, 2, 3, 4, 5, 6, 7], cal_start=36, cal_end_exclusive=101, step=4
    )
    terms = make_synthetic_supplier_terms(weekly, clean_sales_df=clean, seed=42).set_index("stock_code").reindex(skus)
    init_stk = make_synthetic_stock_levels(weekly, snapshot_week_idx=56, seed=42).set_index("stock_code").reindex(skus)

    lead_days = terms["lead_time_days"].fillna(7).to_numpy(dtype=int)
    lead_weeks = np.array([max(1, int(math.ceil(d / 7.0))) for d in lead_days], dtype=int)
    prot_weeks = np.array([protection_weeks(int(d), review_weeks=1) for d in lead_days], dtype=int)
    moqs = np.maximum(terms["moq"].fillna(1).to_numpy(dtype=int), 1)
    unit_costs = terms["unit_cost"].fillna(0.0).to_numpy(dtype=float)

    on_hand = init_stk["on_hand"].fillna(0).to_numpy(dtype=float).copy()
    pipeline: list[tuple[int, int, int]] = []
    horizons = [1, 2, 3, 4, 5, 6, 7]

    open_weeks_seen = 0
    total_demand = 0.0
    total_shipped = 0.0

    # Track missed units by segment and cause across open weeks 7..45
    records: list[dict[str, object]] = []
    dead_stock_weekly: list[dict[str, float]] = []

    for t in range(56, 101):
        rem: list[tuple[int, int, int]] = []
        for arr_w, sku_i, qty in pipeline:
            if arr_w <= t:
                on_hand[sku_i] += qty
            else:
                rem.append((arr_w, sku_i, qty))
        pipeline = rem

        if not closed_arr[t]:
            open_weeks_seen += 1
            demand_t = values[t]
            shipped_t = np.minimum(on_hand, demand_t)
            missed_t = demand_t - shipped_t
            on_hand_before = on_hand.copy()
            on_hand = np.maximum(0.0, on_hand - shipped_t)

            if open_weeks_seen > 6:
                total_demand += float(demand_t.sum())
                total_shipped += float(shipped_t.sum())

                tiers_t = origin_tiers(weekly, t=t, trailing_weeks=52).reindex(skus).fillna("C").to_numpy()
                sm_t = smooth_matrix[t]
                tr13_t, _ = trailing_open_stats(values, closed_arr, t=t, window=13)

                # Dead-stock audit snapshot: SKUs with 0 sales in trailing 13 open weeks
                zero13_mask = tr13_t <= 0.0
                dead_stock_weekly.append(
                    {
                        "week_idx": t,
                        "zero13_sku_count": int(zero13_mask.sum()),
                        "zero13_with_stock_skus": int((zero13_mask & (on_hand > 0)).sum()),
                        "zero13_stock_value_gbp": float((on_hand[zero13_mask] * unit_costs[zero13_mask]).sum()),
                        "interm_zero_net_inv_skus": int(((~sm_t) & (on_hand == 0) & (tr13_t > 0)).sum()),
                    }
                )

                on_order_now = np.zeros(n_skus, dtype=int)
                for _, sku_i, qty in pipeline:
                    on_order_now[sku_i] += qty

                for i in np.where(missed_t > 0)[0]:
                    seg = f"Tier {tiers_t[i]} ({'Smooth' if sm_t[i] else 'Interm'})"
                    if tiers_t[i] == "C":
                        cause = "Tier C uses 2w MA13 rule (not oracle forecast)"
                    elif on_order_now[i] > 0:
                        cause = "Order already in transit (lead-time / review lag)"
                    else:
                        cause = "No open PO at week start (spike > S or post-dormant)"
                    records.append(
                        {
                            "week_idx": t,
                            "open_week_num": open_weeks_seen,
                            "sku": skus[i],
                            "segment": seg,
                            "cause": cause,
                            "missed_units": float(missed_t[i]),
                            "demand_units": float(demand_t[i]),
                        }
                    )

        on_order = np.zeros(n_skus, dtype=int)
        for arr_w, sku_i, qty in pipeline:
            on_order[sku_i] += qty
        net_inv = on_hand + on_order

        decision_t = t + 1
        tr_mean, _ = trailing_open_stats(values, closed_arr, t=decision_t, window=13)
        tiers = origin_tiers(weekly, t=decision_t, trailing_weeks=52).reindex(skus).fillna("C")
        tier_arr = tiers.to_numpy()

        fcsts_by_h = {
            h: values[decision_t : min(decision_t + h, len(values))].sum(axis=0)
            for h in horizons
        }
        ss_by_h, _, _ = compute_segmented_capped_safety_stock(
            cal_df,
            smooth_matrix,
            sku_to_idx,
            decision_origin=decision_t,
            tiers_at_origin=tiers,
            trailing_mean_at_origin=tr_mean,
            skus=skus,
            horizons=horizons,
            service_level=0.95,
            min_scale=2.0,
            max_ss_weeks=6.0,
        )

        rop = np.zeros(n_skus, dtype=float)
        for i in range(n_skus):
            if tier_arr[i] == "C":
                rop[i] = 2.0 * tr_mean[i]
            else:
                h_i = int(prot_weeks[i])
                rop[i] = float(fcsts_by_h[h_i][i]) + float(ss_by_h[h_i][i])

        order_up_to = np.where(
            tier_arr == "C",
            np.maximum(rop, 3.0 * tr_mean),
            rop + 1.0 * tr_mean,
        )
        trigger = (rop > 0.0) & (net_inv <= rop)
        raw_qty = np.where(trigger, np.maximum(0.0, order_up_to - net_inv), 0.0)
        order_qty = np.array([round_up_to_moq(raw_qty[i], int(moqs[i])) for i in range(n_skus)], dtype=int)

        for i in range(n_skus):
            q = int(order_qty[i])
            if q > 0:
                pipeline.append((t + int(lead_weeks[i]), i, q))

    df_miss = pd.DataFrame(records)
    total_missed = df_miss["missed_units"].sum()
    print(f"Oracle (buf=0.95, Weeks 7..45) Fill Rate: {100.0 * total_shipped / total_demand:.2f}% | Missed Units: {total_missed:,.0f} / {total_demand:,.0f}")

    print("\n=== ORACLE MISSED UNITS BY SEGMENT ===")
    seg_grp = (
        df_miss.groupby("segment", as_index=False)
        .agg(missed_units=("missed_units", "sum"), unique_skus=("sku", "nunique"), sku_weeks=("sku", "count"))
        .sort_values("missed_units", ascending=False)
    )
    seg_grp["share_of_missed_pct"] = (100.0 * seg_grp["missed_units"] / total_missed).round(2)
    print(seg_grp.to_string(index=False))

    print("\n=== ORACLE MISSED UNITS BY MECHANISM / CAUSE ===")
    cause_grp = (
        df_miss.groupby("cause", as_index=False)
        .agg(missed_units=("missed_units", "sum"), unique_skus=("sku", "nunique"), sku_weeks=("sku", "count"))
        .sort_values("missed_units", ascending=False)
    )
    cause_grp["share_of_missed_pct"] = (100.0 * cause_grp["missed_units"] / total_missed).round(2)
    print(cause_grp.to_string(index=False))

    df_ds = pd.DataFrame(dead_stock_weekly)
    print("\n=== DEAD-STOCK AUDIT SUMMARY (0 SALES IN TRAILING 13 OPEN WEEKS, WEEKS 7..45) ===")
    print(f"Average per week: {df_ds['zero13_sku_count'].mean():.0f} SKUs with 0 sales in 13w | {df_ds['zero13_with_stock_skus'].mean():.0f} holding stock worth £{df_ds['zero13_stock_value_gbp'].mean():,.2f}")
    last = df_ds.iloc[-1]
    print(f"End-of-replay snapshot (Week 45): {int(last['zero13_sku_count'])} SKUs with 0 sales in 13w | {int(last['zero13_with_stock_skus'])} holding stock worth £{last['zero13_stock_value_gbp']:,.2f}")
    print(f"Average intermittent active-but-stocked-out SKUs per week (48,091 / 39 weeks): {df_ds['interm_zero_net_inv_skus'].mean():.0f} unique SKUs/week")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
