from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from invcopilot.features import detect_closed_weeks, origin_tiers, weekly_demand
from invcopilot.ingest import load_raw
from invcopilot.ml_model import fit_predict
from invcopilot.reorder import build_reorder_recommendations, draft_purchase_orders
from invcopilot.safety_stock import (
    compute_scaled_quantile_safety_stock,
    generate_calibration_residuals,
    trailing_open_stats,
)
from invcopilot.synthetic import make_synthetic_stock_levels, make_synthetic_supplier_terms
from invcopilot.validate import clean_sales


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/raw/online_retail_II.xlsx"))
    parser.add_argument("--origin", type=int, default=100, help="Decision week index (100 = 2011-11-07)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--sync-db", action="store_true", help="Upsert synthetic ERP tables & draft POs to DATABASE_URL")
    args = parser.parse_args()

    raw = load_raw(args.input)
    clean, _ = clean_sales(raw)
    weekly = weekly_demand(clean)
    closed = detect_closed_weeks(weekly)
    values = weekly.to_numpy(dtype=float)
    closed_arr = closed.to_numpy(dtype=bool)
    skus = list(weekly.columns)
    origin = args.origin
    snapshot_date = str(weekly.index[origin].date())

    # 1. Seeded synthetic supplier_terms (1-6w lead times -> 2-7w protection) & stock_levels
    supplier_terms = make_synthetic_supplier_terms(weekly, clean_sales_df=clean, seed=args.seed)
    stock_levels = make_synthetic_stock_levels(weekly, snapshot_week_idx=origin, seed=args.seed)

    # 2. Origin-time ABC tiers, trailing stats, and 1..7w forecasts
    tiers = origin_tiers(weekly, t=origin, trailing_weeks=52).reindex(skus)
    tr_mean, _ = trailing_open_stats(values, closed_arr, t=origin, window=13)
    ma4_rate, _ = trailing_open_stats(values, closed_arr, t=origin, window=4)
    horizons = [1, 2, 3, 4, 5, 6, 7]

    lgb_preds = fit_predict(
        values,
        closed_arr,
        origin=origin,
        train_horizons=horizons,
        predict_horizons=horizons,
        objective="tweedie",
        week_index=weekly.index,
    )
    tier_arr = tiers.to_numpy()
    fcsts_by_h = {
        h: [float(lgb_preds[h][i]) if tier_arr[i] == "A" else float(ma4_rate[i] * h) for i in range(len(skus))]
        for h in horizons
    }

    # 3. Leak-free scaled-quantile safety stock calibrated strictly on windows closed <= origin
    cal_df = generate_calibration_residuals(
        weekly, closed, horizons=horizons, cal_start=48, cal_end_exclusive=origin, step=4
    )
    ss_by_h, _ = compute_scaled_quantile_safety_stock(
        cal_df,
        decision_origin=origin,
        tiers_at_origin=tiers,
        trailing_mean_at_origin=tr_mean,
        skus=skus,
        horizons=horizons,
        service_level=0.95,
    )

    # 4. Deterministic Reorder Points & Draft Purchase Orders
    recs = build_reorder_recommendations(
        snapshot_date=snapshot_date,
        skus=skus,
        tiers=tiers,
        trailing_weekly_mean=tr_mean,
        forecasts_by_horizon=fcsts_by_h,
        safety_stock_by_horizon=ss_by_h,
        supplier_terms=supplier_terms,
        stock_levels=stock_levels,
        review_weeks=1,
        safety_stock_method="empirical_scaled",
    )
    out_po_path = args.out / "week2_draft_purchase_orders.csv"
    existing_pos = pd.read_csv(out_po_path) if out_po_path.exists() else None
    pos = draft_purchase_orders(recs, existing_drafts=existing_pos)

    print(f"=== WEEK 2 REORDER & DRAFT PO SUMMARY (SNAPSHOT: {snapshot_date}, SYNTHETIC ERP TABLES) ===")
    print(f"Total SKUs evaluated      : {len(recs)}")
    print(f"Draft PO lines triggered  : {len(pos)}")
    print(f"Total draft PO units      : {int(pos['recommended_order_qty'].sum()):,}")
    print(f"Total est. PO spend       : \u00a3{pos['est_po_cost'].sum():,.2f}")
    print(f"Lines flagged >1w warning : {int((pos['service_level_warning'] != '').sum())} / {len(pos)}")
    print("\n--- Breakdown by Tier ---")
    print(
        pos.groupby("tier", as_index=False)
        .agg(
            po_lines=("stock_code", "count"),
            total_units=("recommended_order_qty", "sum"),
            est_spend=("est_po_cost", "sum"),
        )
        .to_string(index=False)
    )

    args.out.mkdir(parents=True, exist_ok=True)
    recs.to_csv(args.out / "week2_reorder_recommendations.csv", index=False)
    pos.to_csv(out_po_path, index=False)

    if args.sync_db:
        db_url = os.getenv("DATABASE_URL")
        if not db_url:
            print("ERROR: --sync-db requested but DATABASE_URL is not set in environment or .env")
            return 1
        import psycopg
        from invcopilot.db_po import (
            ensure_po_schema,
            upsert_draft_purchase_orders,
            upsert_stock_levels,
            upsert_supplier_terms,
        )

        with psycopg.connect(db_url) as conn:
            ensure_po_schema(conn)
            n_sup = upsert_supplier_terms(conn, supplier_terms)
            n_stk = upsert_stock_levels(conn, stock_levels)
            n_po = upsert_draft_purchase_orders(conn, pos)
        print(
            f"\nSupabase sync complete -> supplier_terms={n_sup:,} | "
            f"stock_levels={n_stk:,} | draft_purchase_orders={n_po:,}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
