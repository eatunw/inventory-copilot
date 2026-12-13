"""Run Week 3 validation suite: efficient frontier sweep, stratified 50/50 OOS SKU split, 10-seed ranking, & 6w cap binding."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from invcopilot.features import detect_closed_weeks, weekly_demand
from invcopilot.ingest import load_raw
from invcopilot.replay import (
    build_smooth_matrix,
    precompute_lgb_cache,
    run_policy_replay,
    stratified_sku_split,
)
from invcopilot.safety_stock import generate_calibration_residuals
from invcopilot.synthetic import make_synthetic_stock_levels, make_synthetic_supplier_terms
from invcopilot.validate import clean_sales


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/online_retail_II.xlsx"))
    parser.add_argument("--start-week", type=int, default=56, help="56 = 2011-01-03")
    parser.add_argument("--end-week", type=int, default=100, help="100 = 2011-11-07")
    parser.add_argument("--n-seeds", type=int, default=10, help="Number of synthetic ERP seeds (42..42+n-1)")
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    raw = load_raw(args.input)
    clean, _ = clean_sales(raw)
    weekly = weekly_demand(clean)
    closed = detect_closed_weeks(weekly)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Precomputing calibration residuals & periodic LightGBM cache ({time.perf_counter() - t0:.1f}s)...", flush=True)
    cal_df = generate_calibration_residuals(
        weekly,
        closed,
        horizons=[1, 2, 3, 4, 5, 6, 7],
        cal_start=36,
        cal_end_exclusive=args.end_week + 1,
        step=4,
    )
    lgb_cache = precompute_lgb_cache(
        weekly,
        closed,
        start_week_idx=args.start_week,
        end_week_idx=args.end_week,
        retrain_every=4,
    )
    smooth_matrix = build_smooth_matrix(weekly, closed)

    # --- EXPERIMENT 1: EFFICIENT FRONTIER SWEEP (SEED 42, ALL SKUs) ---
    sup_42 = make_synthetic_supplier_terms(weekly, clean_sales_df=clean, seed=42)
    stk_42 = make_synthetic_stock_levels(weekly, snapshot_week_idx=args.start_week, seed=42)

    frontier_specs = [
        ("naive_rop", [1.0, 2.0, 3.0, 4.0, 5.0]),
        ("ma13_flat_buffer", [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]),
        ("copilot_v2_frozen", [0.70, 0.80, 0.85, 0.90, 0.95]),
    ]
    frontier_rows = []
    for pol, knobs in frontier_specs:
        for k in knobs:
            m = run_policy_replay(
                weekly,
                closed,
                sup_42,
                stk_42,
                start_week_idx=args.start_week,
                end_week_idx=args.end_week,
                policy_mode=pol,
                knob_value=k,
                cal_df=cal_df,
                lgb_cache=lgb_cache,
                smooth_matrix=smooth_matrix,
                seed=42,
            )
            frontier_rows.append(m.to_dict())

    frontier_df = pd.DataFrame(frontier_rows)
    frontier_df.to_csv(args.out_dir / "week3_frontier_sweep.csv", index=False)
    print("\n=== 1. EFFICIENT FRONTIER SWEEP (SEED 42, 2011-01-03 to 2011-11-07, SYNTHETIC ERP) ===")
    print(
        frontier_df[
            [
                "policy",
                "knob",
                "avg_stock_value_gbp",
                "fill_rate_pct",
                "stockout_rate_pct",
                "total_po_lines",
                "total_ordered_units",
                "total_demand_units",
                "cap_bind_pct_all",
                "cap_bind_pct_smooth",
                "cap_bind_pct_intermittent",
            ]
        ].to_string(index=False)
    )

    # --- EXPERIMENT 2: STRATIFIED 50/50 OUT-OF-SAMPLE SKU SPLIT (FROZEN V2) ---
    dev_skus, holdout_skus = stratified_sku_split(weekly, ref_week_idx=args.start_week, seed=42)
    cal_dev = cal_df[cal_df["sku"].isin(dev_skus)].copy()
    cal_hold = cal_df[cal_df["sku"].isin(holdout_skus)].copy()

    oos_rows = []
    for subset_name, sku_list, cal_sub in [
        ("dev_half_50pct", dev_skus, cal_dev),
        ("holdout_half_50pct", holdout_skus, cal_hold),
    ]:
        for pol, k in [("ma13_flat_buffer", 1.0), ("ma13_flat_buffer", 2.0), ("copilot_v2_frozen", 0.95)]:
            m = run_policy_replay(
                weekly,
                closed,
                sup_42,
                stk_42,
                start_week_idx=args.start_week,
                end_week_idx=args.end_week,
                policy_mode=pol,
                knob_value=k,
                cal_df=cal_sub,
                lgb_cache=lgb_cache,
                smooth_matrix=smooth_matrix,
                eval_skus=sku_list,
                subset_label=subset_name,
                seed=42,
            )
            oos_rows.append(m.to_dict())

    oos_df = pd.DataFrame(oos_rows)
    oos_df.to_csv(args.out_dir / "week3_oos_sku_split.csv", index=False)
    print("\n=== 2. STRATIFIED 50/50 OUT-OF-SAMPLE SKU SPLIT & 6W CAP BINDING REPORT ===")
    print(
        oos_df[
            [
                "subset",
                "policy",
                "knob",
                "avg_stock_value_gbp",
                "fill_rate_pct",
                "stockout_rate_pct",
                "total_po_lines",
                "cap_bind_pct_all",
                "cap_bind_pct_smooth",
                "cap_bind_pct_intermittent",
            ]
        ].to_string(index=False)
    )

    # --- EXPERIMENT 3: 10-SEED ROBUSTNESS RANKING (SEEDS 42..42+n-1) ---
    seeds = list(range(42, 42 + args.n_seeds))
    seed_rows = []
    for s in seeds:
        sup_s = make_synthetic_supplier_terms(weekly, clean_sales_df=clean, seed=s)
        stk_s = make_synthetic_stock_levels(weekly, snapshot_week_idx=args.start_week, seed=s)
        for pol, k in [
            ("naive_rop", 2.0),
            ("ma13_flat_buffer", 1.0),
            ("ma13_flat_buffer", 2.0),
            ("copilot_v2_frozen", 0.90),
            ("copilot_v2_frozen", 0.95),
        ]:
            m = run_policy_replay(
                weekly,
                closed,
                sup_s,
                stk_s,
                start_week_idx=args.start_week,
                end_week_idx=args.end_week,
                policy_mode=pol,
                knob_value=k,
                cal_df=cal_df,
                lgb_cache=lgb_cache,
                smooth_matrix=smooth_matrix,
                seed=s,
            )
            seed_rows.append(m.to_dict())

    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(args.out_dir / "week3_multiseed_runs.csv", index=False)

    summary_df = (
        seed_df.groupby(["policy", "knob"], as_index=False)
        .agg(
            seeds=("seed", "count"),
            fill_mean=("fill_rate_pct", "mean"),
            fill_min=("fill_rate_pct", "min"),
            fill_max=("fill_rate_pct", "max"),
            stock_val_mean=("avg_stock_value_gbp", "mean"),
            stock_val_min=("avg_stock_value_gbp", "min"),
            stock_val_max=("avg_stock_value_gbp", "max"),
            po_lines_mean=("total_po_lines", "mean"),
            cap_bind_all_mean=("cap_bind_pct_all", "mean"),
            cap_bind_smooth_mean=("cap_bind_pct_smooth", "mean"),
            cap_bind_interm_mean=("cap_bind_pct_intermittent", "mean"),
        )
        .round(2)
    )
    summary_df.to_csv(args.out_dir / "week3_multiseed_summary.csv", index=False)
    print(f"\n=== 3. {args.n_seeds}-SEED ROBUSTNESS SUMMARY (SEEDS {seeds[0]}..{seeds[-1]}) ===")
    print(summary_df.to_string(index=False))
    print(f"\nCompleted all Week 3 experiments in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
