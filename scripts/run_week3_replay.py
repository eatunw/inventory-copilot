"""Monday Week 3 Diagnostics: Matched-Stock Frontier (1..10w Naive, MA13, Copilot, Oracle), Tier A Frontier, & PO Ablations."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from invcopilot.features import detect_closed_weeks, origin_tiers, weekly_demand
from invcopilot.ingest import load_raw
from invcopilot.replay import (
    build_smooth_matrix,
    precompute_lgb_cache,
    run_policy_replay,
)
from invcopilot.safety_stock import generate_calibration_residuals
from invcopilot.synthetic import make_synthetic_stock_levels, make_synthetic_supplier_terms
from invcopilot.validate import clean_sales


def compute_oracle_gap_closure(df_sub: pd.DataFrame) -> pd.DataFrame:
    """At each Copilot stock level, linearly interpolate MA13 and Oracle fill rates and compute gap fraction closed."""
    ma = df_sub[df_sub["policy"] == "ma13_flat_buffer"].sort_values("avg_stock_value_gbp")
    ora = df_sub[df_sub["policy"] == "oracle_perfect_fcst"].sort_values("avg_stock_value_gbp")
    cop = df_sub[df_sub["policy"] == "copilot_v2_frozen"].sort_values("avg_stock_value_gbp")

    rows = []
    for _, r in cop.iterrows():
        stk = float(r["avg_stock_value_gbp"])
        cop_fill = float(r["fill_rate_pct"])
        ma_fill = float(np.interp(stk, ma["avg_stock_value_gbp"], ma["fill_rate_pct"]))
        ora_fill = float(np.interp(stk, ora["avg_stock_value_gbp"], ora["fill_rate_pct"]))
        gap = ora_fill - ma_fill
        closed_frac = ((cop_fill - ma_fill) / gap) if abs(gap) > 1e-6 else 0.0
        rows.append(
            {
                "copilot_knob": r["knob"],
                "avg_stock_value_gbp": round(stk, 2),
                "ma13_interp_fill_pct": round(ma_fill, 2),
                "copilot_fill_pct": round(cop_fill, 2),
                "oracle_interp_fill_pct": round(ora_fill, 2),
                "oracle_minus_ma13_pp": round(gap, 2),
                "copilot_minus_ma13_pp": round(cop_fill - ma_fill, 2),
                "oracle_gap_closed_pct": round(closed_frac * 100.0, 1),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/online_retail_II.xlsx"))
    parser.add_argument("--start-week", type=int, default=56, help="56 = 2011-01-03")
    parser.add_argument("--end-week", type=int, default=100, help="100 = 2011-11-07")
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    raw = load_raw(args.input)
    clean, _ = clean_sales(raw)
    weekly = weekly_demand(clean)
    closed = detect_closed_weeks(weekly)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Precomputing calibration residuals & LightGBM cache ({time.perf_counter() - t0:.1f}s)...", flush=True)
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

    sup_42 = make_synthetic_supplier_terms(weekly, clean_sales_df=clean, seed=42)
    stk_42 = make_synthetic_stock_levels(weekly, snapshot_week_idx=args.start_week, seed=42)

    # --- 1. ALL-SKUs MATCHED-STOCK FRONTIER (1..10w NAIVE, MA13, COPILOT, ORACLE; UNIFIED 1w MA13 DEADBAND) ---
    all_specs = [
        ("naive_rop", [2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
        ("ma13_flat_buffer", [0.0, 1.0, 2.0, 3.0, 4.0]),
        ("copilot_v2_frozen", [0.70, 0.80, 0.85, 0.90, 0.95]),
        ("oracle_perfect_fcst", [0.00, 0.70, 0.80, 0.90, 0.95]),
    ]
    all_rows = []
    for pol, knobs in all_specs:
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
                order_cycle_weeks=1.0,
                cal_df=cal_df,
                lgb_cache=lgb_cache,
                smooth_matrix=smooth_matrix,
                subset_label="all_skus",
                seed=42,
            )
            all_rows.append(m.to_dict())

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(args.out_dir / "week3_matched_frontier_all.csv", index=False)
    print("\n=== 1. ALL-SKUs FRONTIER (UNIFIED ROP + 1w MA13 DEADBAND, SEED 42) ===")
    print(
        df_all[
            [
                "policy",
                "knob",
                "avg_stock_value_gbp",
                "fill_rate_pct",
                "stockout_rate_pct",
                "stockout_smooth_pct",
                "stockout_interm_pct",
                "total_po_lines",
                "cap_bind_pct_all",
            ]
        ].to_string(index=False)
    )

    gap_all = compute_oracle_gap_closure(df_all)
    gap_all.to_csv(args.out_dir / "week3_oracle_gap_all.csv", index=False)
    print("\n=== 1B. ALL-SKUs ORACLE GAP CLOSURE AT MATCHED STOCK ===")
    print(gap_all.to_string(index=False))

    # --- 2. ORIGIN-TIME TIER A ISOLATED FRONTIER (WHERE LIGHTGBM RUNS) ---
    tiers_start = origin_tiers(weekly, t=args.start_week, trailing_weeks=52).reindex(weekly.columns).fillna("C")
    tier_a_skus = sorted(tiers_start.index[tiers_start == "A"].tolist())
    tier_a_specs = [
        ("naive_rop", [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
        ("ma13_flat_buffer", [0.0, 1.0, 2.0, 3.0, 4.0]),
        ("copilot_v2_frozen", [0.70, 0.80, 0.85, 0.90, 0.95]),
        ("oracle_perfect_fcst", [0.00, 0.70, 0.85, 0.95]),
    ]
    ta_rows = []
    for pol, knobs in tier_a_specs:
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
                order_cycle_weeks=1.0,
                cal_df=cal_df,
                lgb_cache=lgb_cache,
                smooth_matrix=smooth_matrix,
                eval_skus=tier_a_skus,
                subset_label=f"tier_a_n{len(tier_a_skus)}",
                seed=42,
            )
            ta_rows.append(m.to_dict())

    df_ta = pd.DataFrame(ta_rows)
    df_ta.to_csv(args.out_dir / "week3_tier_a_frontier.csv", index=False)
    print(f"\n=== 2. ORIGIN-TIME TIER A FRONTIER (n={len(tier_a_skus)} SKUs, LIGHTGBM ACTIVE, SEED 42) ===")
    print(
        df_ta[
            [
                "policy",
                "knob",
                "avg_stock_value_gbp",
                "fill_rate_pct",
                "stockout_rate_pct",
                "stockout_smooth_pct",
                "stockout_interm_pct",
                "total_po_lines",
                "cap_bind_pct_all",
            ]
        ].to_string(index=False)
    )

    gap_ta = compute_oracle_gap_closure(df_ta)
    gap_ta.to_csv(args.out_dir / "week3_oracle_gap_tier_a.csv", index=False)
    print("\n=== 2B. TIER A ONLY ORACLE GAP CLOSURE AT MATCHED STOCK ===")
    print(gap_ta.to_string(index=False))

    # --- 3. TWO PO-LINE ABLATIONS (TRIGGER SWAP & FORECAST SWAP) WITH SEGMENT STOCKOUTS ---
    ablation_specs = [
        # Ablation A: Swap trigger deadband only (0.0w dip vs 1.0w MA13 deadband)
        ("ablation_A_trigger_swap", "ma13_flat_buffer", 2.0, 0.0),
        ("ablation_A_trigger_swap", "ma13_flat_buffer", 2.0, 1.0),
        ("ablation_A_trigger_swap", "copilot_v2_frozen", 0.90, 0.0),
        ("ablation_A_trigger_swap", "copilot_v2_frozen", 0.90, 1.0),
        # Ablation B: Swap forecast only under fixed 1.0w MA13 deadband & fixed v2 safety stock
        ("ablation_B_forecast_swap", "copilot_v2_frozen", 0.90, 1.0),
        ("ablation_B_forecast_swap", "copilot_v2_ma13_bc", 0.90, 1.0),
        ("ablation_B_forecast_swap", "copilot_v2_all_ma13", 0.90, 1.0),
    ]
    ab_rows = []
    for ab_name, pol, k, db_w in ablation_specs:
        m = run_policy_replay(
            weekly,
            closed,
            sup_42,
            stk_42,
            start_week_idx=args.start_week,
            end_week_idx=args.end_week,
            policy_mode=pol,
            knob_value=k,
            order_cycle_weeks=db_w,
            cal_df=cal_df,
            lgb_cache=lgb_cache,
            smooth_matrix=smooth_matrix,
            subset_label=ab_name,
            seed=42,
        )
        ab_rows.append(m.to_dict())

    df_ab = pd.DataFrame(ab_rows)
    df_ab.to_csv(args.out_dir / "week3_po_line_ablations.csv", index=False)
    print("\n=== 3. PO-LINE ABLATIONS (TRIGGER SWAP & FORECAST SWAP, WITH SEGMENT STOCKOUTS) ===")
    print(
        df_ab[
            [
                "subset",
                "policy",
                "knob",
                "deadband_w",
                "avg_stock_value_gbp",
                "fill_rate_pct",
                "stockout_rate_pct",
                "stockout_smooth_pct",
                "stockout_interm_pct",
                "total_po_lines",
            ]
        ].to_string(index=False)
    )

    # --- 4. 10-SEED MATCHED-STOCK SUMMARY (UNIFIED 1w MA13 DEADBAND) ---
    seeds = list(range(42, 42 + args.n_seeds))
    seed_rows = []
    for s in seeds:
        sup_s = make_synthetic_supplier_terms(weekly, clean_sales_df=clean, seed=s)
        stk_s = make_synthetic_stock_levels(weekly, snapshot_week_idx=args.start_week, seed=s)
        for pol, k in [
            ("naive_rop", 6.0),
            ("naive_rop", 8.0),
            ("ma13_flat_buffer", 1.0),
            ("ma13_flat_buffer", 3.0),
            ("copilot_v2_frozen", 0.70),
            ("copilot_v2_frozen", 0.90),
            ("oracle_perfect_fcst", 0.00),
            ("oracle_perfect_fcst", 0.90),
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
                order_cycle_weeks=1.0,
                cal_df=cal_df,
                lgb_cache=lgb_cache,
                smooth_matrix=smooth_matrix,
                subset_label="all_skus",
                seed=s,
            )
            seed_rows.append(m.to_dict())

    df_seeds = pd.DataFrame(seed_rows)
    df_seeds.to_csv(args.out_dir / "week3_multiseed_matched_runs.csv", index=False)
    summary = (
        df_seeds.groupby(["policy", "knob"], as_index=False)
        .agg(
            seeds=("seed", "count"),
            stock_val_mean=("avg_stock_value_gbp", "mean"),
            fill_mean=("fill_rate_pct", "mean"),
            fill_min=("fill_rate_pct", "min"),
            fill_max=("fill_rate_pct", "max"),
            stockout_smooth_mean=("stockout_smooth_pct", "mean"),
            stockout_interm_mean=("stockout_interm_pct", "mean"),
            po_lines_mean=("total_po_lines", "mean"),
        )
        .round(2)
        .sort_values("stock_val_mean")
    )
    summary.to_csv(args.out_dir / "week3_multiseed_matched_summary.csv", index=False)
    print(f"\n=== 4. {args.n_seeds}-SEED MATCHED-STOCK SUMMARY (UNIFIED 1w MA13 DEADBAND, SEEDS {seeds[0]}..{seeds[-1]}) ===")
    print(summary.to_string(index=False))
    print(f"\nDone in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
