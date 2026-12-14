"""Week 3 Warm-Up-Free Replay (Weeks 7..45), Percentage-Point Oracle Gaps, & Intermittent-SKU Rule Comparison."""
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


def compute_oracle_pp_gaps(df_sub: pd.DataFrame) -> pd.DataFrame:
    """Report matched-stock gaps directly in percentage points (pp) after warm-up exclusion."""
    ma = df_sub[df_sub["policy"] == "ma13_flat_buffer"].sort_values("avg_stock_value_gbp")
    ora = df_sub[df_sub["policy"] == "oracle_perfect_fcst"].sort_values("avg_stock_value_gbp")
    cop = df_sub[df_sub["policy"] == "copilot_v2_frozen"].sort_values("avg_stock_value_gbp")

    rows = []
    for _, r in cop.iterrows():
        stk = float(r["avg_stock_value_gbp"])
        cop_fill = float(r["fill_rate_pct"])
        ma_fill = float(np.interp(stk, ma["avg_stock_value_gbp"], ma["fill_rate_pct"]))
        ora_fill = float(np.interp(stk, ora["avg_stock_value_gbp"], ora["fill_rate_pct"]))
        rows.append(
            {
                "copilot_knob": r["knob"],
                "avg_stock_value_gbp": round(stk, 2),
                "ma13_interp_fill_pct": round(ma_fill, 2),
                "copilot_fill_pct": round(cop_fill, 2),
                "oracle_interp_fill_pct": round(ora_fill, 2),
                "copilot_vs_ma13_pp": round(cop_fill - ma_fill, 2),
                "oracle_vs_ma13_pp": round(ora_fill - ma_fill, 2),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/online_retail_II.xlsx"))
    parser.add_argument("--start-week", type=int, default=56)
    parser.add_argument("--end-week", type=int, default=100)
    parser.add_argument("--warmup-weeks", type=int, default=6, help="Skip first N open weeks so initial stock washes out")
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

    # --- 1. WARM-UP-FREE ALL-SKUs FRONTIER (WEEKS 7..45) ---
    all_specs = [
        ("naive_rop", [4.0, 6.0, 8.0, 10.0]),
        ("ma13_flat_buffer", [0.0, 1.0, 2.0, 3.0, 4.0]),
        ("copilot_v2_frozen", [0.70, 0.80, 0.90, 0.95]),
        ("oracle_perfect_fcst", [0.00, 0.80, 0.95]),
    ]
    all_rows = [
        run_policy_replay(
            weekly,
            closed,
            sup_42,
            stk_42,
            start_week_idx=args.start_week,
            end_week_idx=args.end_week,
            warmup_open_weeks=args.warmup_weeks,
            policy_mode=pol,
            knob_value=k,
            cal_df=cal_df,
            lgb_cache=lgb_cache,
            smooth_matrix=smooth_matrix,
            subset_label="all_skus_w7_45",
            seed=42,
        ).to_dict()
        for pol, knobs in all_specs
        for k in knobs
    ]
    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(args.out_dir / "week3_warmup_free_all.csv", index=False)
    print(f"\n=== 1. ALL-SKUs FRONTIER (SCORED OPEN WEEKS {args.warmup_weeks + 1}..45, SEED 42) ===")
    print(df_all[["policy", "knob", "weeks", "avg_stock_value_gbp", "fill_rate_pct", "stockout_smooth_pct", "stockout_interm_pct", "total_po_lines"]].to_string(index=False))

    pp_all = compute_oracle_pp_gaps(df_all)
    print("\n=== 1B. ALL-SKUs PERCENTAGE-POINT GAPS (WEEKS 7..45) ===")
    print(pp_all.to_string(index=False))

    # --- 2. WARM-UP-FREE TIER A FRONTIER (WEEKS 7..45) ---
    tiers_start = origin_tiers(weekly, t=args.start_week, trailing_weeks=52).reindex(weekly.columns).fillna("C")
    tier_a_skus = sorted(tiers_start.index[tiers_start == "A"].tolist())
    ta_specs = [
        ("ma13_flat_buffer", [0.0, 1.0, 2.0, 3.0, 4.0]),
        ("copilot_v2_frozen", [0.70, 0.80, 0.90, 0.95]),
        ("oracle_perfect_fcst", [0.00, 0.80, 0.95]),
    ]
    ta_rows = [
        run_policy_replay(
            weekly,
            closed,
            sup_42,
            stk_42,
            start_week_idx=args.start_week,
            end_week_idx=args.end_week,
            warmup_open_weeks=args.warmup_weeks,
            policy_mode=pol,
            knob_value=k,
            cal_df=cal_df,
            lgb_cache=lgb_cache,
            smooth_matrix=smooth_matrix,
            eval_skus=tier_a_skus,
            subset_label=f"tier_a_w7_45",
            seed=42,
        ).to_dict()
        for pol, knobs in ta_specs
        for k in knobs
    ]
    df_ta = pd.DataFrame(ta_rows)
    df_ta.to_csv(args.out_dir / "week3_warmup_free_tier_a.csv", index=False)
    print(f"\n=== 2. TIER A FRONTIER (n={len(tier_a_skus)}, SCORED OPEN WEEKS {args.warmup_weeks + 1}..45, SEED 42) ===")
    print(df_ta[["policy", "knob", "weeks", "avg_stock_value_gbp", "fill_rate_pct", "stockout_smooth_pct", "stockout_interm_pct", "total_po_lines"]].to_string(index=False))

    pp_ta = compute_oracle_pp_gaps(df_ta)
    print("\n=== 2B. TIER A PERCENTAGE-POINT GAPS (WEEKS 7..45) ===")
    print(pp_ta.to_string(index=False))

    # --- 3. INTERMITTENT-SKU RULE COMPARISON (STANDARD vs NO-REORDER FLAG vs MIN/MAX LUMPY) ---
    interm_rows = []
    for pol, k in [("ma13_flat_buffer", 2.0), ("copilot_v2_frozen", 0.90)]:
        for imode in ["standard", "no_reorder_flag", "min_max_lumpy"]:
            m = run_policy_replay(
                weekly,
                closed,
                sup_42,
                stk_42,
                start_week_idx=args.start_week,
                end_week_idx=args.end_week,
                warmup_open_weeks=args.warmup_weeks,
                policy_mode=pol,
                knob_value=k,
                intermittent_mode=imode,
                cal_df=cal_df,
                lgb_cache=lgb_cache,
                smooth_matrix=smooth_matrix,
                subset_label="intermittent_rule_test",
                seed=42,
            )
            interm_rows.append(m.to_dict())

    df_interm = pd.DataFrame(interm_rows)
    df_interm.to_csv(args.out_dir / "week3_intermittent_rules.csv", index=False)
    print("\n=== 3. INTERMITTENT-SKU RULE COMPARISON (SCORED OPEN WEEKS 7..45, SEED 42) ===")
    print(
        df_interm[
            [
                "policy",
                "knob",
                "interm_rule",
                "avg_stock_value_gbp",
                "avg_stock_interm_gbp",
                "fill_rate_pct",
                "stockout_smooth_pct",
                "stockout_interm_pct",
                "total_po_lines",
                "po_lines_interm",
                "dead_stock_flags",
            ]
        ].to_string(index=False)
    )
    print(f"\nDone in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
