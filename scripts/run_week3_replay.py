"""Run first-pass Jan-Nov 2011 policy replay simulation comparing Copilot vs naive baselines."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from invcopilot.features import detect_closed_weeks, weekly_demand
from invcopilot.ingest import load_raw
from invcopilot.replay import run_policy_replay
from invcopilot.safety_stock import generate_calibration_residuals
from invcopilot.synthetic import make_synthetic_stock_levels, make_synthetic_supplier_terms
from invcopilot.validate import clean_sales


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/online_retail_II.xlsx"))
    parser.add_argument("--start-week", type=int, default=56, help="56 = 2011-01-03 (first full week of Jan 2011)")
    parser.add_argument("--end-week", type=int, default=100, help="100 = 2011-11-07")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("reports/week3_policy_replay.csv"))
    args = parser.parse_args()

    raw = load_raw(args.input)
    clean, _ = clean_sales(raw)
    weekly = weekly_demand(clean)
    closed = detect_closed_weeks(weekly)

    supplier_terms = make_synthetic_supplier_terms(weekly, clean_sales_df=clean, seed=args.seed)
    init_stock = make_synthetic_stock_levels(weekly, snapshot_week_idx=args.start_week, seed=args.seed)

    cal_df = generate_calibration_residuals(
        weekly,
        closed,
        horizons=[1, 2, 3, 4, 5, 6, 7],
        cal_start=36,
        cal_end_exclusive=args.end_week + 1,
        step=4,
    )

    policies = [
        "naive_2w_rop",
        "ma13_flat_buffer",
        "copilot_v1_current",
        "copilot_v2_preview",
    ]
    rows = []
    for pol in policies:
        m = run_policy_replay(
            weekly,
            closed,
            supplier_terms,
            init_stock,
            start_week_idx=args.start_week,
            end_week_idx=args.end_week,
            policy_mode=pol,
            cal_df=cal_df,
            retrain_every=4,
        )
        rows.append(m.to_dict())

    res = pd.DataFrame(rows)
    start_dt = str(weekly.index[args.start_week].date())
    end_dt = str(weekly.index[args.end_week].date())
    print(f"=== POLICY REPLAY SIMULATION ({start_dt} to {end_dt}, SYNTHETIC LEAD TIMES/MOQS/START STOCK) ===")
    print(res.to_string(index=False))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    print(f"\nSaved replay results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
