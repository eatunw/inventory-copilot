"""Week 1 pipeline: load -> validate and clean -> weekly demand -> baseline backtest.

Usage:
    python scripts/run_week1.py --input data/raw/online_retail_II.xlsx
    python scripts/run_week1.py --synthetic          # no real data needed
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from invcopilot.backtest import rolling_backtest, summarize
from invcopilot.features import sku_summary, weekly_demand
from invcopilot.forecast import BASELINES
from invcopilot.ingest import load_raw
from invcopilot.synthetic import make_synthetic_retail
from invcopilot.validate import DataValidationError, clean_sales


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="CSV or Excel transaction file")
    src.add_argument("--synthetic", action="store_true", help="use generated demo data")
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--n-origins", type=int, default=8)
    parser.add_argument("--origin-step", type=int, default=2)
    parser.add_argument("--min-history", type=int, default=52)
    args = parser.parse_args()

    raw = make_synthetic_retail() if args.synthetic else load_raw(args.input)
    print(f"Loaded {len(raw):,} raw rows" + (" (SYNTHETIC DATA)" if args.synthetic else ""))

    try:
        clean, report = clean_sales(raw)
    except DataValidationError as exc:
        print(f"VALIDATION FAILED: {exc}")
        return 1

    print("\nValidation report")
    print(json.dumps(report, indent=2))

    weekly = weekly_demand(clean)
    summary = sku_summary(weekly)
    print(f"\nWeekly demand matrix: {weekly.shape[0]} weeks x {weekly.shape[1]} SKUs")
    print(summary["tier"].value_counts().rename("skus_per_tier").to_string())

    results = rolling_backtest(
        weekly,
        BASELINES,
        horizon=args.horizon,
        n_origins=args.n_origins,
        origin_step=args.origin_step,
        min_history=args.min_history,
    )
    tables = summarize(results, tiers=summary["tier"])

    args.out.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(args.out / "weekly_demand.csv")
    summary.to_csv(args.out / "sku_summary.csv")
    results.to_csv(args.out / "backtest_rows.csv", index=False)
    for name, table in tables.items():
        table.to_csv(args.out / f"wape_{name}.csv")

    fmt = {"wape": "{:.3f}".format, "bias": "{:+.3f}".format}
    print("\nOverall backtest (lower WAPE is better; bias > 0 means over-forecast)")
    print(tables["overall"].to_string(formatters=fmt))
    print("\nBy ABC tier")
    print(tables["by_tier"].to_string(formatters=fmt))
    print(f"\nWrote CSVs to {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
