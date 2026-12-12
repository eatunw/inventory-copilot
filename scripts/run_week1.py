"""Week 1 pipeline: load -> validate and clean -> weekly demand -> baseline backtest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from invcopilot.backtest import rolling_backtest, summarize
from invcopilot.features import detect_closed_weeks, sku_summary, weekly_demand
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

    weekly = weekly_demand(clean)
    closed = detect_closed_weeks(weekly)
    closed_dates = [str(d.date()) for d in weekly.index[closed]]
    report["closed_weeks"] = closed_dates
    report["units_final_weekly"] = int(weekly.sum().sum())

    print("\nValidation report")
    print(json.dumps(report, indent=2))

    summary = sku_summary(weekly, is_closed=closed)
    print(f"\nWeekly demand matrix: {weekly.shape[0]} weeks x {weekly.shape[1]} SKUs (closed weeks: {closed_dates})")
    print(summary["tier"].value_counts().rename("skus_per_tier").to_string())

    results = rolling_backtest(
        weekly,
        BASELINES,
        horizon=args.horizon,
        n_origins=args.n_origins,
        origin_step=args.origin_step,
        min_history=args.min_history,
        is_closed=closed,
    )
    tables = summarize(results, tiers=summary["tier"])

    args.out.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(args.out / "weekly_demand.csv")
    summary.to_csv(args.out / "sku_summary.csv")
    results.to_csv(args.out / "backtest_rows.csv", index=False)
    for name, table in tables.items():
        table.to_csv(args.out / f"wape_{name}.csv")

    fmt = {
        "wape": "{:.3f}".format,
        "bias": "{:+.3f}".format,
        "wape_4w": "{:.3f}".format,
        "bias_4w": "{:+.3f}".format,
    }
    print("\nOverall backtest (per-week vs 4-week total)")
    print(tables["overall"].to_string(formatters=fmt))
    print("\nBy ABC tier (per-week vs 4-week total)")
    print(tables["by_tier"].to_string(formatters=fmt))
    print(f"\nWrote CSVs to {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
