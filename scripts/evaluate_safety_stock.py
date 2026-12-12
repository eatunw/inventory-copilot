from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from invcopilot.features import detect_closed_weeks, origin_tiers, weekly_demand
from invcopilot.ingest import load_raw
from invcopilot.ml_model import fit_predict
from invcopilot.safety_stock import (
    compute_parametric_safety_stock,
    compute_scaled_quantile_safety_stock,
    generate_calibration_residuals,
    trailing_open_stats,
)
from invcopilot.validate import clean_sales


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/raw/online_retail_II.xlsx"))
    parser.add_argument("--service-level", type=float, default=0.95)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()

    raw = load_raw(args.input)
    clean, _ = clean_sales(raw)
    weekly = weekly_demand(clean)
    closed = detect_closed_weeks(weekly)
    values = weekly.to_numpy(dtype=float)
    closed_arr = closed.to_numpy(dtype=bool)
    n_weeks = len(weekly)
    skus = weekly.columns
    horizons = [1, 2, 3, 4, 5, 6, 7]

    cal_df = generate_calibration_residuals(
        weekly,
        closed,
        horizons=horizons,
        cal_start=48,
        cal_end_exclusive=100,
        step=4,
    )

    held_out_origins = [80, 84, 88, 92, 96, 100]
    rows: list[dict] = []

    for origin in held_out_origins:
        valid_h = [
            h for h in horizons
            if (origin + h) <= n_weeks and not closed_arr[origin : origin + h].any()
        ]
        tiers = origin_tiers(weekly, t=origin, trailing_weeks=52).reindex(skus)
        tier_arr = tiers.to_numpy()
        tr_mean, tr_std = trailing_open_stats(values, closed_arr, t=origin, window=13)
        ma4_rate, _ = trailing_open_stats(values, closed_arr, t=origin, window=4)
        launched = (values[:origin] > 0).any(axis=0)

        lgb_preds = fit_predict(
            values,
            closed_arr,
            origin=origin,
            train_horizons=valid_h,
            predict_horizons=valid_h,
            objective="tweedie",
            week_index=weekly.index,
        )

        ss_emp, cal_counts = compute_scaled_quantile_safety_stock(
            cal_df,
            decision_origin=origin,
            tiers_at_origin=tiers,
            trailing_mean_at_origin=tr_mean,
            skus=skus,
            horizons=valid_h,
            service_level=args.service_level,
        )
        ss_param = compute_parametric_safety_stock(
            tr_std, valid_h, service_level=args.service_level
        )

        for h in valid_h:
            actual_h = values[origin : origin + h].sum(axis=0)
            fcst_h = np.where(tier_arr == "A", lgb_preds[h], ma4_rate * float(h))

            for tier in ("A", "B", "C"):
                mask = launched & (tr_mean > 0) & (tier_arr == tier)
                if not mask.any():
                    continue
                act = actual_h[mask]
                fc = fcst_h[mask]
                emp = ss_emp[h][mask]
                par = ss_param[h][mask]
                scale = np.maximum(tr_mean[mask], 0.5)

                rows.append(
                    {
                        "origin": origin,
                        "origin_week": str(weekly.index[origin].date()),
                        "horizon": h,
                        "tier": tier,
                        "n_skus": int(mask.sum()),
                        "n_cal_origins": cal_counts.get((tier, h), 0),
                        "cov_no_ss": float((act <= fc).mean()),
                        "cov_empirical": float((act <= (fc + emp)).mean()),
                        "cov_parametric": float((act <= (fc + par)).mean()),
                        "ss_weeks_empirical": float((emp / scale).mean()),
                        "ss_weeks_parametric": float((par / scale).mean()),
                    }
                )

    res = pd.DataFrame(rows)
    tier_a = res.loc[res["tier"] == "A"]

    by_h = (
        tier_a.groupby("horizon", as_index=False)
        .agg(
            n_heldout_origins=("origin", "nunique"),
            min_cal_origins=("n_cal_origins", "min"),
            max_cal_origins=("n_cal_origins", "max"),
            total_sku_windows=("n_skus", "sum"),
            cov_no_ss=("cov_no_ss", "mean"),
            cov_empirical=("cov_empirical", "mean"),
            cov_parametric=("cov_parametric", "mean"),
            ss_weeks_empirical=("ss_weeks_empirical", "mean"),
            ss_weeks_parametric=("ss_weeks_parametric", "mean"),
        )
    )
    by_h["passes_93_97"] = by_h["cov_empirical"].between(0.93, 0.97)

    print("=== TIER A HELD-OUT COVERAGE BY HORIZON (TARGET = 95.0%, PASS = 93.0%-97.0%) ===")
    print(by_h.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    piv_emp = tier_a.pivot(index="origin_week", columns="horizon", values="cov_empirical")
    piv_par = tier_a.pivot(index="origin_week", columns="horizon", values="cov_parametric")
    print("\n=== TIER A EMPIRICAL COVERAGE BY ORIGIN x HORIZON ===")
    print(piv_emp.round(3).to_string())
    print("\n=== TIER A PARAMETRIC NORMAL COVERAGE BY ORIGIN x HORIZON ===")
    print(piv_par.round(3).to_string())

    by_tier_pooled = (
        res.groupby("tier", as_index=False)
        .agg(
            total_sku_windows=("n_skus", "sum"),
            cov_no_ss=("cov_no_ss", "mean"),
            cov_empirical=("cov_empirical", "mean"),
            cov_parametric=("cov_parametric", "mean"),
            ss_weeks_empirical=("ss_weeks_empirical", "mean"),
            ss_weeks_parametric=("ss_weeks_parametric", "mean"),
        )
    )
    print("\n=== POOLED ACROSS HORIZONS BY TIER ===")
    print(by_tier_pooled.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    args.out.mkdir(parents=True, exist_ok=True)
    by_h.to_csv(args.out / "safety_stock_tier_a_by_horizon.csv", index=False)
    res.to_csv(args.out / "safety_stock_audit_detail.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
