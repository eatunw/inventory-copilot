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


def assign_cv_buckets(
    tr_mean: np.ndarray,
    tr_std: np.ndarray,
    q33: float,
    q67: float,
) -> np.ndarray:
    cv = np.divide(tr_std, tr_mean, out=np.full_like(tr_mean, np.inf), where=tr_mean > 0)
    return np.where(cv <= q33, "low_cv", np.where(cv <= q67, "mid_cv", "high_cv"))


def compute_bucketed_quantile_ss(
    cal_df: pd.DataFrame,
    decision_origin: int,
    tiers_at_origin: pd.Series,
    buckets_at_origin: np.ndarray,
    trailing_mean_at_origin: np.ndarray,
    skus: pd.Index,
    horizons: list[int],
    service_level: float = 0.95,
    min_scale: float = 0.5,
) -> dict[int, np.ndarray]:
    closed_cal = cal_df.loc[cal_df["window_end"] <= decision_origin]
    tier_arr = tiers_at_origin.reindex(skus).to_numpy()
    sku_scale = np.maximum(trailing_mean_at_origin, min_scale)
    ss_by_h: dict[int, np.ndarray] = {}

    for h in horizons:
        sub_h = closed_cal.loc[closed_cal["horizon"] == h]
        ss_h = np.zeros(len(skus), dtype=float)
        for tier in ("A", "B", "C"):
            sub_ht = sub_h.loc[sub_h["tier"] == tier]
            tier_q = float(np.quantile(sub_ht["scaled_error"], service_level)) if len(sub_ht) else 0.0
            for bkt in ("low_cv", "mid_cv", "high_cv"):
                mask = (tier_arr == tier) & (buckets_at_origin == bkt)
                if not mask.any():
                    continue
                errs = sub_ht.loc[sub_ht["cv_bucket"] == bkt, "scaled_error"].to_numpy(dtype=float)
                q_val = float(np.quantile(errs, service_level)) if len(errs) >= 30 else tier_q
                ss_h[mask] = np.maximum(0.0, q_val * sku_scale[mask])
        ss_by_h[h] = ss_h
    return ss_by_h


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/raw/online_retail_II.xlsx"))
    parser.add_argument("--service-level", type=float, default=0.95)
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

    # 1. Choose CV bucket cutoffs STRICTLY on Tuning Origins 1-6 (t = 56, 60, 64, 68, 72, 76)
    tuning_origins = [56, 60, 64, 68, 72, 76]
    tuning_cvs: list[np.ndarray] = []
    for t in tuning_origins:
        tiers_t = origin_tiers(weekly, t=t, trailing_weeks=52).reindex(skus).to_numpy()
        m_t, s_t = trailing_open_stats(values, closed_arr, t=t, window=13)
        mask_a = (tiers_t == "A") & (m_t > 0)
        tuning_cvs.append(s_t[mask_a] / m_t[mask_a])
    all_tuning_cv = np.concatenate(tuning_cvs)
    q33, q67 = float(np.quantile(all_tuning_cv, 1 / 3)), float(np.quantile(all_tuning_cv, 2 / 3))
    print(f"CV bucket thresholds chosen strictly on Origins 1-6 (Tier A): low <= {q33:.3f} < mid <= {q67:.3f} < high")

    # Generate calibration residuals (cal_start=48..96) and attach origin-time CV bucket
    cal_df = generate_calibration_residuals(
        weekly, closed, horizons=horizons, cal_start=48, cal_end_exclusive=100, step=4
    )
    bkt_lookup: dict[tuple[int, str], str] = {}
    for t_cal in cal_df["cal_origin"].unique():
        m_c, s_c = trailing_open_stats(values, closed_arr, t=int(t_cal), window=13)
        bkts_c = assign_cv_buckets(m_c, s_c, q33, q67)
        for sku_name, b_val in zip(skus, bkts_c):
            bkt_lookup[(int(t_cal), str(sku_name))] = str(b_val)
    cal_df["cv_bucket"] = [
        bkt_lookup[(int(o), str(s))] for o, s in zip(cal_df["cal_origin"], cal_df["sku"])
    ]

    # Evaluate on Origins 7-12 (t = 80..100)
    eval_origins = [80, 84, 88, 92, 96, 100]
    rows: list[dict] = []

    for origin in eval_origins:
        valid_h = [
            h for h in horizons
            if (origin + h) <= n_weeks and not closed_arr[origin : origin + h].any()
        ]
        tiers = origin_tiers(weekly, t=origin, trailing_weeks=52).reindex(skus)
        tier_arr = tiers.to_numpy()
        tr_mean, tr_std = trailing_open_stats(values, closed_arr, t=origin, window=13)
        bkts = assign_cv_buckets(tr_mean, tr_std, q33, q67)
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

        ss_emp, _ = compute_scaled_quantile_safety_stock(
            cal_df, origin, tiers, tr_mean, skus, valid_h, service_level=args.service_level
        )
        ss_bkt = compute_bucketed_quantile_ss(
            cal_df, origin, tiers, bkts, tr_mean, skus, valid_h, service_level=args.service_level
        )
        ss_par = compute_parametric_safety_stock(tr_std, valid_h, service_level=args.service_level)

        for h in valid_h:
            actual_h = values[origin : origin + h].sum(axis=0)
            fcst_h = lgb_preds[h]
            mask = launched & (tr_mean > 0) & (tier_arr == "A")
            act = actual_h[mask]
            fc = fcst_h[mask]
            emp = ss_emp[h][mask]
            b_emp = ss_bkt[h][mask]
            par = ss_par[h][mask]
            scale = np.maximum(tr_mean[mask], 0.5)
            bkt_m = bkts[mask]

            # Match parametric normal average SS weeks to empirical v1 average SS weeks
            emp_mean_w = float((emp / scale).mean())
            par_mean_w = float((par / scale).mean())
            par_matched = par * (emp_mean_w / par_mean_w) if par_mean_w > 0 else par

            for b_name in ("low_cv", "mid_cv", "high_cv"):
                bm = bkt_m == b_name
                if not bm.any():
                    continue
                rows.append(
                    {
                        "origin": origin,
                        "horizon": h,
                        "cv_bucket": b_name,
                        "n_skus": int(bm.sum()),
                        "cov_emp_v1": float((act[bm] <= (fc[bm] + emp[bm])).mean()),
                        "cov_emp_bkt": float((act[bm] <= (fc[bm] + b_emp[bm])).mean()),
                        "cov_par_95": float((act[bm] <= (fc[bm] + par[bm])).mean()),
                        "cov_par_matched": float((act[bm] <= (fc[bm] + par_matched[bm])).mean()),
                        "ss_w_emp_v1": float((emp[bm] / scale[bm]).mean()),
                        "ss_w_emp_bkt": float((b_emp[bm] / scale[bm]).mean()),
                        "ss_w_par_95": float((par[bm] / scale[bm]).mean()),
                        "ss_w_par_matched": float((par_matched[bm] / scale[bm]).mean()),
                    }
                )

    df = pd.DataFrame(rows)

    # Weighted aggregation by n_skus
    def _wagg(g: pd.DataFrame) -> pd.Series:
        w = g["n_skus"].to_numpy(dtype=float)
        return pd.Series(
            {
                "sku_windows": int(w.sum()),
                "cov_emp_v1": np.average(g["cov_emp_v1"], weights=w),
                "cov_par_matched": np.average(g["cov_par_matched"], weights=w),
                "ss_w_matched": np.average(g["ss_w_emp_v1"], weights=w),
                "cov_emp_bkt": np.average(g["cov_emp_bkt"], weights=w),
                "ss_w_emp_bkt": np.average(g["ss_w_emp_bkt"], weights=w),
            }
        )

    by_h = df.groupby("horizon").apply(_wagg, include_groups=False).reset_index()
    by_h["passes_bkt_93_97"] = by_h["cov_emp_bkt"].between(0.93, 0.97)
    print("\n=== TIER A BY HORIZON: EQUAL-STOCK COMPARISON & CV-BUCKETED DIAGNOSTIC (NON-HELD-OUT) ===")
    print(by_h.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    by_bkt = df.groupby("cv_bucket").apply(_wagg, include_groups=False).reset_index()
    print("\n=== TIER A BY VOLATILITY BUCKET (POOLED 1W-7W, NON-HELD-OUT DIAGNOSTIC) ===")
    print(by_bkt.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    pooled = _wagg(df)
    print("\n=== TIER A POOLED OVERALL ===")
    for k, v in pooled.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
