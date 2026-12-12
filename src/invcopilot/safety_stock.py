"""Leak-free empirical scaled-quantile safety stock and parametric baseline."""
from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np
import pandas as pd

from invcopilot.features import origin_tiers
from invcopilot.ml_model import fit_predict


def protection_weeks(lead_time_days: int, review_weeks: int = 1) -> int:
    """Convert supplier lead time in days to whole protection weeks (round up + review period)."""
    if lead_time_days < 0 or review_weeks < 0:
        raise ValueError("lead_time_days and review_weeks must be non-negative")
    return int(math.ceil(lead_time_days / 7.0)) + int(review_weeks)


def trailing_open_stats(
    values: np.ndarray,
    is_closed: np.ndarray,
    t: int,
    window: int = 13,
) -> tuple[np.ndarray, np.ndarray]:
    """Return trailing (mean, std) per SKU using up to `window` open weeks strictly before `t`."""
    hist = np.asarray(values[:t], dtype=float)
    closed_hist = np.asarray(is_closed[:t], dtype=bool)
    open_hist = hist[~closed_hist]
    if len(open_hist) == 0:
        n_skus = values.shape[1]
        return np.zeros(n_skus, dtype=float), np.zeros(n_skus, dtype=float)
    sl = open_hist[-window:]
    mean = sl.mean(axis=0)
    std = sl.std(axis=0, ddof=1) if len(sl) > 1 else np.zeros(values.shape[1], dtype=float)
    return mean, std


def generate_calibration_residuals(
    weekly: pd.DataFrame,
    is_closed: pd.Series,
    *,
    horizons: Sequence[int] = (1, 2, 3, 4, 5, 6, 7),
    cal_start: int = 48,
    cal_end_exclusive: int = 96,
    step: int = 4,
    trailing_window: int = 13,
    min_scale: float = 0.5,
) -> pd.DataFrame:
    """Compute out-of-sample scaled residuals across rolling calibration origins.

    For each calibration origin `t_cal`, models are fit strictly on `values[:t_cal]`,
    and only horizons `h` whose target window `[t_cal, t_cal + h)` finishes inside the panel
    and contains no closed weeks are recorded. Each record carries `window_end = t_cal + h`
    so downstream consumers can enforce `window_end <= decision_origin`.
    """
    values = weekly.to_numpy(dtype=float)
    closed_arr = is_closed.to_numpy(dtype=bool)
    n_weeks, n_skus = values.shape
    skus = weekly.columns.to_numpy()
    h_list = list(horizons)

    records: list[pd.DataFrame] = []

    for t_cal in range(cal_start, min(cal_end_exclusive, n_weeks), step):
        max_end = min(cal_end_exclusive, n_weeks)
        valid_h = [
            h for h in h_list
            if (t_cal + h) <= max_end and not closed_arr[t_cal : t_cal + h].any()
        ]
        if not valid_h:
            continue

        # Tier A uses shipped lgb_tweedie; Tier B uses ma4; Tier C uses ma4 (min/max policy)
        lgb_preds = fit_predict(
            values,
            closed_arr,
            origin=t_cal,
            train_horizons=valid_h,
            predict_horizons=valid_h,
            objective="tweedie",
            week_index=weekly.index,
        )
        ma4_rate, _ = trailing_open_stats(values, closed_arr, t=t_cal, window=4)

        tiers_at_cal = origin_tiers(weekly, t=t_cal, trailing_weeks=52).reindex(skus).to_numpy()
        tr_mean, _ = trailing_open_stats(values, closed_arr, t=t_cal, window=trailing_window)
        launched = (values[:t_cal] > 0).any(axis=0)
        scale = np.maximum(tr_mean, min_scale)

        for h in valid_h:
            actual_h = values[t_cal : t_cal + h].sum(axis=0)
            fcst_h = np.where(tiers_at_cal == "A", lgb_preds[h], ma4_rate * float(h))
            raw_err = actual_h - fcst_h
            scaled_err = raw_err / scale

            mask = launched & (tr_mean > 0)
            if not mask.any():
                continue

            records.append(
                pd.DataFrame(
                    {
                        "cal_origin": t_cal,
                        "cal_week": weekly.index[t_cal],
                        "horizon": h,
                        "window_end": t_cal + h,
                        "sku": skus[mask],
                        "tier": tiers_at_cal[mask],
                        "actual": actual_h[mask],
                        "forecast": fcst_h[mask],
                        "raw_error": raw_err[mask],
                        "scale": scale[mask],
                        "scaled_error": scaled_err[mask],
                    }
                )
            )

    if not records:
        return pd.DataFrame(
            columns=[
                "cal_origin", "cal_week", "horizon", "window_end", "sku",
                "tier", "actual", "forecast", "raw_error", "scale", "scaled_error",
            ]
        )
    return pd.concat(records, ignore_index=True)


def compute_scaled_quantile_safety_stock(
    cal_residuals: pd.DataFrame,
    decision_origin: int,
    tiers_at_origin: pd.Series,
    trailing_mean_at_origin: np.ndarray,
    skus: Sequence[str],
    horizons: Sequence[int],
    *,
    service_level: float = 0.95,
    min_scale: float = 0.5,
) -> tuple[dict[int, np.ndarray], dict[tuple[str, int], int]]:
    """Compute leak-free scaled-quantile safety stock at `decision_origin`, floored at 0.

    Strictly filters `cal_residuals` to `window_end <= decision_origin` so no target
    overlapping or crossing `decision_origin` is ever used.
    """
    closed_cal = cal_residuals.loc[cal_residuals["window_end"] <= decision_origin]
    tier_arr = tiers_at_origin.reindex(skus).to_numpy()
    sku_scale = np.maximum(np.asarray(trailing_mean_at_origin, dtype=float), min_scale)

    ss_by_h: dict[int, np.ndarray] = {}
    cal_counts: dict[tuple[str, int], int] = {}

    for h in horizons:
        sub_h = closed_cal.loc[closed_cal["horizon"] == h]
        ss_h = np.zeros(len(skus), dtype=float)
        for tier in ("A", "B", "C"):
            tier_mask = tier_arr == tier
            if not tier_mask.any():
                continue
            errs = sub_h.loc[sub_h["tier"] == tier, "scaled_error"].to_numpy(dtype=float)
            cal_counts[(tier, h)] = int(sub_h.loc[sub_h["tier"] == tier, "cal_origin"].nunique())
            if len(errs) == 0:
                q_scaled = 0.0
            else:
                q_scaled = float(np.quantile(errs, service_level))
            ss_h[tier_mask] = np.maximum(0.0, q_scaled * sku_scale[tier_mask])
        ss_by_h[h] = ss_h

    return ss_by_h, cal_counts


def compute_parametric_safety_stock(
    trailing_std_at_origin: np.ndarray,
    horizons: Sequence[int],
    *,
    service_level: float = 0.95,
) -> dict[int, np.ndarray]:
    """Parametric normal baseline: z * sigma_weekly * sqrt(protection_weeks), floored at 0."""
    z = float(NormalDist().inv_cdf(service_level))
    sigma = np.maximum(np.asarray(trailing_std_at_origin, dtype=float), 0.0)
    return {h: np.maximum(0.0, z * sigma * math.sqrt(float(h))) for h in horizons}
