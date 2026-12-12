"""Rolling-origin backtest with closure-week handling and 1-week + 4-week-total WAPE."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import detect_closed_weeks
from .forecast import Forecaster
from .metrics import bias, wape


def rolling_backtest(
    weekly: pd.DataFrame,
    methods: dict[str, Forecaster],
    *,
    horizon: int = 4,
    n_origins: int = 8,
    origin_step: int = 2,
    min_history: int = 52,
    min_history_units: float = 50.0,
    is_closed: pd.Series | None = None,
) -> pd.DataFrame:
    """Return a long table: origin_week, sku, method, step, actual, forecast, is_closed."""
    if is_closed is None:
        is_closed = detect_closed_weeks(weekly)
    closed_arr = is_closed.reindex(weekly.index, fill_value=False).to_numpy(dtype=bool)

    values = weekly.to_numpy(dtype=float)
    values_for_history = values.copy()
    values_for_history[closed_arr, :] = np.nan

    n_weeks, n_skus = values.shape
    skus = list(weekly.columns)

    last_origin = n_weeks - horizon
    origins = sorted(last_origin - i * origin_step for i in range(n_origins))
    if origins[0] < min_history:
        raise ValueError(
            f"Not enough history: earliest origin is week {origins[0]} but min_history is "
            f"{min_history}. Reduce n_origins, origin_step or min_history."
        )

    has_sales = (values > 0).any(axis=0)
    first_idx = np.where(has_sales, (values > 0).argmax(axis=0), n_weeks)

    rows = []
    for t in origins:
        origin_week = weekly.index[t]
        for j in range(n_skus):
            if first_idx[j] > t - min_history:
                continue
            if values[:t, j].sum() < min_history_units:
                continue
            history = values_for_history[:t, j]
            actual = values[t : t + horizon, j]
            for name, fn in methods.items():
                forecast = np.asarray(fn(history, horizon), dtype=float)
                for step in range(horizon):
                    rows.append(
                        (
                            origin_week,
                            skus[j],
                            name,
                            step + 1,
                            actual[step],
                            forecast[step],
                            bool(closed_arr[t + step]),
                        )
                    )

    return pd.DataFrame(
        rows, columns=["origin_week", "sku", "method", "step", "actual", "forecast", "is_closed"]
    )


def summarize(results: pd.DataFrame, tiers: pd.Series | None = None) -> dict[str, pd.DataFrame]:
    """Aggregate backtest rows into per-week and 4-week-total WAPE and bias tables."""
    scored = results.loc[~results["is_closed"]] if "is_closed" in results.columns else results

    def _agg_1w(group: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "wape": wape(group["actual"], group["forecast"]),
                "bias": bias(group["actual"], group["forecast"]),
                "n_skus": group["sku"].nunique(),
            }
        )

    # Aggregate to multi-week (e.g. 4-week) lead-time totals per (origin_week, sku, method)
    totals_4w = (
        scored.groupby(["origin_week", "sku", "method"], as_index=False)[["actual", "forecast"]]
        .sum()
    )

    def _agg_4w(group: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "wape_4w": wape(group["actual"], group["forecast"]),
                "bias_4w": bias(group["actual"], group["forecast"]),
            }
        )

    overall_1w = scored.groupby("method")[["actual", "forecast", "sku"]].apply(_agg_1w)
    overall_4w = totals_4w.groupby("method")[["actual", "forecast"]].apply(_agg_4w)
    overall = overall_1w.join(overall_4w)[["wape", "bias", "wape_4w", "bias_4w", "n_skus"]]

    out: dict[str, pd.DataFrame] = {
        "overall": overall,
        "by_step": scored.groupby(["method", "step"])[["actual", "forecast", "sku"]].apply(_agg_1w),
    }

    if tiers is not None:
        tagged_1w = scored.assign(tier=scored["sku"].map(tiers))
        tagged_4w = totals_4w.assign(tier=totals_4w["sku"].map(tiers))
        tier_1w = tagged_1w.groupby(["tier", "method"])[["actual", "forecast", "sku"]].apply(_agg_1w)
        tier_4w = tagged_4w.groupby(["tier", "method"])[["actual", "forecast"]].apply(_agg_4w)
        out["by_tier"] = tier_1w.join(tier_4w)[["wape", "bias", "wape_4w", "bias_4w", "n_skus"]]

    return out
