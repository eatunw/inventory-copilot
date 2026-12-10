"""Rolling-origin backtest.

At each origin week we pretend today is that week, forecast the next `horizon` weeks from
history only, then compare with what actually happened. Repeating this across several
origins gives a far more honest accuracy number than a single train/test split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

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
) -> pd.DataFrame:
    """Return a long table: origin_week, sku, method, step, actual, forecast.

    A SKU is evaluated at an origin only if it started selling at least `min_history`
    weeks earlier and sold at least `min_history_units` units before the origin, so the
    comparison is not polluted by brand-new or dead products.
    """
    values = weekly.to_numpy(dtype=float)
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
            history = values[:t, j]
            if history.sum() < min_history_units:
                continue
            actual = values[t : t + horizon, j]
            for name, fn in methods.items():
                forecast = np.asarray(fn(history, horizon), dtype=float)
                for step in range(horizon):
                    rows.append((origin_week, skus[j], name, step + 1, actual[step], forecast[step]))

    return pd.DataFrame(
        rows, columns=["origin_week", "sku", "method", "step", "actual", "forecast"]
    )


def summarize(results: pd.DataFrame, tiers: pd.Series | None = None) -> dict[str, pd.DataFrame]:
    """Aggregate backtest rows into WAPE and bias tables.

    Returns a dict with 'overall', 'by_step' and (when `tiers` is given) 'by_tier'.
    Lower WAPE is better. Compare every model against the best baseline row.
    """

    def _agg(group: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "wape": wape(group["actual"], group["forecast"]),
                "bias": bias(group["actual"], group["forecast"]),
                "n_skus": group["sku"].nunique(),
            }
        )

    out: dict[str, pd.DataFrame] = {
        "overall": results.groupby("method")[["actual", "forecast", "sku"]].apply(_agg),
        "by_step": results.groupby(["method", "step"])[["actual", "forecast", "sku"]].apply(_agg),
    }
    if tiers is not None:
        tagged = results.assign(tier=results["sku"].map(tiers))
        out["by_tier"] = tagged.groupby(["tier", "method"])[
            ["actual", "forecast", "sku"]
        ].apply(_agg)
    return out
