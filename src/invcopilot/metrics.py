"""Forecast accuracy metrics."""
from __future__ import annotations

import numpy as np


def wape(actual, forecast) -> float:
    """Weighted absolute percentage error: sum|actual - forecast| / sum(actual).

    Preferred over MAPE for retail demand because it stays defined when some weeks are
    zero, and it weights high-volume SKUs more. Returns NaN if total actual is zero.
    """
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    denom = actual.sum()
    if denom == 0:
        return float("nan")
    return float(np.abs(actual - forecast).sum() / denom)


def bias(actual, forecast) -> float:
    """Signed error as a share of actual demand. Positive = over-forecasting (overstock risk),
    negative = under-forecasting (stockout risk)."""
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    denom = actual.sum()
    if denom == 0:
        return float("nan")
    return float((forecast - actual).sum() / denom)
