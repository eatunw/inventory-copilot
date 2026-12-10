"""Baseline forecasters.

Every forecaster has the same signature, `fn(history, horizon) -> np.ndarray`, where
`history` is a 1-D array of weekly units (oldest first) and the result has `horizon`
non-negative values. Any new model (XGBoost and so on) plugs into the backtest by
following the same signature and being added to a methods dict.
"""
from __future__ import annotations

from functools import partial
from typing import Callable

import numpy as np

Forecaster = Callable[[np.ndarray, int], np.ndarray]


def moving_average(history: np.ndarray, horizon: int, window: int = 4) -> np.ndarray:
    """Flat forecast equal to the mean of the last `window` weeks."""
    recent = np.asarray(history, dtype=float)[-window:]
    return np.full(horizon, recent.mean() if len(recent) else 0.0)


def seasonal_naive(history: np.ndarray, horizon: int, season: int = 52) -> np.ndarray:
    """Repeat the same weeks from a year ago. Falls back to a 4 week average when there is
    less than a season of history. Requires horizon <= season."""
    h = np.asarray(history, dtype=float)
    if horizon > season:
        raise ValueError("horizon must not exceed the season length")
    if len(h) < season:
        return moving_average(h, horizon, window=4)
    start = len(h) - season
    return np.clip(h[start : start + horizon], 0.0, None)


BASELINES: dict[str, Forecaster] = {
    "ma4": partial(moving_average, window=4),
    "ma13": partial(moving_average, window=13),
    "seasonal_naive": partial(seasonal_naive, season=52),
}
