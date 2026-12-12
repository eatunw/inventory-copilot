"""Baseline forecasters.

Every forecaster has the same signature, `fn(history, horizon) -> np.ndarray`, where
`history` is a 1-D array of weekly units (oldest first; closed weeks may be NaN).
"""
from __future__ import annotations

from functools import partial
from typing import Callable

import numpy as np

Forecaster = Callable[[np.ndarray, int], np.ndarray]


def moving_average(history: np.ndarray, horizon: int, window: int = 4) -> np.ndarray:
    """Flat forecast equal to the mean of the last `window` open (non-NaN) weeks."""
    h = np.asarray(history, dtype=float)
    valid = h[~np.isnan(h)]
    recent = valid[-window:]
    return np.full(horizon, recent.mean() if len(recent) else 0.0)


def seasonal_naive(history: np.ndarray, horizon: int, season: int = 52) -> np.ndarray:
    """Repeat the same weeks from a year ago, imputing closed (NaN) weeks from recent open weeks."""
    h = np.asarray(history, dtype=float)
    if horizon > season:
        raise ValueError("horizon must not exceed the season length")
    if len(h) < season:
        return moving_average(h, horizon, window=4)
    start = len(h) - season
    raw_slice = h[start : start + horizon].copy()
    if np.isnan(raw_slice).any():
        fallback = moving_average(h, 1, window=4)[0]
        raw_slice = np.where(np.isnan(raw_slice), fallback, raw_slice)
    return np.clip(raw_slice, 0.0, None)


BASELINES: dict[str, Forecaster] = {
    "ma4": partial(moving_average, window=4),
    "ma13": partial(moving_average, window=13),
    "seasonal_naive": partial(seasonal_naive, season=52),
}
