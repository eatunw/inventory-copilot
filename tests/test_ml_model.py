import numpy as np
import pandas as pd

from invcopilot.ml_model import build_features_at_week, build_training_set, fit_predict


def _synthetic_panel(n_weeks: int = 90, n_skus: int = 40, seed: int = 42) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-06", periods=n_weeks, freq="7D")
    values = rng.poisson(lam=12.0, size=(n_weeks, n_skus)).astype(float)
    for j in range(n_skus // 2, n_skus):
        values[: 15 + (j % 20), j] = 0.0
    is_closed = np.zeros(n_weeks, dtype=bool)
    is_closed[51] = True
    values[51, :] = 0.0
    return values, is_closed, idx


def test_training_builder_drops_closed_target_windows_and_respects_origin():
    values, is_closed, idx = _synthetic_panel(n_weeks=70, n_skus=5)
    origin = 56
    X, y = build_training_set(values, is_closed, origin=origin, horizon=4, min_train_history=26, week_index=idx)
    assert len(X) > 0
    assert len(X) <= 23 * 5


def test_multi_horizon_ramp_no_target_crosses_origin():
    """Verify for every horizon h in 1..7 that no training label reads values[origin:] (t' + h <= origin)."""
    n_weeks, n_skus = 85, 6
    origin = 60
    values = np.repeat(np.arange(n_weeks, dtype=float)[:, None], n_skus, axis=1)
    # Poison values at and after origin with huge numbers; any crossing target will blow up
    values[origin:, :] = 999_999.0
    is_closed = np.zeros(n_weeks, dtype=bool)
    idx = pd.date_range("2020-01-06", periods=n_weeks, freq="7D")

    horizons = list(range(1, 8))
    X, y = build_training_set(values, is_closed, origin=origin, horizons=horizons, min_train_history=26, week_index=idx)

    for h in horizons:
        y_h = y[X["horizon"].to_numpy() == float(h)]
        expected_max = sum(range(origin - h, origin))
        assert y_h.max() == expected_max


def test_multi_horizon_future_perturbation_identical():
    """Perturbing values[t:] and is_closed[t:] must leave 1..7w features and predictions bit-identical."""
    values, is_closed, idx = _synthetic_panel(n_weeks=90, n_skus=40, seed=7)
    t = 72
    horizons = [1, 2, 3, 4, 5, 6, 7]

    preds_orig = fit_predict(
        values, is_closed, origin=t, train_horizons=horizons, predict_horizons=horizons, n_jobs=1, week_index=idx
    )

    rng = np.random.default_rng(999)
    values_pert = values.copy()
    future_block = values_pert[t:] * 1000.0 + 77.0
    rng.shuffle(future_block)
    values_pert[t:] = future_block

    is_closed_pert = is_closed.copy()
    is_closed_pert[t:] = ~is_closed_pert[t:]

    preds_pert = fit_predict(
        values_pert, is_closed_pert, origin=t, train_horizons=horizons, predict_horizons=horizons, n_jobs=1, week_index=idx
    )

    for h in horizons:
        np.testing.assert_array_equal(preds_orig[h], preds_pert[h])
