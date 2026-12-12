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


def test_ramp_target_window_no_truncation():
    """Set values[w, :] = w; largest 4w target before origin must equal (origin-4)+...+(origin-1) = 4*origin - 10."""
    n_weeks, n_skus = 80, 6
    origin = 60
    values = np.repeat(np.arange(n_weeks, dtype=float)[:, None], n_skus, axis=1)
    is_closed = np.zeros(n_weeks, dtype=bool)
    idx = pd.date_range("2020-01-06", periods=n_weeks, freq="7D")

    _, y = build_training_set(values, is_closed, origin=origin, horizon=4, min_train_history=26, week_index=idx)
    expected_max = 4 * origin - 10  # 56 + 57 + 58 + 59 = 230
    assert y.max() == expected_max


def test_future_perturbation_leaves_features_and_fit_predict_identical():
    """Multiply/shuffle values[t:] and flip is_closed[t:]; features and forecasts at t must be bit-identical."""
    values, is_closed, idx = _synthetic_panel(n_weeks=90, n_skus=40, seed=7)
    t = 72
    horizon = 4

    feats_orig = build_features_at_week(values, is_closed, t=t, horizon=horizon, week_index=idx)
    preds_orig = fit_predict(values, is_closed, origin=t, horizon=horizon, n_jobs=1, week_index=idx)

    rng = np.random.default_rng(999)
    values_pert = values.copy()
    future_block = values_pert[t:] * 1000.0 + 77.0
    rng.shuffle(future_block)
    values_pert[t:] = future_block

    is_closed_pert = is_closed.copy()
    is_closed_pert[t:] = ~is_closed_pert[t:]

    feats_pert = build_features_at_week(values_pert, is_closed_pert, t=t, horizon=horizon, week_index=idx)
    preds_pert = fit_predict(values_pert, is_closed_pert, origin=t, horizon=horizon, n_jobs=1, week_index=idx)

    pd.testing.assert_frame_equal(feats_orig, feats_pert)
    np.testing.assert_array_equal(preds_orig, preds_pert)
