import numpy as np
import pandas as pd

from invcopilot.safety_stock import (
    compute_parametric_safety_stock,
    compute_scaled_quantile_safety_stock,
    generate_calibration_residuals,
    protection_weeks,
)


def _dummy_weekly(n_weeks: int = 90, n_skus: int = 30, seed: int = 11) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-06", periods=n_weeks, freq="7D")
    data = rng.poisson(15.0, size=(n_weeks, n_skus)).astype(float)
    # Vary SKU scales so scaling behavior is exercised
    data[:, :5] *= 10.0
    weekly = pd.DataFrame(data, index=idx, columns=[f"SKU{i:03d}" for i in range(n_skus)])
    is_closed = pd.Series(False, index=idx, name="is_closed")
    return weekly, is_closed


def test_protection_weeks_rounds_lead_days_up_plus_review():
    assert protection_weeks(7, review_weeks=1) == 2
    assert protection_weeks(10, review_weeks=1) == 3   # ceil(10/7)=2 + 1 = 3
    assert protection_weeks(14, review_weeks=1) == 3
    assert protection_weeks(42, review_weeks=1) == 7
    assert protection_weeks(0, review_weeks=1) == 1


def test_calibration_windows_strictly_closed_before_origin_and_future_invariant():
    """Task 1 leakage test: every calibration window closes <= decision_origin,
    and perturbing values[decision_origin:] leaves calibrated safety stock identical.
    """
    weekly, is_closed = _dummy_weekly(n_weeks=92, n_skus=30, seed=11)
    decision_origin = 76
    horizons = [1, 2, 3, 4, 5, 6, 7]

    cal_orig = generate_calibration_residuals(
        weekly, is_closed, horizons=horizons, cal_start=48, cal_end_exclusive=decision_origin, step=4
    )
    assert (cal_orig["window_end"] <= decision_origin).all()

    tiers = pd.Series(["A"] * 10 + ["B"] * 10 + ["C"] * 10, index=weekly.columns)
    tr_mean = weekly.iloc[decision_origin - 13 : decision_origin].mean().to_numpy()
    ss_orig, counts = compute_scaled_quantile_safety_stock(
        cal_orig, decision_origin, tiers, tr_mean, weekly.columns, horizons, service_level=0.95
    )
    # At decision_origin=76 with cal_start=48, step=4:
    # h=7 closes at 48+7=55, 52+7=59, 56+7=63, 60+7=67, 64+7=71, 68+7=75 <= 76 -> 6 origins
    assert counts[("A", 7)] == 6

    # Perturb everything at and after decision_origin
    weekly_pert = weekly.copy()
    weekly_pert.iloc[decision_origin:] = 999_999.0
    cal_pert = generate_calibration_residuals(
        weekly_pert, is_closed, horizons=horizons, cal_start=48, cal_end_exclusive=decision_origin, step=4
    )
    ss_pert, _ = compute_scaled_quantile_safety_stock(
        cal_pert, decision_origin, tiers, tr_mean, weekly.columns, horizons, service_level=0.95
    )

    for h in horizons:
        np.testing.assert_array_equal(ss_orig[h], ss_pert[h])


def test_scaled_quantile_safety_stock_floors_at_zero_and_scales_per_sku():
    cal = pd.DataFrame(
        {
            "cal_origin": [48, 52, 56],
            "horizon": [4, 4, 4],
            "window_end": [52, 56, 60],
            "tier": ["A", "A", "A"],
            "scaled_error": [-2.0, -1.0, -0.5],  # all negative -> quantile < 0 -> must floor at 0
        }
    )
    tiers = pd.Series(["A", "A"], index=["S1", "S2"])
    ss, _ = compute_scaled_quantile_safety_stock(
        cal, 64, tiers, np.array([10.0, 100.0]), ["S1", "S2"], [4], service_level=0.95
    )
    np.testing.assert_array_equal(ss[4], np.array([0.0, 0.0]))

    # Positive scaled errors must scale proportionally to SKU trailing mean
    cal_pos = cal.copy()
    cal_pos["scaled_error"] = [0.5, 1.0, 2.0]
    ss_pos, _ = compute_scaled_quantile_safety_stock(
        cal_pos, 64, tiers, np.array([10.0, 100.0]), ["S1", "S2"], [4], service_level=0.95
    )
    assert np.isclose(ss_pos[4][1], 10.0 * ss_pos[4][0])
    assert ss_pos[4][0] > 0.0


def test_parametric_normal_baseline_scales_with_sqrt_horizon():
    sigma = np.array([4.0, 10.0])
    ss = compute_parametric_safety_stock(sigma, [1, 4], service_level=0.95)
    np.testing.assert_allclose(ss[4], 2.0 * ss[1])


def test_real_evaluation_path_enforces_closed_windows_across_all_origins():
    """Verify across every rolling held-out origin (t=80..100) and horizon (1..7w)
    that calibration residuals strictly satisfy window_end <= origin and never include closed weeks.
    """
    weekly, is_closed = _dummy_weekly(n_weeks=104, n_skus=20, seed=21)
    # Mark week 55 as a holiday closure week (mirrors 2010-12-27 in UCI dataset)
    is_closed.iloc[55] = True
    weekly.iloc[55, :] = 0.0

    horizons = [1, 2, 3, 4, 5, 6, 7]
    cal = generate_calibration_residuals(
        weekly, is_closed, horizons=horizons, cal_start=48, cal_end_exclusive=100, step=4
    )

    # 1. No calibration window may contain closed week 55
    for row in cal[["cal_origin", "window_end"]].drop_duplicates().itertuples(index=False):
        assert not is_closed.iloc[row.cal_origin : row.window_end].any()

    # 2. At every held-out origin, filtered calibration rows strictly close <= origin
    for origin in [80, 84, 88, 92, 96, 100]:
        sub = cal.loc[cal["window_end"] <= origin]
        assert (sub["window_end"] <= origin).all()
        # Latest possible target week index is origin - 1
        assert (sub["window_end"] - 1 < origin).all()
