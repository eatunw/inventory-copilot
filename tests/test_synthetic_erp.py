import numpy as np
import pandas as pd

from invcopilot.synthetic import make_synthetic_stock_levels, make_synthetic_supplier_terms


def _dummy_weekly() -> pd.DataFrame:
    idx = pd.date_range("2020-01-06", periods=60, freq="7D")
    rng = np.random.default_rng(1)
    data = rng.poisson(10.0, size=(60, 25)).astype(float)
    return pd.DataFrame(data, index=idx, columns=[f"SKU{i:03d}" for i in range(25)])


def test_supplier_terms_deterministic_and_schema_valid():
    weekly = _dummy_weekly()
    t1 = make_synthetic_supplier_terms(weekly, seed=42)
    t2 = make_synthetic_supplier_terms(weekly, seed=42)
    pd.testing.assert_frame_equal(t1, t2)

    assert list(t1.columns) == ["stock_code", "supplier", "lead_time_days", "moq", "unit_cost", "is_synthetic"]
    assert t1["is_synthetic"].all()
    assert set(t1["lead_time_days"]).issubset({7, 14, 21, 28, 35, 42})
    assert (t1["moq"] >= 1).all()
    assert (t1["unit_cost"] > 0).all()


def test_stock_levels_uses_only_history_before_snapshot():
    weekly = _dummy_weekly()
    s1 = make_synthetic_stock_levels(weekly, snapshot_week_idx=52, seed=42)

    weekly_future_changed = weekly.copy()
    weekly_future_changed.iloc[52:] = 999_999.0
    s2 = make_synthetic_stock_levels(weekly_future_changed, snapshot_week_idx=52, seed=42)

    pd.testing.assert_frame_equal(s1, s2)
    assert list(s1.columns) == ["snapshot_date", "stock_code", "on_hand", "is_synthetic"]
    assert s1["is_synthetic"].all()
    assert (s1["on_hand"] >= 0).all()
