import numpy as np
import pandas as pd
import pytest

from invcopilot.backtest import rolling_backtest, summarize
from invcopilot.features import detect_closed_weeks, sku_summary, weekly_demand
from invcopilot.forecast import BASELINES, moving_average, seasonal_naive
from invcopilot.metrics import bias, wape


def test_moving_average_uses_last_window():
    out = moving_average(np.array([1, 2, 3, 4, 5, 6]), horizon=3, window=4)
    assert np.allclose(out, [4.5, 4.5, 4.5])


def test_moving_average_skips_closed_nan_weeks():
    out = moving_average(np.array([10.0, np.nan, 20.0]), horizon=2, window=2)
    assert np.allclose(out, [15.0, 15.0])


def test_seasonal_naive_repeats_last_year():
    history = np.arange(60, dtype=float)
    out = seasonal_naive(history, horizon=3, season=52)
    assert np.allclose(out, [8, 9, 10])


def test_seasonal_naive_falls_back_when_history_is_short():
    out = seasonal_naive(np.array([2.0, 4.0, 6.0, 8.0]), horizon=2, season=52)
    assert np.allclose(out, [5.0, 5.0])


def test_seasonal_naive_rejects_horizon_longer_than_season():
    with pytest.raises(ValueError):
        seasonal_naive(np.arange(100, dtype=float), horizon=60, season=52)


def test_wape_and_bias():
    assert wape([10, 10], [8, 12]) == pytest.approx(0.2)
    assert bias([10, 10], [8, 8]) == pytest.approx(-0.2)
    assert np.isnan(wape([0, 0], [1, 1]))


def test_weekly_demand_fills_gaps_and_drops_partial_edges():
    clean = pd.DataFrame(
        {
            "StockCode": ["10001", "10001", "10001"],
            "InvoiceDate": pd.to_datetime(["2024-01-03", "2024-01-15", "2024-01-26"]),
            "Quantity": [5, 7, 9],
        }
    )
    weekly = weekly_demand(clean)
    assert list(weekly.index) == [pd.Timestamp("2024-01-08"), pd.Timestamp("2024-01-15")]
    assert weekly["10001"].tolist() == [0.0, 7.0]


def test_detect_closed_weeks_flags_shutdown_and_excludes_from_scoring():
    idx = pd.date_range("2020-01-06", periods=60, freq="7D")
    weekly = pd.DataFrame({"10001": [100.0] * 60}, index=idx)
    weekly.iloc[57] = 0.0  # simulated holiday closure week in test window
    closed = detect_closed_weeks(weekly)
    assert bool(closed.iloc[57]) is True
    assert int(closed.sum()) == 1

    results = rolling_backtest(
        weekly, {"ma4": BASELINES["ma4"]}, horizon=4, n_origins=1, origin_step=1, min_history=52, min_history_units=10, is_closed=closed
    )
    overall = summarize(results)["overall"]
    # Because the 0-unit closed week is excluded from scoring, ma4 on flat 100s has 0 error
    assert overall.loc["ma4", "wape"] == pytest.approx(0.0)
    assert overall.loc["ma4", "wape_4w"] == pytest.approx(0.0)


def test_4week_total_wape_cancels_weekly_timing_noise():
    # Alternating 0 and 20 weekly demand -> MA4 predicts 10/wk -> 1w WAPE=1.0, 4w total WAPE=0.0
    idx = pd.date_range("2020-01-06", periods=60, freq="7D")
    pattern = np.tile([0.0, 20.0], 30)
    weekly = pd.DataFrame({"10001": pattern}, index=idx)
    results = rolling_backtest(
        weekly, {"ma4": BASELINES["ma4"]}, horizon=4, n_origins=1, origin_step=1, min_history=52, min_history_units=10, is_closed=pd.Series(False, index=weekly.index))
    overall = summarize(results)["overall"]
    assert overall.loc["ma4", "wape"] == pytest.approx(1.0)
    assert overall.loc["ma4", "wape_4w"] == pytest.approx(0.0)


def test_sku_summary_assigns_abc_tiers():
    weekly = pd.DataFrame({"big": [100.0] * 10, "mid": [10.0] * 10, "tiny": [1.0] * 10})
    tiers = sku_summary(weekly)["tier"]
    assert tiers["big"] == "A"
    assert tiers["tiny"] == "C"


def _periodic_weekly(n_weeks=130, n_skus=3) -> pd.DataFrame:
    idx = pd.date_range("2020-01-06", periods=n_weeks, freq="7D")
    t = np.arange(n_weeks)
    data = {
        f"1000{i}": np.round(50 + 30 * np.sin(2 * np.pi * (t + 5 * i) / 52))
        for i in range(n_skus)
    }
    return pd.DataFrame(data, index=idx)


def test_seasonal_naive_is_perfect_on_perfectly_seasonal_data():
    weekly = _periodic_weekly()
    results = rolling_backtest(
        weekly, BASELINES, horizon=4, n_origins=4, origin_step=2, min_history=52, min_history_units=10, is_closed=pd.Series(False, index=weekly.index))
    overall = summarize(results)["overall"]
    assert overall.loc["seasonal_naive", "wape"] == pytest.approx(0.0, abs=1e-9)
    assert overall.loc["ma4", "wape"] > overall.loc["seasonal_naive", "wape"]


def test_backtest_raises_when_history_is_too_short():
    weekly = _periodic_weekly(n_weeks=60)
    with pytest.raises(ValueError, match="Not enough history"):
        rolling_backtest(weekly, BASELINES, horizon=4, n_origins=8, origin_step=2, min_history=52)


def test_backtest_never_uses_future_data():
    weekly = _periodic_weekly()
    seen_lengths = []

    def spy(history, horizon):
        seen_lengths.append(len(history))
        return np.zeros(horizon)

    rolling_backtest(
        weekly, {"spy": spy}, horizon=4, n_origins=3, origin_step=2, min_history=52, min_history_units=10, is_closed=pd.Series(False, index=weekly.index))
    last_origin = len(weekly) - 4
    assert max(seen_lengths) == last_origin

from invcopilot.features import origin_tiers


def test_origin_tiers_uses_only_trailing_window_before_t():
    idx = pd.date_range("2020-01-06", periods=60, freq="7D")
    # SKU "old_leader" leads in weeks 0..51; "future_spike" explodes at week 52+
    weekly = pd.DataFrame(
        {
            "old_leader": [100.0] * 52 + [0.0] * 8,
            "future_spike": [1.0] * 52 + [10000.0] * 8,
            "tiny": [0.1] * 60,
        },
        index=idx,
    )
    tiers_at_52 = origin_tiers(weekly, t=52, trailing_weeks=52)
    assert tiers_at_52["old_leader"] == "A"
    assert tiers_at_52["future_spike"] != "A"
