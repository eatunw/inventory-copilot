import numpy as np
import pandas as pd

from invcopilot.replay import run_policy_replay


def test_policy_replay_respects_lead_times_and_tracks_fill_rate():
    dates = pd.date_range("2010-01-04", periods=65, freq="W-MON")
    weekly = pd.DataFrame(
        {
            "SKU1": np.full(65, 20.0),
            "SKU2": np.full(65, 5.0),
        },
        index=dates,
    )
    closed = pd.Series(False, index=dates)
    supplier_terms = pd.DataFrame(
        {
            "stock_code": ["SKU1", "SKU2"],
            "supplier": ["SUP1", "SUP1"],
            "lead_time_days": [14, 7],
            "moq": [10, 5],
            "unit_cost": [2.0, 4.0],
            "is_synthetic": [True, True],
        }
    )
    init_stock = pd.DataFrame(
        {
            "snapshot_date": [str(dates[56].date())] * 2,
            "stock_code": ["SKU1", "SKU2"],
            "on_hand": [30, 10],
            "is_synthetic": [True, True],
        }
    )

    m_naive = run_policy_replay(
        weekly,
        closed,
        supplier_terms,
        init_stock,
        start_week_idx=56,
        end_week_idx=62,
        policy_mode="naive_2w_rop",
    )
    m_flat = run_policy_replay(
        weekly,
        closed,
        supplier_terms,
        init_stock,
        start_week_idx=56,
        end_week_idx=62,
        policy_mode="ma13_flat_buffer",
    )
    assert m_naive.weeks_simulated == 7
    assert 0.0 <= m_naive.unit_fill_rate <= 1.0
    assert m_flat.unit_fill_rate >= m_naive.unit_fill_rate
    assert m_flat.total_po_lines > 0
