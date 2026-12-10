"""Turn clean transaction lines into a weekly demand matrix and SKU summaries."""
from __future__ import annotations

import pandas as pd


def weekly_demand(clean: pd.DataFrame, *, drop_partial_edges: bool = True) -> pd.DataFrame:
    """Return units sold per week (rows, Monday start) per SKU (columns).

    Weeks with no sales become explicit zeros. By default the first and last weeks are
    dropped when the data starts or ends mid-week, since a partial week looks like a
    demand collapse to a forecaster.
    """
    df = clean[["StockCode", "InvoiceDate", "Quantity"]].copy()
    df["week"] = df["InvoiceDate"].dt.to_period("W-SUN").dt.start_time

    weekly = (
        df.groupby(["week", "StockCode"])["Quantity"]
        .sum()
        .unstack("StockCode", fill_value=0.0)
        .astype(float)
    )
    full_index = pd.date_range(weekly.index.min(), weekly.index.max(), freq="7D")
    weekly = weekly.reindex(full_index, fill_value=0.0)
    weekly.index.name = "week"

    if drop_partial_edges and len(weekly) > 2:
        first_day = clean["InvoiceDate"].min().normalize()
        last_day = clean["InvoiceDate"].max().normalize()
        if first_day > weekly.index[0]:
            weekly = weekly.iloc[1:]
        if last_day < weekly.index[-1] + pd.Timedelta(days=6):
            weekly = weekly.iloc[:-1]
    return weekly


def sku_summary(weekly: pd.DataFrame) -> pd.DataFrame:
    """Per-SKU volume, intermittency and ABC tier (A = top 80% of units, B = next 15%, C = rest)."""
    total = weekly.sum()
    order = total.sort_values(ascending=False)
    share = order / order.sum()
    share_before = share.cumsum() - share  # units share of all higher-volume SKUs
    tier = pd.Series("C", index=order.index)
    tier[share_before < 0.95] = "B"
    tier[share_before < 0.80] = "A"  # the SKU that crosses 80% still counts as A

    out = pd.DataFrame(
        {
            "total_units": total,
            "active_weeks": (weekly > 0).sum(),
            "zero_week_share": (weekly == 0).mean(),
            "tier": tier.reindex(total.index),
        }
    )
    return out.sort_values("total_units", ascending=False)
