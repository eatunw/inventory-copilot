"""Turn clean transaction lines into a weekly demand matrix, closure flags, and SKU summaries."""
from __future__ import annotations

import pandas as pd


def weekly_demand(clean: pd.DataFrame, *, drop_partial_edges: bool = True) -> pd.DataFrame:
    """Return units sold per week (rows, Monday start) per SKU (columns)."""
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


def detect_closed_weeks(weekly: pd.DataFrame, *, threshold_frac: float = 0.05) -> pd.Series:
    """Flag weeks where storewide demand is near zero (e.g., holiday shutdown weeks)."""
    totals = weekly.sum(axis=1)
    med = float(totals.median())
    if med <= 0:
        return pd.Series(False, index=weekly.index, name="is_closed")
    return (totals < threshold_frac * med).rename("is_closed")


def _assign_abc_tiers(totals: pd.Series) -> pd.Series:
    """Assign A/B/C tiers using 80/15/5 cumulative share cutoffs."""
    order = totals.sort_values(ascending=False)
    total_sum = float(order.sum())
    if total_sum <= 0:
        return pd.Series("C", index=totals.index)
    share = order / total_sum
    share_before = share.cumsum() - share
    tier = pd.Series("C", index=order.index)
    tier[share_before < 0.95] = "B"
    tier[share_before < 0.80] = "A"
    return tier.reindex(totals.index)


def sku_summary(weekly: pd.DataFrame, is_closed: pd.Series | None = None) -> pd.DataFrame:
    """Per-SKU volume, intermittency (excluding closed weeks), and ABC tier."""
    active_weekly = weekly.loc[~is_closed] if is_closed is not None else weekly
    total = weekly.sum()
    tier = _assign_abc_tiers(total)

    out = pd.DataFrame(
        {
            "total_units": total,
            "active_weeks": (active_weekly > 0).sum(),
            "zero_week_share": (active_weekly == 0).mean(),
            "tier": tier,
        }
    )
    return out.sort_values("total_units", ascending=False)


def origin_tiers(weekly: pd.DataFrame, t: int, trailing_weeks: int = 52) -> pd.Series:
    """Assign ABC tiers at decision week `t` using only trailing `trailing_weeks` strictly before `t`."""
    start = max(0, t - trailing_weeks)
    hist_totals = weekly.iloc[start:t].sum()
    return _assign_abc_tiers(hist_totals)
