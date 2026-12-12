"""Synthetic retail data in the UCI Online Retail II schema.

Used for tests and for running the pipeline before you have the real file. It has
yearly seasonality, trends, late-launching SKUs and deliberately dirty rows (cancellations,
fees, zero prices, exact duplicates) so the validation code has something to catch.
Always label demos built on this as synthetic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_retail(
    n_skus: int = 250, weeks: int = 105, start: str = "2009-12-07", seed: int = 7
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp(start)  # should be a Monday

    base = rng.lognormal(mean=2.0, sigma=1.1, size=n_skus)
    amp = rng.uniform(0.0, 0.8, n_skus)
    phase = rng.uniform(0, 52, n_skus)
    trend = rng.normal(0.0, 0.003, n_skus)
    launch = np.where(rng.random(n_skus) < 0.8, 0, rng.integers(5, 60, n_skus))
    price = rng.lognormal(mean=1.0, sigma=0.6, size=n_skus).round(2) + 0.5
    suffix = rng.choice(["", "A", "B"], size=n_skus)
    codes = [f"{10000 + i}{suffix[i]}" for i in range(n_skus)]

    sale_days = np.array([0, 1, 2, 3, 4, 6])  # no Saturday trading
    invoice_no = 500000
    rows = []
    for j in range(n_skus):
        for w in range(weeks):
            if w < launch[j]:
                continue
            lam = base[j] * (1 + amp[j] * np.sin(2 * np.pi * (w + phase[j]) / 52)) * (1 + trend[j] * w)
            lam = max(lam, 0.0)
            units = int(rng.poisson(rng.gamma(shape=3.0, scale=max(lam, 1e-9) / 3.0)))
            if units == 0:
                continue
            n_inv = int(min(units, rng.integers(1, 4)))
            qtys = rng.multinomial(units - n_inv, np.ones(n_inv) / n_inv) + 1
            for q in qtys:
                day = int(rng.choice(sale_days))
                hour = int(rng.integers(8, 18))
                ts = start_ts + pd.Timedelta(weeks=w, days=day, hours=hour)
                invoice_no += 1
                rows.append(
                    (str(invoice_no), codes[j], int(q), ts, float(price[j]), int(rng.integers(12000, 18000)), "United Kingdom")
                )

    df = pd.DataFrame(
        rows, columns=["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    )

    # Dirty rows
    cancels = df.sample(frac=0.02, random_state=seed).copy()
    cancels["Invoice"] = "C" + cancels["Invoice"]
    cancels["Quantity"] = -cancels["Quantity"]

    fees = df.sample(n=60, random_state=seed + 1).copy()
    fees["StockCode"] = rng.choice(["POST", "M", "BANK CHARGES", "D"], size=len(fees))
    fees["Quantity"] = 1

    dupes = df.sample(frac=0.005, random_state=seed + 2).copy()

    zero_price = df.sample(frac=0.003, random_state=seed + 3).copy()
    zero_price["Price"] = 0.0

    out = pd.concat([df, cancels, fees, dupes, zero_price], ignore_index=True)
    return out.sort_values("InvoiceDate", kind="stable").reset_index(drop=True)


def make_synthetic_supplier_terms(
    weekly: pd.DataFrame,
    clean_sales_df: pd.DataFrame | None = None,
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate seeded synthetic supplier_terms (1-6w lead times, MOQs, unit costs).

    Matches `sql/schema.sql` (`supplier_terms`) plus `is_synthetic=True` label.
    """
    rng = np.random.default_rng(seed)
    skus = list(weekly.columns)
    n_skus = len(skus)

    # Median selling price per SKU if clean_sales_df is provided, else lognormal fallback
    if clean_sales_df is not None and {"StockCode", "Price"}.issubset(clean_sales_df.columns):
        med_price = (
            clean_sales_df.groupby("StockCode")["Price"]
            .median()
            .reindex(skus)
            .fillna(3.50)
            .to_numpy(dtype=float)
        )
        unit_cost = np.round(np.maximum(med_price * rng.uniform(0.35, 0.55, size=n_skus), 0.10), 4)
    else:
        unit_cost = np.round(rng.lognormal(mean=0.6, sigma=0.7, size=n_skus) + 0.25, 4)

    suppliers = rng.choice(
        ["SUP-UK-NORTH", "SUP-EU-CENTRAL", "SUP-ASIA-DIRECT", "SUP-MIDLANDS", "SUP-BALTIC"],
        size=n_skus,
        p=[0.30, 0.25, 0.20, 0.15, 0.10],
    )
    # Lead times of 1 to 6 weeks expressed in days (7, 14, 21, 28, 35, 42)
    lead_time_weeks = rng.choice([1, 2, 3, 4, 5, 6], size=n_skus, p=[0.15, 0.25, 0.25, 0.20, 0.10, 0.05])
    lead_time_days = (lead_time_weeks * 7).astype(int)

    # MOQ scaled roughly to 1-3 weeks of mean demand rounded to clean pack sizes
    mean_weekly = weekly.mean(axis=0).to_numpy(dtype=float)
    raw_moq = mean_weekly * rng.choice([1.0, 2.0, 3.0], size=n_skus, p=[0.5, 0.35, 0.15])
    pack_choices = np.array([1, 6, 12, 24, 48, 100])
    idx = np.searchsorted(pack_choices, np.ceil(raw_moq), side="left")
    moq = pack_choices[np.clip(idx, 0, len(pack_choices) - 1)].astype(int)

    return pd.DataFrame(
        {
            "stock_code": skus,
            "supplier": suppliers,
            "lead_time_days": lead_time_days,
            "moq": moq,
            "unit_cost": unit_cost,
            "is_synthetic": True,
        }
    )


def make_synthetic_stock_levels(
    weekly: pd.DataFrame,
    snapshot_week_idx: int,
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate seeded synthetic stock_levels snapshot at `weekly.index[snapshot_week_idx]`.

    Uses strictly trailing 13-week demand before `snapshot_week_idx` (no future leakage)
    to simulate realistic on-hand positions (ranging from stockout risk to overstocked).
    """
    if snapshot_week_idx < 1 or snapshot_week_idx >= len(weekly):
        raise ValueError(f"snapshot_week_idx must be in [1, {len(weekly) - 1}], got {snapshot_week_idx}")

    rng = np.random.default_rng(seed + snapshot_week_idx)
    skus = list(weekly.columns)
    n_skus = len(skus)
    snapshot_date = pd.Timestamp(weekly.index[snapshot_week_idx]).date()

    start = max(0, snapshot_week_idx - 13)
    trailing_mean = weekly.iloc[start:snapshot_week_idx].mean(axis=0).to_numpy(dtype=float)

    # Weeks of cover on hand: ~15% near zero (reorder trigger), ~60% normal (2-6w), ~25% heavy (6-12w)
    regime = rng.choice([0, 1, 2], size=n_skus, p=[0.15, 0.60, 0.25])
    woc = np.where(
        regime == 0,
        rng.uniform(0.0, 1.2, size=n_skus),
        np.where(regime == 1, rng.uniform(1.5, 5.5, size=n_skus), rng.uniform(6.0, 12.0, size=n_skus)),
    )
    on_hand = np.rint(trailing_mean * woc).astype(int)

    return pd.DataFrame(
        {
            "snapshot_date": snapshot_date,
            "stock_code": skus,
            "on_hand": np.maximum(on_hand, 0),
            "is_synthetic": True,
        }
    )
