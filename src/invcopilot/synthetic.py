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
