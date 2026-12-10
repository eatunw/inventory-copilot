# Inventory Copilot

Weekly demand forecasting, reorder logic and purchase order drafting for e-commerce and
distribution brands. This repo is Week 1: data validation, a weekly demand table and an honest
backtest of baseline forecasters.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
```

## Run the pipeline

```bash
# With the real UCI Online Retail II file
python scripts/run_week1.py --input data/raw/online_retail_II.xlsx

# Without any data (generated demo data, always label it synthetic)
python scripts/run_week1.py --synthetic
```

Outputs go to `reports/`: the weekly demand matrix, a per-SKU summary, every backtest row and
the WAPE tables.

## What each module does

| Module | Purpose |
| --- | --- |
| `validate.py` | Checks columns, dates and numbers; drops cancellations, fees, bad prices and duplicates; reports every drop; raises on files it cannot trust |
| `features.py` | Weekly demand matrix with explicit zero weeks, partial edge weeks removed, ABC tiers |
| `forecast.py` | Baseline forecasters with one shared signature `fn(history, horizon)` |
| `backtest.py` | Rolling-origin backtest and WAPE and bias tables |
| `metrics.py` | WAPE and bias |
| `synthetic.py` | Demo data in the same schema, with deliberately dirty rows |

## Rules this repo follows

- The forecast and reorder math is plain, tested Python. An LLM never calculates a number.
- A model ships only if it beats the best baseline in the backtest. Otherwise the baseline ships.
- A bad input file stops the run and says why. It never produces a quiet wrong answer.

## Results

Fill this in on Day 7 with the real-data backtest table and the decision on which forecaster ships.
