# Week 1 plan: data and baseline forecast

Window: Thu 10 Dec to Wed 16 Dec 2026. Goal for the week: **cleaned data in Postgres and a
backtest that reports WAPE for every baseline and for one real model, on the real dataset.**

Send a three bullet check-in each evening (done, blocked, next). Each day below ends with a
"Send me" line so the check-in has something concrete in it.

## Day 1, Thu 10 Dec: get the real data through the pipeline

1. Create a GitHub repo called `inventory-copilot`, copy this folder in, push.
2. `python -m venv .venv`, activate, `pip install -e ".[dev]"`, run `pytest -q`. All green.
3. Download **Online Retail II** from the UCI repository (the `online_retail_II.xlsx` inside the zip). Put it in `data/raw/`.
4. Run it once: `python scripts/run_week1.py --input data/raw/online_retail_II.xlsx`. Reading the workbook takes a minute or two.
5. Read the validation report line by line. For each dropped category, write one sentence on why those rows are not demand.
6. Run the same script with `--synthetic` and compare the two reports. Which numbers differ most?

Send me: the validation report, the tier counts, and the three overall WAPE numbers.

## Day 2, Fri 11 Dec: Postgres

1. Create a Supabase project. Keep the connection string in `.env` (never committed).
2. Run `sql/schema.sql` in the SQL editor.
3. Write `scripts/load_to_postgres.py` yourself. Requirements:
   - reads the cleaned data and writes `sales_clean`, `weekly_demand` and one `load_audit` row
   - **idempotent**: running it twice leaves the same row counts (use `batch_id` and an upsert on `weekly_demand`)
   - fails without writing anything if validation fails
4. Check with SQL: row counts match the report, and `SELECT stock_code, SUM(units) ... ORDER BY 2 DESC LIMIT 10` matches pandas.

Send me: the script, and the two row counts after running it twice.

## Day 3, Sat 12 Dec: understand the demand

In a notebook (`notebooks/01_eda.ipynb`), answer with charts or numbers:

1. What share of SKUs have more than 50% zero weeks? (These are intermittent; averages mislead on them.)
2. How many SKUs are tier A, B and C, and what share of units is each?
3. Plot total weekly units. What happens around November and December? What happens in the first week of January?
4. Pick three tier A SKUs and plot their weekly demand with the baselines overlaid.
5. Decide and write down which SKUs the backtest covers (default: 52 weeks of history and 50 units) and why.

Send me: your answers to 1 and 2 and the plot from 3.

## Day 4, Sun 13 Dec: tests and lighter work

1. Add two tests of your own: one for the loader (idempotence, using a temporary SQLite database or a mocked connection) and one for a validation case the real data exposed.
2. Write down three things the validation does not yet catch that could hurt a client (for example a unit change, a price spike, a SKU renamed mid-year).

Send me: your list from step 2.

## Day 5, Mon 14 Dec: first real model

Build a **global** gradient boosting model (one model across all SKUs) in `src/invcopilot/model_gbm.py`:

- Features at each origin: lag 1, 2, 3, 4, 52; rolling means over 4 and 13 weeks; week of year; SKU total volume; share of zero weeks.
- Target: units in week t+k, one model per step 1..4, or step as a feature.
- Train only on rows before the origin. No future data. The backtest has a test for exactly this; keep it passing.
- It must expose the same signature as the baselines, `fn(history, horizon)`, or a thin wrapper that does, so it drops into `rolling_backtest`.

I will review the feature code before you train anything.

Send me: the feature function and one sentence on how you avoid leakage.

## Day 6, Tue 15 Dec: compare honestly

1. Backtest the model against `ma4`, `ma13` and `seasonal_naive` on identical SKUs and origins.
2. Report overall WAPE, WAPE by tier and bias. Which tier does the model help, and which does it hurt?
3. If it does not beat the best baseline on tier A, **the shipped model is the baseline.** Write that down plainly. That is a valid result.
4. Look at the 20 worst SKU forecasts. What do they have in common?

Send me: the comparison table and your read of the worst 20.

## Day 7, Wed 16 Dec: wrap and package

1. README with the install steps, the results table and the decision on which forecaster ships.
2. CI green on GitHub.
3. Tag `v0.1.0`.
4. Check the Week 1 done-when list below.

## Week 1 done when

- [ ] Real data cleaned and loaded into Postgres, idempotently
- [ ] Validation tests pass and a bad file fails loudly
- [ ] Backtest table with WAPE and bias for three baselines plus the model
- [ ] A written decision on which forecaster goes to Week 2
- [ ] Repo on GitHub with green CI
