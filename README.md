[![CI](https://github.com/eatunw/inventory-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/eatunw/inventory-copilot/actions/workflows/ci.yml)

# Inventory Copilot

> **Data Disclosure:** Demand is real (UCI Online Retail II). Supplier terms, lead times, stock levels and costs are synthetic.

### Executive Summary (What This Proved ? and What It Didn't)

1. **Working-capital lever vs. forecast complexity:** Across 45 open weeks of real UCI Online Retail II demand (`4.34M` units, `4,700` SKUs) with seeded synthetic suppliers, a simple **`MA13` forecast + flat buffer + `ROP + 1w MA13` deadband** sits on the same fill-rate-versus-stock frontier (`83.1%?88.5%` fill at `?503k??808k` stock) as LightGBM + empirical quantile safety stock (`82.0%?87.9%` fill at `?471k??855k` stock), even on Tier A SKUs alone.
2. **Where the copilot delivers operational value:** Fail-loud transaction validation, human-in-the-loop PO approval gating, immutable audit logging, and a unified `ROP + 1w MA13` order-up-to deadband that cuts PO line volume by **18%?23%** (fewer, larger orders, trading ~10% higher average stock for ~0.7?1.0pp higher fill).
3. **Honest architecture decision:** `MA13 + buffer + deadband` is the default production engine; global LightGBM is optional (enabled only when a client's historical replay shows a frontier lift), and empirical quantile safety stock is marked experimental.

![Fill Rate vs. Average Stock Value Frontier](assets/week3_frontier_chart.png)


Weekly demand forecasting, reorder logic, and purchase order drafting for e-commerce and
distribution brands. Week 1 delivers fail-loud transaction validation, a Postgres/Supabase demand
store, leak-free rolling-origin backtesting, and a global LightGBM forecaster.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
```

## Run the pipeline

```bash
# Week 1 validation, weekly matrix, and baseline backtest
python scripts/run_week1.py --input data/raw/online_retail_II.xlsx

# Idempotent load into Postgres / Supabase
python scripts/load_to_postgres.py --input data/raw/online_retail_II.xlsx --force

# 12-origin ML vs. baseline comparison (tunes on origins 3-6, evaluates on origins 7-12)
python scripts/evaluate_models.py --input data/raw/online_retail_II.xlsx
```

## What each module does

| Module | Purpose |
| --- | --- |
| `validate.py` | Checks columns, dates and numbers; caps cancellation matching at 30 days (`4,440` pairs / `288,296` units); flags bulk outliers; reports full units waterfall; fails loud on untrusted files |
| `features.py` | Weekly demand matrix (`104 x 4,700`), holiday shutdown detection (`detect_closed_weeks`), and leak-free trailing-52-week origin ABC tiering (`origin_tiers`) |
| `forecast.py` | Baseline forecasters (`ma4`, `ma13`, `seasonal_naive`, `seasonal_scaled`) skipping closed weeks |
| `ml_model.py` | Leak-free global LightGBM forecaster (`build_features_at_week`, `build_training_set`, `fit_predict`) predicting 4-week lead-time totals |
| `backtest.py` | Rolling-origin backtest supporting per-SKU baselines and global ML models with 1-week and 4-week WAPE/bias |
| `metrics.py` | WAPE and bias |
| `synthetic.py` | Demo data generator in the same schema with deliberate dirty rows |

## Rules & Policy Decisions

- **Deterministic Math:** All forecast and reorder math is plain, tested Python. An LLM never calculates a number.
- **Fail-Loud Validation:** A bad input file stops the run and explains why before writing any rows.
- **Production Closure Calendar:** Historical `detect_closed_weeks()` flags storewide shutdown weeks (`2009-12-28`, `2010-12-27`) via full-sample median so moving averages and training targets do not treat closed doors as zero demand. In production, the client provides their closure calendar explicitly as an input.
- **Calendar Feature Guardrail (`week_of_year`):** Keep `week_of_year` when a client has at least 2 full years of history; for clients with fewer than 2 years of history, train without `week_of_year` so trees cannot memorize single-year noise.
- **Model Objective Rule:** Tune LightGBM (`regression_l1` vs. `tweedie`) on origins 3£6 (where `n_train_rows >= 50k`) by 4-week WAPE, rejecting any objective with Tier A bias < `-0.10` to prevent median-collapse stockouts.
- **Tier A Ship Rule (Evaluated on Held-Out Origins 7–12, Origin-Time Tiers):** Ship `lgb_tweedie` for Tier A only if (1) pooled 4-week WAPE beats the best baseline by >= `0.03` absolute, (2) Tier A `|bias| <= 0.10`, and (3) the 4-week WAPE win holds in >= `4` of `6` held-out origins individually.
- **Tier B & Tier C Replenishment Policy:** Because every PO is human-approved before release:
  - **Tier B:** Use `ma4` (`0.730` 4w WAPE, beating zero) to suggest a reorder quantity labeled **low confidence**, paired with a wider safety stock buffer.
  - **Tier C:** `ma4` (`0.840` origin-time / `0.955` full-sample) is close to zero-forecast error; manage via a deterministic **min/max rule** rather than ML forecasting.

## Week 1 Results & Ship Decision

**Ship Decision:** **Ship `lgb_tweedie` for Tier A** on this dataset (beats best baseline `ma13` by `0.057` 4-week WAPE, Tier A bias = `-0.043`, wins `6/6` held-out origins from Jun to Nov 2011). Note: `roll_mean_4` and `roll_mean_13` dominate feature gain, making the shipped model a **calibrated moving average with lifecycle awareness** (`weeks_since_last_sale`, `weeks_since_first_sale`, `zero_week_share`) suited to portfolio churn (`-1.5%` storewide YoY vs. `-30.8%` on established SKUs). In client engagements, the backtest is re-run on each client's own historical data before shipping.

### Held-Out Evaluation (Origins 7–12, Jun–Nov 2011): Overall

| Method | 4w WAPE (Primary) | 4w Bias | 1w WAPE | 1w Bias | SKUs |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`lgb_tweedie` (Shipped for Tier A)** | **0.509** | **-0.029** | **0.711** | **-0.029** | 3,296 |
| `lgb_no_woy` (Ablation) | 0.504 | -0.074 | 0.701 | -0.074 | 3,296 |
| `lgb_l1` (Rejected in tuning: bias < -0.10) | 0.487 | -0.243 | 0.657 | -0.243 | 3,296 |
| `ma13` | 0.552 | -0.143 | 0.731 | -0.143 | 3,296 |
| `ma4` | 0.555 | -0.089 | 0.729 | -0.089 | 3,296 |
| `seasonal_scaled` | 0.871 | +0.287 | 1.165 | +0.287 | 3,296 |
| `seasonal_naive` | 0.974 | +0.442 | 1.273 | +0.442 | 3,296 |

### Held-Out Evaluation (Origins 7–12): By Origin-Time Trailing-52w Tier (Leak-Free)

| Tier | Method | 4w WAPE | 4w Bias | 1w WAPE | 1w Bias | SKUs |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **A** | **`lgb_tweedie` (Shipped)** | **0.447** | **-0.043** | **0.638** | **-0.043** | 863 |
| **A** | `lgb_no_woy` | 0.449 | -0.091 | 0.633 | -0.091 | 863 |
| **A** | `ma13` | 0.504 | -0.123 | 0.675 | -0.123 | 863 |
| **A** | `ma4` | 0.510 | -0.073 | 0.675 | -0.073 | 863 |
| **A** | `seasonal_scaled` | 0.808 | +0.323 | 1.098 | +0.323 | 863 |
| **A** | `seasonal_naive` | 0.836 | +0.406 | 1.136 | +0.406 | 863 |
| **B** | `lgb_tweedie` | 0.701 | -0.010 | 0.942 | -0.010 | 1,039 |
| **B** | **`ma4` (Low-Confidence Policy)** | **0.730** | **-0.119** | **0.941** | **-0.119** | 1,039 |
| **B** | `ma13` | 0.730 | -0.201 | 0.941 | -0.201 | 1,039 |
| **C** | **`ma4` (Min/Max Rule Policy)** | **0.840** | **-0.274** | **1.059** | **-0.274** | 1,983 |
| **C** | `lgb_tweedie` | 1.030 | +0.164 | 1.306 | +0.164 | 1,983 |

### Held-Out Evaluation (Origins 7–12): By Full-Timeline Tier (Reference)

| Tier | Method | 4w WAPE | 4w Bias | 1w WAPE | 1w Bias | SKUs |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **A** | `lgb_tweedie` | 0.457 | -0.057 | 0.647 | -0.057 | 931 |
| **A** | `ma13` | 0.512 | -0.144 | 0.682 | -0.144 | 931 |
| **A** | `ma4` | 0.517 | -0.089 | 0.683 | -0.089 | 931 |
| **B** | `lgb_tweedie` | 0.750 | +0.066 | 1.012 | +0.066 | 918 |
| **B** | `ma4` | 0.764 | -0.096 | 0.987 | -0.096 | 918 |
| **C** | `ma4` | 0.955 | -0.066 | 1.220 | -0.066 | 1,447 |
| **C** | `lgb_tweedie` | 1.243 | +0.533 | 1.574 | +0.533 | 1,447 |

## Metric Definitions & Week 2 Pass Criteria (Committed Before Week 2 Runs)

- **1w vs. 4w Evaluation Metrics:**
  - `wape_1w`: Weekly WAPE across all individual weeks in the forecast horizon (`sum(|forecast - actual|) / sum(actual)`).
  - `wape_4w`: Cumulative 4-week lead-time WAPE (`sum(|sum_4w(forecast) - sum_4w(actual)|) / sum(actual)`), allowing intra-window weekly timing noise to cancel.
  - `bias_1w` and `bias_4w`: Signed relative error (`sum(forecast - actual) / sum(actual)`). Because summation is linear, `bias_1w` and `bias_4w` are mathematically identical across complete 4-week windows.
- **Multi-Horizon Coverage (Lead Time 1–6w + 1w Review = 1–7w):**
  - Complete rolling origins (step 4 from `t=52` on the 104-week matrix ending `2011-11-28`): **13 origins** for horizons `1w£4w` (last origin `2011-11-07`) and **12 origins** for horizons `5w£7w` (last origin `2011-10-10`). Any incomplete window past `2011-12-04` is dropped, never zero-padded.
- **Week 2 Safety Stock Pass Mark:**
  - Quantiles are calibrated strictly on backtest residuals (`actual - forecast`) whose target windows closed on or before the decision origin (avoiding double-counting bias).
  - For a **capped buffer-week target (actual delivered fill and stockout rates reported below)** on origin-time **Tier A** SKUs, achieved empirical coverage must fall within **93.0%–97.0% at each individual horizon (`1w` through `7w`)**, not only pooled.
  - Lead times in days convert to protection weeks via `ceil(lead_time_days / 7) + review_weeks` (e.g., 10 lead days + 1 review week = `2 + 1 = 3` protection weeks).

## Week 2 Results: Safety Stock Audit & Draft Purchase Orders

- **Safety Stock Policy (`empirical_scaled` Default):** Calibrate quantiles of trailing-13w-mean-scaled residuals (`(actual - forecast) / trailing_mean_13`) by ABC tier and protection horizon (`ceil(lead_time_days / 7) + review_weeks`), floored at `0`, using strictly closed calibration windows (`window_end <= decision_origin`, where `window_end = t_cal + h` is exclusive). Volatility-bucketed quantiles were tested diagnostically but not made default (overall Tier A coverage stayed flat at `91.7%` vs. `91.8%` while raising average stock ~10%).
- **Held-Out Service-Level Audit (Origins 7–12, Tier A, 95% Target, Pass = 93.0%–97.0% Each Horizon):**
  - **1w:** **93.3%** coverage (`2.04w` avg SS) — **PASS**
  - **2w£7w:** **90.1%–92.6%** coverage (`3.57w` to `10.74w` avg SS) — **FAIL** (undercoverage during summer-to-autumn demand ramp). Draft PO lines with `protection_weeks > 1` carry an explicit `UNVERIFIED_ABOVE_1W` warning.
- **Equal-Average-Stock Benchmark (Client Pitch):** At identical average safety stock (`6.33w` pooled across `1w£7w`), empirical scaled quantiles deliver **+1.3 percentage points** higher coverage than the textbook parametric normal formula (`91.8%` vs. `90.5%`) on this retail dataset.
- **Human-in-the-Loop PO Governance (`reorder.py`):** All generated purchase orders are marked `DRAFT_REQUIRES_HUMAN_APPROVAL`, round positive order quantities up to supplier `moq`, label Tier B orders `LOW_CONFIDENCE_MA4`, and manage Tier C via a deterministic min/max rule.

## Week 3 Policy Replay & Dated Ship-Decision Amendment (2026-12-14)

> **Data Disclosure:** Demand is real (UCI Online Retail II). Supplier terms, lead times, stock levels and costs are synthetic.

### Dated Ship-Decision Amendment (2026-12-14)
- **Original Week 1 Decision (Preserved):** Global `lgb_tweedie` passed all three origin-time Tier A forecast accuracy gates (`0.447` vs. `0.504` pooled 4-week WAPE, `-0.043` bias, `6/6` held-out origins beating `ma13`, `n = 863`).
- **Amendment Triggered by End-to-End Policy Replay:** When evaluated on the business decision metric (**unit fill rate against average stock value** across 45 open weeks, `2011-01-03` to `2011-11-07`, `10` synthetic ERP seeds), LightGBM + segmented quantile safety stock sits within `?0.6pp` of `ma13_flat_buffer` on Tier A (`n = 852`) and `0.6?0.8pp` behind on the full catalog (`n = 4,700`). At high buffer settings (`buf=0.90?0.95`), the 6-week safety-stock cap binds on `44%?78%` of Tier A lines, causing the statistical rule to converge toward a multiple of `MA13`.
- **Updated Production Default:**
  - **Default Engine:** `MA13` demand rate + configurable buffer weeks + unified `ROP + 1w MA13` order-up-to deadband.
  - **Optional ML Engine:** Global LightGBM (`src/invcopilot/ml_model.py`), enabled only when a client's replay backtest demonstrates a measurable frontier lift over `MA13`.
  - **Experimental Module:** Empirical residual-quantile safety stock (`src/invcopilot/safety_stock.py`), retained for calibration research and client frontier audits.

### Warm-Up-Free Matched-Stock Frontier (`Open Weeks 7..45`, `Seed 42`, Unified `ROP + 1w MA13` Deadband)

*First 6 open weeks excluded as warm-up so initial stock snapshots wash out (`39` scored open weeks).*

| Policy | Knob | All-SKUs Stock (?) | All-SKUs Fill | All-SKUs Stockout (Smooth / Interm.) | All-SKUs PO Lines | Tier A Stock (?) | Tier A Fill |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_rop` | `4.0w_rop` | ?410,627 | 78.20% | 11.06% smooth / 26.64% interm. | 24,418 | ? | ? |
| `ma13_flat_buffer` | `+0.0w_buf` | ?405,232 | 79.46% | 9.56% smooth / 26.47% interm. | 24,602 | ?229,351 | 86.97% |
| `ma13_flat_buffer` | `+1.0w_buf` | ?503,005 | 83.60% | 6.23% smooth / 22.65% interm. | 24,913 | ?285,031 | 91.21% |
| `copilot_v2_frozen` | `buf=0.70` | ?471,904 | 82.44% | 7.07% smooth / 28.91% interm. | 21,388 | ?287,379 | 90.67% |
| `ma13_flat_buffer` | `+2.0w_buf` | ?607,285 | 86.25% | 4.31% smooth / 19.84% interm. | 24,534 | ?341,504 | 93.62% |
| `copilot_v2_frozen` | `buf=0.80` | ?588,988 | 85.38% | 5.17% smooth / 27.78% interm. | 20,982 | ?347,456 | 93.55% |
| `ma13_flat_buffer` | `+3.0w_buf` | ?715,997 | 88.13% | 3.13% smooth / 17.58% interm. | 24,205 | ?402,367 | 95.29% |
| `copilot_v2_frozen` | `buf=0.90` | ?780,459 | 88.02% | 3.47% smooth / 27.00% interm. | 20,462 | ?444,362 | 96.14% |
| `ma13_flat_buffer` | `+4.0w_buf` | ?831,796 | 89.45% | 2.32% smooth / 15.82% interm. | 23,768 | ?467,191 | 96.37% |
| `copilot_v2_frozen` | `buf=0.95` | ?885,857 | 88.83% | 3.04% smooth / 26.87% interm. | 20,253 | ?501,418 | 96.90% |
| `oracle_perfect_fcst` | `buf=0.00` | ?304,750 | 91.44% | 2.13% smooth / 26.57% interm. | 25,002 | ?174,511 | 98.63% |

- **Matched-Stock Frontier Comparison (`Weeks 7..45`):**
  - Across 10 synthetic ERP seeds (`42..51`), single-seed fill rates vary by **`?0.35pp`**. Within that single-seed noise band, LightGBM (`copilot_v2_frozen`) shows **no detectable difference** vs. `ma13_flat_buffer` on either Tier A (`n = 852`, `96.90%` vs. `96.37%` at `~?501k`) or All SKUs (`n = 4,700`). By contrast, the perfect-foresight oracle reaches **`98.80%`** fill on Tier A (**`+2.4pp` to `+7.5pp`** above `ma13_flat_buffer`; the all-SKU oracle figure of `91.51%` is mostly a policy artifact because the oracle only forecasts Tiers A/B while Tier C uses a flat `2w MA13` rule).
- **Intermittent-SKU Policy Comparison (`zero_week_share > 0.30`, `Weeks 7..45`, `Seed 42`):**
  - `ma13_flat_buffer (+2.0w, standard)`: **86.25%** overall fill | **19.84%** intermittent stockout rate | `?235,240` intermittent stock | `12,335` intermittent PO lines.
  - `ma13_flat_buffer (+2.0w, min_max_lumpy)`: **78.93%** overall fill (**`?63.8k` stock saved**, **`7.32pp` fill lost**) | **32.28%** intermittent stockout rate | `7,088` intermittent PO lines.
  - `ma13_flat_buffer (+2.0w, no_reorder_flag)`: **68.13%** overall fill (**`?106.5k` stock saved**, **`18.12pp` fill lost**) | **76.67%** intermittent stockout rate | `0` intermittent PO lines.
  - **Decision:** On the main frontier, `?100k` of working capital buys only `1?2pp` of fill rate, making both intermittent alternatives poor trades (`?64k` saved for `7.3pp` fill lost; `?106k` saved for `18.1pp` fill lost). Standard `ma13_flat_buffer` wins clearly for replenishment (`19.84%` intermittent stockouts), while `13+` zero-sale weeks is surfaced as an audit report flag rather than an auto-block policy.
  - **Dead-Stock Audit Metric (`0` sales in trailing `13` open weeks):** As an example output on demo data (with synthetic starting stock levels), the audit flags an average of **1,701 unique SKUs/week** with zero 13-week sales, including **579 unique SKUs/week** holding stranded stock worth **?52,745** (`816` SKUs holding **?73,555** at Week 45). (The `48,091` SKU-weeks under `no_reorder_flag` equal `1,233` stocked-out intermittent SKUs/week?`281` with positive 13-week demand?confirming why auto-blocking reorders destroys fill rate.)
- **Why the All-SKUs Oracle Caps at `91.51%` Fill (`Weeks 7..45`):**
  - Across `333,398` missed units (`3,926,818` total demand), **75.63%** (`252,160` units, `1,847` unique SKUs) is structural policy design: the oracle only forecasts Tiers A/B while Tier C SKUs use a flat `2w MA13` rule (`72.37%` Tier C Intermittent, `3.26%` Tier C Smooth). The remaining **24.37%** (`81,238` units, `354` unique SKUs) occurs on Tier A/B items (`21.44%` Tier B Intermittent, `1.58%` Tier A Intermittent, `1.34%` Tier B Smooth) when lumpy demand spikes arrive while a replenishment order is already in transit or capped by the 6-week safety-stock ceiling. On Tier A alone (`n = 852`), the oracle reaches **98.80%** fill.
- **10-Seed Robustness & SKU-Half Stability:** Across 10 synthetic ERP seeds (`42..51`), policy rankings hold within `?0.35pp` fill rate; stratified 50/50 SKU splits track within `0.51pp` (`ma13 +2.0w`) and `0.70pp` (`copilot buf=0.95`).
- **Deadband Ablation:** Adding the unified `ROP + 1w MA13` order-up-to deadband yields **18%?23% fewer, larger orders, with about 10% more stock** (`29,299` vs. `35,927` PO lines across 45 open weeks on `ma13 +2.0w`, stock `?599k` vs. `?540k`, fill `+1.03pp`).

## Dataset Attribution & License

- **Dataset:** Daqing Chen (2012), *Online Retail II* [Dataset], UCI Machine Learning Repository (`DOI: 10.24432/C5CG6D`), licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
- **Repository Scope:** Raw spreadsheet files (`data/raw/online_retail_II.xlsx`) are gitignored and not committed to this repository; download the dataset directly from UCI to reproduce.
- **Synthetic ERP Terms:** All supplier lead times, MOQs, unit costs, and starting stock snapshots (`src/invcopilot/synthetic.py`) are synthetic (`is_synthetic=True`).
