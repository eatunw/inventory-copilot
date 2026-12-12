from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from invcopilot.backtest import rolling_backtest
from invcopilot.features import detect_closed_weeks, origin_tiers, sku_summary, weekly_demand
from invcopilot.forecast import BASELINES
from invcopilot.ingest import load_raw
from invcopilot.metrics import bias, wape
from invcopilot.ml_model import FEATURE_COLS, build_features_at_week, fit_predict
from invcopilot.validate import clean_sales

def _score_with_tier_col(df: pd.DataFrame, tier_col: str):
    scored = df.loc[~df["is_closed"]]
    t4 = scored.groupby(["origin_week", "sku", "method", tier_col], as_index=False)[["actual", "forecast"]].sum()
    overall = pd.DataFrame([
        {"method": m, "wape_1w": wape(g1["actual"], g1["forecast"]), "bias_1w": bias(g1["actual"], g1["forecast"]),
         "wape_4w": wape(t4[t4["method"] == m]["actual"], t4[t4["method"] == m]["forecast"]),
         "bias_4w": bias(t4[t4["method"] == m]["actual"], t4[t4["method"] == m]["forecast"]), "n_skus": g1["sku"].nunique()}
        for m, g1 in scored.groupby("method")
    ]).set_index("method")
    by_tier = pd.DataFrame([
        {"tier": tier, "method": m,
         "wape_1w": wape(scored[(scored["method"] == m) & (scored[tier_col] == tier)]["actual"],
                         scored[(scored["method"] == m) & (scored[tier_col] == tier)]["forecast"]),
         "bias_1w": bias(scored[(scored["method"] == m) & (scored[tier_col] == tier)]["actual"],
                         scored[(scored["method"] == m) & (scored[tier_col] == tier)]["forecast"]),
         "wape_4w": wape(g4["actual"], g4["forecast"]), "bias_4w": bias(g4["actual"], g4["forecast"]), "n_skus": g4["sku"].nunique()}
        for (tier, m), g4 in t4.groupby([tier_col, "method"])
    ]).set_index(["tier", "method"])
    t4_a = t4[t4[tier_col] == "A"]
    per_orig_a = pd.DataFrame([
        {"origin_week": o, "method": m, "wape_4w_tier_a": wape(g["actual"], g["forecast"])}
        for (o, m), g in t4_a.groupby(["origin_week", "method"])
    ]).pivot(index="origin_week", columns="method", values="wape_4w_tier_a")
    return overall, by_tier, per_orig_a
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/raw/online_retail_II.xlsx"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()
    raw = load_raw(args.input)
    clean, _ = clean_sales(raw)
    weekly = weekly_demand(clean)
    closed = detect_closed_weeks(weekly)
    full_tiers = sku_summary(weekly, is_closed=closed)["tier"]

    week_to_idx = {w: i for i, w in enumerate(weekly.index)}
    origin_tier_map = {
        w: origin_tiers(weekly, t, trailing_weeks=52)
        for w, t in week_to_idx.items() if t >= 52
    }

    train_log, imp_store = {}, {"lgb_l1": [], "lgb_tweedie": []}
    def _make_lgb(name, obj, cols=None):
        def _fn(vals, is_cl, origin, horizon, week_index=None, return_train_rows=True):
            preds, n_tr, imp = fit_predict(vals, is_cl, origin, horizon, objective=obj, feature_cols=cols, week_index=week_index, return_train_rows=True, return_importances=True)
            if name in imp_store:
                imp_store[name].append(imp)
            return preds, n_tr
        return _fn

    results = rolling_backtest(weekly, BASELINES, global_methods={"lgb_l1": _make_lgb("lgb_l1", "regression_l1"), "lgb_tweedie": _make_lgb("lgb_tweedie", "tweedie")}, horizon=4, n_origins=12, origin_step=4, min_history=52, is_closed=closed, train_row_log=train_log)
    all_origins = sorted(results["origin_week"].unique())
    cols_no_woy = [c for c in FEATURE_COLS if c != "week_of_year"]
    ablation = rolling_backtest(weekly, {}, global_methods={"lgb_no_woy": _make_lgb("lgb_no_woy", "tweedie", cols_no_woy)}, horizon=4, n_origins=12, origin_step=4, min_history=52, is_closed=closed)

    full_df = pd.concat([results, ablation], ignore_index=True)
    full_df["full_tier"] = full_df["sku"].map(full_tiers)
    full_df["origin_tier"] = [origin_tier_map[ow][sku] for ow, sku in zip(full_df["origin_week"], full_df["sku"])]

    # Check tuning window (origins 3-6) under origin-time tiers
    tune_df = full_df[full_df["origin_week"].isin(set(all_origins[2:6]))]
    _, tune_orig_tier, _ = _score_with_tier_col(tune_df, "origin_tier")
    print("=== TUNING WINDOW (ORIGINS 3-6) ORIGIN-TIME TIER A ===")
    for c in ["lgb_l1", "lgb_tweedie"]:
        print(f"  {c:12s} | Tier A 4w WAPE={tune_orig_tier.loc[('A', c), 'wape_4w']:.3f} | bias={tune_orig_tier.loc[('A', c), 'bias_4w']:+.3f}")

    # Evaluate held-out origins 7-12 under BOTH tier definitions
    eval_df = full_df[full_df["origin_week"].isin(set(all_origins[6:12]))]
    eval_overall, eval_full_tier, full_per_orig_a = _score_with_tier_col(eval_df, "full_tier")
    _, eval_origin_tier, orig_per_orig_a = _score_with_tier_col(eval_df, "origin_tier")

    fmt = {"wape_1w": "{:.3f}".format, "bias_1w": "{:+.3f}".format, "wape_4w": "{:.3f}".format, "bias_4w": "{:+.3f}".format}
    print("\n=== HELD-OUT (ORIGINS 7-12): OVERALL ===\n" + eval_overall.to_string(formatters=fmt))
    print("\n=== HELD-OUT (ORIGINS 7-12): BY ORIGIN-TIME TRAILING-52W TIER (LEAK-FREE) ===\n" + eval_origin_tier.to_string(formatters=fmt))
    print("\n=== HELD-OUT (ORIGINS 7-12): BY FULL-TIMELINE TIER (REFERENCE) ===\n" + eval_full_tier.to_string(formatters=fmt))

    cols_show = ["ma4", "ma13", "seasonal_naive", "seasonal_scaled", "lgb_tweedie", "lgb_no_woy"]
    w4_orig_a = orig_per_orig_a[cols_show]
    print("\n=== HELD-OUT (ORIGINS 7-12): PER-ORIGIN TIER A (ORIGIN-TIME) 4W WAPE ===\n" + w4_orig_a.round(3).to_string())

    # Ship Gate Verification on Origin-Time Tier A
    baselines_only = ["ma4", "ma13", "seasonal_naive", "seasonal_scaled"]
    best_base_name = min(baselines_only, key=lambda m: eval_origin_tier.loc[("A", m), "wape_4w"])
    best_base_wape = eval_origin_tier.loc[("A", best_base_name), "wape_4w"]
    lgb_wape = eval_origin_tier.loc[("A", "lgb_tweedie"), "wape_4w"]
    lgb_bias = eval_origin_tier.loc[("A", "lgb_tweedie"), "bias_4w"]
    per_orig_best_base = w4_orig_a[baselines_only].min(axis=1)
    wins = int((w4_orig_a["lgb_tweedie"] < per_orig_best_base).sum())

    print("\n=== SHIP GATE CHECK (ORIGIN-TIME TIER A, ORIGINS 7-12) ===")
    print(f"  1. Pooled 4w WAPE: lgb_tweedie={lgb_wape:.3f} vs best baseline {best_base_name}={best_base_wape:.3f} -> diff={best_base_wape - lgb_wape:+.3f} (need >= +0.030)")
    print(f"  2. Tier A |bias| : {abs(lgb_bias):.3f} (bias={lgb_bias:+.3f}, need <= 0.100)")
    print(f"  3. Origin wins   : {wins} / 6 origins beat best baseline individually (need >= 4 / 6)")

    args.out.mkdir(parents=True, exist_ok=True)
    eval_origin_tier.to_csv(args.out / "eval_origins7_12_by_origin_tier.csv")
    w4_orig_a.to_csv(args.out / "eval_origins7_12_per_origin_tier_a_leakfree.csv")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
