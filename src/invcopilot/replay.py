"""Weekly inventory policy replay simulator with warm-up exclusion, fair (s,S) deadband, and intermittent rules."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from invcopilot.features import origin_tiers
from invcopilot.ml_model import fit_predict
from invcopilot.reorder import round_up_to_moq
from invcopilot.safety_stock import (
    compute_scaled_quantile_safety_stock,
    protection_weeks,
    trailing_open_stats,
)


@dataclass
class ReplayMetrics:
    policy_name: str
    knob_label: str
    intermittent_mode: str
    deadband_weeks: float
    warmup_weeks_skipped: int
    seed: int
    sku_subset: str
    weeks_scored: int
    total_demand_units: float
    total_shipped_units: float
    unit_fill_rate: float
    sku_week_stockouts: int
    stockout_week_rate: float
    stockout_rate_smooth: float
    stockout_rate_intermittent: float
    avg_on_hand_units: float
    avg_stock_value_gbp: float
    avg_stock_value_interm_gbp: float
    total_po_lines: int
    po_lines_interm: int
    dead_stock_flags_raised: int
    total_ordered_units: int
    total_po_spend_gbp: float
    cap_bind_pct_all: float
    cap_bind_pct_smooth: float
    cap_bind_pct_intermittent: float

    @property
    def weeks_simulated(self) -> int:
        return self.weeks_scored

    def to_dict(self) -> dict[str, object]:
        return {
            "policy": self.policy_name,
            "knob": self.knob_label,
            "interm_rule": self.intermittent_mode,
            "warmup_skip": self.warmup_weeks_skipped,
            "seed": self.seed,
            "subset": self.sku_subset,
            "weeks": self.weeks_scored,
            "fill_rate_pct": round(self.unit_fill_rate * 100.0, 2),
            "stockout_rate_pct": round(self.stockout_week_rate * 100.0, 2),
            "stockout_smooth_pct": round(self.stockout_rate_smooth * 100.0, 2),
            "stockout_interm_pct": round(self.stockout_rate_intermittent * 100.0, 2),
            "avg_stock_value_gbp": round(self.avg_stock_value_gbp, 2),
            "avg_stock_interm_gbp": round(self.avg_stock_value_interm_gbp, 2),
            "total_po_lines": self.total_po_lines,
            "po_lines_interm": self.po_lines_interm,
            "dead_stock_flags": self.dead_stock_flags_raised,
            "cap_bind_pct_all": round(self.cap_bind_pct_all, 2),
        }


def build_smooth_matrix(
    weekly: pd.DataFrame,
    is_closed: pd.Series,
    window: int = 26,
    threshold: float = 0.30,
) -> np.ndarray:
    """Precompute boolean matrix [t, sku_idx] where trailing open zero-week share <= threshold."""
    values = weekly.to_numpy(dtype=float)
    closed_arr = is_closed.to_numpy(dtype=bool)
    n_weeks, n_skus = values.shape
    smooth = np.zeros((n_weeks + 1, n_skus), dtype=bool)
    for t in range(1, n_weeks + 1):
        oh = values[:t][~closed_arr[:t]]
        if len(oh) > 0:
            sl = oh[-window:]
            smooth[t] = (sl == 0).mean(axis=0) <= threshold
    return smooth


def stratified_sku_split(
    weekly: pd.DataFrame,
    ref_week_idx: int = 56,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Split SKUs 50/50 stratified by origin-time ABC tier at `ref_week_idx`."""
    rng = np.random.default_rng(seed)
    tiers = origin_tiers(weekly, t=ref_week_idx, trailing_weeks=52).reindex(weekly.columns).fillna("C")
    dev_skus: list[str] = []
    holdout_skus: list[str] = []
    for tier in ("A", "B", "C"):
        t_skus = sorted(tiers.index[tiers == tier].tolist())
        perm = rng.permutation(len(t_skus))
        mid = len(t_skus) // 2
        dev_skus.extend([t_skus[i] for i in perm[:mid]])
        holdout_skus.extend([t_skus[i] for i in perm[mid:]])
    return sorted(dev_skus), sorted(holdout_skus)


def compute_segmented_capped_safety_stock(
    cal_residuals: pd.DataFrame,
    smooth_matrix: np.ndarray,
    sku_to_idx: dict[str, int],
    decision_origin: int,
    tiers_at_origin: pd.Series,
    trailing_mean_at_origin: np.ndarray,
    skus: list[str],
    horizons: list[int],
    *,
    service_level: float = 0.95,
    min_scale: float = 2.0,
    max_ss_weeks: float = 6.0,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray]:
    """Segment SKUs by intermittency (zero_week_share <= 0.30 vs > 0.30) and cap SS at max_ss_weeks."""
    max_t = smooth_matrix.shape[0] - 1
    smooth_mask = smooth_matrix[min(max(decision_origin, 0), max_t)]
    closed_cal = cal_residuals.loc[cal_residuals["window_end"] <= decision_origin]

    if not closed_cal.empty:
        cal_origins = np.clip(closed_cal["cal_origin"].to_numpy(dtype=int), 0, max_t)
        cal_sku_idx = closed_cal["sku"].map(sku_to_idx).fillna(-1).to_numpy(dtype=int)
        valid_idx = cal_sku_idx >= 0
        is_smooth_cal = np.zeros(len(closed_cal), dtype=bool)
        is_smooth_cal[valid_idx] = smooth_matrix[cal_origins[valid_idx], cal_sku_idx[valid_idx]]
        re_scaled = closed_cal["raw_error"].to_numpy(dtype=float) / np.maximum(
            closed_cal["scale"].to_numpy(dtype=float), min_scale
        )
        cal_h = closed_cal["horizon"].to_numpy(dtype=int)
        cal_tier = closed_cal["tier"].to_numpy()
    else:
        cal_h = np.array([], dtype=int)
        cal_tier = np.array([], dtype=object)
        is_smooth_cal = np.array([], dtype=bool)
        re_scaled = np.array([], dtype=float)

    tier_arr = tiers_at_origin.reindex(skus).to_numpy()
    tr_mean_arr = np.asarray(trailing_mean_at_origin, dtype=float)
    sku_scale = np.maximum(tr_mean_arr, min_scale)
    ss_cap = max_ss_weeks * np.maximum(tr_mean_arr, 0.0)

    ss_by_h: dict[int, np.ndarray] = {}
    capped_by_h: dict[int, np.ndarray] = {}
    for h in horizons:
        h_mask = cal_h == h
        ss_h = np.zeros(len(skus), dtype=float)
        cap_h = np.zeros(len(skus), dtype=bool)
        for tier in ("A", "B", "C"):
            t_mask = h_mask & (cal_tier == tier)
            for smooth_flag in (True, False):
                mask = (tier_arr == tier) & (smooth_mask == smooth_flag)
                if not mask.any():
                    continue
                if service_level <= 0.0:
                    q_val = 0.0
                else:
                    errs = re_scaled[t_mask & (is_smooth_cal == smooth_flag)]
                    if len(errs) < 20:
                        errs = re_scaled[t_mask]
                    q_val = float(np.quantile(errs, service_level)) if len(errs) > 0 else 0.0
                raw_ss = np.maximum(0.0, q_val * sku_scale[mask])
                cap_h[mask] = (raw_ss > ss_cap[mask] + 1e-9) & (ss_cap[mask] > 0.0)
                ss_h[mask] = np.minimum(raw_ss, ss_cap[mask])
        ss_by_h[h] = ss_h
        capped_by_h[h] = cap_h
    return ss_by_h, capped_by_h, smooth_mask


def precompute_lgb_cache(
    weekly: pd.DataFrame,
    is_closed: pd.Series,
    *,
    start_week_idx: int = 56,
    end_week_idx: int = 100,
    retrain_every: int = 4,
    horizons: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7),
) -> dict[int, dict[int, np.ndarray]]:
    """Precompute periodic LightGBM forecasts across all SKUs once."""
    values = weekly.to_numpy(dtype=float)
    closed_arr = is_closed.to_numpy(dtype=bool)
    h_list = list(horizons)
    cache: dict[int, dict[int, np.ndarray]] = {}
    last_fit = -999
    last_preds: dict[int, np.ndarray] | None = None
    for t in range(start_week_idx, end_week_idx + 1):
        decision_t = t + 1
        if last_preds is None or (decision_t - last_fit) >= retrain_every:
            last_preds = fit_predict(
                values,
                closed_arr,
                origin=decision_t,
                train_horizons=h_list,
                predict_horizons=h_list,
                objective="tweedie",
                week_index=weekly.index,
            )
            last_fit = decision_t
        cache[decision_t] = last_preds
    return cache


def run_policy_replay(
    weekly: pd.DataFrame,
    is_closed: pd.Series,
    supplier_terms: pd.DataFrame,
    initial_stock_levels: pd.DataFrame,
    *,
    start_week_idx: int = 56,
    end_week_idx: int = 100,
    warmup_open_weeks: int = 6,
    policy_mode: str = "ma13_flat_buffer",
    knob_value: float | None = None,
    intermittent_mode: str = "standard",
    order_cycle_weeks: float = 1.0,
    cal_df: pd.DataFrame | None = None,
    lgb_cache: dict[int, dict[int, np.ndarray]] | None = None,
    smooth_matrix: np.ndarray | None = None,
    eval_skus: list[str] | None = None,
    subset_label: str = "all",
    seed: int = 42,
    retrain_every: int = 4,
) -> ReplayMetrics:
    """Replay weekly ordering and lost-sales fulfillment, scoring open weeks after `warmup_open_weeks`.

    `intermittent_mode` controls behavior for SKUs with trailing 26w zero-week share > 0.30:
      - 'standard': same policy logic as smooth SKUs
      - 'no_reorder_flag': suppress automatic reorders on intermittent SKUs and raise dead-stock review flags
      - 'min_max_lumpy': (s, S) shelf-presence rule for active intermittent SKUs (reorder at net_inv < s, up to S)
    """
    all_skus = list(weekly.columns)
    all_sku_to_idx = {s: i for i, s in enumerate(all_skus)}

    if eval_skus is None:
        skus = all_skus
        col_indices = np.arange(len(all_skus), dtype=int)
    else:
        skus = [s for s in eval_skus if s in all_sku_to_idx]
        col_indices = np.array([all_sku_to_idx[s] for s in skus], dtype=int)

    n_skus = len(skus)
    values = weekly.to_numpy(dtype=float)[:, col_indices]
    closed_arr = is_closed.to_numpy(dtype=bool)

    if smooth_matrix is None:
        full_sm = build_smooth_matrix(weekly, is_closed)
        sm_sub = full_sm[:, col_indices]
    else:
        sm_sub = smooth_matrix[:, col_indices]

    sub_sku_to_idx = {s: i for i, s in enumerate(skus)}

    terms = supplier_terms.drop_duplicates(subset=["stock_code"], keep="last").set_index("stock_code").reindex(skus)
    init_stk = initial_stock_levels.drop_duplicates(subset=["stock_code"], keep="last").set_index("stock_code").reindex(skus)

    lead_days = terms["lead_time_days"].fillna(7).to_numpy(dtype=int)
    lead_weeks = np.array([max(1, int(math.ceil(d / 7.0))) for d in lead_days], dtype=int)
    prot_weeks = np.array([protection_weeks(int(d), review_weeks=1) for d in lead_days], dtype=int)
    moqs = np.maximum(terms["moq"].fillna(1).to_numpy(dtype=int), 1)
    unit_costs = terms["unit_cost"].fillna(0.0).to_numpy(dtype=float)

    on_hand = init_stk["on_hand"].fillna(0).to_numpy(dtype=float).copy()
    pipeline: list[tuple[int, int, int]] = []

    horizons = [1, 2, 3, 4, 5, 6, 7]
    local_lgb: dict[int, np.ndarray] | None = None
    last_fit_week = -999

    open_weeks_seen = 0
    scored_weeks = 0
    total_demand = 0.0
    total_shipped = 0.0
    stockout_sku_weeks = 0
    active_sku_weeks = 0
    stockout_smooth_weeks = 0
    active_smooth_weeks = 0
    stockout_interm_weeks = 0
    active_interm_weeks = 0

    weekly_stock_values: list[float] = []
    weekly_stock_interm_values: list[float] = []
    weekly_on_hand_units: list[float] = []
    total_po_lines = 0
    po_lines_interm = 0
    dead_stock_flags = 0
    total_ordered_units = 0
    total_po_spend = 0.0

    cap_eval_all = 0
    cap_hit_all = 0
    cap_eval_smooth = 0
    cap_hit_smooth = 0
    cap_eval_interm = 0
    cap_hit_interm = 0

    max_sm_t = sm_sub.shape[0] - 1

    for t in range(start_week_idx, end_week_idx + 1):
        # 1. Receive POs arriving on or before week t
        remaining_pipeline: list[tuple[int, int, int]] = []
        for arr_w, sku_i, qty in pipeline:
            if arr_w <= t:
                on_hand[sku_i] += qty
            else:
                remaining_pipeline.append((arr_w, sku_i, qty))
        pipeline = remaining_pipeline

        is_scored_week = False
        # 2. Fulfill week t demand (skip closed weeks where store is shut)
        if not closed_arr[t]:
            open_weeks_seen += 1
            demand_t = values[t]
            shipped_t = np.minimum(on_hand, demand_t)
            on_hand = np.maximum(0.0, on_hand - shipped_t)

            if open_weeks_seen > warmup_open_weeks:
                is_scored_week = True
                scored_weeks += 1
                total_demand += float(demand_t.sum())
                total_shipped += float(shipped_t.sum())
                dem_pos = demand_t > 0
                so_mask = dem_pos & (shipped_t < demand_t - 1e-9)

                active_sku_weeks += int(dem_pos.sum())
                stockout_sku_weeks += int(so_mask.sum())

                sm_t = sm_sub[min(max(t, 0), max_sm_t)]
                active_smooth_weeks += int((dem_pos & sm_t).sum())
                stockout_smooth_weeks += int((so_mask & sm_t).sum())
                active_interm_weeks += int((dem_pos & (~sm_t)).sum())
                stockout_interm_weeks += int((so_mask & (~sm_t)).sum())

                weekly_stock_values.append(float((on_hand * unit_costs).sum()))
                weekly_stock_interm_values.append(float((on_hand[~sm_t] * unit_costs[~sm_t]).sum()))
                weekly_on_hand_units.append(float(on_hand.sum()))

        # 3. Compute in-transit on_order after week t
        on_order = np.zeros(n_skus, dtype=int)
        for arr_w, sku_i, qty in pipeline:
            on_order[sku_i] += qty
        net_inv = on_hand + on_order

        # 4. Compute Reorder Point (ROP) per policy
        decision_t = t + 1
        tr_mean, _ = trailing_open_stats(values, closed_arr, t=decision_t, window=13)
        ma4_rate, _ = trailing_open_stats(values, closed_arr, t=decision_t, window=4)
        tiers = origin_tiers(weekly.iloc[:, col_indices], t=decision_t, trailing_weeks=52).reindex(skus).fillna("C")
        tier_arr = tiers.to_numpy()
        sm_dec = sm_sub[min(max(decision_t, 0), max_sm_t)]

        if policy_mode == "naive_rop":
            mult = float(knob_value) if knob_value is not None else 2.0
            knob_lbl = f"{mult:.1f}w_rop"
            rop = mult * tr_mean
        elif policy_mode == "ma13_flat_buffer":
            buf_w = float(knob_value) if knob_value is not None else 1.0
            knob_lbl = f"+{buf_w:.1f}w_buf"
            rop = (prot_weeks + buf_w) * tr_mean
        elif policy_mode in {"copilot_v2_frozen", "oracle_perfect_fcst"}:
            sl = float(knob_value) if knob_value is not None else 0.90
            knob_lbl = f"buf={sl:.2f}"
            if policy_mode == "oracle_perfect_fcst":
                fcsts_by_h = {
                    h: values[decision_t : min(decision_t + h, len(values))].sum(axis=0)
                    for h in horizons
                }
            else:
                if lgb_cache is not None and decision_t in lgb_cache:
                    preds_t = {h: lgb_cache[decision_t][h][col_indices] for h in horizons}
                else:
                    if local_lgb is None or (decision_t - last_fit_week) >= retrain_every:
                        local_lgb = fit_predict(
                            values,
                            closed_arr,
                            origin=decision_t,
                            train_horizons=h_list if (h_list := horizons) else horizons,
                            predict_horizons=horizons,
                            objective="tweedie",
                            week_index=weekly.index,
                        )
                        last_fit_week = decision_t
                    preds_t = local_lgb

                fcsts_by_h = {
                    h: np.where(tier_arr == "A", preds_t[h], ma4_rate * float(h))
                    for h in horizons
                }

            assert cal_df is not None, "cal_df required for copilot / oracle policies"
            ss_by_h, capped_by_h, smooth_mask = compute_segmented_capped_safety_stock(
                cal_df,
                sm_sub,
                sub_sku_to_idx,
                decision_origin=decision_t,
                tiers_at_origin=tiers,
                trailing_mean_at_origin=tr_mean,
                skus=skus,
                horizons=horizons,
                service_level=sl,
                min_scale=2.0,
                max_ss_weeks=6.0,
            )
            if is_scored_week:
                active_ab = (tier_arr != "C") & (tr_mean > 0)
                for i in np.where(active_ab)[0]:
                    h_i = int(prot_weeks[i])
                    is_cap = bool(capped_by_h[h_i][i])
                    cap_eval_all += 1
                    cap_hit_all += int(is_cap)
                    if smooth_mask[i]:
                        cap_eval_smooth += 1
                        cap_hit_smooth += int(is_cap)
                    else:
                        cap_eval_interm += 1
                        cap_hit_interm += int(is_cap)

            rop = np.zeros(n_skus, dtype=float)
            for i in range(n_skus):
                if tier_arr[i] == "C":
                    rop[i] = 2.0 * tr_mean[i]
                else:
                    h_i = int(prot_weeks[i])
                    rop[i] = float(fcsts_by_h[h_i][i]) + float(ss_by_h[h_i][i])
        else:
            raise ValueError(f"Unknown policy_mode: {policy_mode}")

        # 5. Apply unified deadband + explicit intermittent-SKU rule
        order_up_to = np.where(
            tier_arr == "C",
            np.maximum(rop, (2.0 + float(order_cycle_weeks)) * tr_mean),
            rop + float(order_cycle_weeks) * tr_mean,
        )
        trigger = (rop > 0.0) & (net_inv <= rop)
        raw_qty = np.where(trigger, np.maximum(0.0, order_up_to - net_inv), 0.0)

        interm_mask = ~sm_dec
        if intermittent_mode == "no_reorder_flag":
            if is_scored_week:
                dead_stock_flags += int((interm_mask & (net_inv == 0) & (tr_mean > 0)).sum())
            raw_qty = np.where(interm_mask, 0.0, raw_qty)
        elif intermittent_mode == "min_max_lumpy":
            # Keep minimal 1-MOQ shelf presence for intermittent SKUs with positive 13w demand:
            # trigger when net_inv < s (moq), order up to S = max(2 * moq, ceil(2w * tr_mean))
            s_min = moqs.astype(float)
            S_max = np.maximum(2.0 * moqs.astype(float), np.ceil(2.0 * tr_mean))
            lumpy_trig = interm_mask & (tr_mean > 0.0) & (net_inv < s_min)
            lumpy_qty = np.where(lumpy_trig, np.maximum(0.0, S_max - net_inv), 0.0)
            raw_qty = np.where(interm_mask, lumpy_qty, raw_qty)
        elif intermittent_mode != "standard":
            raise ValueError(f"Unknown intermittent_mode: {intermittent_mode}")

        order_qty = np.array([round_up_to_moq(raw_qty[i], int(moqs[i])) for i in range(n_skus)], dtype=int)

        # 6. Place orders into pipeline
        for i in range(n_skus):
            q = int(order_qty[i])
            if q > 0:
                pipeline.append((t + int(lead_weeks[i]), i, q))
                if is_scored_week:
                    total_po_lines += 1
                    if interm_mask[i]:
                        po_lines_interm += 1
                    total_ordered_units += q
                    total_po_spend += q * float(unit_costs[i])

    fill_rate = (total_shipped / total_demand) if total_demand > 0 else 1.0
    stockout_rate = (stockout_sku_weeks / active_sku_weeks) if active_sku_weeks > 0 else 0.0
    so_smooth_rate = (stockout_smooth_weeks / active_smooth_weeks) if active_smooth_weeks > 0 else 0.0
    so_interm_rate = (stockout_interm_weeks / active_interm_weeks) if active_interm_weeks > 0 else 0.0
    return ReplayMetrics(
        policy_name=policy_mode,
        knob_label=knob_lbl,
        intermittent_mode=intermittent_mode,
        deadband_weeks=float(order_cycle_weeks),
        warmup_weeks_skipped=warmup_open_weeks,
        seed=seed,
        sku_subset=subset_label,
        weeks_scored=scored_weeks,
        total_demand_units=total_demand,
        total_shipped_units=total_shipped,
        unit_fill_rate=fill_rate,
        sku_week_stockouts=stockout_sku_weeks,
        stockout_week_rate=stockout_rate,
        stockout_rate_smooth=so_smooth_rate,
        stockout_rate_intermittent=so_interm_rate,
        avg_on_hand_units=float(np.mean(weekly_on_hand_units)) if weekly_on_hand_units else 0.0,
        avg_stock_value_gbp=float(np.mean(weekly_stock_values)) if weekly_stock_values else 0.0,
        avg_stock_value_interm_gbp=float(np.mean(weekly_stock_interm_values)) if weekly_stock_interm_values else 0.0,
        total_po_lines=total_po_lines,
        po_lines_interm=po_lines_interm,
        dead_stock_flags_raised=dead_stock_flags,
        total_ordered_units=total_ordered_units,
        total_po_spend_gbp=total_po_spend,
        cap_bind_pct_all=(100.0 * cap_hit_all / cap_eval_all) if cap_eval_all > 0 else 0.0,
        cap_bind_pct_smooth=(100.0 * cap_hit_smooth / cap_eval_smooth) if cap_eval_smooth > 0 else 0.0,
        cap_bind_pct_intermittent=(100.0 * cap_hit_interm / cap_eval_interm) if cap_eval_interm > 0 else 0.0,
    )
