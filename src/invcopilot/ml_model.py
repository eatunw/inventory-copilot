"""Global LightGBM demand forecaster predicting 4-week lead-time totals."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "roll_mean_4",
    "roll_mean_13",
    "roll_mean_26",
    "ly_4w_total",
    "yoy_ratio_13",
    "week_of_year",
    "zero_week_share",
    "weeks_since_first_sale",
    "weeks_since_last_sale",
    "is_left_censored",
]


def build_features_at_week(
    values: np.ndarray,
    is_closed: np.ndarray,
    t: int,
    horizon: int = 4,
    week_index: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Build strictly leak-free features for all SKUs at decision week index `t`.

    Every feature reads exclusively from `values[:t]` and `is_closed[:t]`.
    Where year-ago history is unavailable or zero, features are left as `np.nan`.
    """
    hist = np.asarray(values[:t], dtype=float)
    closed_hist = np.asarray(is_closed[:t], dtype=bool)
    open_hist = hist[~closed_hist]  # (n_open_weeks, n_skus)
    n_open, n_skus = open_hist.shape

    def _recent_open_slice(k: int) -> np.ndarray:
        return open_hist[-k:] if n_open >= k else open_hist

    # 1. Lags 1..4 and rolling means (4, 13, 26) over open weeks strictly before t
    lag_1 = open_hist[-1] if n_open >= 1 else np.full(n_skus, np.nan)
    lag_2 = open_hist[-2] if n_open >= 2 else np.full(n_skus, np.nan)
    lag_3 = open_hist[-3] if n_open >= 3 else np.full(n_skus, np.nan)
    lag_4 = open_hist[-4] if n_open >= 4 else np.full(n_skus, np.nan)

    roll_mean_4 = _recent_open_slice(4).mean(axis=0) if n_open else np.full(n_skus, np.nan)
    roll_mean_13 = _recent_open_slice(13).mean(axis=0) if n_open else np.full(n_skus, np.nan)
    roll_mean_26 = _recent_open_slice(26).mean(axis=0) if n_open else np.full(n_skus, np.nan)

    # 2. Year-ago 4-week total and 13-week YoY ratio (NaN when unavailable or zero)
    if t >= 52:
        ly_slice = hist[t - 52 : min(t, t - 52 + horizon)]
        ly_closed = closed_hist[t - 52 : min(t, t - 52 + horizon)]
        ly_open = ly_slice[~ly_closed]
        if len(ly_open) > 0:
            ly_4w_total = ly_open.mean(axis=0) * horizon
        else:
            ly_4w_total = np.full(n_skus, np.nan)
    else:
        ly_4w_total = np.full(n_skus, np.nan)

    if t >= 65 and n_open >= 13:
        ly13_slice = hist[t - 65 : t - 52]
        ly13_closed = closed_hist[t - 65 : t - 52]
        ly13_open = ly13_slice[~ly13_closed]
        if len(ly13_open) > 0:
            ly_13_mean = ly13_open.mean(axis=0)
            recent_13_mean = open_hist[-13:].mean(axis=0)
            raw_ratio = np.divide(
                recent_13_mean,
                ly_13_mean,
                out=np.full(n_skus, np.nan),
                where=ly_13_mean > 0,
            )
            yoy_ratio_13 = np.where(np.isnan(raw_ratio), np.nan, np.clip(raw_ratio, 0.1, 5.0))
        else:
            yoy_ratio_13 = np.full(n_skus, np.nan)
    else:
        yoy_ratio_13 = np.full(n_skus, np.nan)

    # 3. Calendar & SKU lifecycle features (computed strictly inside hist = values[:t])
    woy = int(week_index[t].isocalendar().week) if week_index is not None else int((t % 52) + 1)

    has_sales_open = (open_hist > 0).any(axis=0)
    first_open_idx = np.where(has_sales_open, (open_hist > 0).argmax(axis=0), n_open)
    active_span = np.maximum(n_open - first_open_idx, 1)

    row_grid = np.arange(n_open)[:, None]
    post_launch_mask = row_grid >= first_open_idx[None, :]
    zero_post_launch = ((open_hist == 0) & post_launch_mask).sum(axis=0)
    zero_week_share = np.where(has_sales_open, zero_post_launch / active_span, np.nan)

    has_any_hist = (hist > 0).any(axis=0)
    first_any_idx = np.where(has_any_hist, (hist > 0).argmax(axis=0), t)
    weeks_since_first_sale = np.where(has_any_hist, (t - first_any_idx).astype(float), np.nan)

    rev_pos = hist[::-1] > 0
    steps_back = np.argmax(rev_pos, axis=0)
    weeks_since_last_sale = np.where(has_any_hist, steps_back.astype(float), np.nan)

    # Flag SKUs whose first observed sale occurred within the first 13 weeks (left-censored age)
    is_left_censored = (has_any_hist & (first_any_idx < 13)).astype(float)

    return pd.DataFrame(
        {
            "lag_1": lag_1,
            "lag_2": lag_2,
            "lag_3": lag_3,
            "lag_4": lag_4,
            "roll_mean_4": roll_mean_4,
            "roll_mean_13": roll_mean_13,
            "roll_mean_26": roll_mean_26,
            "ly_4w_total": ly_4w_total,
            "yoy_ratio_13": yoy_ratio_13,
            "week_of_year": woy,
            "zero_week_share": zero_week_share,
            "weeks_since_first_sale": weeks_since_first_sale,
            "weeks_since_last_sale": weeks_since_last_sale,
            "is_left_censored": is_left_censored,
        }
    )


def build_training_set(
    values: np.ndarray,
    is_closed: np.ndarray,
    origin: int,
    horizon: int = 4,
    min_train_history: int = 26,
    week_index: pd.DatetimeIndex | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Assemble strictly leak-free training rows (X, y) for forecast origin `origin`."""
    closed_arr = np.asarray(is_closed, dtype=bool)
    max_t_prime = origin - horizon  # guarantees t' + horizon <= origin

    X_parts: list[pd.DataFrame] = []
    y_parts: list[np.ndarray] = []

    for t_prime in range(min_train_history, max_t_prime + 1):
        if closed_arr[t_prime : t_prime + horizon].any():
            continue

        launched_mask = (values[:t_prime] > 0).any(axis=0)
        if not launched_mask.any():
            continue

        feats = build_features_at_week(
            values[:origin],
            closed_arr[:origin],
            t=t_prime,
            horizon=horizon,
            week_index=week_index[:origin] if week_index is not None else None,
        )
        target_4w = values[t_prime : t_prime + horizon].sum(axis=0)

        X_parts.append(feats.loc[launched_mask])
        y_parts.append(target_4w[launched_mask])

    if not X_parts:
        return pd.DataFrame(columns=FEATURE_COLS), np.empty(0, dtype=float)

    return pd.concat(X_parts, ignore_index=True), np.concatenate(y_parts)


def fit_predict(
    values: np.ndarray,
    is_closed: np.ndarray,
    origin: int,
    horizon: int = 4,
    *,
    objective: str = "regression_l1",
    tweedie_variance_power: float = 1.3,
    min_train_history: int = 26,
    feature_cols: list[str] | None = None,
    n_jobs: int = -1,
    week_index: pd.DatetimeIndex | None = None,
    return_train_rows: bool = False,
    return_importances: bool = False,
) -> np.ndarray | tuple:
    """Train LightGBM strictly on history <= `origin` and predict next `horizon`-week totals."""
    cols = feature_cols if feature_cols is not None else FEATURE_COLS
    closed_arr = np.asarray(is_closed, dtype=bool)
    hist_values = np.asarray(values[:origin], dtype=float)
    hist_closed = closed_arr[:origin]
    hist_index = week_index[:origin] if week_index is not None else None

    X_train, y_train = build_training_set(
        hist_values,
        hist_closed,
        origin=origin,
        horizon=horizon,
        min_train_history=min_train_history,
        week_index=hist_index,
    )
    n_train_rows = len(X_train)

    X_pred = build_features_at_week(
        hist_values,
        hist_closed,
        t=origin,
        horizon=horizon,
        week_index=week_index,
    )

    if n_train_rows == 0:
        preds = np.zeros(values.shape[1], dtype=float)
        if return_importances:
            return preds, 0, pd.Series(0.0, index=cols)
        return (preds, 0) if return_train_rows else preds

    params: dict = {
        "objective": objective,
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample_for_bin": 50000,
        "deterministic": True,
        "force_row_wise": True,
        "random_state": 42,
        "n_jobs": n_jobs,
        "verbose": -1,
    }
    if objective == "tweedie":
        params["tweedie_variance_power"] = tweedie_variance_power

    model = lgb.LGBMRegressor(**params)
    model.fit(X_train[cols], y_train)

    preds = np.clip(model.predict(X_pred[cols]), 0.0, None)
    if return_importances:
        imp = pd.Series(model.booster_.feature_importance(importance_type="gain"), index=cols)
        return preds, n_train_rows, imp
    return (preds, n_train_rows) if return_train_rows else preds
