"""Reusable recursive multi-step forecasting engine for store-item demand."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

from src.evaluation.model_selection import (
    CONFIG_JSON_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)

REQUIRED_HISTORY_DAYS = 28


def load_selected_model_config(config_path: Path = CONFIG_JSON_PATH) -> dict[str, Any]:
    """Load and validate the Stage 1 selected model configuration JSON.

    Args:
        config_path: Path to ``selected_model_config.json``.

    Returns:
        Parsed configuration dictionary after asserting feature-order parity.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Selected model config not found at {config_path}.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError(
            "Selected model config feature_columns do not match Stage 1 FEATURE_COLUMNS: "
            f"{config.get('feature_columns')} != {FEATURE_COLUMNS}"
        )
    if config.get("target_column") != TARGET_COLUMN:
        raise ValueError(
            f"Unexpected target_column in config: {config.get('target_column')} != {TARGET_COLUMN}"
        )
    return config


def build_selected_estimator(
    config: dict[str, Any],
) -> xgb.XGBRegressor | RandomForestRegressor:
    """Instantiate an unfitted estimator from the Stage 1 model configuration."""
    family = config["estimator_family"]
    params = dict(config["parameters"])
    if family == "XGBRegressor":
        return xgb.XGBRegressor(**params)
    if family == "RandomForestRegressor":
        return RandomForestRegressor(**params)
    raise ValueError(f"Unsupported estimator_family in config: {family}")


def build_calendar_features(forecast_date: pd.Timestamp) -> dict[str, int]:
    """Compute calendar predictors matching Week 1/2 feature engineering."""
    ts = pd.Timestamp(forecast_date)
    day_of_week = int(ts.day_of_week)
    return {
        "year": int(ts.year),
        "month": int(ts.month),
        "day": int(ts.day),
        "day_of_week": day_of_week,
        "week_of_year": int(ts.isocalendar().week),
        "quarter": int(ts.quarter),
        "is_weekend": 1 if day_of_week >= 5 else 0,
    }


def build_step_features(
    series_keys: pd.DataFrame,
    sales_history: np.ndarray,
    forecast_date: pd.Timestamp,
) -> pd.DataFrame:
    """Construct the exact 15-feature matrix for one future date across series.

    Args:
        series_keys: DataFrame with ``store`` and ``item`` columns aligned to rows
            of ``sales_history``.
        sales_history: 2D float array of shape ``(n_series, history_len)`` where
            columns are chronologically ordered daily values ending at ``t - 1``.
        forecast_date: Target date ``t`` being predicted.

    Returns:
        DataFrame with columns in exact ``FEATURE_COLUMNS`` order.
    """
    if sales_history.ndim != 2 or sales_history.shape[1] < REQUIRED_HISTORY_DAYS:
        raise ValueError(
            f"sales_history must be 2D with at least {REQUIRED_HISTORY_DAYS} trailing days; "
            f"got shape {sales_history.shape}."
        )
    if len(series_keys) != sales_history.shape[0]:
        raise ValueError(
            f"Row count mismatch between series_keys ({len(series_keys)}) "
            f"and sales_history ({sales_history.shape[0]})."
        )

    cal = build_calendar_features(forecast_date)
    n_series = sales_history.shape[0]

    feature_data: dict[str, Any] = {
        "store": series_keys["store"].to_numpy(dtype=np.int64),
        "item": series_keys["item"].to_numpy(dtype=np.int64),
        "year": np.full(n_series, cal["year"], dtype=np.int64),
        "month": np.full(n_series, cal["month"], dtype=np.int64),
        "day": np.full(n_series, cal["day"], dtype=np.int64),
        "day_of_week": np.full(n_series, cal["day_of_week"], dtype=np.int64),
        "week_of_year": np.full(n_series, cal["week_of_year"], dtype=np.int64),
        "quarter": np.full(n_series, cal["quarter"], dtype=np.int64),
        "is_weekend": np.full(n_series, cal["is_weekend"], dtype=np.int64),
        "lag_1": sales_history[:, -1],
        "lag_7": sales_history[:, -7],
        "lag_14": sales_history[:, -14],
        "lag_28": sales_history[:, -28],
        "rolling_mean_7": sales_history[:, -7:].mean(axis=1),
        "rolling_mean_28": sales_history[:, -28:].mean(axis=1),
    }
    return pd.DataFrame(feature_data, columns=FEATURE_COLUMNS)


def prepare_series_history(
    history_df: pd.DataFrame,
    forecast_origin: str | pd.Timestamp,
    series_filter: Iterable[tuple[int, int]] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, pd.Timestamp]:
    """Validate and extract the trailing 28-day history matrix up to forecast_origin.

    Only observations with ``date <= forecast_origin`` are retained so future actual
    sales can never enter recursive feature construction.
    """
    required_cols = {"date", "store", "item", "sales"}
    missing_cols = required_cols - set(history_df.columns)
    if missing_cols:
        raise ValueError(f"history_df is missing required columns: {sorted(missing_cols)}")
    if history_df.empty:
        raise ValueError("history_df is empty; cannot prepare recursive forecasting history.")

    origin_ts = pd.Timestamp(forecast_origin)
    window_start = origin_ts - pd.Timedelta(days=REQUIRED_HISTORY_DAYS - 1)

    df = history_df[["date", "store", "item", "sales"]].copy()
    df["date"] = pd.to_datetime(df["date"])

    # Strictly exclude any observations after forecast_origin.
    df = df[(df["date"] >= window_start) & (df["date"] <= origin_ts)]
    if df.empty:
        raise ValueError(
            f"No historical observations found in required 28-day window "
            f"[{window_start.date()} .. {origin_ts.date()}]."
        )

    if df[["date", "store", "item", "sales"]].isna().any().any():
        raise ValueError("Missing/NaN values found in required 28-day history window.")
    if (df["sales"] < 0).any():
        raise ValueError("Negative sales values found in historical window.")
    if df.duplicated(subset=["store", "item", "date"]).any():
        raise ValueError("Duplicate (store, item, date) rows found in history window.")

    expected_dates = pd.date_range(window_start, origin_ts, freq="D")
    pivoted = (
        df.pivot(index=["store", "item"], columns="date", values="sales")
        .sort_index()
        .reindex(columns=expected_dates)
    )

    if series_filter is not None:
        filter_list = sorted({(int(s), int(i)) for s, i in series_filter})
        if not filter_list:
            raise ValueError("series_filter cannot be empty when provided.")
        requested_index = pd.MultiIndex.from_tuples(filter_list, names=["store", "item"])
        pivoted = pivoted.reindex(index=requested_index)

    if pivoted.empty:
        raise ValueError("No store-item series available after filtering.")

    incomplete_mask = pivoted.isna().any(axis=1)
    if incomplete_mask.any():
        bad_series = pivoted.index[incomplete_mask].tolist()[:5]
        raise ValueError(
            f"Insufficient or gapped 28-day history ending {origin_ts.date()} for "
            f"{int(incomplete_mask.sum())} series (examples: {bad_series})."
        )

    series_keys = pivoted.index.to_frame(index=False)
    sales_history = pivoted.to_numpy(dtype=np.float64)
    return series_keys, sales_history, origin_ts


def recursive_forecast(
    model: Any,
    history_df: pd.DataFrame,
    forecast_origin: str | pd.Timestamp,
    horizon: int,
    model_name: str = "selected_model",
    series_filter: Iterable[tuple[int, int]] | None = None,
    clip_negative: bool = True,
) -> pd.DataFrame:
    """Generate multi-step recursive demand forecasts independently per store-item.

    At each step ``h = 1 .. horizon``, calendar features and lag/rolling features
    are computed from historical observations up to ``forecast_origin`` plus prior
    model predictions for ``1 .. h - 1``. Predictions are clipped at 0.0 by default
    because unit demand cannot be negative, and each clipped prediction is appended
    to the internal history buffer before computing step ``h + 1``.

    Args:
        model: Fitted regressor implementing ``predict(X)``.
        history_df: Historical observations containing ``date, store, item, sales``.
        forecast_origin: Last observed date ``T0``; forecasts cover ``T0 + 1 .. T0 + horizon``.
        horizon: Number of future daily steps to forecast (must be >= 1).
        model_name: Identifier written to the output ``model_name`` column.
        series_filter: Optional iterable of ``(store, item)`` pairs to forecast.
        clip_negative: Whether to clip negative predictions at 0.0.

    Returns:
        DataFrame sorted by ``["date", "store", "item"]`` with columns:
        ``forecast_origin, date, store, item, step_ahead, predicted_sales,
        model_name, clipped_at_zero``.
    """
    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError(f"horizon must be a positive integer; got {horizon!r}.")

    series_keys, sales_history, origin_ts = prepare_series_history(
        history_df=history_df,
        forecast_origin=forecast_origin,
        series_filter=series_filter,
    )

    step_frames: list[pd.DataFrame] = []
    origin_str = origin_ts.strftime("%Y-%m-%d")

    for step in range(1, int(horizon) + 1):
        forecast_date = origin_ts + pd.Timedelta(days=step)
        X_step = build_step_features(series_keys, sales_history, forecast_date)

        raw_preds = np.asarray(model.predict(X_step), dtype=np.float64)
        if raw_preds.shape != (len(series_keys),):
            raise ValueError(
                f"Model predict returned unexpected shape {raw_preds.shape}; "
                f"expected ({len(series_keys)},)."
            )
        if not np.all(np.isfinite(raw_preds)):
            raise ValueError(f"Non-finite predictions encountered at step {step} ({forecast_date.date()}).")

        clipped_flags = raw_preds < 0.0
        preds = np.clip(raw_preds, 0.0, None) if clip_negative else raw_preds

        # Append step predictions so subsequent steps consume predicted history only.
        sales_history = np.concatenate([sales_history, preds[:, None]], axis=1)

        step_frames.append(
            pd.DataFrame(
                {
                    "forecast_origin": origin_str,
                    "date": forecast_date,
                    "store": series_keys["store"].to_numpy(dtype=np.int64),
                    "item": series_keys["item"].to_numpy(dtype=np.int64),
                    "step_ahead": step,
                    "predicted_sales": preds,
                    "model_name": model_name,
                    "clipped_at_zero": clipped_flags,
                }
            )
        )

    result = pd.concat(step_frames, ignore_index=True)
    result = result.sort_values(["date", "store", "item"]).reset_index(drop=True)
    return result
