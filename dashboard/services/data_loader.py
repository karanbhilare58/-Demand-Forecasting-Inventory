"""Repository-relative data loading, schema validation, and Streamlit caching."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_NOTICE = (
    "Historical benchmark forecast: January 1–28, 2018. "
    "Not live current-date predictions."
)


def ensure_project_root() -> Path:
    """Ensure the repository root is on sys.path for cross-platform imports."""
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return PROJECT_ROOT


ensure_project_root()

from src.inventory.replenishment import INPUT_COLUMNS, SNAPSHOT_DATE  # noqa: E402


def _read_validated_csv(
    path: Path,
    required_columns: set[str],
    date_columns: tuple[str, ...] = (),
    keep_default_na: bool = True,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    df = pd.read_csv(path, keep_default_na=keep_default_na)
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{path.name} is empty.")
    for col in date_columns:
        df[col] = pd.to_datetime(df[col])
    return df


def load_historical_sales(
    root_dir: Path = PROJECT_ROOT,
) -> tuple[pd.DataFrame | None, str]:
    """Load local historical sales if present; return availability notice if absent."""
    cleaned_path = root_dir / "data" / "processed" / "sales_cleaned.csv"
    raw_path = root_dir / "data" / "raw" / "train.csv"
    required = {"date", "store", "item", "sales"}

    if cleaned_path.exists():
        df = _read_validated_csv(cleaned_path, required, date_columns=("date",))
        return df, f"Loaded local cleaned history from `{cleaned_path.relative_to(root_dir)}` ({len(df):,} rows)."

    if raw_path.exists():
        df = _read_validated_csv(raw_path, required, date_columns=("date",))
        df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)
        return df, f"Loaded local raw training history from `{raw_path.relative_to(root_dir)}` ({len(df):,} rows)."

    return (
        None,
        "Local historical sales file (`data/processed/sales_cleaned.csv` or `data/raw/train.csv`) "
        "is not present in this workspace (excluded from Git). Showing sampled H1 2017 "
        "backtest actuals (3 × 28-day origins, 84 days) where applicable.",
    )


def load_historical_demand_stats(root_dir: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Load and validate committed precomputed historical demand std fallback table."""
    path = root_dir / "reports" / "historical_demand_stats.csv"
    required = {"store", "item", "daily_demand_std", "n_days", "cutoff_date"}
    df = _read_validated_csv(path, required)

    if df[list(required)].isna().any().any():
        raise ValueError("historical_demand_stats.csv contains missing/NaN values.")
    if df.duplicated(subset=["store", "item"]).any():
        raise ValueError("historical_demand_stats.csv contains duplicate (store, item) rows.")

    stds = df["daily_demand_std"].to_numpy(dtype=float)
    if not np.all(np.isfinite(stds)) or np.any(stds < 0.0):
        raise ValueError("historical_demand_stats.csv contains negative or non-finite daily_demand_std.")
    if (df["n_days"] < 2).any():
        raise ValueError("historical_demand_stats.csv contains n_days < 2.")
    if set(df["cutoff_date"].astype(str).unique()) != {SNAPSHOT_DATE}:
        raise ValueError(
            f"historical_demand_stats.csv cutoff_date must equal {SNAPSHOT_DATE}."
        )
    return df.sort_values(["store", "item"]).reset_index(drop=True)


def load_backtest_predictions_data(root_dir: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Load and validate historical recursive backtest predictions."""
    path = root_dir / "reports" / "recursive_backtest_predictions.csv"
    required = {
        "forecast_origin",
        "date",
        "store",
        "item",
        "step_ahead",
        "actual_sales",
        "predicted_sales",
        "forecast_error",
    }
    return _read_validated_csv(path, required, date_columns=("date",))


def load_future_forecasts_data(root_dir: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Load and validate January 1–28, 2018 historical benchmark future forecasts."""
    path = root_dir / "reports" / "future_forecasts.csv"
    required = {"date", "store", "item", "predicted_sales", "model_name", "step_ahead"}
    return _read_validated_csv(path, required, date_columns=("date",))


def load_model_evaluation_data(root_dir: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Load and validate Stage 1 model evaluation table."""
    path = root_dir / "reports" / "model_evaluation.csv"
    required = {
        "evaluation_type",
        "split_or_fold",
        "group_type",
        "group_id",
        "model",
        "mae",
        "rmse",
        "wape",
        "forecast_bias",
        "n_samples",
    }
    return _read_validated_csv(path, required)


def load_recursive_backtest_metrics_data(root_dir: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Load and validate Stage 2 cumulative 7/14/28-day backtest metrics."""
    path = root_dir / "reports" / "recursive_backtest_metrics.csv"
    required = {
        "aggregation_level",
        "forecast_origin",
        "horizon_days",
        "steps_included",
        "model_name",
        "mae",
        "rmse",
        "wape",
        "forecast_bias",
        "n_samples",
    }
    return _read_validated_csv(path, required)


def load_error_analysis_tables(root_dir: Path = PROJECT_ROOT) -> dict[str, pd.DataFrame]:
    """Load all five Stage 3 grouped error analysis CSV files."""
    reports_dir = root_dir / "reports"
    metric_cols = {"mae", "rmse", "wape", "forecast_bias", "n_samples"}
    specs = {
        "store": (reports_dir / "store_error_analysis.csv", {"store"} | metric_cols),
        "item": (reports_dir / "item_error_analysis.csv", {"item"} | metric_cols),
        "step": (reports_dir / "forecast_step_error_analysis.csv", {"step_ahead"} | metric_cols),
        "origin": (reports_dir / "forecast_origin_error_analysis.csv", {"forecast_origin"} | metric_cols),
        "store_item": (reports_dir / "store_item_error_analysis.csv", {"store", "item"} | metric_cols),
    }
    return {
        key: _read_validated_csv(path, required)
        for key, (path, required) in specs.items()
    }


def load_selected_model_config_data(root_dir: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Load Stage 1 selected model configuration JSON."""
    path = root_dir / "reports" / "selected_model_config.json"
    if not path.exists():
        raise FileNotFoundError(f"Selected model config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_replenishment_template_data(root_dir: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Load the 500-row blank operational input template."""
    path = root_dir / "data" / "templates" / "replenishment_inputs_template.csv"
    return _read_validated_csv(
        path,
        set(INPUT_COLUMNS),
        keep_default_na=False,
    )


# Streamlit-cached wrappers for UI pages
@st.cache_data(show_spinner=False)
def cached_historical_sales() -> tuple[pd.DataFrame | None, str]:
    return load_historical_sales(PROJECT_ROOT)


@st.cache_data(show_spinner=False)
def cached_historical_demand_stats() -> tuple[pd.DataFrame | None, str | None]:
    try:
        return load_historical_demand_stats(PROJECT_ROOT), None
    except (FileNotFoundError, ValueError) as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False)
def cached_backtest_predictions() -> pd.DataFrame:
    return load_backtest_predictions_data(PROJECT_ROOT)


@st.cache_data(show_spinner=False)
def cached_future_forecasts() -> pd.DataFrame:
    return load_future_forecasts_data(PROJECT_ROOT)


@st.cache_data(show_spinner=False)
def cached_model_evaluation() -> pd.DataFrame:
    return load_model_evaluation_data(PROJECT_ROOT)


@st.cache_data(show_spinner=False)
def cached_recursive_backtest_metrics() -> pd.DataFrame:
    return load_recursive_backtest_metrics_data(PROJECT_ROOT)


@st.cache_data(show_spinner=False)
def cached_error_analysis_tables() -> dict[str, pd.DataFrame]:
    return load_error_analysis_tables(PROJECT_ROOT)


@st.cache_data(show_spinner=False)
def cached_selected_model_config() -> dict[str, Any]:
    return load_selected_model_config_data(PROJECT_ROOT)


@st.cache_data(show_spinner=False)
def cached_replenishment_template() -> pd.DataFrame:
    return load_replenishment_template_data(PROJECT_ROOT)
