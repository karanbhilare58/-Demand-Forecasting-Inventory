"""Forecast evaluation metrics and store/item breakdown helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import mean_absolute_error, mean_squared_error

BIAS_CONVENTION = "Mean(Predicted Sales - Actual Sales); positive=overprediction, negative=underprediction"


def compute_forecast_metrics(
    actual: ArrayLike,
    predicted: ArrayLike,
) -> dict[str, float | int]:
    """Compute MAE, RMSE, WAPE (%), and Forecast Bias for aligned arrays.

    Args:
        actual: Ground-truth sales values.
        predicted: Model-predicted sales values.

    Returns:
        Dictionary containing mae, rmse, wape, forecast_bias, n_samples,
        mean_actual, and mean_predicted.

    Raises:
        ValueError: If inputs are empty or have mismatched lengths.
    """
    y_true = np.asarray(actual, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)

    if y_true.size == 0:
        raise ValueError("Cannot compute forecast metrics on empty inputs.")
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch between actual {y_true.shape} and predicted {y_pred.shape}."
        )

    errors = y_pred - y_true
    abs_actual_sum = float(np.sum(np.abs(y_true)))
    wape = (
        float(np.sum(np.abs(errors)) / abs_actual_sum * 100.0)
        if abs_actual_sum > 0.0
        else float("nan")
    )

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "wape": wape,
        "forecast_bias": float(np.mean(errors)),
        "n_samples": int(y_true.size),
        "mean_actual": float(np.mean(y_true)),
        "mean_predicted": float(np.mean(y_pred)),
    }


def evaluate_by_group(
    df: pd.DataFrame,
    group_col: str,
    model_name: str,
    evaluation_type: str,
    split_name: str,
    actual_col: str = "sales",
    predicted_col: str = "predicted_sales",
) -> list[dict[str, Any]]:
    """Compute forecast metrics grouped by an entity column such as store or item.

    Args:
        df: DataFrame containing actuals, predictions, and the grouping column.
        group_col: Column name to group by (e.g., ``"store"`` or ``"item"``).
        model_name: Display name of the evaluated model.
        evaluation_type: Category label for the evaluation run.
        split_name: Name of the data partition or fold.
        actual_col: Column containing actual sales.
        predicted_col: Column containing predicted sales.

    Returns:
        List of structured metric dictionaries, sorted by ``group_col``.
    """
    rows: list[dict[str, Any]] = []
    for group_value, group_df in df.groupby(group_col, sort=True):
        metrics = compute_forecast_metrics(
            group_df[actual_col].to_numpy(),
            group_df[predicted_col].to_numpy(),
        )
        rows.append(
            {
                "evaluation_type": evaluation_type,
                "split_or_fold": split_name,
                "group_type": group_col,
                "group_id": str(group_value),
                "model": model_name,
                **metrics,
            }
        )
    return rows
