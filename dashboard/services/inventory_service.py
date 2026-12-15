"""Inventory risk service delegating validation and formulas to src.inventory."""

from __future__ import annotations

from typing import Any

import pandas as pd

from dashboard.services.data_loader import ensure_project_root

ensure_project_root()

from src.inventory.replenishment import (  # noqa: E402
    INPUT_COLUMNS,
    SNAPSHOT_DATE,
    ReplenishmentInputError,
    compute_replenishment_recommendations,
)


def inspect_template_status(template_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize the blank operational input template status."""
    operational_cols = ("on_hand", "on_order", "backorders", "lead_time_days", "service_level")
    blank_counts = {
        col: int(
            (
                template_df[col].isna()
                | (template_df[col].astype(str).str.strip() == "")
            ).sum()
        )
        for col in operational_cols
    }
    return {
        "row_count": int(len(template_df)),
        "unique_pairs": int(template_df[["store", "item"]].drop_duplicates().shape[0]),
        "snapshot_dates": sorted(template_df["inventory_snapshot_date"].astype(str).unique().tolist()),
        "blank_counts": blank_counts,
        "is_complete": all(cnt == 0 for cnt in blank_counts.values()),
    }


def evaluate_uploaded_inventory(
    uploaded_df: pd.DataFrame,
    history_df: pd.DataFrame | None,
    future_df: pd.DataFrame,
    require_all_series: bool = True,
) -> dict[str, Any]:
    """Validate uploaded operational inputs and compute replenishment via src.inventory."""
    if history_df is None or history_df.empty:
        return {
            "status": "missing_history",
            "error": (
                "Local historical daily sales (`data/processed/sales_cleaned.csv`) are required "
                "to compute sample demand standard deviation (ddof=1) up to 2017-12-31."
            ),
            "recommendations": None,
            "summary": None,
        }

    missing_cols = [c for c in INPUT_COLUMNS if c not in uploaded_df.columns]
    if missing_cols:
        return {
            "status": "invalid_inputs",
            "error": f"Uploaded CSV missing required columns: {missing_cols}.",
            "recommendations": None,
            "summary": None,
        }

    try:
        recommendations_df = compute_replenishment_recommendations(
            inputs_df=uploaded_df,
            history_df=history_df,
            forecasts_df=future_df,
            snapshot_date=SNAPSHOT_DATE,
            require_all_series=require_all_series,
        )
    except ReplenishmentInputError as exc:
        return {
            "status": "invalid_inputs",
            "error": str(exc),
            "recommendations": None,
            "summary": None,
        }

    at_risk_df = recommendations_df[
        recommendations_df["suggested_order_quantity"] > 0
    ].sort_values("suggested_order_quantity", ascending=False)

    summary = {
        "total_skus": int(len(recommendations_df)),
        "at_risk_skus": int(len(at_risk_df)),
        "covered_skus": int(len(recommendations_df) - len(at_risk_df)),
        "total_suggested_units": int(recommendations_df["suggested_order_quantity"].sum()),
        "total_lead_time_demand": float(recommendations_df["forecast_demand_lead_time"].sum()),
        "total_safety_stock": float(recommendations_df["safety_stock"].sum()),
    }

    return {
        "status": "ok",
        "error": None,
        "recommendations": recommendations_df,
        "at_risk": at_risk_df,
        "summary": summary,
    }
