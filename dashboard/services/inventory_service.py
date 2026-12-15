"""Inventory risk service delegating validation and formulas to src.inventory."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from dashboard.services.data_loader import ensure_project_root

ensure_project_root()

from src.inventory.replenishment import (  # noqa: E402
    INPUT_COLUMNS,
    OUTPUT_COLUMNS,
    SNAPSHOT_DATE,
    ReplenishmentInputError,
    calculate_forecast_demand_lead_time,
    calculate_inventory_position,
    calculate_reorder_point,
    calculate_safety_stock,
    calculate_suggested_order_quantity,
    calculate_z_score,
    compute_replenishment_recommendations,
    validate_replenishment_inputs,
)

REQUIRED_STATS_COLUMNS: set[str] = {
    "store",
    "item",
    "daily_demand_std",
    "n_days",
    "cutoff_date",
}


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


def _validate_demand_stats_fallback(
    demand_stats_df: pd.DataFrame,
    required_series: set[tuple[int, int]],
    snapshot_date: str = SNAPSHOT_DATE,
) -> dict[tuple[int, int], float]:
    """Validate precomputed historical daily demand std fallback table."""
    missing = REQUIRED_STATS_COLUMNS - set(demand_stats_df.columns)
    if missing:
        raise ReplenishmentInputError(
            f"Committed historical demand stats missing required columns: {sorted(missing)}."
        )
    if demand_stats_df.empty:
        raise ReplenishmentInputError("Committed historical demand stats table is empty.")
    if demand_stats_df[list(REQUIRED_STATS_COLUMNS)].isna().any().any():
        raise ReplenishmentInputError("Committed historical demand stats contain missing/NaN values.")
    if demand_stats_df.duplicated(subset=["store", "item"]).any():
        raise ReplenishmentInputError("Committed historical demand stats contain duplicate (store, item) rows.")
    if set(demand_stats_df["cutoff_date"].astype(str).unique()) != {snapshot_date}:
        raise ReplenishmentInputError(
            f"Committed historical demand stats cutoff_date must equal {snapshot_date}."
        )
    if (demand_stats_df["n_days"] < 2).any():
        raise ReplenishmentInputError("Committed historical demand stats contain n_days < 2.")

    stds = demand_stats_df["daily_demand_std"].to_numpy(dtype=float)
    if not np.all(np.isfinite(stds)) or np.any(stds < 0.0):
        raise ReplenishmentInputError(
            "Committed historical demand stats contain negative or non-finite standard deviations."
        )

    stats_map = {
        (int(r.store), int(r.item)): float(r.daily_demand_std)
        for r in demand_stats_df.itertuples(index=False)
    }
    missing_series = required_series - set(stats_map.keys())
    if missing_series:
        raise ReplenishmentInputError(
            f"Committed historical demand stats missing {len(missing_series)} store-item series "
            f"(examples: {sorted(missing_series)[:5]})."
        )
    return stats_map


def _compute_from_stats_fallback(
    inputs_df: pd.DataFrame,
    demand_stats_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    snapshot_date: str = SNAPSHOT_DATE,
    require_all_series: bool = True,
) -> pd.DataFrame:
    """Compute replenishment recommendations using committed historical std fallback."""
    fcst = forecasts_df[["date", "store", "item", "predicted_sales"]].copy()
    fcst["date"] = pd.to_datetime(fcst["date"])
    valid_series = {
        (int(r.store), int(r.item))
        for r in fcst[["store", "item"]].drop_duplicates().itertuples(index=False)
    }
    validated = validate_replenishment_inputs(
        inputs_df=inputs_df,
        valid_series=valid_series,
        expected_snapshot_date=snapshot_date,
        require_all_series=require_all_series,
    )

    needed_series = {(int(r.store), int(r.item)) for r in validated.itertuples(index=False)}
    stats_map = _validate_demand_stats_fallback(
        demand_stats_df,
        required_series=needed_series,
        snapshot_date=snapshot_date,
    )
    fcst_groups = {key: grp for key, grp in fcst.groupby(["store", "item"], sort=False)}

    records: list[dict[str, Any]] = []
    for row in validated.itertuples(index=False):
        key = (int(row.store), int(row.item))
        d_lt = calculate_forecast_demand_lead_time(
            fcst_groups[key],
            lead_time_days=int(row.lead_time_days),
            snapshot_date=snapshot_date,
        )
        sigma_d = stats_map[key]
        z_score = calculate_z_score(float(row.service_level))
        safety_stock = calculate_safety_stock(z_score, sigma_d, int(row.lead_time_days))
        rop = calculate_reorder_point(d_lt, safety_stock)
        ip = calculate_inventory_position(
            float(row.on_hand),
            float(row.on_order),
            float(row.backorders),
        )
        qty = calculate_suggested_order_quantity(rop, ip)
        records.append(
            {
                "inventory_snapshot_date": row.inventory_snapshot_date,
                "store": int(row.store),
                "item": int(row.item),
                "lead_time_days": int(row.lead_time_days),
                "service_level": float(row.service_level),
                "forecast_demand_lead_time": d_lt,
                "historical_daily_demand_std": sigma_d,
                "z_score": z_score,
                "safety_stock": safety_stock,
                "reorder_point": rop,
                "inventory_position": ip,
                "suggested_order_quantity": qty,
            }
        )

    return pd.DataFrame(records, columns=list(OUTPUT_COLUMNS)).sort_values(
        ["store", "item"]
    ).reset_index(drop=True)


def evaluate_uploaded_inventory(
    uploaded_df: pd.DataFrame,
    history_df: pd.DataFrame | None,
    future_df: pd.DataFrame,
    demand_stats_df: pd.DataFrame | None = None,
    require_all_series: bool = True,
) -> dict[str, Any]:
    """Validate uploaded operational inputs and compute replenishment via src.inventory.

    Prefers full local historical daily sales (`history_df`) when present, and falls
    back to the committed precomputed historical statistics table (`demand_stats_df`)
    only when local historical sales are unavailable.
    """
    missing_cols = [c for c in INPUT_COLUMNS if c not in uploaded_df.columns]
    if missing_cols:
        return {
            "status": "invalid_inputs",
            "error": f"Uploaded CSV missing required columns: {missing_cols}.",
            "variability_source": None,
            "recommendations": None,
            "summary": None,
        }

    use_full_history = history_df is not None and not history_df.empty
    if not use_full_history and demand_stats_df is None:
        return {
            "status": "missing_history",
            "error": (
                "Neither local historical sales (`data/processed/sales_cleaned.csv`) nor "
                "valid committed historical demand statistics (`reports/historical_demand_stats.csv`) "
                "are available to compute daily demand variability (ddof=1)."
            ),
            "variability_source": None,
            "recommendations": None,
            "summary": None,
        }

    try:
        if use_full_history:
            recommendations_df = compute_replenishment_recommendations(
                inputs_df=uploaded_df,
                history_df=history_df,
                forecasts_df=future_df,
                snapshot_date=SNAPSHOT_DATE,
                require_all_series=require_all_series,
            )
            variability_source = "local_full_history"
        else:
            recommendations_df = _compute_from_stats_fallback(
                inputs_df=uploaded_df,
                demand_stats_df=demand_stats_df,  # type: ignore[arg-type]
                forecasts_df=future_df,
                snapshot_date=SNAPSHOT_DATE,
                require_all_series=require_all_series,
            )
            variability_source = "committed_demand_stats_fallback"
    except ReplenishmentInputError as exc:
        return {
            "status": "invalid_inputs",
            "error": str(exc),
            "variability_source": None,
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
        "variability_source": variability_source,
        "recommendations": recommendations_df,
        "at_risk": at_risk_df,
        "summary": summary,
    }
