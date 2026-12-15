"""Forecast aggregation, store/item slicing, and horizon selection service."""

from __future__ import annotations

from typing import Any

import pandas as pd

SUPPORTED_HORIZONS: tuple[int, ...] = (7, 14, 28)


def summarize_demand_overview(
    history_df: pd.DataFrame | None,
    backtest_df: pd.DataFrame,
    future_df: pd.DataFrame,
    date_range: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> dict[str, Any]:
    """Compute overview KPIs, daily/monthly historical trends, and aggregate forecasts."""
    if history_df is not None and not history_df.empty:
        hist = history_df.copy()
        if date_range is not None:
            start_ts, end_ts = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
            hist = hist[(hist["date"] >= start_ts) & (hist["date"] <= end_ts)]

        daily_hist = (
            hist.groupby("date", as_index=False)["sales"]
            .sum()
            .sort_values("date")
            .reset_index(drop=True)
        )
        monthly_hist = (
            hist.assign(year_month=hist["date"].dt.to_period("M").astype(str))
            .groupby("year_month", as_index=False)["sales"]
            .sum()
            .sort_values("year_month")
            .reset_index(drop=True)
        )
        n_stores = int(hist["store"].nunique())
        n_items = int(hist["item"].nunique())
        total_sales = float(hist["sales"].sum())
        avg_daily_total = float(daily_hist["sales"].mean()) if not daily_hist.empty else 0.0
        history_source = "local_full_history"
    else:
        # Fallback to committed H1 2017 backtest actuals when local sales_cleaned.csv is absent.
        bt_actuals = backtest_df[["date", "store", "item", "actual_sales"]].rename(
            columns={"actual_sales": "sales"}
        )
        if date_range is not None:
            start_ts, end_ts = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
            bt_actuals = bt_actuals[
                (bt_actuals["date"] >= start_ts) & (bt_actuals["date"] <= end_ts)
            ]
        daily_hist = (
            bt_actuals.groupby("date", as_index=False)["sales"]
            .sum()
            .sort_values("date")
            .reset_index(drop=True)
        )
        monthly_hist = (
            bt_actuals.assign(year_month=bt_actuals["date"].dt.to_period("M").astype(str))
            .groupby("year_month", as_index=False)["sales"]
            .sum()
            .sort_values("year_month")
            .reset_index(drop=True)
        )
        n_stores = int(future_df["store"].nunique())
        n_items = int(future_df["item"].nunique())
        total_sales = float(bt_actuals["sales"].sum())
        avg_daily_total = float(daily_hist["sales"].mean()) if not daily_hist.empty else 0.0
        history_source = "backtest_actuals_fallback"

    daily_backtest = (
        backtest_df.groupby(["forecast_origin", "date"], as_index=False)[
            ["actual_sales", "predicted_sales"]
        ]
        .sum()
        .sort_values(["forecast_origin", "date"])
        .reset_index(drop=True)
    )
    daily_future = (
        future_df.groupby("date", as_index=False)["predicted_sales"]
        .sum()
        .sort_values("date")
        .reset_index(drop=True)
    )

    return {
        "history_source": history_source,
        "total_historical_sales": total_sales,
        "average_daily_total_sales": avg_daily_total,
        "n_stores": n_stores,
        "n_items": n_items,
        "daily_history": daily_hist,
        "monthly_history": monthly_hist,
        "daily_backtest": daily_backtest,
        "daily_future": daily_future,
        "total_28d_benchmark_forecast": float(future_df["predicted_sales"].sum()),
    }


def get_store_item_forecast_view(
    store_id: int,
    item_id: int,
    horizon_days: int,
    history_df: pd.DataFrame | None,
    future_df: pd.DataFrame,
    backtest_df: pd.DataFrame,
    store_item_error_df: pd.DataFrame,
) -> dict[str, Any]:
    """Build historical, horizon-filtered 2018 forecast, and backtest views for one SKU."""
    if horizon_days not in SUPPORTED_HORIZONS:
        raise ValueError(
            f"Unsupported horizon_days={horizon_days}; expected one of {SUPPORTED_HORIZONS}."
        )

    series_future = future_df[
        (future_df["store"] == int(store_id))
        & (future_df["item"] == int(item_id))
        & (future_df["step_ahead"] <= int(horizon_days))
    ].sort_values("date").reset_index(drop=True)

    if series_future.empty:
        raise ValueError(f"No forecast rows found for store={store_id}, item={item_id}.")

    series_backtest = backtest_df[
        (backtest_df["store"] == int(store_id))
        & (backtest_df["item"] == int(item_id))
    ].sort_values(["forecast_origin", "date"]).reset_index(drop=True)

    if history_df is not None and not history_df.empty:
        series_history = (
            history_df[
                (history_df["store"] == int(store_id))
                & (history_df["item"] == int(item_id))
            ][["date", "sales"]]
            .sort_values("date")
            .reset_index(drop=True)
        )
        history_source = "local_full_history"
    else:
        series_history = (
            series_backtest[["date", "actual_sales"]]
            .rename(columns={"actual_sales": "sales"})
            .sort_values("date")
            .reset_index(drop=True)
        )
        history_source = "backtest_actuals_fallback"

    err_match = store_item_error_df[
        (store_item_error_df["store"] == int(store_id))
        & (store_item_error_df["item"] == int(item_id))
    ]
    series_metrics = err_match.iloc[0].to_dict() if not err_match.empty else None

    return {
        "store": int(store_id),
        "item": int(item_id),
        "horizon_days": int(horizon_days),
        "history_source": history_source,
        "history": series_history,
        "forecast": series_future,
        "backtest": series_backtest,
        "series_metrics": series_metrics,
        "horizon_forecast_total": float(series_future["predicted_sales"].sum()),
    }
