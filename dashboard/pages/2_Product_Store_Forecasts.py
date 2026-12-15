"""Page 2: Product & Store Level Recursive Forecasts."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.banners import (  # noqa: E402
    render_benchmark_banner,
    render_missing_data_banner,
)
from dashboard.components.charts import (  # noqa: E402
    build_backtest_actual_vs_predicted_chart,
    build_sku_trajectory_chart,
)
from dashboard.components.kpi_cards import render_kpi_row  # noqa: E402
from dashboard.services.data_loader import (  # noqa: E402
    cached_backtest_predictions,
    cached_error_analysis_tables,
    cached_future_forecasts,
    cached_historical_sales,
)
from dashboard.services.forecast_service import (  # noqa: E402
    SUPPORTED_HORIZONS,
    get_store_item_forecast_view,
)


def main() -> None:
    st.set_page_config(page_title="Product & Store Forecasts", page_icon="🔎", layout="wide")
    st.title("2. Product & Store Forecasts")
    render_benchmark_banner()

    history_df, history_msg = cached_historical_sales()
    future_df = cached_future_forecasts()
    backtest_df = cached_backtest_predictions()
    error_tables = cached_error_analysis_tables()
    store_item_error_df = error_tables["store_item"]

    if history_df is None:
        render_missing_data_banner(history_msg)

    stores = sorted(future_df["store"].unique().tolist())
    items = sorted(future_df["item"].unique().tolist())

    with st.sidebar:
        st.header("Series & Horizon Controls")
        store_id = st.selectbox("Store ID", options=stores, index=0)
        item_id = st.selectbox("Item ID", options=items, index=0)
        horizon_days = st.radio("Forecast Horizon (Days)", options=list(SUPPORTED_HORIZONS), index=2, horizontal=True)
        trailing_window = st.selectbox(
            "Historical Trailing Window",
            options=["Last 90 days", "Last 180 days", "Last 365 days", "All available history"],
            index=1,
        )

    view = get_store_item_forecast_view(
        store_id=store_id,
        item_id=item_id,
        horizon_days=horizon_days,
        history_df=history_df,
        future_df=future_df,
        backtest_df=backtest_df,
        store_item_error_df=store_item_error_df,
    )

    hist_plot_df = view["history"]
    if trailing_window != "All available history" and not hist_plot_df.empty:
        days_back = int(trailing_window.split()[1])
        cutoff = hist_plot_df["date"].max() - pd.Timedelta(days=days_back)
        hist_plot_df = hist_plot_df[hist_plot_df["date"] >= cutoff]

    metrics = view["series_metrics"] or {}
    render_kpi_row(
        [
            (f"{horizon_days}-Day Forecast Total", f"{view['horizon_forecast_total']:.1f} units", "Sum of Jan 2018 benchmark predictions"),
            ("Backtest MAE", f"{metrics.get('mae', float('nan')):.3f}", "H1 2017 3-origin recursive MAE"),
            ("Backtest WAPE", f"{metrics.get('wape', float('nan')):.2f}%", "H1 2017 3-origin recursive WAPE"),
            ("Backtest Bias", f"{metrics.get('forecast_bias', float('nan')):+.3f}", "Mean(Predicted - Actual)"),
        ]
    )

    st.plotly_chart(
        build_sku_trajectory_chart(
            history_df=hist_plot_df,
            forecast_df=view["forecast"],
            store_id=store_id,
            item_id=item_id,
            horizon_days=horizon_days,
            history_source=view["history_source"],
        ),
        width="stretch",
    )

    st.subheader(f"{horizon_days}-Day Forecast Table (Jan 2018)")
    fcst_display = view["forecast"][["date", "step_ahead", "predicted_sales"]].copy()
    fcst_display["date"] = fcst_display["date"].dt.strftime("%Y-%m-%d")
    st.dataframe(fcst_display, width="stretch", hide_index=True)

    st.subheader("Historical Recursive Backtest Comparison (H1 2017)")
    st.plotly_chart(
        build_backtest_actual_vs_predicted_chart(
            view["backtest"],
            title=f"Store {store_id} / Item {item_id}: H1 2017 Backtest",
        ),
        width="stretch",
    )


if __name__ == "__main__":
    main()
