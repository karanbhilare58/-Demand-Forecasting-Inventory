"""Page 1: Aggregate Demand Overview & Historical Benchmark Forecast."""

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
    build_benchmark_forecast_chart,
    build_daily_history_chart,
    build_monthly_history_chart,
)
from dashboard.components.kpi_cards import render_kpi_row  # noqa: E402
from dashboard.services.data_loader import (  # noqa: E402
    cached_backtest_predictions,
    cached_future_forecasts,
    cached_historical_sales,
)
from dashboard.services.forecast_service import summarize_demand_overview  # noqa: E402


def main() -> None:
    st.set_page_config(page_title="Demand Overview", page_icon="📈", layout="wide")
    st.title("1. Demand Overview")
    render_benchmark_banner()

    history_df, history_msg = cached_historical_sales()
    backtest_df = cached_backtest_predictions()
    future_df = cached_future_forecasts()

    if history_df is None:
        render_missing_data_banner(history_msg)
        date_source_df = backtest_df
    else:
        st.caption(history_msg)
        date_source_df = history_df

    min_date = pd.Timestamp(date_source_df["date"].min()).date()
    max_date = pd.Timestamp(date_source_df["date"].max()).date()

    with st.sidebar:
        st.header("Overview Filters")
        selected_dates = st.date_input(
            "Historical Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

    date_range = None
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        date_range = (pd.Timestamp(selected_dates[0]), pd.Timestamp(selected_dates[1]))

    overview = summarize_demand_overview(
        history_df=history_df,
        backtest_df=backtest_df,
        future_df=future_df,
        date_range=date_range,
    )

    render_kpi_row(
        [
            ("Total Historical Sales", f"{overview['total_historical_sales']:,.0f}", "Sum of daily units in selected range"),
            ("Avg Daily Total Sales", f"{overview['average_daily_total_sales']:,.1f}", "Mean daily units across stores & items"),
            ("Stores", str(overview["n_stores"]), "Distinct retail stores"),
            ("Products (Items)", str(overview["n_items"]), "Distinct SKU items"),
            ("28-Day Forecast Total", f"{overview['total_28d_benchmark_forecast']:,.0f}", "Jan 1–28, 2018 historical benchmark"),
        ]
    )

    st.subheader("Historical Demand Trends")
    st.plotly_chart(build_daily_history_chart(overview["daily_history"]), width="stretch")
    st.plotly_chart(build_monthly_history_chart(overview["monthly_history"]), width="stretch")

    st.subheader("Historical Recursive Backtest: Actual vs. Predicted Demand (H1 2017)")
    st.plotly_chart(
        build_backtest_actual_vs_predicted_chart(overview["daily_backtest"]),
        width="stretch",
    )

    st.subheader("Historical Benchmark Forecast Trend (January 1–28, 2018)")
    st.plotly_chart(
        build_benchmark_forecast_chart(
            overview["daily_future"],
            title="Aggregate Benchmark Forecast (Jan 1–28, 2018)",
        ),
        width="stretch",
    )


if __name__ == "__main__":
    main()
