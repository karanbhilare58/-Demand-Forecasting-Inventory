"""Main Streamlit entrypoint for the Demand Forecasting & Inventory Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.banners import render_benchmark_banner  # noqa: E402
from dashboard.components.kpi_cards import render_kpi_row  # noqa: E402
from dashboard.services.data_loader import (  # noqa: E402
    cached_backtest_predictions,
    cached_future_forecasts,
    cached_historical_sales,
    cached_replenishment_template,
    cached_selected_model_config,
)


def main() -> None:
    st.set_page_config(
        page_title="Demand Forecasting & Inventory Optimization",
        page_icon="📦",
        layout="wide",
    )

    st.title("Demand Forecasting & Inventory Optimization Dashboard")
    st.caption(
        "Interactive decision-support interface powered by verified Week 1–3 outputs, "
        "recursive XGBoost forecasts, and src/inventory/replenishment.py."
    )

    render_benchmark_banner()

    history_df, history_msg = cached_historical_sales()
    backtest_df = cached_backtest_predictions()
    future_df = cached_future_forecasts()
    config = cached_selected_model_config()
    template_df = cached_replenishment_template()

    if history_df is not None:
        st.success(history_msg)
    else:
        st.info(history_msg)

    render_kpi_row(
        [
            ("Selected Model", config["selected_candidate"], "Selected on 3-fold rolling one-step MAE"),
            ("Store-Item Series", "500 (10 × 50)", "Stores 1–10 × Items 1–50"),
            ("Backtest Predictions", f"{len(backtest_df):,}", "3 origins × 28 days × 500 series"),
            ("2018 Benchmark Forecast", f"{len(future_df):,} rows", "Jan 1–28, 2018 from 2017-12-31 origin"),
            ("Replenishment Template", f"{len(template_df):,} blank SKUs", "Awaiting real inventory inputs"),
        ]
    )

    st.subheader("Dashboard Pages")
    st.markdown(
        """
Use the left sidebar to navigate across the four pages:

1. **Demand Overview** — Historical total daily/monthly demand, H1 2017 recursive backtest actual vs. predicted trends, and aggregate January 1–28, 2018 benchmark projections.
2. **Product & Store Forecasts** — Filter by Store (`1–10`), Item (`1–50`), and Horizon (`7`, `14`, or `28` days) to inspect historical demand, series forecasts, backtest comparisons, and series-level MAE/WAPE/bias.
3. **Inventory Risk** — Download the 500-row blank operational input template, upload completed real inventory inputs, and compute validated lead-time demand, safety stock, reorder point, inventory position, and suggested order quantities via `src.inventory.replenishment`.
4. **Model Performance** — Compare one-step validation, 3-fold rolling validation, cumulative 7/14/28-day recursive backtests, store/item/step/origin error diagnostics, and the previously exposed H2 2017 historical test split without mixing incomparable regimes.
"""
    )

    st.info(
        "Scope reminder: Operational inventory inputs (on-hand, on-order, backorders, supplier lead times, "
        "service levels) are absent from the Kaggle dataset; no real replenishment orders are generated until "
        "completed operational data is supplied on the Inventory Risk page."
    )


if __name__ == "__main__":
    main()
