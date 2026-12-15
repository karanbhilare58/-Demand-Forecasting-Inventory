"""Page 4: Model Performance, Backtesting Regimes & Error Diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.banners import (  # noqa: E402
    render_benchmark_banner,
    render_test_exposure_banner,
)
from dashboard.components.charts import (  # noqa: E402
    build_model_comparison_bar_chart,
    build_store_item_heatmap,
)
from dashboard.components.kpi_cards import render_kpi_row  # noqa: E402
from dashboard.services.data_loader import (  # noqa: E402
    cached_error_analysis_tables,
    cached_model_evaluation,
    cached_recursive_backtest_metrics,
    cached_selected_model_config,
)


def main() -> None:
    st.set_page_config(page_title="Model Performance", page_icon="📊", layout="wide")
    st.title("4. Model Performance & Error Analysis")
    st.caption(
        "Forecast Bias = Mean(Predicted Sales - Actual Sales); positive indicates overprediction, "
        "negative indicates underprediction."
    )

    eval_df = cached_model_evaluation()
    bt_metrics_df = cached_recursive_backtest_metrics()
    err_tables = cached_error_analysis_tables()
    config = cached_selected_model_config()

    val_metrics = config["validation_metrics_2017_h1"]
    test_metrics = config["historical_test_metrics_2017_h2_exposed"]
    bt_28 = bt_metrics_df[
        (bt_metrics_df["aggregation_level"] == "across_origins")
        & (bt_metrics_df["horizon_days"] == 28)
    ].iloc[0]

    render_kpi_row(
        [
            ("Selected Model", config["selected_candidate"], "Chosen on 3-fold rolling one-step MAE"),
            ("One-Step Val MAE (H1 2017)", f"{val_metrics['mae']:.4f}", f"WAPE {val_metrics['wape']:.2f}% (teacher-forced)"),
            ("28-Day Recursive MAE (H1 2017)", f"{bt_28['mae']:.4f}", f"WAPE {bt_28['wape']:.2f}% (multi-step backtest)"),
            ("Exposed Hist. Test MAE (H2 2017)", f"{test_metrics['mae']:.4f}", f"WAPE {test_metrics['wape']:.2f}% (exposed in Week 2)"),
        ]
    )

    tab_one_step, tab_recursive, tab_errors = st.tabs(
        [
            "One-Step & Exposed Test",
            "Recursive Backtesting",
            "Error Diagnostics",
        ]
    )

    with tab_one_step:
        st.subheader("H1 2017 One-Step Validation (`2017-01-01` to `2017-06-30`)")
        h1_val = eval_df[
            eval_df["evaluation_type"].isin(
                ["week2_validation_reproduction", "selected_model_validation"]
            )
        ].sort_values("mae")
        st.plotly_chart(
            build_model_comparison_bar_chart(
                h1_val,
                metric_col="wape",
                title="H1 2017 One-Step Validation WAPE (%)",
                y_label="WAPE (%)",
            ),
            width="stretch",
        )
        st.dataframe(
            h1_val[["model", "mae", "rmse", "wape", "forecast_bias", "n_samples"]],
            width="stretch",
            hide_index=True,
        )

        st.subheader("Three-Fold Rolling One-Step-Ahead Validation (H1 2017 Pre-Test)")
        rolling_mean = eval_df[
            eval_df["evaluation_type"] == "rolling_one_step_validation_mean"
        ].sort_values("mae")
        st.dataframe(
            rolling_mean[["model", "mae", "rmse", "wape", "forecast_bias", "n_samples"]],
            width="stretch",
            hide_index=True,
        )

        st.subheader("Previously Exposed H2 2017 Historical Test (`2017-07-01` to `2017-12-31`)")
        render_test_exposure_banner()
        hist_test = eval_df[eval_df["evaluation_type"] == "historical_test_exposed"].sort_values("mae")
        st.dataframe(
            hist_test[["model", "mae", "rmse", "wape", "forecast_bias", "n_samples"]],
            width="stretch",
            hide_index=True,
        )

        st.subheader("Selected Model Configuration (`reports/selected_model_config.json`)")
        st.json(config["parameters"])

    with tab_recursive:
        st.subheader("Cumulative 7 / 14 / 28-Day Recursive Backtest Metrics (H1 2017 Only)")
        st.info(
            "One-step validation, recursive multi-step backtesting, historical exposed H2 test results, "
            "and unlabeled January 2018 predictions measure distinct regimes and are not interchangeable."
        )
        across_df = bt_metrics_df[bt_metrics_df["aggregation_level"] == "across_origins"]
        by_origin_df = bt_metrics_df[bt_metrics_df["aggregation_level"] == "by_origin"]

        st.markdown("**Aggregated Across All 3 Origins (`2017-03-31`, `2017-04-30`, `2017-05-31`)**")
        st.dataframe(
            across_df[["horizon_days", "steps_included", "mae", "rmse", "wape", "forecast_bias", "n_samples"]],
            width="stretch",
            hide_index=True,
        )
        st.markdown("**Per-Origin Cumulative Breakdown**")
        st.dataframe(
            by_origin_df[["forecast_origin", "horizon_days", "mae", "rmse", "wape", "forecast_bias", "n_samples"]],
            width="stretch",
            hide_index=True,
        )
        render_benchmark_banner()

    with tab_errors:
        step_df = err_tables["step"]
        origin_df = err_tables["origin"]
        store_df = err_tables["store"].sort_values("mae", ascending=False)
        item_df = err_tables["item"]
        si_df = err_tables["store_item"]

        fig_step_mae = px.line(
            step_df,
            x="step_ahead",
            y="mae",
            markers=True,
            title="Recursive Backtest MAE by Step (1–28)",
            labels={"step_ahead": "Step Ahead (Days)", "mae": "MAE (Units)"},
        )
        fig_step_mae.update_layout(margin=dict(t=64, b=45, l=50, r=20))
        st.plotly_chart(fig_step_mae, width="stretch")

        fig_step_wape = px.line(
            step_df,
            x="step_ahead",
            y="wape",
            markers=True,
            title="Recursive Backtest WAPE by Step (1–28)",
            labels={"step_ahead": "Step Ahead (Days)", "wape": "WAPE (%)"},
        )
        fig_step_wape.update_layout(margin=dict(t=64, b=45, l=50, r=20))
        st.plotly_chart(fig_step_wape, width="stretch")

        fig_origin = px.bar(
            origin_df,
            x="forecast_origin",
            y="mae",
            text=origin_df["wape"].map(lambda v: f"{v:.2f}% WAPE"),
            title="28-Day Backtest MAE & WAPE by Origin",
            labels={"forecast_origin": "Forecast Origin", "mae": "MAE (Units)"},
        )
        fig_origin.update_traces(textposition="outside")
        fig_origin.update_xaxes(type="category")
        fig_origin.update_yaxes(range=[0, float(origin_df["mae"].max()) * 1.18])
        fig_origin.update_layout(margin=dict(t=64, b=45, l=50, r=20))
        st.plotly_chart(fig_origin, width="stretch")

        fig_store = px.bar(
            store_df.assign(store_label=lambda d: "Store " + d["store"].astype(str)),
            x="store_label",
            y="mae",
            text=store_df["wape"].map(lambda v: f"{v:.1f}%"),
            title="Recursive Backtest MAE by Store (Labels = WAPE)",
            labels={"store_label": "Store", "mae": "MAE (Units)"},
        )
        fig_store.update_traces(textposition="outside")
        fig_store.update_yaxes(range=[0, float(store_df["mae"].max()) * 1.18])
        fig_store.update_layout(margin=dict(t=64, b=45, l=50, r=20))
        st.plotly_chart(fig_store, width="stretch")

        st.subheader("Top 10 Highest-MAE vs. Bottom 10 Lowest-MAE Items")
        st.caption("Lowest MAE reflects smaller absolute unit error on low-volume SKUs, not lower percentage WAPE.")
        st.markdown("**10 Highest-MAE Items**")
        st.dataframe(
            item_df.sort_values("mae", ascending=False).head(10)[
                ["item", "mae", "rmse", "wape", "forecast_bias", "mean_actual"]
            ],
            width="stretch",
            hide_index=True,
        )
        st.markdown("**10 Lowest-MAE Items**")
        st.dataframe(
            item_df.sort_values("mae", ascending=True).head(10)[
                ["item", "mae", "rmse", "wape", "forecast_bias", "mean_actual"]
            ],
            width="stretch",
            hide_index=True,
        )

        st.plotly_chart(build_store_item_heatmap(si_df), width="stretch")


if __name__ == "__main__":
    main()
