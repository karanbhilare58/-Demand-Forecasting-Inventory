"""Data loading, forecasting, and inventory service wrappers for the dashboard."""

from dashboard.services.data_loader import (
    BENCHMARK_NOTICE,
    PROJECT_ROOT,
    ensure_project_root,
    load_backtest_predictions_data,
    load_error_analysis_tables,
    load_future_forecasts_data,
    load_historical_demand_stats,
    load_historical_sales,
    load_model_evaluation_data,
    load_recursive_backtest_metrics_data,
    load_replenishment_template_data,
    load_selected_model_config_data,
)

__all__ = [
    "BENCHMARK_NOTICE",
    "PROJECT_ROOT",
    "ensure_project_root",
    "load_backtest_predictions_data",
    "load_error_analysis_tables",
    "load_future_forecasts_data",
    "load_historical_demand_stats",
    "load_historical_sales",
    "load_model_evaluation_data",
    "load_recursive_backtest_metrics_data",
    "load_replenishment_template_data",
    "load_selected_model_config_data",
]
