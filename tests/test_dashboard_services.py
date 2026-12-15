"""Automated unit tests for dashboard services and chart builders (no server needed)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from dashboard.components.charts import (
    build_backtest_actual_vs_predicted_chart,
    build_benchmark_forecast_chart,
    build_daily_history_chart,
    build_inventory_risk_chart,
    build_monthly_history_chart,
    build_sku_trajectory_chart,
    build_store_item_heatmap,
)
from dashboard.services.data_loader import (
    load_backtest_predictions_data,
    load_error_analysis_tables,
    load_future_forecasts_data,
    load_historical_sales,
    load_model_evaluation_data,
    load_recursive_backtest_metrics_data,
    load_replenishment_template_data,
    load_selected_model_config_data,
)
from dashboard.services.forecast_service import (
    get_store_item_forecast_view,
    summarize_demand_overview,
)
from dashboard.services.inventory_service import (
    evaluate_uploaded_inventory,
    inspect_template_status,
)


def test_committed_reports_and_template_load_cleanly() -> None:
    """Verify all committed Week 3 CSV/JSON artifacts load and pass schema checks."""
    bt_preds = load_backtest_predictions_data()
    future_df = load_future_forecasts_data()
    eval_df = load_model_evaluation_data()
    bt_metrics = load_recursive_backtest_metrics_data()
    err_tables = load_error_analysis_tables()
    config = load_selected_model_config_data()
    template_df = load_replenishment_template_data()

    assert len(bt_preds) == 42_000
    assert len(future_df) == 14_000
    assert len(eval_df) == 218
    assert len(bt_metrics) == 12
    assert set(err_tables.keys()) == {"store", "item", "step", "origin", "store_item"}
    assert len(err_tables["store"]) == 10
    assert len(err_tables["item"]) == 50
    assert len(err_tables["step"]) == 28
    assert len(err_tables["origin"]) == 3
    assert len(err_tables["store_item"]) == 500
    assert config["selected_candidate"] == "xgb_depth7_lr05_reg"
    assert len(template_df) == 500


def test_missing_file_and_schema_validation(tmp_path: Path) -> None:
    """Verify missing files raise FileNotFoundError and bad schemas raise ValueError."""
    # Missing local history returns (None, message) gracefully
    hist_df, msg = load_historical_sales(root_dir=tmp_path)
    assert hist_df is None
    assert "not present" in msg

    # Missing required report CSV raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_future_forecasts_data(root_dir=tmp_path)

    # Corrupted schema raises ValueError
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True)
    pd.DataFrame({"date": ["2018-01-01"], "store": [1]}).to_csv(
        reports_dir / "future_forecasts.csv", index=False
    )
    with pytest.raises(ValueError, match="missing required columns"):
        load_future_forecasts_data(root_dir=tmp_path)


def test_store_item_filtering_horizon_and_fallback_history() -> None:
    """Verify store/item slicing, 7/14/28-day horizons, and missing local history fallback."""
    bt_preds = load_backtest_predictions_data()
    future_df = load_future_forecasts_data()
    err_tables = load_error_analysis_tables()

    for horizon in (7, 14, 28):
        view = get_store_item_forecast_view(
            store_id=2,
            item_id=15,
            horizon_days=horizon,
            history_df=None,
            future_df=future_df,
            backtest_df=bt_preds,
            store_item_error_df=err_tables["store_item"],
        )
        assert view["history_source"] == "backtest_actuals_fallback"
        assert len(view["forecast"]) == horizon
        assert view["forecast"]["step_ahead"].tolist() == list(range(1, horizon + 1))
        assert (view["forecast"]["store"] == 2).all()
        assert (view["forecast"]["item"] == 15).all()
        assert view["series_metrics"] is not None
        assert len(view["backtest"]) == 84

    with pytest.raises(ValueError, match="Unsupported horizon_days"):
        get_store_item_forecast_view(
            store_id=1,
            item_id=1,
            horizon_days=10,
            history_df=None,
            future_df=future_df,
            backtest_df=bt_preds,
            store_item_error_df=err_tables["store_item"],
        )


def test_demand_overview_fallback_and_date_filter() -> None:
    """Verify aggregate overview computes KPIs cleanly even without local sales_cleaned.csv."""
    bt_preds = load_backtest_predictions_data()
    future_df = load_future_forecasts_data()

    overview = summarize_demand_overview(
        history_df=None,
        backtest_df=bt_preds,
        future_df=future_df,
        date_range=(pd.Timestamp("2017-04-01"), pd.Timestamp("2017-04-28")),
    )
    assert overview["history_source"] == "backtest_actuals_fallback"
    assert overview["n_stores"] == 10
    assert overview["n_items"] == 50
    assert len(overview["daily_history"]) == 28
    assert len(overview["daily_future"]) == 28
    assert overview["total_28d_benchmark_forecast"] > 0.0

    # Verify Plotly figures build cleanly
    assert isinstance(build_daily_history_chart(overview["daily_history"]), go.Figure)
    assert isinstance(build_monthly_history_chart(overview["monthly_history"]), go.Figure)
    assert isinstance(build_backtest_actual_vs_predicted_chart(overview["daily_backtest"]), go.Figure)
    assert isinstance(build_benchmark_forecast_chart(overview["daily_future"]), go.Figure)


def test_inventory_template_rejection_and_valid_upload() -> None:
    """Verify blank template is rejected and valid synthetic fixture produces recommendations."""
    template_df = load_replenishment_template_data()
    future_df = load_future_forecasts_data()
    tpl_status = inspect_template_status(template_df)
    assert tpl_status["row_count"] == 500
    assert tpl_status["unique_pairs"] == 500
    assert not tpl_status["is_complete"]

    # Missing history is flagged cleanly
    res_no_hist = evaluate_uploaded_inventory(template_df, history_df=None, future_df=future_df)
    assert res_no_hist["status"] == "missing_history"

    # Synthetic history for validation tests only
    dates = pd.date_range("2017-12-20", periods=12, freq="D")
    hist_df = pd.DataFrame(
        [
            {"date": dt, "store": int(r.store), "item": int(r.item), "sales": 25.0 + (idx % 4)}
            for r in template_df.head(5).itertuples(index=False)
            for idx, dt in enumerate(dates)
        ]
    )
    sub_future = future_df.merge(
        template_df.head(5)[["store", "item"]], on=["store", "item"], how="inner"
    )

    # Blank template rejected
    res_blank = evaluate_uploaded_inventory(
        template_df.head(5), history_df=hist_df, future_df=sub_future, require_all_series=False
    )
    assert res_blank["status"] == "invalid_inputs"
    assert "missing/blank" in res_blank["error"]

    # Completed synthetic fixture succeeds
    completed = template_df.head(5).copy()
    completed["on_hand"] = 20.0
    completed["on_order"] = 5.0
    completed["backorders"] = 0.0
    completed["lead_time_days"] = 7
    completed["service_level"] = 0.95

    res_ok = evaluate_uploaded_inventory(
        completed, history_df=hist_df, future_df=sub_future, require_all_series=False
    )
    assert res_ok["status"] == "ok"
    assert res_ok["summary"]["total_skus"] == 5
    assert isinstance(build_inventory_risk_chart(res_ok["recommendations"]), go.Figure)


def test_chart_helpers_for_sku_and_heatmap() -> None:
    """Verify SKU trajectory and store-item heatmap Plotly builders."""
    bt_preds = load_backtest_predictions_data()
    future_df = load_future_forecasts_data()
    err_tables = load_error_analysis_tables()
    view = get_store_item_forecast_view(
        store_id=1,
        item_id=1,
        horizon_days=14,
        history_df=None,
        future_df=future_df,
        backtest_df=bt_preds,
        store_item_error_df=err_tables["store_item"],
    )
    assert isinstance(
        build_sku_trajectory_chart(view["history"], view["forecast"], 1, 1, 14),
        go.Figure,
    )
    assert isinstance(build_store_item_heatmap(err_tables["store_item"]), go.Figure)
