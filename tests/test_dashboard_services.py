"""Automated unit and regression tests for dashboard services and chart builders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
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
    load_historical_demand_stats,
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
from src.inventory.replenishment import SNAPSHOT_DATE


def test_committed_reports_and_template_load_cleanly() -> None:
    """Verify all committed Week 3-4 CSV/JSON artifacts load and pass schema checks."""
    bt_preds = load_backtest_predictions_data()
    future_df = load_future_forecasts_data()
    eval_df = load_model_evaluation_data()
    bt_metrics = load_recursive_backtest_metrics_data()
    err_tables = load_error_analysis_tables()
    config = load_selected_model_config_data()
    template_df = load_replenishment_template_data()
    demand_stats = load_historical_demand_stats()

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
    assert len(demand_stats) == 500


def test_historical_demand_stats_report_integrity() -> None:
    """Verify historical_demand_stats.csv has 500 unique pairs, finite stds, and 2017-12-31 cutoff."""
    stats_df = load_historical_demand_stats()
    assert len(stats_df) == 500
    assert stats_df[["store", "item"]].drop_duplicates().shape[0] == 500
    assert not stats_df.duplicated(subset=["store", "item"]).any()
    assert np.all(np.isfinite(stats_df["daily_demand_std"]))
    assert (stats_df["daily_demand_std"] >= 0.0).all()
    assert set(stats_df["cutoff_date"].astype(str).unique()) == {SNAPSHOT_DATE}
    assert (stats_df["n_days"] == 1826).all()


def test_missing_file_and_schema_validation(tmp_path: Path) -> None:
    """Verify missing files raise FileNotFoundError and bad schemas raise ValueError."""
    hist_df, msg = load_historical_sales(root_dir=tmp_path)
    assert hist_df is None
    assert "not present" in msg

    with pytest.raises(FileNotFoundError):
        load_future_forecasts_data(root_dir=tmp_path)

    with pytest.raises(FileNotFoundError):
        load_historical_demand_stats(root_dir=tmp_path)

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True)
    pd.DataFrame({"date": ["2018-01-01"], "store": [1]}).to_csv(
        reports_dir / "future_forecasts.csv", index=False
    )
    with pytest.raises(ValueError, match="missing required columns"):
        load_future_forecasts_data(root_dir=tmp_path)


def test_fallback_inventory_works_without_sales_cleaned_and_matches_full_history() -> None:
    """Verify fresh-clone fallback produces exact parity with full history and rejects corruption."""
    template_df = load_replenishment_template_data()
    future_df = load_future_forecasts_data()
    demand_stats_df = load_historical_demand_stats()

    completed_500 = template_df.copy()
    completed_500["on_hand"] = 25
    completed_500["on_order"] = 10
    completed_500["backorders"] = 2
    completed_500["lead_time_days"] = 7
    completed_500["service_level"] = 0.95

    res_fallback = evaluate_uploaded_inventory(
        uploaded_df=completed_500,
        history_df=None,
        future_df=future_df,
        demand_stats_df=demand_stats_df,
        require_all_series=True,
    )
    assert res_fallback["status"] == "ok"
    assert res_fallback["variability_source"] == "committed_demand_stats_fallback"
    assert res_fallback["summary"]["total_skus"] == 500

    # If local sales_cleaned.csv is present, verify exact numeric parity with fallback
    hist_df, _ = load_historical_sales()
    if hist_df is not None:
        res_full = evaluate_uploaded_inventory(
            uploaded_df=completed_500,
            history_df=hist_df,
            future_df=future_df,
            demand_stats_df=demand_stats_df,
            require_all_series=True,
        )
        assert res_full["status"] == "ok"
        assert res_full["variability_source"] == "local_full_history"
        pd.testing.assert_frame_equal(
            res_full["recommendations"],
            res_fallback["recommendations"],
            rtol=1e-12,
            atol=1e-12,
        )


def test_full_local_history_takes_precedence_over_fallback_report() -> None:
    """Verify full local history overrides demand_stats_df whenever available."""
    template_df = load_replenishment_template_data().head(3)
    future_df = load_future_forecasts_data().merge(
        template_df[["store", "item"]], on=["store", "item"], how="inner"
    )
    dates = pd.date_range("2017-12-20", periods=10, freq="D")
    # Constant sales => ddof=1 std is 0.0
    hist_df = pd.DataFrame(
        [
            {"date": dt, "store": int(r.store), "item": int(r.item), "sales": 30.0}
            for r in template_df.itertuples(index=False)
            for dt in dates
        ]
    )
    # Deliberately distinct fallback std (99.0) that must be ignored when history_df exists
    fake_stats = pd.DataFrame(
        [
            {
                "store": int(r.store),
                "item": int(r.item),
                "daily_demand_std": 99.0,
                "n_days": 100,
                "cutoff_date": SNAPSHOT_DATE,
            }
            for r in template_df.itertuples(index=False)
        ]
    )

    completed = template_df.copy()
    completed["on_hand"] = 20.0
    completed["on_order"] = 5.0
    completed["backorders"] = 0.0
    completed["lead_time_days"] = 7
    completed["service_level"] = 0.95

    res = evaluate_uploaded_inventory(
        uploaded_df=completed,
        history_df=hist_df,
        future_df=future_df,
        demand_stats_df=fake_stats,
        require_all_series=False,
    )
    assert res["status"] == "ok"
    assert res["variability_source"] == "local_full_history"
    assert np.allclose(res["recommendations"]["historical_daily_demand_std"], 0.0)


def test_missing_or_corrupted_fallback_stats_fail_safely() -> None:
    """Verify missing, negative, wrong-cutoff, or incomplete stats are rejected safely."""
    template_df = load_replenishment_template_data().head(3)
    future_df = load_future_forecasts_data().merge(
        template_df[["store", "item"]], on=["store", "item"], how="inner"
    )
    completed = template_df.copy()
    completed["on_hand"] = 20.0
    completed["on_order"] = 5.0
    completed["backorders"] = 0.0
    completed["lead_time_days"] = 7
    completed["service_level"] = 0.95

    # None stats + None history -> missing_history
    res_none = evaluate_uploaded_inventory(completed, history_df=None, future_df=future_df, demand_stats_df=None, require_all_series=False)
    assert res_none["status"] == "missing_history"
    assert res_none["recommendations"] is None

    valid_stats = pd.DataFrame(
        [
            {
                "store": int(r.store),
                "item": int(r.item),
                "daily_demand_std": 5.0,
                "n_days": 100,
                "cutoff_date": SNAPSHOT_DATE,
            }
            for r in template_df.itertuples(index=False)
        ]
    )

    # Negative std
    neg_stats = valid_stats.copy()
    neg_stats.loc[0, "daily_demand_std"] = -1.0
    res_neg = evaluate_uploaded_inventory(completed, history_df=None, future_df=future_df, demand_stats_df=neg_stats, require_all_series=False)
    assert res_neg["status"] == "invalid_inputs"
    assert res_neg["recommendations"] is None

    # Wrong cutoff date
    bad_cutoff = valid_stats.copy()
    bad_cutoff["cutoff_date"] = "2018-01-01"
    res_cut = evaluate_uploaded_inventory(completed, history_df=None, future_df=future_df, demand_stats_df=bad_cutoff, require_all_series=False)
    assert res_cut["status"] == "invalid_inputs"
    assert res_cut["recommendations"] is None

    # Missing series in stats
    short_stats = valid_stats.iloc[:2].copy()
    res_short = evaluate_uploaded_inventory(completed, history_df=None, future_df=future_df, demand_stats_df=short_stats, require_all_series=False)
    assert res_short["status"] == "invalid_inputs"
    assert res_short["recommendations"] is None


def test_store_item_filtering_horizon_and_gap_preserving_fallback() -> None:
    """Verify store/item slicing, 7/14/28-day horizons, and non-bridged origin traces."""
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
        assert "forecast_origin" in view["history"].columns
        assert view["history"]["forecast_origin"].nunique() == 3
        assert len(view["forecast"]) == horizon
        assert view["forecast"]["step_ahead"].tolist() == list(range(1, horizon + 1))

        fig = build_sku_trajectory_chart(
            view["history"],
            view["forecast"],
            2,
            15,
            horizon,
            history_source=view["history_source"],
        )
        assert isinstance(fig, go.Figure)
        # 3 separate sampled backtest origin traces + 1 benchmark forecast trace = 4 traces (no bridged gaps)
        assert len(fig.data) == 4
        assert "Sampled Backtest Actuals" in fig.layout.title.text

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


def test_demand_overview_fallback_labels_and_omitted_monthly_chart() -> None:
    """Verify fallback overview relabels KPIs accurately and omits partial-month aggregation."""
    bt_preds = load_backtest_predictions_data()
    future_df = load_future_forecasts_data()

    overview = summarize_demand_overview(
        history_df=None,
        backtest_df=bt_preds,
        future_df=future_df,
        date_range=(pd.Timestamp("2017-04-01"), pd.Timestamp("2017-04-28")),
    )
    assert overview["history_source"] == "backtest_actuals_fallback"
    assert overview["monthly_history"] is None
    assert "Sampled Backtest Actuals" in overview["labels"]["total_sales_label"]
    assert "Backtest Days" in overview["labels"]["avg_daily_label"]
    assert overview["n_history_days"] == 28
    assert "forecast_origin" in overview["daily_history"].columns

    # Full fallback (all 3 origins = 84 days) produces 3 separate origin traces without bridging gaps
    overview_all = summarize_demand_overview(
        history_df=None,
        backtest_df=bt_preds,
        future_df=future_df,
    )
    assert overview_all["monthly_history"] is None
    assert overview_all["n_history_days"] == 84
    fig_daily = build_daily_history_chart(
        overview_all["daily_history"],
        title=overview_all["labels"]["daily_chart_title"],
    )
    assert isinstance(fig_daily, go.Figure)
    assert len(fig_daily.data) == 3

    assert isinstance(build_backtest_actual_vs_predicted_chart(overview_all["daily_backtest"]), go.Figure)
    assert isinstance(build_benchmark_forecast_chart(overview_all["daily_future"]), go.Figure)


def test_demand_overview_full_history_keeps_monthly_chart() -> None:
    """Verify full-history presentation includes monthly totals and standard labels."""
    bt_preds = load_backtest_predictions_data()
    future_df = load_future_forecasts_data()
    dates = pd.date_range("2017-01-01", periods=65, freq="D")
    synth_hist = pd.DataFrame(
        [{"date": dt, "store": 1, "item": 1, "sales": 20.0} for dt in dates]
    )
    overview = summarize_demand_overview(synth_hist, bt_preds, future_df)
    assert overview["history_source"] == "local_full_history"
    assert overview["monthly_history"] is not None
    assert overview["labels"]["total_sales_label"] == "Total Historical Sales"
    assert isinstance(build_monthly_history_chart(overview["monthly_history"]), go.Figure)


def test_inventory_template_rejection_and_heatmap_helper() -> None:
    """Verify blank template rejection and heatmap builder."""
    template_df = load_replenishment_template_data()
    future_df = load_future_forecasts_data()
    err_tables = load_error_analysis_tables()

    tpl_status = inspect_template_status(template_df)
    assert tpl_status["row_count"] == 500
    assert tpl_status["unique_pairs"] == 500
    assert not tpl_status["is_complete"]

    res_blank = evaluate_uploaded_inventory(
        template_df, history_df=None, future_df=future_df, demand_stats_df=load_historical_demand_stats()
    )
    assert res_blank["status"] == "invalid_inputs"
    assert "missing/blank" in res_blank["error"]

    assert isinstance(build_store_item_heatmap(err_tables["store_item"]), go.Figure)
    assert isinstance(
        build_inventory_risk_chart(
            evaluate_uploaded_inventory(
                template_df.assign(
                    on_hand=20, on_order=5, backorders=0, lead_time_days=7, service_level=0.95
                ),
                history_df=None,
                future_df=future_df,
                demand_stats_df=load_historical_demand_stats(),
            )["recommendations"]
        ),
        go.Figure,
    )
