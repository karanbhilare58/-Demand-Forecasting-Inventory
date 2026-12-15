"""Automated unit tests for Stage 3 forecast error analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.evaluation.error_analysis import (
    FIGURE_FILENAMES,
    build_all_error_tables,
    compute_grouped_error_metrics,
    generate_error_figures,
    load_backtest_predictions,
    write_error_analysis_report,
)


def _make_predictions_df(
    n_stores: int = 2,
    n_items: int = 3,
    n_steps: int = 28,
    origins: tuple[str, ...] = ("2017-03-31", "2017-04-30"),
) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows: list[dict[str, object]] = []
    for origin in origins:
        origin_ts = pd.Timestamp(origin)
        for step in range(1, n_steps + 1):
            dt = origin_ts + pd.Timedelta(days=step)
            for store in range(1, n_stores + 1):
                for item in range(1, n_items + 1):
                    actual = float(rng.integers(15, 90))
                    pred = float(max(0.0, actual + rng.normal(loc=-0.5, scale=4.0)))
                    rows.append(
                        {
                            "forecast_origin": origin,
                            "date": dt,
                            "store": store,
                            "item": item,
                            "step_ahead": step,
                            "actual_sales": actual,
                            "predicted_sales": pred,
                            "forecast_error": pred - actual,
                            "model_name": "dummy_model",
                            "clipped_at_zero": False,
                        }
                    )
    return pd.DataFrame(rows)


def test_grouped_error_metrics_accuracy_and_bias_sign() -> None:
    """Verify MAE, RMSE, WAPE, bias sign, and over/underprediction rates."""
    df = pd.DataFrame(
        {
            "forecast_origin": ["2017-03-31"] * 4,
            "date": pd.date_range("2017-04-01", periods=4, freq="D"),
            "store": [1, 1, 2, 2],
            "item": [1, 1, 1, 1],
            "step_ahead": [1, 2, 1, 2],
            "actual_sales": [10.0, 20.0, 30.0, 40.0],
            "predicted_sales": [12.0, 16.0, 33.0, 39.0],
            "forecast_error": [2.0, -4.0, 3.0, -1.0],
        }
    )
    store_metrics = compute_grouped_error_metrics(df, ["store"])
    assert len(store_metrics) == 2

    s1 = store_metrics[store_metrics["store"] == 1].iloc[0]
    # Errors for store 1: +2, -4 -> MAE=3, RMSE=sqrt(10), WAPE=6/30*100=20%, Bias=-1
    assert np.isclose(s1["mae"], 3.0)
    assert np.isclose(s1["rmse"], np.sqrt(10.0))
    assert np.isclose(s1["wape"], 20.0)
    assert np.isclose(s1["forecast_bias"], -1.0)
    assert np.isclose(s1["overprediction_pct"], 50.0)
    assert np.isclose(s1["underprediction_pct"], 50.0)
    assert s1["n_samples"] == 2

    s2 = store_metrics[store_metrics["store"] == 2].iloc[0]
    # Errors for store 2: +3, -1 -> MAE=2, RMSE=sqrt(5), Bias=+1
    assert np.isclose(s2["mae"], 2.0)
    assert np.isclose(s2["rmse"], np.sqrt(5.0))
    assert np.isclose(s2["forecast_bias"], 1.0)


def test_build_all_error_tables_grouping_coverage() -> None:
    """Verify store, item, step, origin, and store-item grouping counts."""
    preds_df = _make_predictions_df(n_stores=2, n_items=3, n_steps=28)
    tables = build_all_error_tables(preds_df)

    assert len(tables["overall"]) == 1
    assert len(tables["store"]) == 2
    assert len(tables["item"]) == 3
    assert len(tables["step"]) == 28
    assert (tables["step"]["n_samples"] == 12).all()
    assert len(tables["origin"]) == 2
    assert len(tables["store_item"]) == 6
    assert tables["step"]["step_ahead"].tolist() == list(range(1, 29))


def test_load_backtest_predictions_validation_edge_cases(tmp_path: Path) -> None:
    """Verify missing columns, duplicate keys, and inconsistent errors fail fast."""
    preds_df = _make_predictions_df(n_stores=1, n_items=1, n_steps=3, origins=("2017-03-31",))

    # Mismatched forecast_error
    bad_err_path = tmp_path / "bad_err.csv"
    bad_err = preds_df.copy()
    bad_err["forecast_error"] = bad_err["forecast_error"] + 5.0
    bad_err.to_csv(bad_err_path, index=False)
    with pytest.raises(ValueError, match="forecast_error"):
        load_backtest_predictions(bad_err_path)

    # Duplicate keys
    dup_path = tmp_path / "dup.csv"
    pd.concat([preds_df, preds_df.iloc[[0]]], ignore_index=True).to_csv(dup_path, index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        load_backtest_predictions(dup_path)

    # Missing required column
    missing_col_path = tmp_path / "missing_col.csv"
    preds_df.drop(columns=["step_ahead"]).to_csv(missing_col_path, index=False)
    with pytest.raises(ValueError, match="Missing required"):
        load_backtest_predictions(missing_col_path)

    # Invalid group column
    with pytest.raises(ValueError, match="Grouping columns"):
        compute_grouped_error_metrics(preds_df, ["nonexistent_col"])


def test_generate_figures_and_report_outputs(tmp_path: Path) -> None:
    """Verify all 8 figures and markdown report render cleanly on valid synthetic data."""
    preds_df = _make_predictions_df(n_stores=3, n_items=12, n_steps=28)
    tables = build_all_error_tables(preds_df)

    figs_dir = tmp_path / "figures"
    saved = generate_error_figures(preds_df, tables, figures_dir=figs_dir)
    assert len(saved) == 8
    assert [p.name for p in saved] == list(FIGURE_FILENAMES)
    for fig_path in saved:
        assert fig_path.exists()
        with Image.open(fig_path) as img:
            assert img.size[0] > 0 and img.size[1] > 0

    report_path = write_error_analysis_report(preds_df, tables, output_path=tmp_path / "report.md")
    assert report_path.exists()
    assert "## 10. Limitations & Recommendations" in report_path.read_text(encoding="utf-8")
