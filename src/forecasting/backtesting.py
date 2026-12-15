"""Stage 2 historical recursive backtesting and future operational forecasting."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation.metrics import BIAS_CONVENTION, compute_forecast_metrics
from src.evaluation.model_selection import (
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    REPORTS_DIR,
    TARGET_COLUMN,
    load_feature_dataset,
)
from src.forecasting.recursive import (
    build_selected_estimator,
    load_selected_model_config,
    recursive_forecast,
)

CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "sales_cleaned.csv"
RAW_TEST_PATH = PROJECT_ROOT / "data" / "raw" / "test.csv"

BACKTEST_PREDICTIONS_PATH = REPORTS_DIR / "recursive_backtest_predictions.csv"
BACKTEST_METRICS_PATH = REPORTS_DIR / "recursive_backtest_metrics.csv"
FUTURE_FORECASTS_PATH = REPORTS_DIR / "future_forecasts.csv"
METHODOLOGY_MD_PATH = REPORTS_DIR / "recursive_forecasting_methodology.md"

BACKTEST_ORIGINS: tuple[str, ...] = ("2017-03-31", "2017-04-30", "2017-05-31")
BACKTEST_HORIZON = 28
CUMULATIVE_HORIZONS: tuple[int, ...] = (7, 14, 28)

FUTURE_FORECAST_ORIGIN = "2017-12-31"
FUTURE_HORIZON = 28
H1_VALIDATION_END = "2017-06-30"


def load_cleaned_sales(path: Path = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load the cleaned store-item daily sales history sorted chronologically."""
    if not path.exists():
        raise FileNotFoundError(f"Cleaned sales dataset not found at {path}.")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["store", "item", "date"]).reset_index(drop=True)


def run_historical_backtesting(
    features_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run leak-free 28-day recursive backtesting across the 3 H1 2017 origins."""
    model_name = config["selected_candidate"]
    origin_frames: list[pd.DataFrame] = []

    for origin in BACKTEST_ORIGINS:
        origin_ts = pd.Timestamp(origin)
        horizon_end = origin_ts + pd.Timedelta(days=BACKTEST_HORIZON)
        if horizon_end > pd.Timestamp(H1_VALIDATION_END):
            raise ValueError(
                f"Backtest horizon from {origin} extends past H1 validation ({H1_VALIDATION_END})."
            )

        train_df = features_df[features_df["date"] <= origin_ts]
        history_df = cleaned_df[cleaned_df["date"] <= origin_ts]

        t0 = time.perf_counter()
        estimator = build_selected_estimator(config)
        estimator.fit(train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN])
        fit_s = time.perf_counter() - t0

        preds_df = recursive_forecast(
            model=estimator,
            history_df=history_df,
            forecast_origin=origin_ts,
            horizon=BACKTEST_HORIZON,
            model_name=model_name,
            clip_negative=True,
        )

        # Join actuals strictly after recursive predictions complete.
        actuals_window = cleaned_df[
            (cleaned_df["date"] > origin_ts) & (cleaned_df["date"] <= horizon_end)
        ][["date", "store", "item", "sales"]].rename(columns={"sales": "actual_sales"})

        merged = preds_df.merge(
            actuals_window,
            on=["date", "store", "item"],
            how="left",
            validate="one_to_one",
        )
        if merged["actual_sales"].isna().any():
            raise ValueError(f"Missing actual_sales when evaluating backtest origin {origin}.")

        merged["forecast_error"] = merged["predicted_sales"] - merged["actual_sales"]
        origin_frames.append(merged)
        print(
            f"[backtest origin={origin}] fit={fit_s:.1f}s, "
            f"rows={len(merged):,}, clipped={int(merged['clipped_at_zero'].sum())}"
        )

    predictions_df = (
        pd.concat(origin_frames, ignore_index=True)
        .sort_values(["forecast_origin", "date", "store", "item"])
        .reset_index(drop=True)
    )
    predictions_df = predictions_df[
        [
            "forecast_origin",
            "date",
            "store",
            "item",
            "step_ahead",
            "actual_sales",
            "predicted_sales",
            "forecast_error",
            "model_name",
            "clipped_at_zero",
        ]
    ]

    metric_rows: list[dict[str, Any]] = []
    for origin in BACKTEST_ORIGINS:
        origin_df = predictions_df[predictions_df["forecast_origin"] == origin]
        for horizon_days in CUMULATIVE_HORIZONS:
            subset = origin_df[origin_df["step_ahead"] <= horizon_days]
            metrics = compute_forecast_metrics(
                subset["actual_sales"].to_numpy(),
                subset["predicted_sales"].to_numpy(),
            )
            metric_rows.append(
                {
                    "aggregation_level": "by_origin",
                    "forecast_origin": origin,
                    "horizon_days": horizon_days,
                    "steps_included": f"1-{horizon_days}",
                    "model_name": model_name,
                    **metrics,
                }
            )

    for horizon_days in CUMULATIVE_HORIZONS:
        subset = predictions_df[predictions_df["step_ahead"] <= horizon_days]
        metrics = compute_forecast_metrics(
            subset["actual_sales"].to_numpy(),
            subset["predicted_sales"].to_numpy(),
        )
        metric_rows.append(
            {
                "aggregation_level": "across_origins",
                "forecast_origin": "all_3_origins",
                "horizon_days": horizon_days,
                "steps_included": f"1-{horizon_days}",
                "model_name": model_name,
                **metrics,
            }
        )

    metrics_df = pd.DataFrame(metric_rows)
    return predictions_df, metrics_df


def run_future_forecasting(
    features_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    config: dict[str, Any],
    raw_test_path: Path = RAW_TEST_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Refit selected config through 2017-12-31 and forecast 28 days from 2018-01-01."""
    if not raw_test_path.exists():
        raise FileNotFoundError(f"Raw Kaggle test.csv not found at {raw_test_path}.")

    test_df = pd.read_csv(raw_test_path)
    test_df["date"] = pd.to_datetime(test_df["date"])

    expected_cols = {"id", "date", "store", "item"}
    if not expected_cols.issubset(test_df.columns):
        raise ValueError(f"test.csv missing expected columns: {expected_cols - set(test_df.columns)}")
    if "sales" in test_df.columns:
        raise ValueError("Unexpected labeled 'sales' column found in test.csv.")

    series_pairs = sorted(
        {(int(r.store), int(r.item)) for r in test_df[["store", "item"]].drop_duplicates().itertuples(index=False)}
    )
    origin_ts = pd.Timestamp(FUTURE_FORECAST_ORIGIN)
    train_df = features_df[features_df["date"] <= origin_ts]
    history_df = cleaned_df[cleaned_df["date"] <= origin_ts]

    t0 = time.perf_counter()
    estimator = build_selected_estimator(config)
    estimator.fit(train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN])
    fit_s = time.perf_counter() - t0

    model_name = config["selected_candidate"]
    future_df = recursive_forecast(
        model=estimator,
        history_df=history_df,
        forecast_origin=origin_ts,
        horizon=FUTURE_HORIZON,
        model_name=model_name,
        series_filter=series_pairs,
        clip_negative=True,
    )

    test_window = test_df[
        (test_df["date"] >= future_df["date"].min())
        & (test_df["date"] <= future_df["date"].max())
    ][["id", "date", "store", "item"]].rename(columns={"id": "test_id"})

    aligned = future_df.merge(
        test_window,
        on=["date", "store", "item"],
        how="left",
        validate="one_to_one",
    )
    if aligned["test_id"].isna().any():
        raise ValueError("Some future forecast rows failed to align with test.csv keys.")

    aligned["test_id"] = aligned["test_id"].astype("int64")
    aligned["horizon_days"] = FUTURE_HORIZON
    aligned = aligned[
        [
            "date",
            "store",
            "item",
            "predicted_sales",
            "model_name",
            "forecast_origin",
            "step_ahead",
            "horizon_days",
            "test_id",
            "clipped_at_zero",
        ]
    ].sort_values(["date", "store", "item"]).reset_index(drop=True)

    meta = {
        "fit_seconds": fit_s,
        "train_rows": int(len(train_df)),
        "train_end": str(train_df["date"].max().date()),
        "test_csv_rows": int(len(test_df)),
        "test_csv_date_min": str(test_df["date"].min().date()),
        "test_csv_date_max": str(test_df["date"].max().date()),
        "aligned_series_count": len(series_pairs),
        "clipped_predictions": int(aligned["clipped_at_zero"].sum()),
    }
    print(
        f"[future forecast] fit={fit_s:.1f}s on {len(train_df):,} rows, "
        f"output={len(aligned):,} rows, clipped={meta['clipped_predictions']}"
    )
    return aligned, meta


def _format_markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells: list[str] = []
        for col in columns:
            val = row[col]
            if isinstance(val, float):
                cells.append(f"{val:.6f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_outputs(
    backtest_preds: pd.DataFrame,
    backtest_metrics: pd.DataFrame,
    future_df: pd.DataFrame,
    future_meta: dict[str, Any],
    config: dict[str, Any],
) -> None:
    """Persist Stage 2 CSV outputs and methodology Markdown documentation."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    preds_out = backtest_preds.copy()
    preds_out["date"] = preds_out["date"].dt.strftime("%Y-%m-%d")
    preds_out.to_csv(BACKTEST_PREDICTIONS_PATH, index=False)

    backtest_metrics.to_csv(BACKTEST_METRICS_PATH, index=False)

    future_out = future_df.copy()
    future_out["date"] = future_out["date"].dt.strftime("%Y-%m-%d")
    future_out.to_csv(FUTURE_FORECASTS_PATH, index=False)

    across_df = backtest_metrics[backtest_metrics["aggregation_level"] == "across_origins"]
    by_origin_df = backtest_metrics[backtest_metrics["aggregation_level"] == "by_origin"]

    md_lines = [
        "# Week 3 Stage 2 — Recursive Multi-Step Forecasting Methodology & Results",
        "",
        "## 1. Recursive Forecasting Design",
        "",
        f"- **Selected Model Configuration:** `{config['selected_candidate']}` (`{config['estimator_family']}`), loaded directly from `reports/selected_model_config.json` without retuning.",
        f"- **Feature Order (15 features):** `{', '.join(FEATURE_COLUMNS)}`.",
        "- **Per-Series History Buffer:** Forecasts are computed independently per `(store, item)` series. Each step uses the trailing 28 daily values ending on `t - 1` to compute `lag_1`, `lag_7`, `lag_14`, `lag_28`, `rolling_mean_7`, and `rolling_mean_28` identically to `notebooks/04_feature_engineering.ipynb`.",
        "- **Zero-Clipping Policy:** Model predictions below `0.0` are clipped to `0.0` before recording and before appending to the recursive history buffer, because unit retail demand cannot be negative. Clipping is flagged via `clipped_at_zero`.",
        "- **Leakage Prevention:** `prepare_series_history()` filters `date <= forecast_origin` before entering the forecast loop. Actual sales after the forecast origin are never accessed during prediction.",
        "",
        "## 2. Historical Recursive Backtesting (H1 2017 Only)",
        "",
        "- **Forecast Origins:** `2017-03-31`, `2017-04-30`, and `2017-05-31` (28-day horizon each -> latest backtest date `2017-06-28`, strictly inside H1 2017; H2 2017 was never used).",
        f"- **Total Backtest Rows:** `{len(preds_out):,}` (`3 origins x 28 days x 500 series`).",
        f"- **Error & Bias Convention:** `forecast_error = predicted_sales - actual_sales`; `{BIAS_CONVENTION}`.",
        "- **Cumulative Horizon Metrics:** Horizon `H` (`7`, `14`, or `28` days) evaluates all pooled steps `1..H` (`step_ahead <= H`) rather than only step `H`, reflecting cumulative multi-day demand accuracy relevant to replenishment lead times.",
        "",
        "### Aggregated Backtest Metrics Across All 3 Origins",
        "",
        _format_markdown_table(
            across_df,
            ["horizon_days", "steps_included", "mae", "rmse", "wape", "forecast_bias", "n_samples"],
        ),
        "",
        "### Per-Origin Cumulative Backtest Metrics",
        "",
        _format_markdown_table(
            by_origin_df,
            ["forecast_origin", "horizon_days", "mae", "rmse", "wape", "forecast_bias", "n_samples"],
        ),
        "",
        "## 3. Future Operational Forecasting (`2018-01-01` to `2018-01-28`)",
        "",
        f"- **Training Cutoff:** Refitted `{config['selected_candidate']}` on all `{future_meta['train_rows']:,}` labeled rows in `data/processed/sales_features.csv` through `{future_meta['train_end']}` (fit time `{future_meta['fit_seconds']:.2f}s`).",
        f"- **`test.csv` Alignment:** `data/raw/test.csv` contains `{future_meta['test_csv_rows']:,}` unlabeled rows (`{future_meta['test_csv_date_min']}` to `{future_meta['test_csv_date_max']}`) across `{future_meta['aligned_series_count']}` `(store, item)` pairs. All `{len(future_out):,}` rows in `reports/future_forecasts.csv` (`28 days x 500 series`) align 1-to-1 with `test.csv` keys via `test_id`. `test.csv` was never used as labeled training data.",
        "- **Operational Output Note:** Future forecasts (`2018-01-01` to `2018-01-28`) have no observed actuals and represent forward demand projections, not accuracy benchmarks.",
        f"- **Future Forecast Summary:** mean predicted sales = `{future_out['predicted_sales'].mean():.4f}`, min = `{future_out['predicted_sales'].min():.4f}`, max = `{future_out['predicted_sales'].max():.4f}`, clipped-at-zero count = `{future_meta['clipped_predictions']}`.",
        "",
        "## 4. Limitations & Assumptions",
        "",
        "- **Recursive error propagation:** Once `step_ahead > 1`, `lag_1` (and progressively `rolling_mean_7`, `lag_7`, `lag_14`, `lag_28`, `rolling_mean_28`) consumes model predictions rather than actual sales, causing expected error growth relative to Stage 1 one-step-ahead metrics.",
        "- **No exogenous drivers:** The dataset provides `date`, `store`, `item`, and `sales` only; promotions, pricing changes, holidays outside calendar fields, and stockouts are unobserved.",
        "- **Stationary relationship assumption:** Operational 2018 forecasts assume 2013–2017 store-item demand patterns continue without structural breaks.",
        "",
    ]
    METHODOLOGY_MD_PATH.write_text("\n".join(md_lines), encoding="utf-8")


def main() -> None:
    """Execute Stage 2 historical recursive backtesting and future forecasting."""
    config = load_selected_model_config()
    features_df = load_feature_dataset()
    cleaned_df = load_cleaned_sales()

    print("Running Stage 2 historical recursive backtesting...")
    backtest_preds, backtest_metrics = run_historical_backtesting(
        features_df=features_df,
        cleaned_df=cleaned_df,
        config=config,
    )

    print("Running Stage 2 future 28-day operational forecasting...")
    future_df, future_meta = run_future_forecasting(
        features_df=features_df,
        cleaned_df=cleaned_df,
        config=config,
    )

    write_outputs(
        backtest_preds=backtest_preds,
        backtest_metrics=backtest_metrics,
        future_df=future_df,
        future_meta=future_meta,
        config=config,
    )
    print(f"Saved: {BACKTEST_PREDICTIONS_PATH}")
    print(f"Saved: {BACKTEST_METRICS_PATH}")
    print(f"Saved: {FUTURE_FORECASTS_PATH}")
    print(f"Saved: {METHODOLOGY_MD_PATH}")


if __name__ == "__main__":
    main()
