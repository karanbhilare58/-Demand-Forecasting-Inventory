# Week 3 Stage 2 — Recursive Multi-Step Forecasting Methodology & Results

## 1. Recursive Forecasting Design

- **Selected Model Configuration:** `xgb_depth7_lr05_reg` (`XGBRegressor`), loaded directly from `reports/selected_model_config.json` without retuning.
- **Feature Order (15 features):** `store, item, year, month, day, day_of_week, week_of_year, quarter, is_weekend, lag_1, lag_7, lag_14, lag_28, rolling_mean_7, rolling_mean_28`.
- **Per-Series History Buffer:** Forecasts are computed independently per `(store, item)` series. Each step uses the trailing 28 daily values ending on `t - 1` to compute `lag_1`, `lag_7`, `lag_14`, `lag_28`, `rolling_mean_7`, and `rolling_mean_28` identically to `notebooks/04_feature_engineering.ipynb`.
- **Zero-Clipping Policy:** Model predictions below `0.0` are clipped to `0.0` before recording and before appending to the recursive history buffer, because unit retail demand cannot be negative. Clipping is flagged via `clipped_at_zero`.
- **Leakage Prevention:** `prepare_series_history()` filters `date <= forecast_origin` before entering the forecast loop. Actual sales after the forecast origin are never accessed during prediction.

## 2. Historical Recursive Backtesting (H1 2017 Only)

- **Forecast Origins:** `2017-03-31`, `2017-04-30`, and `2017-05-31` (28-day horizon each -> latest backtest date `2017-06-28`, strictly inside H1 2017; H2 2017 was never used).
- **Total Backtest Rows:** `42,000` (`3 origins x 28 days x 500 series`).
- **Error & Bias Convention:** `forecast_error = predicted_sales - actual_sales`; `Mean(Predicted Sales - Actual Sales); positive=overprediction, negative=underprediction`.
- **Cumulative Horizon Metrics:** Horizon `H` (`7`, `14`, or `28` days) evaluates all pooled steps `1..H` (`step_ahead <= H`) rather than only step `H`, reflecting cumulative multi-day demand accuracy relevant to replenishment lead times.

### Aggregated Backtest Metrics Across All 3 Origins

| horizon_days | steps_included | mae | rmse | wape | forecast_bias | n_samples |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | 1-7 | 6.563001 | 8.521244 | 9.873318 | -0.102725 | 10500 |
| 14 | 1-14 | 6.542904 | 8.448847 | 9.842478 | -0.198562 | 21000 |
| 28 | 1-28 | 6.533827 | 8.457072 | 9.825740 | -0.214730 | 42000 |

### Per-Origin Cumulative Backtest Metrics

| forecast_origin | horizon_days | mae | rmse | wape | forecast_bias | n_samples |
| --- | --- | --- | --- | --- | --- | --- |
| 2017-03-31 | 7 | 6.385954 | 8.296121 | 10.322283 | -0.147566 | 3500 |
| 2017-03-31 | 14 | 6.320467 | 8.195056 | 10.216240 | -0.263805 | 7000 |
| 2017-03-31 | 28 | 6.339504 | 8.204295 | 10.231914 | -0.347642 | 14000 |
| 2017-04-30 | 7 | 6.518838 | 8.387001 | 9.772952 | -0.117541 | 3500 |
| 2017-04-30 | 14 | 6.535092 | 8.372079 | 9.802567 | -0.212806 | 7000 |
| 2017-04-30 | 28 | 6.503457 | 8.391421 | 9.755220 | -0.232742 | 14000 |
| 2017-05-31 | 7 | 6.784212 | 8.869462 | 9.575767 | -0.043068 | 3500 |
| 2017-05-31 | 14 | 6.773154 | 8.769175 | 9.553840 | -0.119076 | 7000 |
| 2017-05-31 | 28 | 6.758520 | 8.765830 | 9.536964 | -0.063805 | 14000 |

## 3. Future Operational Forecasting (`2018-01-01` to `2018-01-28`)

- **Training Cutoff:** Refitted `xgb_depth7_lr05_reg` on all `899,000` labeled rows in `data/processed/sales_features.csv` through `2017-12-31` (fit time `26.22s`).
- **`test.csv` Alignment:** `data/raw/test.csv` contains `45,000` unlabeled rows (`2018-01-01` to `2018-03-31`) across `500` `(store, item)` pairs. All `14,000` rows in `reports/future_forecasts.csv` (`28 days x 500 series`) align 1-to-1 with `test.csv` keys via `test_id`. `test.csv` was never used as labeled training data.
- **Operational Output Note:** Future forecasts (`2018-01-01` to `2018-01-28`) have no observed actuals and represent forward demand projections, not accuracy benchmarks.
- **Future Forecast Summary:** mean predicted sales = `42.3334`, min = `7.8550`, max = `112.4911`, clipped-at-zero count = `0`.

## 4. Limitations & Assumptions

- **Recursive error propagation:** Once `step_ahead > 1`, `lag_1` (and progressively `rolling_mean_7`, `lag_7`, `lag_14`, `lag_28`, `rolling_mean_28`) consumes model predictions rather than actual sales, causing expected error growth relative to Stage 1 one-step-ahead metrics.
- **No exogenous drivers:** The dataset provides `date`, `store`, `item`, and `sales` only; promotions, pricing changes, holidays outside calendar fields, and stockouts are unobserved.
- **Stationary relationship assumption:** Operational 2018 forecasts assume 2013–2017 store-item demand patterns continue without structural breaks.
