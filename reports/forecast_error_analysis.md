# Week 3 Stage 3 — Forecast Error Analysis Report

## 1. Dataset & Analysis Scope

- **Source Data:** `reports/recursive_backtest_predictions.csv` (`42,000` observations = `3 forecast origins × 28 days × 500 store-item series`).
- **Backtest Forecast Origins:** `2017-03-31`, `2017-04-30`, and `2017-05-31`, covering forecast dates `2017-04-01` through `2017-06-28` inside H1 2017 validation.
- **Exclusions:** `reports/future_forecasts.csv` (`2018-01-01` to `2018-01-28`) is strictly excluded because actual 2018 sales are unobserved.
- **Model Analyzed:** `xgb_depth7_lr05_reg` (`XGBRegressor`), trained up to each respective forecast origin and executed recursively without access to future actual sales.

## 2. Metric Definitions & Sign Convention

- **MAE:** `Mean(|predicted_sales - actual_sales|)` (units).
- **RMSE:** `sqrt(Mean((predicted_sales - actual_sales)^2))` (units).
- **WAPE (%):** `Sum(|predicted_sales - actual_sales|) / Sum(|actual_sales|) * 100`.
- **Forecast Bias:** `Mean(Predicted Sales - Actual Sales); positive=overprediction, negative=underprediction` (`forecast_error = predicted_sales - actual_sales`).

## 3. Aggregate Backtest Metrics (All 42,000 Predictions)

| mae | rmse | wape | forecast_bias | error_std | overprediction_pct | underprediction_pct | n_samples | mean_actual | mean_predicted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6.5338 | 8.4571 | 9.8257 | -0.2147 | 8.4544 | 50.0738 | 49.9262 | 42000 | 66.4970 | 66.2823 |

- Overall residual distribution spans `p05 = -14.48` to `p95 = 13.21` units (median error `+0.015`, std `8.454`).
- Across all 42,000 forecasts, **49.93%** underpredict actual sales and **50.07%** overpredict actual sales, resulting in a slight net negative bias of `-0.2147` units.

## 4. Store-Level Findings (All 10 Stores)

| store | mae | rmse | wape | forecast_bias | mean_actual | mean_predicted | n_samples |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 7.4490 | 9.5748 | 8.7558 | -0.4565 | 85.0745 | 84.6180 | 4200 |
| 8 | 7.4469 | 9.6367 | 9.1175 | -0.8057 | 81.6769 | 80.8712 | 4200 |
| 10 | 7.0537 | 9.0784 | 9.4497 | -0.0992 | 74.6452 | 74.5461 | 4200 |
| 3 | 6.9730 | 8.9179 | 9.1742 | -0.2618 | 76.0069 | 75.7451 | 4200 |
| 4 | 6.8551 | 8.8262 | 9.8265 | -0.0928 | 69.7614 | 69.6686 | 4200 |
| 9 | 6.6563 | 8.5513 | 9.4943 | -0.2738 | 70.1086 | 69.8348 | 4200 |
| 1 | 6.2656 | 8.1151 | 10.4012 | -0.1702 | 60.2388 | 60.0686 | 4200 |
| 5 | 5.6403 | 7.2502 | 11.1403 | 0.0187 | 50.6298 | 50.6485 | 4200 |
| 6 | 5.6039 | 7.2041 | 11.1015 | 0.0286 | 50.4790 | 50.5076 | 4200 |
| 7 | 5.3944 | 6.8839 | 11.6385 | -0.0347 | 46.3493 | 46.3146 | 4200 |

- **Highest-MAE store:** Store `2` (`MAE = 7.4490`, `WAPE = 8.76%`, `mean_actual = 85.07`).
- **Lowest-MAE store:** Store `7` (`MAE = 5.3944`, `WAPE = 11.64%`, `mean_actual = 46.35`).
- Higher-volume stores exhibit larger absolute MAE in units while achieving lower relative percentage error (WAPE).

## 5. Item-Level Findings (All 50 Items)

- Across all 50 items (full table in `reports/item_error_analysis.csv`), MAE ranges from **3.8125** to **9.1723** (median **6.6849**), while WAPE ranges from **7.55%** (Item `22`, mean sales `101.66`) to **16.19%** (Item `5`, mean sales `23.54`).
- **Store-Item Granularity (`500` pairs):** In `reports/store_item_error_analysis.csv`, pair MAE spans `3.0696` (Store `5`, Item `5`) to `12.0082` (Store `2`, Item `28`).

## 6. Error Behavior Across Forecast Steps (Steps 1–28)

- **Step 1:** `MAE = 6.3854`, `RMSE = 8.3544`, `WAPE = 9.98%`, `Bias = -0.0406` (`1,500` rows).
- **Step 7:** `MAE = 6.5788`, `RMSE = 8.4562`, `WAPE = 9.37%`, `Bias = -0.3621`.
- **Step 14:** `MAE = 6.6603`, `RMSE = 8.4700`, `WAPE = 9.52%`, `Bias = -0.0241`.
- **Step 28:** `MAE = 6.5164`, `RMSE = 8.4169`, `WAPE = 9.29%`, `Bias = -0.1934`.
- **Lowest step MAE:** Step `12` (`MAE = 6.2134`); **highest step MAE:** Step `4` (`MAE = 6.8437`).
- Notice that per-step recursive error does not grow monotonically after week 1 because weekday periodicity (`day_of_week`, `is_weekend`) and seasonal upward spring-to-summer demand volume shift relative WAPE across the 28-day horizon.

## 7. Comparison of All Three Forecast Origins

| forecast_origin | mae | rmse | wape | forecast_bias | mean_actual | mean_predicted | n_samples |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2017-03-31 | 6.3395 | 8.2043 | 10.2319 | -0.3476 | 61.9581 | 61.6105 | 14000 |
| 2017-04-30 | 6.5035 | 8.3914 | 9.7552 | -0.2327 | 66.6664 | 66.4337 | 14000 |
| 2017-05-31 | 6.7585 | 8.7658 | 9.5370 | -0.0638 | 70.8666 | 70.8028 | 14000 |

- Mean actual demand rises across the three spring/early-summer windows (`61.96` -> `66.67` -> `70.87`), which increases unit MAE (`6.3395` -> `6.5035` -> `6.7585`) while WAPE improves (`10.23%` -> `9.76%` -> `9.54%`).
- All three origins show mild negative bias (`-0.3476`, `-0.2327`, `-0.0638`), consistent with recursive features lagging slightly behind an upward seasonal demand ramp.

## 8. Top 10 Highest-MAE and Bottom 10 Lowest-MAE Products

> **Interpretation Note:** Lower MAE indicates smaller absolute unit error and typically occurs on lower-volume items; it does **not** imply better percentage accuracy (WAPE).

### Top 10 Highest-MAE Items

| item | mae | rmse | wape | forecast_bias | mean_actual |
| --- | --- | --- | --- | --- | --- |
| 28 | 9.1723 | 11.6169 | 8.2300 | -1.8808 | 111.4488 |
| 15 | 8.8925 | 11.2946 | 7.9354 | -2.8497 | 112.0619 |
| 13 | 8.7890 | 11.1907 | 8.1954 | -0.5154 | 107.2429 |
| 18 | 8.6383 | 10.8908 | 8.0534 | -1.6465 | 107.2619 |
| 36 | 8.5588 | 10.6768 | 8.7535 | -0.4278 | 97.7750 |
| 12 | 8.4985 | 10.6790 | 9.5673 | -0.6151 | 88.8286 |
| 45 | 8.2985 | 10.5334 | 8.0549 | -1.4953 | 103.0238 |
| 38 | 8.2439 | 10.3785 | 8.0816 | -0.3817 | 102.0083 |
| 25 | 8.1659 | 10.3690 | 7.9703 | -0.2407 | 102.4536 |
| 10 | 8.0122 | 10.0636 | 8.5473 | -0.6396 | 93.7393 |

### Bottom 10 Lowest-MAE Items

| item | mae | rmse | wape | forecast_bias | mean_actual |
| --- | --- | --- | --- | --- | --- |
| 5 | 3.8125 | 4.8376 | 16.1939 | -0.1161 | 23.5429 |
| 41 | 4.2963 | 5.3877 | 15.2216 | -0.0885 | 28.2250 |
| 27 | 4.3356 | 5.4090 | 15.3771 | 0.0353 | 28.1952 |
| 1 | 4.3934 | 5.6240 | 15.7075 | -0.2625 | 27.9702 |
| 4 | 4.4032 | 5.4444 | 15.7842 | 0.0540 | 27.8964 |
| 47 | 4.4525 | 5.5637 | 15.7723 | -0.0790 | 28.2298 |
| 16 | 4.7816 | 5.9244 | 14.7939 | 0.5566 | 32.3214 |
| 40 | 4.9070 | 6.1502 | 13.0940 | 0.1322 | 37.4750 |
| 34 | 4.9161 | 6.1539 | 15.0821 | 0.2695 | 32.5952 |
| 49 | 4.9168 | 6.1617 | 13.1640 | 0.4627 | 37.3500 |

## 9. Key Observations from Visualizations (`reports/figures/`)

1. `01_actual_vs_predicted_daily_total.png`: Aggregate recursive predictions closely track the pronounced weekly demand peaks and troughs across all three 28-day windows, with slight underprediction on peak days in April and May.
2. `02_residual_distribution.png`: Residuals are centered near zero (`mean bias = -0.215`, `median = +0.015`) and roughly symmetric (`p05 = -14.48`, `p95 = 13.21`).
3. `03_mae_by_forecast_step.png` & `04_wape_by_forecast_step.png`: Step 1 starts at `MAE = 6.385` (`WAPE = 9.98%`), then per-step MAE fluctuates between `6.21` (Step `12`) and `6.84` (Step `4`) (`9.03%`–`10.73%` WAPE) across steps 1–28 without monotonic explosion.
4. `05_error_by_forecast_origin.png`: Absolute MAE increases monotonically from the March 31 origin (`6.340`) to the May 31 origin (`6.759`) while WAPE decreases monotonically (`10.23%` to `9.54%`) as average demand volume rises.
5. `06_store_mae_comparison.png`: Stores `2`, `8`, `10`, and `3` have the highest unit MAE (and highest sales volume), whereas Stores `7`, `6`, and `5` have the lowest unit MAE (and lowest sales volume).
6. `07_item_mae_top_bottom_10.png`: Low-volume items (`item 5`, `item 41`, `item 27`, `item 1`, `item 4`, `item 47`) occupy the lowest-MAE group (`3.81`–`4.92` MAE) despite carrying high WAPE (`~13%`–`16%`), confirming volume scaling drives absolute MAE differences.
7. `08_store_item_mae_heatmap.png`: Error concentrates in a consistent band of high-volume items across high-volume stores (notably Stores `2`, `8`, and `10`, e.g., Item `28`, Item `15`, Item `13`, Item `18`).

## 10. Limitations & Recommendations

- **Observed data boundaries:** The Kaggle dataset includes only `date`, `store`, `item`, and `sales`; causes of item/store-specific spikes (promotions, holidays, stockouts, price changes) cannot be established from these columns.
- **Horizon window limitation:** Backtests cover H1 2017 (`Apr–Jun` seasonal ramp-up) only; error behavior during Q4 holiday peaks or Q1 troughs is not measured in this Stage 3 backtest.
- **Recommendation for Stage 4 (Inventory Replenishment):** Use horizon- and series-appropriate forecast error standard deviations (`error_std` from historical recursive backtests) rather than assuming zero error or constant percentage error across low- and high-volume SKUs.
