# Week 3 Stage 1 — Model Evaluation & Selection Summary

## 1. Evaluation Scope & Methodology

- **Evaluation Type:** All metrics in Stage 1 are **one-step-ahead** evaluations using engineered historical lag (`lag_1`, `lag_7`, `lag_14`, `lag_28`) and trailing rolling mean (`rolling_mean_7`, `rolling_mean_28`) features from `data/processed/sales_features.csv`.
- **Rolling-Origin Caveat:** The 3 expanding-window folds below measure **rolling one-step-ahead validation**, **not** recursive multi-day forecasting (which is implemented separately in Stage 2).
- **Forecast Bias Convention:** `Mean(Predicted Sales - Actual Sales); positive=overprediction, negative=underprediction`.
- **Verified Feature Order (15 features):** `store, item, year, month, day, day_of_week, week_of_year, quarter, is_weekend, lag_1, lag_7, lag_14, lag_28, rolling_mean_7, rolling_mean_28`.
- **Target Column:** `sales`.

### Rolling One-Step-Ahead Folds (Pre-Test Only)

- **Fold 1:** Train through `2016-12-31`; validate `2017-01-01` to `2017-03-01`.
- **Fold 2:** Train through `2017-03-01`; validate `2017-03-02` to `2017-04-30`.
- **Fold 3:** Train through `2017-04-30`; validate `2017-05-01` to `2017-06-29`.

## 2. Week 2 Reproduction & Full Validation Comparison (`2017-01-01` to `2017-06-30`)

| model | mae | rmse | wape | forecast_bias | n_samples |
| --- | --- | --- | --- | --- | --- |
| Selected (xgb_depth7_lr05_reg) | 5.936722 | 7.713696 | 10.564780 | 0.048891 | 90500 |
| XGBoost (Week 2 saved) | 5.937418 | 7.721819 | 10.566019 | 0.045589 | 90500 |
| Random Forest (Week 2 saved) | 6.087063 | 7.930230 | 10.832321 | -0.018199 | 90500 |
| Seasonal Naive (lag_7) | 8.462630 | 11.046334 | 15.059795 | -1.101061 | 90500 |
| Naive (lag_1) | 10.894011 | 14.891796 | 19.386595 | -0.147956 | 90500 |

## 3. Rolling One-Step-Ahead Validation Results (Mean Across 3 Folds)

> **Aggregation Note:** Each fold contains 30,000 validation rows (`90,000` total across the 3 folds). The summary metrics below (`mae`, `rmse`, `wape`, `forecast_bias`) are **unweighted arithmetic means across the three fold-level results**, **not** pooled prediction metrics recomputed over all 90,000 rows concatenated together.

| model | mae | rmse | wape | forecast_bias | n_samples |
| --- | --- | --- | --- | --- | --- |
| xgb_depth7_lr05_reg | 5.930875 | 7.672110 | 10.778997 | 0.043976 | 90000 |
| xgb_week2_baseline | 5.933589 | 7.679137 | 10.783647 | 0.035476 | 90000 |
| xgb_depth6_lr08_reg | 5.942004 | 7.682582 | 10.798875 | 0.053400 | 90000 |
| xgb_depth6_lr05 | 5.942123 | 7.685418 | 10.799089 | 0.046362 | 90000 |
| rf_compact | 6.208396 | 8.053850 | 11.294017 | -0.208365 | 90000 |
| Seasonal Naive (lag_7) | 8.459800 | 10.985765 | 15.371890 | -1.109889 | 90000 |
| Naive (lag_1) | 10.901222 | 14.758428 | 19.677533 | -0.127978 | 90000 |

### Per-Fold Breakdown

| split_or_fold | model | mae | rmse | wape | forecast_bias |
| --- | --- | --- | --- | --- | --- |
| fold_1 (train<=2016-12-31; val 2017-01-01..2017-03-01) | Naive (lag_1) | 9.044233 | 12.120169 | 21.478386 | -0.026300 |
| fold_1 (train<=2016-12-31; val 2017-01-01..2017-03-01) | Seasonal Naive (lag_7) | 7.247167 | 9.404653 | 17.210684 | -0.386033 |
| fold_1 (train<=2016-12-31; val 2017-01-01..2017-03-01) | rf_compact | 5.392466 | 6.975919 | 12.806112 | 0.660382 |
| fold_1 (train<=2016-12-31; val 2017-01-01..2017-03-01) | xgb_week2_baseline | 5.146868 | 6.669025 | 12.222863 | 0.323893 |
| fold_1 (train<=2016-12-31; val 2017-01-01..2017-03-01) | xgb_depth6_lr05 | 5.152311 | 6.672072 | 12.235788 | 0.303765 |
| fold_1 (train<=2016-12-31; val 2017-01-01..2017-03-01) | xgb_depth6_lr08_reg | 5.154258 | 6.674606 | 12.240412 | 0.324392 |
| fold_1 (train<=2016-12-31; val 2017-01-01..2017-03-01) | xgb_depth7_lr05_reg | 5.145348 | 6.661904 | 12.219253 | 0.301252 |
| fold_2 (train<=2017-03-01; val 2017-03-02..2017-04-30) | Naive (lag_1) | 11.047400 | 14.954431 | 19.080709 | -0.406800 |
| fold_2 (train<=2017-03-01; val 2017-03-02..2017-04-30) | Seasonal Naive (lag_7) | 8.939100 | 11.656579 | 15.439322 | -1.909900 |
| fold_2 (train<=2017-03-01; val 2017-03-02..2017-04-30) | rf_compact | 6.452680 | 8.422461 | 11.144859 | -1.344974 |
| fold_2 (train<=2017-03-01; val 2017-03-02..2017-04-30) | xgb_week2_baseline | 6.071483 | 7.850997 | 10.486468 | -0.116147 |
| fold_2 (train<=2017-03-01; val 2017-03-02..2017-04-30) | xgb_depth6_lr05 | 6.086241 | 7.867095 | 10.511957 | -0.097817 |
| fold_2 (train<=2017-03-01; val 2017-03-02..2017-04-30) | xgb_depth6_lr08_reg | 6.079046 | 7.856495 | 10.499530 | -0.092100 |
| fold_2 (train<=2017-03-01; val 2017-03-02..2017-04-30) | xgb_depth7_lr05_reg | 6.069046 | 7.846310 | 10.482258 | -0.096201 |
| fold_3 (train<=2017-04-30; val 2017-05-01..2017-06-29) | Naive (lag_1) | 12.612033 | 17.200685 | 18.473504 | 0.049167 |
| fold_3 (train<=2017-04-30; val 2017-05-01..2017-06-29) | Seasonal Naive (lag_7) | 9.193133 | 11.896064 | 13.465662 | -1.033733 |
| fold_3 (train<=2017-04-30; val 2017-05-01..2017-06-29) | rf_compact | 6.780041 | 8.763171 | 9.931080 | 0.059497 |
| fold_3 (train<=2017-04-30; val 2017-05-01..2017-06-29) | xgb_week2_baseline | 6.582417 | 8.517387 | 9.641609 | -0.101317 |
| fold_3 (train<=2017-04-30; val 2017-05-01..2017-06-29) | xgb_depth6_lr05 | 6.587819 | 8.517086 | 9.649522 | -0.066861 |
| fold_3 (train<=2017-04-30; val 2017-05-01..2017-06-29) | xgb_depth6_lr08_reg | 6.592708 | 8.516643 | 9.656684 | -0.072093 |
| fold_3 (train<=2017-04-30; val 2017-05-01..2017-06-29) | xgb_depth7_lr05_reg | 6.578231 | 8.508117 | 9.635478 | -0.073124 |

## 4. Selected Model & Rationale

- **Selected Candidate:** `xgb_depth7_lr05_reg` (`XGBRegressor`)
- **Description:** Mid-depth regularized XGBoost (500 trees, depth 7, lr 0.05, reg_alpha 0.1, reg_lambda 2.0).
- **Selection Criterion:** Lowest mean rolling one-step-ahead validation MAE across Folds 1–3, strictly without consulting the 2017 H2 test set.
- **Comparison vs. Week 2 Baseline:** The improvement over the Week 2 XGBoost configuration is **marginal** (3-fold mean rolling MAE improvement of `0.002714`, from `5.933589` to `5.930875`; full 2017 H1 validation MAE improvement of `0.000696`, from `5.937418` to `5.936722`).
- **Saved Artifact (local, git-ignored):** `models/selected_model.pkl` (trained through `2016-12-31`; fit time `22.28s`).
- **Configuration Document:** `reports/selected_model_config.json`.
- **Stage 2 Refitting Strategy:**
  - **Historical recursive backtesting:** Fit the selected configuration using **only** historical data available strictly before each forecast origin (never consuming future actuals).
  - **Future operational forecasting:** After model selection is finalized, refit the selected configuration using all available historical data through the latest dataset date (currently `2017-12-31`) before generating multi-day operational forecasts.

## 5. Store-Level Validation Performance (`2017-01-01` to `2017-06-30`, Selected Model)

| store | mae | rmse | wape | forecast_bias | mean_actual | mean_predicted |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 5.689495 | 7.356748 | 11.193586 | 0.158839 | 50.828177 | 50.987016 |
| 2 | 6.743468 | 8.730299 | 9.371839 | -0.066738 | 71.954586 | 71.887847 |
| 3 | 6.376480 | 8.229809 | 9.930947 | 0.052741 | 64.208177 | 64.260917 |
| 4 | 6.200655 | 8.017281 | 10.512813 | 0.151695 | 58.981878 | 59.133574 |
| 5 | 5.165287 | 6.668375 | 12.066309 | 0.073369 | 42.807514 | 42.880882 |
| 6 | 5.134579 | 6.634270 | 12.029414 | 0.047109 | 42.683536 | 42.730645 |
| 7 | 4.925598 | 6.345180 | 12.588471 | 0.076880 | 39.127845 | 39.204726 |
| 8 | 6.631743 | 8.591358 | 9.608652 | -0.128603 | 69.018453 | 68.889850 |
| 9 | 6.109994 | 7.857630 | 10.314736 | 0.074792 | 59.235580 | 59.310372 |
| 10 | 6.389926 | 8.268543 | 10.128350 | 0.048831 | 63.089503 | 63.138333 |

## 6. Item-Level Validation Highlights (`2017-01-01` to `2017-06-30`, Selected Model)

Across all 50 items (full rows in `reports/model_evaluation.csv`), validation WAPE ranges from **8.33%** to **18.09%** (median **10.87%**).

### Top 5 Items by Lowest Validation WAPE

| item | mae | rmse | wape | forecast_bias | mean_actual |
| --- | --- | --- | --- | --- | --- |
| 15 | 7.878807 | 10.041339 | 8.325340 | -0.723778 | 94.636464 |
| 13 | 7.689557 | 9.872372 | 8.474244 | -0.418306 | 90.740331 |
| 25 | 7.327372 | 9.345937 | 8.481514 | 0.003985 | 86.392265 |
| 28 | 8.003602 | 10.276721 | 8.494649 | -0.582611 | 94.219337 |
| 22 | 7.368173 | 9.431340 | 8.563187 | 0.220553 | 86.044751 |

### Bottom 5 Items by Highest Validation WAPE

| item | mae | rmse | wape | forecast_bias | mean_actual |
| --- | --- | --- | --- | --- | --- |
| 5 | 3.607732 | 4.568138 | 18.089129 | 0.006497 | 19.944199 |
| 47 | 4.035164 | 5.079909 | 16.971805 | 0.148815 | 23.775691 |
| 41 | 4.003455 | 5.030530 | 16.874511 | 0.167594 | 23.724862 |
| 4 | 3.932880 | 4.953389 | 16.761273 | 0.032591 | 23.464088 |
| 27 | 3.953203 | 4.985339 | 16.694192 | 0.183957 | 23.680110 |

## 7. Historical Test Period Comparison (`2017-07-01` to `2017-12-31` — Exposure Caveat)

> **Disclosure:** The `2017-07-01` to `2017-12-31` test partition was previously evaluated during Week 2 (`reports/model_comparison.csv`). Consequently, these figures are reported solely as a post-selection historical comparison and **not** as an untouched holdout benchmark.

| model | mae | rmse | wape | forecast_bias | n_samples |
| --- | --- | --- | --- | --- | --- |
| Selected (xgb_depth7_lr05_reg) | 6.252540 | 8.114178 | 10.184325 | -0.135579 | 92000 |
| XGBoost (Week 2 saved) | 6.260879 | 8.129999 | 10.197908 | -0.155431 | 92000 |
| Random Forest (Week 2 saved) | 6.453025 | 8.392492 | 10.510881 | -0.010809 | 92000 |
| Seasonal Naive (lag_7) | 9.214098 | 12.113728 | 15.008199 | 1.003380 | 92000 |
| Naive (lag_1) | 11.589739 | 15.863372 | 18.877715 | 0.116978 | 92000 |
