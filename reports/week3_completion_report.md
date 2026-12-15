# Week 3 Completion Report — Demand Forecasting & Inventory Optimization

- **Repository:** `https://github.com/karanbhilare58/-Demand-Forecasting-Inventory`
- **Branch:** `week3-inventory-optimization`
- **Scope:** End-to-end Week 3 implementation across Stage 1 (Model Evaluation & Selection), Stage 2 (Recursive Multi-Step Forecasting), Stage 3 (Forecast Error Analysis & Visualizations), and Stage 4 (Inventory Replenishment Module).

---

## 1. Executive Summary

Week 3 transformed the Week 1–2 exploratory and single-step notebook experiments into a tested, modular Python forecasting and inventory replenishment decision-support pipeline:

- **Stage 1 (`41974bed`):** Reproduced Week 2 baselines and saved tree models, evaluated 5 candidate configurations across 3 expanding-window rolling one-step-ahead folds in H1 2017 (`<= 2017-06-29`), and selected `xgb_depth7_lr05_reg` (`XGBRegressor`), which achieved a marginal `0.002714` rolling MAE improvement over the Week 2 XGBoost configuration (`5.930875` vs. `5.933589`) and `5.936722` MAE (`10.564780%` WAPE) on full H1 2017 validation.
- **Stage 2 (`3e9c77c6`):** Built a leak-free recursive multi-step forecasting engine under `src/forecasting/`, ran 28-day historical backtests from 3 H1 2017 origins (`42,000` rows; 28-day cumulative MAE `6.533827`, WAPE `9.825740%`), and generated `14,000` operational future forecast rows (`2018-01-01` to `2018-01-28`) aligned 1-to-1 with `data/raw/test.csv`.
- **Stage 3 (`f357a673`):** Produced granular error and bias diagnostics across stores, items, forecast steps (`1–28`), forecast origins (`3`), and store-item pairs (`500`), generating 5 grouped CSVs, 8 high-resolution 300-DPI figures, and `reports/forecast_error_analysis.md`.
- **Stage 4 (`4b526cdc`):** Implemented a validated continuous-review reorder-point replenishment calculator (`src/inventory/replenishment.py`), a 500-row blank operational input template (`2017-12-31` snapshot date), and a safe CLI runner (`scripts/run_replenishment.py`) that refuses to emit fabricated recommendations when operational inputs are missing.

All **21 automated tests** pass (`pytest tests/ -v`), no Week 4 dashboard or API has been built, and no real replenishment recommendations have been fabricated without real inventory data.

---

## 2. Original Week 3 Objectives

1. Reproduce and verify Week 2 baseline (`Naive`, `Seasonal Naive`) and tree-based (`Random Forest`, `XGBoost`) models using an explicit 15-feature schema and `Forecast Bias = Mean(Predicted - Actual)`.
2. Perform validation-only hyperparameter tuning and expanding-window rolling validation without tuning on the previously exposed H2 2017 test set.
3. Implement reusable multi-step recursive forecasting (7, 14, and 28 days) cleanly separating historical backtesting from unlabeled future operational forecasting.
4. Analyze forecast errors and residuals across store, item, step, origin, and store-item dimensions with reproducible visualizations.
5. Build a validated inventory replenishment calculator supporting lead-time demand, historical demand variability, safety stock, reorder point, inventory position, and suggested order quantity while strictly respecting dataset boundaries.
6. Verify everything with automated tests and clean, reviewable Git history on `week3-inventory-optimization`.

---

## 3. Deliverable-by-Deliverable Audit Table

| Requirement | Stage | Implemented Artifact(s) | Verification Status |
|---|---|---|---|
| 1. Evaluated forecasting model & config | Stage 1 | `src/evaluation/model_selection.py`, `reports/selected_model_config.json`, `reports/model_selection_summary.md`, local `models/selected_model.pkl` (ignored) | **Complete** (`xgb_depth7_lr05_reg` verified; 15-feature parity asserted) |
| 2. Baseline & model comparison | Stage 1 | `src/evaluation/metrics.py`, `reports/model_evaluation.csv` (`218` metric rows) | **Complete** (reproduces Week 2 val/test + 3 rolling folds + store/item splits) |
| 3. Forecast output dataset (backtest + future) | Stage 2 | `src/forecasting/recursive.py`, `src/forecasting/backtesting.py`, `reports/recursive_backtest_predictions.csv` (`42,000` rows), `reports/recursive_backtest_metrics.csv`, `reports/future_forecasts.csv` (`14,000` rows), `reports/recursive_forecasting_methodology.md` | **Complete** (zero future leakage; 1-to-1 `test.csv` key alignment) |
| 4. Inventory replenishment calculation module | Stage 4 | `src/inventory/replenishment.py`, `scripts/run_replenishment.py`, `data/templates/replenishment_inputs_template.csv` (`500` blank rows), `reports/replenishment_methodology.md` | **Complete** (CLI safely rejects blank template; zero fake recommendations) |
| 5. Forecast error visualizations & CSVs | Stage 3 | `src/evaluation/error_analysis.py`, `scripts/run_forecast_error_analysis.py`, 5 grouped CSVs (`store`, `item`, `step`, `origin`, `store_item`), 8 PNGs in `reports/figures/`, `reports/forecast_error_analysis.md` | **Complete** (all 591 grouped metric rows independently verified; 8 PNGs visually inspected) |
| 6. Documented assumptions, limitations & tests | Stages 1–4 | `tests/test_forecasting.py` (`10` tests), `tests/test_error_analysis.py` (`4` tests), `tests/test_replenishment.py` (`7` tests), `README.md`, `reports/week3_completion_report.md` | **Complete** (`21 passed` in `pytest`; `compileall` and `git diff --check` pass) |

---

## 4. Dataset Summary

- **Source:** Kaggle Store Item Demand Forecasting Challenge (`data/raw/train.csv`, `913,000` rows, `10` stores × `50` items = `500` series, `2013-01-01` to `2017-12-31`, `1,826` consecutive days per series, zero nulls, zero duplicates, `sales` range `0–231`, mean `52.25`, std `28.80`).
- **Cleaned Data (`data/processed/sales_cleaned.csv`):** `913,000` chronologically sorted records used for lag history (`Stage 2`) and historical daily demand variability (`Stage 4`).
- **Engineered Features (`data/processed/sales_features.csv`):** `899,000` rows (`2013-01-29` to `2017-12-31`) with exact 15 predictors (`store`, `item`, `year`, `month`, `day`, `day_of_week`, `week_of_year`, `quarter`, `is_weekend`, `lag_1`, `lag_7`, `lag_14`, `lag_28`, `rolling_mean_7`, `rolling_mean_28`).
- **Unlabeled Test Structure (`data/raw/test.csv`):** `45,000` rows (`2018-01-01` to `2018-03-31`, `id, date, store, item`), used solely to align the 28-day future forecast keys (`2018-01-01` to `2018-01-28`).

---

## 5. Model Selection Methodology & Regime Distinction

> **Important Regime Distinction:** The four evaluation/output regimes across Week 2–3 are **not interchangeable**:
> 1. **One-step validation metrics** (`2017-01-01` to `2017-06-30`, `90,500` rows, and 3-fold rolling one-step validation `2017-01-01` to `2017-06-29`, `90,000` rows) evaluate single-day predictions where lag/rolling features use **observed actual sales** up to `t - 1`.
> 2. **Historical recursive backtest metrics** (`2017-03-31`, `2017-04-30`, `2017-05-31` origins × 28 days, `42,000` rows) evaluate multi-day forecasts where lag/rolling features progressively consume **predicted sales** after step 1.
> 3. **Historical test results** (`2017-07-01` to `2017-12-31`, `92,000` rows) are one-step-ahead metrics on a split already examined during Week 2; they are reported solely for historical comparison, not as an untouched holdout.
> 4. **Future operational forecasts** (`2018-01-01` to `2018-01-28`, `14,000` rows) have no observed actual labels and are projections, not accuracy evaluations.

### Rolling One-Step-Ahead Validation (3 Expanding Folds, Unweighted Fold Mean)

- **Fold 1:** Train `<= 2016-12-31`; validate `2017-01-01` to `2017-03-01` (`30,000` rows)
- **Fold 2:** Train `<= 2017-03-01`; validate `2017-03-02` to `2017-04-30` (`30,000` rows)
- **Fold 3:** Train `<= 2017-04-30`; validate `2017-05-01` to `2017-06-29` (`30,000` rows)

| Candidate / Baseline | Mean MAE | Mean RMSE | Mean WAPE (%) | Mean Bias |
|---|---:|---:|---:|---:|
| **`xgb_depth7_lr05_reg` (Selected)** | **5.930875** | **7.672110** | **10.778997%** | +0.043976 |
| `xgb_week2_baseline` | 5.933589 | 7.679137 | 10.783647% | +0.035476 |
| `xgb_depth6_lr08_reg` | 5.942004 | 7.682582 | 10.798875% | +0.053400 |
| `xgb_depth6_lr05` | 5.942123 | 7.685418 | 10.799089% | +0.046362 |
| `rf_compact` | 6.208396 | 8.053850 | 11.294017% | -0.208365 |
| `Seasonal Naive (lag_7)` | 8.459800 | 10.985765 | 15.371890% | -1.109889 |
| `Naive (lag_1)` | 10.901222 | 14.758428 | 19.677533% | -0.127978 |

Selection of `xgb_depth7_lr05_reg` represents a **marginal numerical improvement** (`-0.002714` rolling MAE) over `xgb_week2_baseline`, driven consistently across all three pre-test folds without consulting H2 2017.

---

## 6. Baseline Comparison (Validation vs. Historical Exposed Test)

`Forecast Bias = Mean(Predicted Sales - Actual Sales)`.

| Model | H1 Val MAE | H1 Val RMSE | H1 Val WAPE | H1 Val Bias | Hist. Test MAE (Exposed) | Hist. Test RMSE (Exposed) | Hist. Test WAPE (Exposed) | Hist. Test Bias (Exposed) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Selected (`xgb_depth7_lr05_reg`)** | **5.936722** | **7.713696** | **10.564780%** | +0.048891 | **6.252540** | **8.114178** | **10.184325%** | -0.135579 |
| XGBoost (Week 2 saved) | 5.937418 | 7.721819 | 10.566019% | +0.045589 | 6.260879 | 8.129999 | 10.197908% | -0.155431 |
| Random Forest (Week 2 saved) | 6.087063 | 7.930230 | 10.832321% | -0.018199 | 6.453025 | 8.392492 | 10.510881% | -0.010809 |
| Seasonal Naive (`lag_7`) | 8.462630 | 11.046334 | 15.059795% | -1.101061 | 9.214098 | 12.113728 | 15.008199% | +1.003380 |
| Naive (`lag_1`) | 10.894011 | 14.891796 | 19.386595% | -0.147956 | 11.589739 | 15.863372 | 18.877715% | +0.116978 |

---

## 7. Recursive Forecasting Methodology & Results

- **Recursive Loop (`src/forecasting/recursive.py`):** Filters `date <= forecast_origin`, extracts the 28-day trailing sales window per `(store, item)` series, iteratively predicts `step_ahead = 1..horizon`, clips negative values at `0.0` (`0` clipped rows occurred in both backtesting and 2018 forecasting), and appends each prediction before computing the next step's `lag_1`, `lag_7`, `lag_14`, `lag_28`, `rolling_mean_7`, and `rolling_mean_28`.
- **Historical Recursive Backtesting (`reports/recursive_backtest_predictions.csv`, `42,000` rows):** Executed across origins `2017-03-31`, `2017-04-30`, and `2017-05-31` (latest forecast date `2017-06-28`, strictly inside H1 2017). Actual sales were merged strictly after forecasting completed.

### Cumulative Horizon Metrics Across Origins (`reports/recursive_backtest_metrics.csv`)

| Horizon | Steps | MAE | RMSE | WAPE (%) | Forecast Bias | Samples |
|---:|---|---:|---:|---:|---:|---:|
| 7-day | `1–7` | 6.563001 | 8.521244 | 9.873318% | -0.102725 | 10,500 |
| 14-day | `1–14` | 6.542904 | 8.448847 | 9.842478% | -0.198562 | 21,000 |
| 28-day | `1–28` | 6.533827 | 8.457072 | 9.825740% | -0.214730 | 42,000 |

- **Per-Origin 28-Day Results:**
  - `2017-03-31` (`14,000` rows): `MAE = 6.339504`, `RMSE = 8.204295`, `WAPE = 10.231914%`, `Bias = -0.347642`.
  - `2017-04-30` (`14,000` rows): `MAE = 6.503457`, `RMSE = 8.391421`, `WAPE = 9.755220%`, `Bias = -0.232742`.
  - `2017-05-31` (`14,000` rows): `MAE = 6.758520`, `RMSE = 8.765830`, `WAPE = 9.536964%`, `Bias = -0.063805`.
- **Future Operational Forecast (`reports/future_forecasts.csv`):** Refitted `xgb_depth7_lr05_reg` on all `899,000` rows through `2017-12-31` and generated `14,000` unlabeled projections for `2018-01-01` to `2018-01-28` (mean `42.3334`, range `7.8550–112.4911`), aligned 1-to-1 with `test.csv` via `test_id`.

---

## 8. Error Analysis Findings & Visualization References

Analyzed all `42,000` historical backtest predictions in [reports/forecast_error_analysis.md](reports/forecast_error_analysis.md):

- **Aggregate Residuals:** `MAE = 6.5338`, `RMSE = 8.4571`, `WAPE = 9.8257%`, `Bias = -0.2147`, `error_std = 8.4544`, `50.07%` overprediction vs. `49.93%` underprediction.
- **Volume Scaling (MAE vs. WAPE):** Higher-volume entities have larger absolute unit MAE and lower WAPE (`Store 2`: `MAE = 7.4490`, `WAPE = 8.76%`; `Item 28`: `MAE = 9.1723`, `WAPE = 8.23%`), whereas lower-volume entities have smaller unit MAE and higher WAPE (`Store 7`: `MAE = 5.3944`, `WAPE = 11.64%`; `Item 5`: `MAE = 3.8125`, `WAPE = 16.19%`).
- **Step & Origin Dynamics:** Per-step MAE fluctuates between `6.2134` (`Step 12`) and `6.8437` (`Step 4`) with weekly seasonality rather than exploding across steps 1–28. Rising spring-to-summer demand (`61.96` -> `70.87`) explains mild negative bias (`-0.2147` overall).
- **CSVs:** `reports/store_error_analysis.csv` (`10`), `reports/item_error_analysis.csv` (`50`), `reports/forecast_step_error_analysis.csv` (`28`), `reports/forecast_origin_error_analysis.csv` (`3`), `reports/store_item_error_analysis.csv` (`500`).
- **Visualizations (`reports/figures/`):**
  - `01_actual_vs_predicted_daily_total.png`
  - `02_residual_distribution.png`
  - `03_mae_by_forecast_step.png`
  - `04_wape_by_forecast_step.png`
  - `05_error_by_forecast_origin.png`
  - `06_store_mae_comparison.png`
  - `07_item_mae_top_bottom_10.png`
  - `08_store_item_mae_heatmap.png`

---

## 9. Replenishment Methodology & Formulas

Implemented in `src/inventory/replenishment.py` and documented in [reports/replenishment_methodology.md](reports/replenishment_methodology.md):

- **Lead-Time Demand:** $D_{\text{LT}} = \sum_{h=1}^{L} \hat{y}_{T_0 + h}$ (`1 <= L <= 28`, from `reports/future_forecasts.csv`)
- **Daily Variability:** $\sigma_d = \text{std}(\text{sales}_{t \le 2017\text{-}12\text{-}31},\ \text{ddof}=1)$ (from `data/processed/sales_cleaned.csv`)
- **Z-Score:** $Z = \Phi^{-1}(\text{service\_level})$ (`0.50 < service_level < 1.00`, via `scipy.stats.norm.ppf`)
- **Safety Stock:** $\text{SS} = Z \times \sigma_d \times \sqrt{L}$
- **Reorder Point:** $\text{ROP} = D_{\text{LT}} + \text{SS}$
- **Inventory Position:** $\text{IP} = \text{on\_hand} + \text{on\_order} - \text{backorders}$
- **Suggested Order Quantity:** $Q = \max(0,\ \lceil \text{ROP} - \text{IP} \rceil)$

Strict validation rejects missing/blank values, negative inventory, non-integer or out-of-range lead times, invalid service levels, duplicate/unknown series, wrong snapshot dates (`!= 2017-12-31`), and incomplete forecasts or histories. Because `data/templates/replenishment_inputs_template.csv` contains 500 blank operational rows, running `scripts/run_replenishment.py` halts cleanly and produces no `reports/replenishment_recommendations.csv`.

---

## 10. Testing & Validation Results

- **Pytest Suite (`python -m pytest tests/ -v`):** **21 passed, 0 failed, 0 skipped**:
  - `tests/test_forecasting.py`: 10 passed (lag/rolling parity, recursive history updates, zero future leakage, 7/14/28-day boundaries, 500-series coverage, zero-clipping & finiteness, missing/gapped history rejection, reproducibility).
  - `tests/test_error_analysis.py`: 4 passed (grouped metrics & bias sign, grouping coverage, validation edge cases, figure & report generation).
  - `tests/test_replenishment.py`: 7 passed (Z-scores, lead-time summation, `ddof=1` sample std & snapshot cutoff, SS/ROP/IP/Q formulas & zero-order cases, invalid/duplicate rejection, 500-row template & CLI rejection, 500-series synthetic reproducibility).
- **Compilation & Hygiene:** `python -m compileall -q src scripts` and `git diff --check` passed with exit code `0`.

---

## 11. Git Commit References (`week3-inventory-optimization`)

| Stage | Commit SHA | Commit Message |
|---|---|---|
| Stage 1 | `41974bedd5adf7dd12cef1f80512ebfadd98d2da` | `Week 3: Add forecasting model evaluation` |
| Stage 2 | `3e9c77c6217cf3e94c482df8f3c25468a5892403` | `Week 3: Implement recursive multi-step forecasting` |
| Stage 3 | `f357a673c8578bdc49bbff29602e55a7a4a92703` | `Week 3: Add forecast error analysis` |
| Stage 4 | `4b526cdce3d03ca94e9aa14ca3be3274c2e33b2e` | `Week 3: Implement inventory replenishment calculations` |

---

## 12. Limitations, Assumptions & Unresolved Dependencies

- **Unresolved Operational Inputs:** Live replenishment recommendations depend on connecting real ERP/WMS extracts for `on_hand`, `on_order`, `backorders`, `lead_time_days`, and `service_level`.
- **28-Day Horizon & Fixed Origin:** Replenishment lead times are bounded to `1–28` days anchored at `2017-12-31`.
- **Safety Stock Assumptions:** $\text{SS} = Z \times \sigma_d \times \sqrt{L}$ assumes independent daily demand, constant lead time, stable variance, and uses historical daily sales standard deviation rather than horizon-specific forecast residual variance.
- **Unobserved Exogenous & Commercial Factors:** Promotions, price changes, stockout censoring, MOQs, pack sizes, storage capacities, and holding/ordering costs are absent from the source dataset.
- **Non-Portable `requirements.txt`:** `requirements.txt` remains an unedited Week 1 environment export containing local `file:///` references; portable installation instructions are documented in `README.md`.

---

## 13. Final Week 3 Completion Assessment

All Week 3 technical deliverables—model selection, recursive multi-step forecasting, forecast error analysis and visualizations, inventory replenishment calculations, automated test coverage, and documentation—are complete, verified, and free of fabricated operational data. Ready for final Week 3 documentation commit, pull request review against `main`, and subsequent Week 4 dashboard/API integration once operational inventory data is available.
