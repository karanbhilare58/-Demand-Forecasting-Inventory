# Final Project Completion Report — Demand Forecasting & Inventory Optimization

- **Project:** Demand Forecasting & Inventory Optimization Using Machine Learning
- **Repository:** `https://github.com/karanbhilare58/-Demand-Forecasting-Inventory`
- **Scope:** End-to-End Weeks 1–4 Deliverables (EDA, Feature Engineering, Baselines, ML Model Selection, Recursive Forecasting, Forecast Error Analysis, Inventory Replenishment Module, and Interactive Streamlit + Plotly Dashboard)
- **Baseline Main Merge Verified:** `acc138f5f582b9d16807dc82817a3f54c0a8aaa1`

---

## 1. Executive Summary

Over Weeks 1 through 4, this project progressed from raw retail transaction exploration into a modular, tested, fresh-clone-ready demand forecasting and inventory replenishment decision-support system.

Key technical achievements across the four weekly phases:

1. **Data Auditing & Feature Engineering (Weeks 1–2):** Cleaned and validated **913,000** daily sales records spanning **10 stores** and **50 items** (`500` series) over **2013-01-01 to 2017-12-31** (`data/processed/sales_cleaned.csv`), generating **899,000** leak-free lagged feature rows (`2013-01-29` to `2017-12-31`, **15 ordered features**).
2. **Pre-Test Model Evaluation & Selection (Week 3 Stage 1):** Evaluated Naive, Seasonal Naive, Random Forest, and candidate regularized XGBoost models strictly within H1 2017 using three expanding-window rolling one-step-ahead folds without tuning on H2 2017. Selected `xgb_depth7_lr05_reg` (`XGBRegressor`), achieving **5.930875** 3-fold mean rolling MAE (a marginal **0.002714** MAE improvement over the Week 2 XGBoost configuration's `5.933589`), **5.936722** full H1 2017 validation MAE (**10.564780%** WAPE), and **6.252540** MAE (**10.184325%** WAPE) on the previously exposed H2 2017 historical test split.
3. **Recursive Multi-Step Forecasting & Backtesting (Week 3 Stage 2):** Built a leak-free recursive forecaster (`src/forecasting/`) supporting configurable 7-, 14-, and 28-day horizons. Executed 28-day backtests across three H1 2017 origins (`42,000` predictions; 28-day cumulative MAE **6.533827**, RMSE **8.457072**, WAPE **9.825740%**, Bias **-0.214730**) and generated **14,000** historical benchmark projections for **2018-01-01 to 2018-01-28** (`reports/future_forecasts.csv`) aligned 1-to-1 with `test.csv`.
4. **Error & Bias Diagnostics (Week 3 Stage 3):** Analyzed all `42,000` backtest residuals across stores, items, forecast steps (`1–28`), origins (`3`), and store-item combinations (`500`), producing 5 grouped CSV tables, 8 300-DPI diagnostic figures, and `reports/forecast_error_analysis.md`.
5. **Validated Inventory Replenishment Module (Week 3 Stage 4):** Implemented `src/inventory/replenishment.py` and `scripts/run_replenishment.py` for lead-time demand ($D_{\text{LT}}$), sample historical demand variability ($\sigma_d$, `ddof=1`), safety stock ($\text{SS}$), reorder point ($\text{ROP}$), inventory position ($\text{IP}$), and suggested order quantity ($Q$), paired with a 500-row blank operational input template (`2017-12-31` snapshot date).
6. **Interactive Dashboard & Fresh-Clone Hardening (Week 4):** Built a 4-page Streamlit + Plotly dashboard (`dashboard/`) backed by tested service modules, portable `requirements.txt`, and `reports/historical_demand_stats.csv` so all pages and replenishment CSV uploads operate reliably even on a fresh clone without Git-ignored local datasets (`data/raw/`, `data/processed/`, `models/`).

> **Operational Scope Disclosure:** The Kaggle dataset provides transaction counts (`sales`) only and contains **no** actual inventory balances, purchase orders, backorders, stockout flags, supplier lead times, or service-level targets. Consequently, no live replenishment recommendations are generated until real operational inputs are supplied via CSV upload or CLI, and the January 1–28, 2018 outputs represent **historical benchmark forecasts from origin `2017-12-31`**, not live current-date predictions. No REST API / FastAPI service is implemented.

---

## 2. Problem Statement

Retail inventory teams managing hundreds of store-SKU combinations face asymmetric operational risk: underforecasting triggers stockouts and lost revenue, while overforecasting inflates holding costs and working capital. Two common failure modes undermine notebook prototypes when moved toward operations:

1. **Evaluation & Target Leakage:** Standard train/test notebook workflows frequently reuse one-step teacher-forced lags (consuming actual sales at $t-1$) to report multi-week performance, masking error accumulation in true multi-day operational horizons, or repeatedly tune against a single exposed test split.
2. **Disconnect Between Point Forecasts and Replenishment Decisions:** A point forecast alone does not specify when or how much to order. Converting forecasts into actionable reorder decisions requires integrating lead-time cumulative demand, historical demand variability, target service levels, and net inventory position under strict validation—without inventing missing operational inputs.

This project solves both problems with an auditable multi-step recursive forecasting engine, strict regime-separated evaluation, and a validated reorder-point replenishment module exposed through an interactive Streamlit + Plotly decision-support dashboard.

---

## 3. Project Objectives

1. Audit, clean, and document historical daily store-item demand across 10 stores and 50 items (`2013-01-01` to `2017-12-31`).
2. Engineer leak-free calendar, lag, and shifted rolling-mean features consistent across training notebooks and production inference.
3. Evaluate Naive baselines, Random Forest, and regularized XGBoost candidates strictly on pre-test validation and 3-fold expanding-window rolling validation without tuning against H2 2017.
4. Implement a reusable recursive multi-step forecaster supporting 7-, 14-, and 28-day horizons with zero future-actual leakage.
5. Quantify forecast error and bias across stores, items, horizons, forecast origins, and individual SKU series.
6. Build a strictly validated inventory replenishment calculator grounded in explicit statistical assumptions and clear missing-data safeguards.
7. Deliver a fresh-clone-ready Streamlit + Plotly dashboard with comprehensive automated tests (`pytest`) and reproducible repository hygiene.

---

## 4. Dataset Description

The project uses the Kaggle **Store Item Demand Forecasting Challenge** dataset:

| Artifact | Availability | Rows | Date Range | Columns & Purpose |
|---|---|---:|---|---|
| `data/raw/train.csv` | Local-only (Git-ignored) | 913,000 | `2013-01-01` to `2017-12-31` | `date`, `store` (`1–10`), `item` (`1–50`), `sales` (`0–231`) |
| `data/raw/test.csv` | Local-only (Git-ignored) | 45,000 | `2018-01-01` to `2018-03-31` | `id`, `date`, `store`, `item` (unlabeled; used solely for `test_id` key alignment of days `1–28`) |
| `data/processed/sales_cleaned.csv` | Local-only (Git-ignored) | 913,000 | `2013-01-01` to `2017-12-31` | Chronologically sorted `(store, item, date)` panel |
| `data/processed/sales_features.csv` | Local-only (Git-ignored) | 899,000 | `2013-01-29` to `2017-12-31` | Target `sales` + exact 15 predictors (`28` initial warmup days dropped per series) |
| `reports/historical_demand_stats.csv` | **Committed** | 500 | Cutoff `2017-12-31` | Precomputed `daily_demand_std` (`ddof=1`), `n_days=1826`, `cutoff_date` per `(store, item)` |

Key structural facts verified in `reports/data_dictionary_and_dataset_documentation.md`:
- **Entity completeness:** Exactly `500` unique `(store, item)` combinations (`10 × 50`), each with `1,826` consecutive daily records (`0` missing dates, `0` nulls, `0` duplicates).
- **Sales summary (`913,000` rows):** Total `47,704,512` units, mean `52.25` units/SKU-day, median `47.00`, standard deviation `28.80`, minimum `0` (one occurrence: Store `6`, Item `4`, `2014-01-15`), maximum `231` (Store `2`, Item `15`, `2017-07-23`).

---

## 5. Data Cleaning and Exploratory Data Analysis

Completed in `notebooks/01_dataset_understanding.ipynb`, `notebooks/02_data_cleaning.ipynb`, and `notebooks/03_exploratory_data_analysis.ipynb`, documented in `reports/data_dictionary_and_dataset_documentation.md`, and summarized across 8 EDA figures (`01_daily_total_sales_trend.png` through `08_store_item_sales_heatmap.png`):

- **Cleaning Pipeline:** Converted ISO date strings to datetime, confirmed zero nulls, zero duplicates, and non-negative integer sales, sorted chronologically by `store, item, date`, and exported `data/processed/sales_cleaned.csv`.
- **Multi-Year Growth Trend:** Aggregate annual unit sales increased `+35.16%` over five years:
  - `2013`: `7,941,243` units (`43.51` mean units/SKU-day)
  - `2014`: `9,135,482` (`50.06`)
  - `2015`: `9,536,887` (`52.26`)
  - `2016`: `10,357,160` (`56.60`, leap year)
  - `2017`: `10,733,740` (`58.82`)
- **Strong Annual Seasonality:** Mean sales nearly double from January (`35.52` units) to the July peak (`67.00` units), before easing back through December (`39.37` units).
- **Day-of-Week Seasonality:** Mean unit sales rise monotonically across the week from Monday (`41.43`) to Sunday (`62.14`, ~1.50× Monday volume).
- **Store & Item Skew:** Store `2` (`6,120,128` total; `67.03` mean) and Store `8` (`5,856,169`; `64.14` mean) generate roughly `1.84×` and `1.76×` the volume of Store `7` (`3,320,009`; `36.36` mean). Items range nearly `4.8×` in volume from Item `15` (`1,607,442`; `88.03` mean) and Item `28` (`1,604,713`; `87.88` mean) down to Item `5` (`335,230`; `18.36` mean).

---

## 6. Feature Engineering

Implemented in `notebooks/04_feature_engineering.ipynb` and mirrored identically inside `src/forecasting/recursive.py` (`FEATURE_COLUMNS`):

1. **Identifiers (`2`):** `store`, `item`
2. **Calendar Features (`7`):** `year`, `month`, `day`, `day_of_week` (`0=Mon..6=Sun`), `week_of_year` (ISO week), `quarter` (`1–4`), `is_weekend` (`1` if Sat/Sun else `0`)
3. **Lag Features (`4`, grouped by `(store, item)`):** `lag_1`, `lag_7`, `lag_14`, `lag_28`
4. **Shifted Trailing Rolling Means (`2`, grouped by `(store, item)`):**
   - `rolling_mean_7`: 7-day rolling average computed on `sales.shift(1)` ($t-1$ through $t-7$)
   - `rolling_mean_28`: 28-day rolling average computed on `sales.shift(1)` ($t-1$ through $t-28$)

**Exact 15-Feature Model Order:**
`["store", "item", "year", "month", "day", "day_of_week", "week_of_year", "quarter", "is_weekend", "lag_1", "lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_mean_28"]`.

Feature importance reports (`reports/xgboost_feature_importance.csv` and `reports/random_forest_feature_importance.csv`) confirm that recent level and weekly periodicity dominate: in Week 2 XGBoost, `rolling_mean_7` (`0.4840`), `lag_7` (`0.2103`), `rolling_mean_28` (`0.0962`), `is_weekend` (`0.0655`), `lag_14` (`0.0523`), and `day_of_week` (`0.0424`) account for over `95%` of split gain.

---

## 7. Baseline Forecasting

Evaluated in `notebooks/05_baseline_forecasting.ipynb` and reproduced in Stage 1 (`src/evaluation/model_selection.py`):

- **Naive (`lag_1`):** Predicts tomorrow's sales equal to yesterday's sales ($\hat{y}_t = y_{t-1}$).
- **Seasonal Naive (`lag_7`):** Predicts today's sales equal to the same weekday one week prior ($\hat{y}_t = y_{t-7}$).

On both pre-test H1 2017 validation and H2 2017 historical comparison, Seasonal Naive outperforms Naive by ~4.3 percentage points of WAPE (`15.06%` vs. `19.39%` in H1 validation; `15.01%` vs. `18.88%` in H2 historical test), confirming that weekly periodicity is a primary baseline signal before machine learning is introduced.

---

## 8. Machine Learning Models

Three ML architectures / candidate families were evaluated:

1. **Random Forest (`notebooks/06_random_forest_model.ipynb` & `rf_compact`):**
   - Week 2 saved model (`models/random_forest_model.pkl`, local): `RandomForestRegressor(n_estimators=100, max_depth=15, ...)`.
   - Stage 1 rolling comparison compact baseline (`rf_compact`) for bounded runtime benchmarking.
2. **Week 2 XGBoost (`notebooks/07_xgboost_model.ipynb`):**
   - Saved baseline (`models/xgboost_model.pkl`, local): `max_depth=8`, `n_estimators=500`, trained up to `2016-12-31`.
3. **Stage 1 Candidate XGBoost Models (`src/evaluation/model_selection.py`):**
   - Tuned strictly on three H1 2017 rolling expanding folds using histogram-based gradient boosting (`tree_method="hist"`, `objective="reg:squarederror"`, `eval_metric="mae"`, `random_state=42`):
     - `xgb_week2_baseline`
     - `xgb_depth6_lr05`
     - `xgb_depth6_lr08_reg`
     - `xgb_depth7_lr05_reg` (**Selected**)

### Selected Model Configuration (`reports/selected_model_config.json`)

```json
{
  "selected_candidate": "xgb_depth7_lr05_reg",
  "estimator_family": "XGBRegressor",
  "parameters": {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 7,
    "min_child_weight": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 2.0,
    "objective": "reg:squarederror",
    "eval_metric": "mae",
    "tree_method": "hist",
    "n_jobs": -1,
    "random_state": 42
  }
}
```

---

## 9. Model Evaluation and Selection

### Strict Regime Separation & Sign Convention

All error metrics follow explicit mathematical definitions (`src/evaluation/metrics.py`):

$$\text{MAE} = \frac{1}{N}\sum_{i=1}^{N}|\hat{y}_i - y_i|, \qquad \text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i - y_i)^2}, \qquad \text{WAPE (\%)} = \frac{\sum_{i=1}^{N}|\hat{y}_i - y_i|}{\sum_{i=1}^{N}|y_i|} \times 100$$

$$\text{Forecast Bias} = \frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i - y_i) \quad (+\text{ overprediction},\ -\text{ underprediction})$$

Critically, five distinct evaluation/output regimes exist across the project and are **not interchangeable**:

1. **Three-Fold Rolling One-Step-Ahead Validation (H1 2017 Pre-Test):** Used strictly for hyperparameter candidate selection (`Fold 1: 2017-01-01..2017-03-01`, `Fold 2: 2017-03-02..2017-04-30`, `Fold 3: 2017-05-01..2017-06-29`, `30,000` rows each). Reported summary metrics are **unweighted arithmetic means across the 3 fold-level metrics**, not pooled concatenation metrics.
2. **Full H1 2017 One-Step Validation (`2017-01-01` to `2017-06-30`, `90,500` rows):** Teacher-forced one-step evaluation (lags consume actual $t-1$ sales).
3. **Previously Exposed H2 2017 Historical Test (`2017-07-01` to `2017-12-31`, `92,000` rows):** Evaluated during Week 2 (`reports/model_comparison.csv`). Never used in Stage 1 tuning or model selection; reported solely as a post-selection historical comparison, **not** an untouched holdout.
4. **Historical Recursive Backtesting (`2017-03-31`, `2017-04-30`, `2017-05-31` origins × 28 days, `42,000` rows):** True multi-step recursive forecasts consuming predicted sales after step 1.
5. **Historical January 2018 Benchmark Forecasts (`2018-01-01` to `2018-01-28`, `14,000` rows):** Unlabeled projections from `2017-12-31` origin; not accuracy results or live current-date predictions.

### Rolling One-Step-Ahead Validation (Unweighted 3-Fold Mean, `reports/model_evaluation.csv`)

| Candidate / Baseline | Mean MAE | Mean RMSE | Mean WAPE (%) | Mean Bias | Samples |
|---|---:|---:|---:|---:|---:|
| **`xgb_depth7_lr05_reg` (Selected)** | **5.930875** | **7.672110** | **10.778997%** | +0.043976 | 90,000 |
| `xgb_week2_baseline` | 5.933589 | 7.679137 | 10.783647% | +0.035476 | 90,000 |
| `xgb_depth6_lr08_reg` | 5.942004 | 7.682582 | 10.798875% | +0.053400 | 90,000 |
| `xgb_depth6_lr05` | 5.942123 | 7.685418 | 10.799089% | +0.046362 | 90,000 |
| `rf_compact` | 6.208396 | 8.053850 | 11.294017% | -0.208365 | 90,000 |
| Seasonal Naive (`lag_7`) | 8.459800 | 10.985765 | 15.371890% | -1.109889 | 90,000 |
| Naive (`lag_1`) | 10.901222 | 14.758428 | 19.677533% | -0.127978 | 90,000 |

`xgb_depth7_lr05_reg` won all three individual pre-test folds consistently (`Fold 1 MAE = 5.145348`, `Fold 2 MAE = 6.069046`, `Fold 3 MAE = 6.578231`), delivering a **marginal `0.002714` MAE improvement** over `xgb_week2_baseline`.

### Full H1 Validation vs. Previously Exposed H2 Historical Test

| Model | H1 Val MAE | H1 Val RMSE | H1 Val WAPE | H1 Val Bias | Hist. Test MAE (Exposed) | Hist. Test RMSE (Exposed) | Hist. Test WAPE (Exposed) | Hist. Test Bias (Exposed) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Selected (`xgb_depth7_lr05_reg`)** | **5.936722** | **7.713696** | **10.564780%** | +0.048891 | **6.252540** | **8.114178** | **10.184325%** | -0.135579 |
| XGBoost (Week 2 saved) | 5.937418 | 7.721819 | 10.566019% | +0.045589 | 6.260879 | 8.129999 | 10.197908% | -0.155431 |
| Random Forest (Week 2 saved) | 6.087063 | 7.930230 | 10.832321% | -0.018199 | 6.453025 | 8.392492 | 10.510881% | -0.010809 |
| Seasonal Naive (`lag_7`) | 8.462630 | 11.046334 | 15.059795% | -1.101061 | 9.214098 | 12.113728 | 15.008199% | +1.003380 |
| Naive (`lag_1`) | 10.894011 | 14.891796 | 19.386595% | -0.147956 | 11.589739 | 15.863372 | 18.877715% | +0.116978 |

---

## 10. Recursive Forecasting

Implemented in `src/forecasting/recursive.py` and `src/forecasting/backtesting.py` (documented in `reports/recursive_forecasting_methodology.md`):

1. **Strict Origin Cutoff (`prepare_series_history`):** Filters observations to `date <= forecast_origin` and retains the trailing 28 daily sales values per `(store, item)` series. Future actuals never enter the recursive loop.
2. **Iterative Prediction & Buffer Update (`recursive_forecast_series`):** For each `step_ahead` from `1` to `horizon_days` (`7`, `14`, or `28`), computes calendar features for `target_date` and extracts `lag_1`, `lag_7`, `lag_14`, `lag_28`, `rolling_mean_7`, and `rolling_mean_28` from the internal buffer, predicts $\hat{y}$, clips negative outputs at `0.0` (`clipped_at_zero` flag; `0` clipped rows observed), and appends $\hat{y}$ before advancing one day.
3. **Separate Fitting Protocol:**
   - **Historical Backtesting (`reports/recursive_backtest_predictions.csv`, `42,000` rows):** Refits `xgb_depth7_lr05_reg` independently on rows `<= origin` for three H1 2017 origins (`2017-03-31`, `2017-04-30`, `2017-05-31`) and forecasts 28 days (`latest backtest date = 2017-06-28`).
   - **January 2018 Benchmark Forecast (`reports/future_forecasts.csv`, `14,000` rows):** Refits `xgb_depth7_lr05_reg` on all `899,000` labeled feature rows through `2017-12-31` and generates 28-day forecasts (`2018-01-01` to `2018-01-28`, mean `42.3334`, range `7.8550–112.4911`) aligned 1-to-1 with `data/raw/test.csv` via `test_id`.

### Cumulative Recursive Backtest Performance (`reports/recursive_backtest_metrics.csv`)

| Aggregation | Horizon / Origin | Steps Included | MAE | RMSE | WAPE (%) | Forecast Bias | Samples |
|---|---|---|---:|---:|---:|---:|---:|
| Across all 3 origins | **7-day** | `1–7` | 6.563001 | 8.521244 | 9.873318% | -0.102725 | 10,500 |
| Across all 3 origins | **14-day** | `1–14` | 6.542904 | 8.448847 | 9.842478% | -0.198562 | 21,000 |
| Across all 3 origins | **28-day** | `1–28` | 6.533827 | 8.457072 | 9.825740% | -0.214730 | 42,000 |
| Origin `2017-03-31` | 28-day | `1–28` | 6.339504 | 8.204295 | 10.231914% | -0.347642 | 14,000 |
| Origin `2017-04-30` | 28-day | `1–28` | 6.503457 | 8.391421 | 9.755220% | -0.232742 | 14,000 |
| Origin `2017-05-31` | 28-day | `1–28` | 6.758520 | 8.765830 | 9.536964% | -0.063805 | 14,000 |

Compared with full H1 2017 one-step validation (`MAE = 5.936722`), recursive 28-day backtesting increases MAE by ~`0.60` units (`6.533827`) due to recursive feature feedback—quantifying realistic multi-week degradation that one-step validation hides.

---

## 11. Forecast Error Analysis

Implemented in `src/evaluation/error_analysis.py` and `scripts/run_forecast_error_analysis.py`, strictly using the `42,000` labeled recursive backtest observations (`reports/forecast_error_analysis.md`):

- **Aggregate Residuals (`42,000` predictions):** `MAE = 6.5338`, `RMSE = 8.4571`, `WAPE = 9.8257%`, `Bias = -0.2147`, `error_std = 8.4544`, `median error = +0.015`, `p05 = -14.48` to `p95 = 13.21`; `50.07%` overprediction vs. `49.93%` underprediction.
- **Volume-Driven MAE vs. WAPE Divergence:**
  - High-volume entities carry higher unit MAE yet lower WAPE: Store `2` (`MAE = 7.4490`, `WAPE = 8.76%`, mean sales `85.07`), Store `8` (`MAE = 7.4469`, `WAPE = 9.12%`); Item `28` (`MAE = 9.1723`, `WAPE = 8.23%`), Item `15` (`MAE = 8.8925`, `WAPE = 7.94%`).
  - Low-volume entities show smaller unit MAE yet higher percentage WAPE: Store `7` (`MAE = 5.3944`, `WAPE = 11.64%`, mean sales `46.35`); Item `5` (`MAE = 3.8125`, `WAPE = 16.19%`, mean sales `23.54`).
  - Across all `500` `(store, item)` pairs (`reports/store_item_error_analysis.csv`), MAE spans `3.0696` (Store `5`, Item `5`) to `12.0082` (Store `2`, Item `28`).
- **Horizon Stability (`1–28` days):** Per-step MAE (`1,500` observations per step) ranges from `6.2134` (Step `12`) to `6.8437` (Step `4`), finishing at `6.5164` (`WAPE = 9.29%`) on Step `28`. Weekly calendar features anchor periodicity so errors do not diverge uncontrollably over 28 days, though spring-to-summer upward volume (`61.96` -> `70.87`) causes mild negative bias across origins (`-0.3476`, `-0.2327`, `-0.0638`).
- **Outputs:** 5 grouped CSVs (`store`, `item`, `forecast_step`, `forecast_origin`, `store_item`) and 8 300-DPI diagnostic figures (`01_actual_vs_predicted_daily_total.png` through `08_store_item_mae_heatmap.png`) under `reports/figures/`.

---

## 12. Inventory Optimization Methodology

Implemented in `src/inventory/replenishment.py` and `scripts/run_replenishment.py` (documented in `reports/replenishment_methodology.md`):

### Formulas

Given an operational input snapshot anchored at `inventory_snapshot_date = 2017-12-31`:

1. **Lead-Time Forecast Demand ($D_{\text{LT}}$):** Sum of `predicted_sales` from `reports/future_forecasts.csv` over days `1..L` (`1 <= L <= 28`):
   $$D_{\text{LT}} = \sum_{h=1}^{L} \hat{y}_{T_0 + h}$$
2. **Historical Daily Demand Variability ($\sigma_d$):** Sample standard deviation (`ddof=1`) of historical daily unit sales on or before `2017-12-31` (`n_days >= 2`).
3. **Service-Level Z-Score ($Z$):** $Z = \Phi^{-1}(\text{service\_level})$ via `scipy.stats.norm.ppf` for `0.50 < service_level < 1.00`.
4. **Safety Stock ($\text{SS}$):**
   $$\text{SS} = Z \times \sigma_d \times \sqrt{L}$$
5. **Reorder Point ($\text{ROP}$):** $\text{ROP} = D_{\text{LT}} + \text{SS}$
6. **Inventory Position ($\text{IP}$):** $\text{IP} = \text{on\_hand} + \text{on\_order} - \text{backorders}$
7. **Suggested Order Quantity ($Q$):**
   $$Q = \max\left(0,\ \lceil \text{ROP} - \text{IP} \rceil\right)$$

### Input Schema, Validation & Fresh-Clone Fallback

- **Blank Operational Template (`data/templates/replenishment_inputs_template.csv`):** Exactly `500` rows (`inventory_snapshot_date = 2017-12-31`), leaving `on_hand`, `on_order`, `backorders`, `lead_time_days`, and `service_level` blank.
- **Strict Input Guardrails:** Rejects blank/missing values, negative inventory quantities, non-integer or out-of-range lead times (`not in 1..28`), invalid service levels (`not in (0.50, 1.00)`), wrong snapshot dates (`!= 2017-12-31`), duplicate or unknown `(store, item)` pairs, and missing forecasts/history without silent imputation.
- **Fresh-Clone Variability Fallback (`reports/historical_demand_stats.csv`):** Because `data/processed/sales_cleaned.csv` is Git-ignored, `dashboard/services/inventory_service.py` prefers full local history when present and falls back to the committed precomputed 500-row table (`daily_demand_std` using `ddof=1`, `n_days=1826`, `cutoff_date=2017-12-31`) when local history is absent. Zero-stock or corrupted fallback files fail safely with explicit diagnostic errors.

---

## 13. Dashboard Architecture and Functionality

Built in Week 4 using Streamlit (`1.40+`) and Plotly (`5.24+`) under `dashboard/`:

| Module / Page | Primary Responsibility | Fresh-Clone Behavior |
|---|---|---|
| `dashboard/app.py` | Landing hub, benchmark banner, data-source status, and top-level KPI summary | Displays local-history availability notice and summarizes committed outputs |
| `1_Demand_Overview.py` | Aggregate KPIs, date range filter, daily/monthly trends, H1 backtest actual vs. predicted, Jan 2018 forecast | Explicitly relabels KPIs/charts to `"Sampled Backtest Actuals (84 Days)"`, hides partial-month bar chart, and separates the 3 origin windows |
| `2_Product_Store_Forecasts.py` | Store (`1–10`), Item (`1–50`), Horizon (`7`/`14`/`28` days), trailing window filters, forecast table, series backtest metrics | Labels fallback history `"Sampled Backtest Actuals (H1 2017)"` and renders 3 separate unbridged origin traces |
| `3_Inventory_Risk.py` | 500-row blank template download, operational CSV uploader, strict validation, ROP/SS/IP/Q calculations, Top 20 chart, recommendations download | Falls back to `reports/historical_demand_stats.csv` for $\sigma_d$; halts safely with banner when inputs are blank/invalid |
| `4_Model_Performance.py` | Tabbed performance diagnostics (`One-Step & Exposed Test`, `Recursive Backtesting`, `Error Diagnostics`) + `10 × 50` heatmap | Fully powered by committed Stage 1–3 CSVs/JSON with explicit regime & H2 exposure banners |

Thin page scripts delegate loading, slicing, and inventory orchestration to `dashboard/services/` (`data_loader.py`, `forecast_service.py`, `inventory_service.py`) and reusable UI helpers in `dashboard/components/` (`banners.py`, `charts.py`, `kpi_cards.py`).

---

## 14. System Architecture

```text
  [Local Kaggle Data (Git-ignored)]               [Committed Reference Artifacts]
  data/raw/{train,test}.csv                       reports/selected_model_config.json
  data/processed/sales_cleaned.csv                reports/model_evaluation.csv
  data/processed/sales_features.csv               reports/recursive_backtest_{predictions,metrics}.csv
                 |                                reports/future_forecasts.csv (Jan 1-28, 2018)
                 v                                reports/historical_demand_stats.csv (500-SKU std)
  +------------------------------+                reports/*_error_analysis.csv & figures/*.png
  |  Week 3 Core Python Package  |                data/templates/replenishment_inputs_template.csv
  |  - src/evaluation/           |                                 |
  |  - src/forecasting/          |                                 v
  |  - src/inventory/            |                +------------------------------------+
  |  - scripts/run_*.py          | -------------> |  Week 4 Streamlit + Plotly App     |
  +------------------------------+                |  - dashboard/services/ (data,      |
                 ^                                |    forecast, inventory w/ fallback)|
                 |                                |  - dashboard/components/           |
        External Real CSV                         |  - dashboard/pages/ (Pages 1-4)    |
     (Completed 500 SKUs)                         +------------------------------------+
```

---

## 15. Technology Stack

Defined portably in `requirements.txt` (compatible bounds, zero local `file:///` references):

- **Core Scientific & Data:** Python `3.13`, `numpy>=2.0,<3`, `pandas>=2.2,<4`, `scipy>=1.13,<2`
- **Machine Learning & Serialization:** `scikit-learn>=1.5,<2`, `xgboost>=2.1,<4`, `joblib>=1.4,<2`
- **Visualization & Dashboard:** `matplotlib>=3.9,<4`, `seaborn>=0.13,<1`, `pillow>=10.4,<14`, `plotly>=5.24,<8`, `streamlit>=1.40,<2`
- **Notebooks & Testing:** `notebook>=7.2,<8`, `ipykernel>=6.29,<8`, `nbformat>=5.10,<6`, `pytest>=8.0,<10`

---

## 16. Testing and Validation

Automated verification spans **31 unit and integration tests** across four dedicated test suites (`tests/`):

| Test Suite | Tests | Scope Verified |
|---|---:|---|
| `tests/test_forecasting.py` | 10 | Lag/rolling parity with Notebook 04, recursive history buffer updates, zero future-actual leakage, 7/14/28-day boundaries, 500-series coverage, zero-clipping & finiteness, missing/gapped history rejection, deterministic reproducibility |
| `tests/test_error_analysis.py` | 4 | Grouped MAE/RMSE/WAPE/Bias parity with Stage 1/2 metrics, store/item/step/origin/pair key coverage, edge-case validation, figure and Markdown report generation |
| `tests/test_replenishment.py` | 7 | Inverse-normal Z-scores, lead-time demand summation, `ddof=1` sample std with `<= 2017-12-31` cutoff, SS/ROP/IP/Q formulas & zero-order logic, invalid/duplicate rejection, 500-row template check & CLI halt, 500-SKU synthetic fixture reproducibility |
| `tests/test_dashboard_services.py` | 10 | Committed report & template loading, `historical_demand_stats.csv` 500-row integrity, missing-file/schema checks, fresh-clone inventory fallback parity & local-history precedence, corrupted-fallback safe failure, unbridged backtest chart series, Demand Overview fallback labeling & hidden monthly chart |

Additional quality checks run across the pipeline:
- `pip check` (dependency integrity inside `.venv`)
- `python -m compileall -q src scripts dashboard`
- `git diff --check`
- Streamlit AppTest and live headless browser verification across all 4 pages in both local-data mode and an isolated fresh-clone simulation (0 Streamlit exceptions, 0 browser console errors, verified 500-SKU completed CSV upload using `committed_demand_stats_fallback`).

---

## 17. Deployment and Fresh-Clone Setup

1. Clone the repository and create a virtual environment (`python -m venv .venv`).
2. Install dependencies from the portable specification: `python -m pip install -r requirements.txt`.
3. Launch the dashboard immediately without downloading Kaggle files:
   ```bash
   streamlit run dashboard/app.py
   ```
   - Pages 1–4 launch immediately using committed artifacts under `reports/` and `data/templates/`.
   - Pages 1 and 2 automatically switch between full 5-year daily history (when `data/processed/sales_cleaned.csv` or `data/raw/train.csv` exists locally) and explicitly labeled 84-day sampled H1 2017 backtest actuals (fresh-clone fallback).
   - Page 3 prefers full local history for $\sigma_d$ and falls back cleanly to `reports/historical_demand_stats.csv` on fresh clones, enabling completed 500-row inventory CSV uploads to compute exact recommendations out of the box.
4. To re-run Stage 1–3 training, backtesting, or custom future dates locally, place Kaggle `train.csv` and `test.csv` under `data/raw/`, run Notebooks `02` and `04`, and execute `python -m src.evaluation.model_selection`, `python -m src.forecasting.backtesting`, and `python scripts/run_forecast_error_analysis.py`.

---

## 18. Limitations and Assumptions

1. **Missing Operational Inventory & Commercial Data:** `train.csv` records unit sales only. Physical stock on hand, open purchase orders, backorders, true supplier lead times, target service levels, supplier MOQs, pack sizes, warehouse capacity constraints, and holding/ordering costs are absent and must come from external ERP/WMS systems.
2. **Unobserved Exogenous Drivers & Stockout Censoring:** Historical sales exclude promotions, price changes, localized holidays, and stockout indicators; recorded unit sales are treated as unconstrained demand.
3. **Safety Stock Modeling Assumptions:** $\text{SS} = Z \times \sigma_d \times \sqrt{L}$ treats daily demand as independent across days with constant deterministic lead time $L \in [1, 28]$ and approximates lead-time uncertainty using unconditional historical daily sales standard deviation (`ddof=1`) rather than horizon-specific forecast error standard deviation.
4. **Fixed Benchmark Snapshot (`2017-12-31`) & Horizon Cap (`28` days):** `reports/future_forecasts.csv` covers `2018-01-01` through `2018-01-28` from origin `2017-12-31`; Page 3 and `run_replenishment.py` restrict `lead_time_days` to `1–28` and `inventory_snapshot_date` to `2017-12-31` until the forecaster is re-run on live operational dates.
5. **Previously Exposed H2 2017 Test Split:** Because `2017-07-01` to `2017-12-31` was evaluated during Week 2, Stage 1 strictly prevented tuning on H2 2017 and reports H2 metrics solely as a historical comparison, not an untouched holdout.
6. **Fresh-Clone History Boundary:** On clones lacking `data/processed/sales_cleaned.csv`, historical charts on Pages 1–2 display 84 sampled H1 2017 days across three 28-day windows rather than the full 1,826-day panel (explicitly labeled and with monthly sums suppressed).

---

## 19. Future Improvements

1. **ERP / WMS Operational Integration & FastAPI Service:** Build an authenticated REST API (e.g., FastAPI) connecting live daily POS sales, inventory snapshots, open POs, and supplier master tables to scheduled recursive model refitting and automated replenishment generation.
2. **Business & Supplier Constraints in Replenishment:** Extend `src/inventory/replenishment.py` to enforce supplier minimum order quantities (MOQs), case/pack-size rounding multiples, maximum storage capacities (with infeasibility warnings if MOQ exceeds capacity), and periodic review ($T + L$) policies.
3. **Probabilistic / Quantile Forecasting & Forecast-Error Safety Stock:** Replace unconditional historical $\sigma_d$ with horizon-specific empirical forecast error distributions or quantile gradient boosting (`P90`/`P95` demand over lead time) and stochastic lead-time variance ($\sigma_L$).
4. **Exogenous & Cross-Series Features:** Incorporate retail calendar holidays, price/promotion feeds, and stockout-censoring imputation where operational data permits.
5. **Automated Drift Monitoring & CI/CD:** Track rolling weekly WAPE and bias drift in production with automated retraining triggers and GitHub Actions CI running `pytest`, `compileall`, and fresh-clone AppTests on every pull request.

---

## 20. Conclusion

Across Weeks 1–4, the Demand Forecasting & Inventory Optimization project successfully delivered an end-to-end, rigorously tested pipeline bridging machine-learning time-series forecasting with practical inventory replenishment decision support:

- Verified **500 store-item series** (`913,000` daily observations) with leak-free lag and rolling engineering.
- Selected regularized `XGBRegressor` (`xgb_depth7_lr05_reg`) exclusively on pre-test H1 2017 rolling validation (`5.930875` 3-fold mean MAE), honestly disclosing the marginal gain over Week 2 and the prior Week 2 exposure of H2 2017.
- Validated multi-step accuracy across `42,000` recursive backtest predictions (`9.8257%` 28-day WAPE) and produced `14,000` benchmark projections (`2018-01-01` to `2018-01-28`).
- Delivered a strictly validated replenishment engine (`src/inventory/replenishment.py`) paired with a 4-page Streamlit + Plotly dashboard (`dashboard/`) that runs cleanly on fresh clones without fabricating missing inventory data.
