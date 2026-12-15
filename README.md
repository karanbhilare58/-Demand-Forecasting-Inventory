# Demand Forecasting & Inventory Optimization

An end-to-end machine-learning pipeline for store-item retail demand analysis, rolling model selection, multi-step recursive forecasting, forecast error diagnostics, and reorder-point inventory replenishment decision support.

> **Current scope:** Weeks 1–3 are implemented and tested: exploratory analysis, feature engineering, baseline and tree-based model selection, 28-day recursive forecasting (`2018-01-01` to `2018-01-28`), forecast error analysis (8 diagnostic figures and 5 grouped CSVs), and a validated inventory replenishment calculator (`src/inventory/replenishment.py`) paired with a 500-row blank input template. **No dashboard or REST API is implemented yet (planned for Week 4), and no real replenishment recommendations have been generated because actual on-hand inventory, on-order, backorder, supplier lead-time, and service-level inputs are not present in the Kaggle sales dataset.**

---

## Project Objectives

1. Clean, audit, and analyze historical daily unit sales across 10 stores and 50 items (`2013-01-01` to `2017-12-31`).
2. Engineer leak-free calendar, lag, and trailing rolling-average features per `(store, item)` series.
3. Evaluate and select a forecasting model strictly on pre-test validation and rolling one-step-ahead folds without tuning against the previously exposed H2 2017 test split.
4. Implement a leak-free recursive multi-step forecaster supporting 7-, 14-, and 28-day horizons for both historical backtesting and future operational forecasting.
5. Quantify forecast error and bias across stores, items, forecast steps, forecast origins, and store-item combinations.
6. Provide a validated, reproducible inventory replenishment calculator (lead-time demand, safety stock, reorder point, inventory position, and suggested order quantity) ready for real operational inputs.

---

## Dataset Source, Structure & Limitations

The project uses the Kaggle **Store Item Demand Forecasting Challenge** dataset:

- **Raw Training File (`data/raw/train.csv`):** **913,000 rows**, **10 stores** (`1–10`), **50 items** (`1–50`), covering **2013-01-01 to 2017-12-31** (`1,826` consecutive days × `500` series). Columns: `date`, `store`, `item`, `sales`.
- **Raw Test Template (`data/raw/test.csv`):** **45,000 unlabeled rows** covering **2018-01-01 to 2018-03-31** (`id`, `date`, `store`, `item`), used strictly for structural key alignment (`test_id`) of the first 28 days of future forecasts, never as labeled training data.
- **Engineered Feature Dataset (`data/processed/sales_features.csv`):** **899,000 rows** covering **2013-01-29 to 2017-12-31** after dropping the initial 28-day warmup window per series.

### Critical Data Limitations

- The source dataset contains historical transaction counts (`sales`) only. It does **not** contain on-hand stock, purchase orders (`on_order`), backorders, stockout indicators, supplier lead times, service-level targets, MOQs, pack sizes, warehouse capacity, pricing, promotions, or holding costs.
- Recorded sales are treated as unconstrained demand in this benchmark because stockout censoring is unobserved.
- Operational inventory inputs are not fabricated; [data/templates/replenishment_inputs_template.csv](data/templates/replenishment_inputs_template.csv) leaves all operational fields blank until supplied externally.

For schema and data-quality audits, see [Dataset Documentation & Data Dictionary](reports/data_dictionary_and_dataset_documentation.md).

---

## Repository Structure

```text
.
├── data/
│   ├── raw/                        # Local Kaggle CSVs (ignored by Git)
│   ├── processed/                  # Local cleaned/feature CSVs (ignored by Git)
│   └── templates/
│       └── replenishment_inputs_template.csv
├── dashboard/                      # Reserved for Week 4 (no dashboard/API implemented yet)
├── models/                         # Local .pkl model binaries (ignored by Git)
├── notebooks/
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_baseline_forecasting.ipynb
│   ├── 06_random_forest_model.ipynb
│   ├── 07_xgboost_model.ipynb
│   └── 08_model_comparison.ipynb
├── reports/
│   ├── figures/                    # 8 Week 1 EDA figures + 8 Week 3 error analysis figures
│   ├── data_dictionary_and_dataset_documentation.md
│   ├── model_comparison.csv
│   ├── model_evaluation.csv
│   ├── model_selection_summary.md
│   ├── selected_model_config.json
│   ├── recursive_backtest_predictions.csv
│   ├── recursive_backtest_metrics.csv
│   ├── future_forecasts.csv
│   ├── recursive_forecasting_methodology.md
│   ├── store_error_analysis.csv
│   ├── item_error_analysis.csv
│   ├── forecast_step_error_analysis.csv
│   ├── forecast_origin_error_analysis.csv
│   ├── store_item_error_analysis.csv
│   ├── forecast_error_analysis.md
│   ├── replenishment_methodology.md
│   └── week3_completion_report.md
├── scripts/
│   ├── run_forecast_error_analysis.py
│   └── run_replenishment.py
├── src/
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── model_selection.py
│   │   └── error_analysis.py
│   ├── forecasting/
│   │   ├── recursive.py
│   │   └── backtesting.py
│   ├── inventory/
│   │   └── replenishment.py
│   └── test_environment.py
├── tests/
│   ├── test_forecasting.py
│   ├── test_error_analysis.py
│   └── test_replenishment.py
├── .gitignore
└── requirements.txt
```

---

## Week 1–2 Notebook Workflow

| Notebook | Purpose |
|---|---|
| `01_dataset_understanding.ipynb` | Inspect dimensions, types, missing values, duplicates, and entity coverage |
| `02_data_cleaning.ipynb` | Parse dates, sort chronologically by `store, item, date`, save `sales_cleaned.csv` |
| `03_exploratory_data_analysis.ipynb` | Analyze sales trends, store/item volume, seasonality; export 8 EDA figures |
| `04_feature_engineering.ipynb` | Construct 15 calendar, lag, and shifted rolling features (`sales_features.csv`) |
| `05_baseline_forecasting.ipynb` | Evaluate Naive (`lag_1`) and Seasonal Naive (`lag_7`) baselines |
| `06_random_forest_model.ipynb` | Train and evaluate baseline Random Forest (`max_depth=15, n_estimators=100`) |
| `07_xgboost_model.ipynb` | Train and evaluate baseline XGBoost (`max_depth=8, n_estimators=500`) |
| `08_model_comparison.ipynb` | Consolidate Week 2 test-set metrics (`reports/model_comparison.csv`) |

### Engineered 15-Feature Schema (Exact Model Order)

`store`, `item`, `year`, `month`, `day`, `day_of_week`, `week_of_year`, `quarter`, `is_weekend`, `lag_1`, `lag_7`, `lag_14`, `lag_28`, `rolling_mean_7`, `rolling_mean_28`.

Rolling averages shift `sales` by 1 period (`t - 1`) within each `(store, item)` group before applying the rolling window so target $y_t$ never leaks into its own features.

---

## Week 3 Stage 1 — Model Selection & Evaluation

Model selection in [src/evaluation/model_selection.py](src/evaluation/model_selection.py) used **three expanding-window rolling one-step-ahead validation folds** strictly within H1 2017 (not recursive multi-day forecasting, and without touching H2 2017):

- **Fold 1:** Train `<= 2016-12-31`; validate `2017-01-01` to `2017-03-01` (`30,000` rows)
- **Fold 2:** Train `<= 2017-03-01`; validate `2017-03-02` to `2017-04-30` (`30,000` rows)
- **Fold 3:** Train `<= 2017-04-30`; validate `2017-05-01` to `2017-06-29` (`30,000` rows)

### Selected XGBoost Configuration (`xgb_depth7_lr05_reg`)

Selected for lowest unweighted 3-fold mean rolling MAE (`5.930875`, a marginal `0.002714` improvement over the Week 2 XGBoost configuration's `5.933589`) and saved in [reports/selected_model_config.json](reports/selected_model_config.json):

- `XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=7, min_child_weight=10, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=2.0, objective="reg:squarederror", eval_metric="mae", tree_method="hist", random_state=42)`

### One-Step-Ahead Comparison Results

`Forecast Bias = Mean(Predicted Sales - Actual Sales)` (`+` overprediction, `-` underprediction).

| Model | Split / Evaluation | MAE | RMSE | WAPE (%) | Forecast Bias |
|---|---|---:|---:|---:|---:|
| **Selected (`xgb_depth7_lr05_reg`)** | **H1 Validation (`2017-01-01..2017-06-30`, 90,500 rows)** | **5.936722** | **7.713696** | **10.564780%** | **+0.048891** |
| XGBoost (Week 2 saved) | H1 Validation (`2017-01-01..2017-06-30`) | 5.937418 | 7.721819 | 10.566019% | +0.045589 |
| Random Forest (Week 2 saved) | H1 Validation (`2017-01-01..2017-06-30`) | 6.087063 | 7.930230 | 10.832321% | -0.018199 |
| Seasonal Naive (`lag_7`) | H1 Validation (`2017-01-01..2017-06-30`) | 8.462630 | 11.046334 | 15.059795% | -1.101061 |
| Naive (`lag_1`) | H1 Validation (`2017-01-01..2017-06-30`) | 10.894011 | 14.891796 | 19.386595% | -0.147956 |
| **Selected (`xgb_depth7_lr05_reg`)** | **Historical Test (`2017-07-01..2017-12-31`, 92,000 rows, exposed)** | **6.252540** | **8.114178** | **10.184325%** | **-0.135579** |
| XGBoost (Week 2 saved) | Historical Test (`2017-07-01..2017-12-31`, exposed) | 6.260879 | 8.129999 | 10.197908% | -0.155431 |
| Random Forest (Week 2 saved) | Historical Test (`2017-07-01..2017-12-31`, exposed) | 6.453025 | 8.392492 | 10.510881% | -0.010809 |
| Seasonal Naive (`lag_7`) | Historical Test (`2017-07-01..2017-12-31`, exposed) | 9.214098 | 12.113728 | 15.008199% | +1.003380 |
| Naive (`lag_1`) | Historical Test (`2017-07-01..2017-12-31`, exposed) | 11.589739 | 15.863372 | 18.877715% | +0.116978 |

> **Holdout Disclosure:** The `2017-07-01` to `2017-12-31` test partition was already evaluated during Week 2 ([reports/model_comparison.csv](reports/model_comparison.csv)). It was never used for Stage 1 tuning or model selection and is reported strictly as a post-selection historical comparison rather than an untouched holdout benchmark.

---

## Week 3 Stage 2 — Recursive Multi-Step Forecasting & Backtesting

Implemented in [src/forecasting/recursive.py](src/forecasting/recursive.py) and [src/forecasting/backtesting.py](src/forecasting/backtesting.py):

- Predicts one day at a time per `(store, item)` series, clipping negative outputs at `0.0` and appending each prediction to the internal 28-day buffer before recalculating calendar, lag, and rolling features for the next step. Actual future sales never enter the recursive loop.
- **Historical Recursive Backtesting (H1 2017 only):** Refitted `xgb_depth7_lr05_reg` separately on data `<= origin` for three origins (`2017-03-31`, `2017-04-30`, `2017-05-31`) and generated 28 recursive steps per series (`3 × 28 × 500 = 42,000` rows in [reports/recursive_backtest_predictions.csv](reports/recursive_backtest_predictions.csv)).

### Aggregated Recursive Backtest Metrics (Across All 3 Origins)

| Cumulative Horizon | Steps Included | MAE | RMSE | WAPE (%) | Forecast Bias | Samples |
|---:|---|---:|---:|---:|---:|---:|
| **7 days** | `1–7` | 6.563001 | 8.521244 | 9.873318% | -0.102725 | 10,500 |
| **14 days** | `1–14` | 6.542904 | 8.448847 | 9.842478% | -0.198562 | 21,000 |
| **28 days** | `1–28` | 6.533827 | 8.457072 | 9.825740% | -0.214730 | 42,000 |

- **Future Operational Forecast (`2018-01-01` to `2018-01-28`):** Refitted `xgb_depth7_lr05_reg` on all `899,000` labeled rows through `2017-12-31` and generated **`14,000` unlabeled future forecast rows** (`28 days × 500 series`) aligned 1-to-1 with `data/raw/test.csv` via `test_id` in [reports/future_forecasts.csv](reports/future_forecasts.csv). These are forward demand projections, not accuracy results.

---

## Week 3 Stage 3 — Forecast Error Analysis & Visualizations

Implemented in [src/evaluation/error_analysis.py](src/evaluation/error_analysis.py) and [scripts/run_forecast_error_analysis.py](scripts/run_forecast_error_analysis.py) using strictly the `42,000` historical backtest predictions (`14,000` rows per origin; `future_forecasts.csv` excluded):

- **Five Grouped Error-Analysis CSVs:**
  - [reports/store_error_analysis.csv](reports/store_error_analysis.csv) (`10` stores)
  - [reports/item_error_analysis.csv](reports/item_error_analysis.csv) (`50` items)
  - [reports/forecast_step_error_analysis.csv](reports/forecast_step_error_analysis.csv) (`28` steps, `1,500` rows each)
  - [reports/forecast_origin_error_analysis.csv](reports/forecast_origin_error_analysis.csv) (`3` origins, `14,000` rows each)
  - [reports/store_item_error_analysis.csv](reports/store_item_error_analysis.csv) (`500` store-item pairs)
- **Eight 300-DPI Visualizations (`reports/figures/`):**
  - `01_actual_vs_predicted_daily_total.png`
  - `02_residual_distribution.png`
  - `03_mae_by_forecast_step.png`
  - `04_wape_by_forecast_step.png`
  - `05_error_by_forecast_origin.png`
  - `06_store_mae_comparison.png`
  - `07_item_mae_top_bottom_10.png`
  - `08_store_item_mae_heatmap.png`

See [reports/forecast_error_analysis.md](reports/forecast_error_analysis.md) for detailed findings.

---

## Week 3 Stage 4 — Inventory Replenishment Module

Implemented in [src/inventory/replenishment.py](src/inventory/replenishment.py) and [scripts/run_replenishment.py](scripts/run_replenishment.py):

- **Lead-Time Forecast Demand ($D_{\text{LT}}$):** Sum of `predicted_sales` from `reports/future_forecasts.csv` over the first $L$ days (`1 <= L <= 28`).
- **Historical Daily Demand Variability ($\sigma_d$):** Sample standard deviation (`ddof=1`) of historical daily sales from `sales_cleaned.csv` on or before `2017-12-31`.
- **Service-Level Z-Score ($Z$):** $\Phi^{-1}(\text{service\_level})$ via `scipy.stats.norm.ppf` (`0.50 < service_level < 1.00`).
- **Safety Stock ($\text{SS}$):** $Z \times \sigma_d \times \sqrt{L}$ (assumes independent daily demand, stable variability, deterministic lead time, and $\sigma_d$ as variability proxy).
- **Reorder Point ($\text{ROP}$):** $D_{\text{LT}} + \text{SS}$.
- **Inventory Position ($\text{IP}$):** $\text{on\_hand} + \text{on\_order} - \text{backorders}$.
- **Suggested Order Quantity ($Q$):** $\max(0,\ \lceil \text{ROP} - \text{IP} \rceil)$.
- **Template & Operational Status:** [data/templates/replenishment_inputs_template.csv](data/templates/replenishment_inputs_template.csv) provides `500` blank store-item rows (`inventory_snapshot_date = 2017-12-31`). Running `scripts/run_replenishment.py` against the blank template safely rejects execution and generates **no** recommendations CSV because real inventory inputs are not available. See [reports/replenishment_methodology.md](reports/replenishment_methodology.md).

---

## Installation & Execution

### 1. Create and Activate Virtual Environment

Linux/macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install Core Dependencies

> Note: `requirements.txt` is an environment export containing machine-specific local paths. Install the portable runtime and test packages directly:

```bash
python -m pip install --upgrade pip
python -m pip install pandas numpy scipy scikit-learn xgboost joblib matplotlib seaborn pillow pytest jupyter ipykernel
```

### 3. Prepare Data & Execute Week 3 Pipeline

Place Kaggle `train.csv` and `test.csv` under `data/raw/`, run Notebooks `02` and `04` (generating `data/processed/sales_cleaned.csv` and `data/processed/sales_features.csv`), then run:

```bash
# Stage 1: Model evaluation, 3-fold rolling validation, and selection
python -m src.evaluation.model_selection

# Stage 2: Historical recursive backtesting and 2018 28-day forecasts
python -m src.forecasting.backtesting

# Stage 3: Forecast error analysis CSVs, 8 figures, and report
python scripts/run_forecast_error_analysis.py

# Stage 4: Replenishment (halted cleanly on blank template; supply --input <completed.csv> when real data exists)
python scripts/run_replenishment.py --input path/to/completed_replenishment_inputs.csv
```

### 4. Run Automated Tests

```bash
python -m pytest tests/ -v
```

---

## Limitations & Week 4 Scope

- **No operational inventory or commercial constraints in data:** Real stock levels, open POs, backorders, lead times, MOQs, pack sizes, warehouse capacities, and stockout logs must be supplied externally before generating live replenishment orders.
- **One-step vs. recursive error:** One-step validation (`~5.94` MAE), historical recursive backtesting (`~6.53`–`6.56` MAE), historical exposed test (`~6.25` MAE), and unlabeled 2018 forecasts measure distinct regimes and are not interchangeable.
- **Planned Week 4 scope (not yet implemented):** Interactive dashboard / decision-support UI (`dashboard/`) and API integration once real operational inventory feeds are connected.

---

## Author

GitHub: [@karanbhilare58](https://github.com/karanbhilare58)
