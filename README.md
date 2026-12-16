
# Demand Forecasting & Inventory Optimization

A machine-learning project that analyzes retail sales, forecasts product demand, and helps estimate when a store may need to reorder stock.

The project covers **10 stores, 50 items, and 500 store-item combinations** using the Kaggle Store Item Demand Forecasting Challenge dataset.

## What the Project Does

- Explores and cleans five years of daily sales data.
- Builds features such as calendar dates, sales lags, and rolling averages.
- Compares baseline models, Random Forest, and XGBoost.
- Generates 7-, 14-, and 28-day recursive forecasts.
- Measures forecast errors across stores, items, dates, and forecast horizons.
- Calculates reorder points and suggested order quantities when real inventory inputs are provided.
- Displays results through an interactive Streamlit dashboard.

## Dataset

| Detail | Value |
|---|---|
| Source | Kaggle Store Item Demand Forecasting Challenge |
| Historical Period | 1 Jan 2013 – 31 Dec 2017 |
| Daily Records | 913,000 |
| Stores | 10 |
| Items | 50 |
| Store-Item Series | 500 |
| Missing Values | 0 |
| Duplicate Rows | 0 |

The original Kaggle files are not included in this repository. They are excluded by `.gitignore` and must be added locally when rerunning data preparation or model-training workflows.

## Model and Results

The selected model is **XGBoost (`xgb_depth7_lr05_reg`)**.

| Evaluation | Result |
|---|---:|
| 3-Fold Rolling Validation MAE | **5.9309** |
| H1 2017 One-Step Validation MAE | **5.9367** |
| H1 2017 One-Step Validation WAPE | **10.56%** |
| 28-Day Recursive Backtest MAE | **6.5338** |
| 28-Day Recursive Backtest WAPE | **9.83%** |

These results come from different evaluation setups and should not be compared as though they were the same test.

**Important:** The H2 2017 test period was evaluated during earlier project work. It is a historical comparison, not an untouched test set.

The repository also contains forecasts for **1–28 January 2018**. These are historical benchmark forecasts from 31 December 2017, not live predictions for current dates.

## Interactive Dashboard

The Streamlit dashboard has four pages:

| Page | Functionality |
|---|---|
| Demand Overview | Sales summaries, historical trends, and benchmark forecasts |
| Product & Store Forecasts | Select a store, item, and forecast horizon |
| Inventory Risk | Upload inventory data and view reorder-point calculations |
| Model Performance | Compare evaluation results and explore forecast errors |

The dashboard can run from a fresh clone using committed files in `reports/` and `data/templates/`.

When local Kaggle history is unavailable:
- Pages 1 and 2 use clearly labelled samples from three 28-day backtest windows (84 days total), not the full five-year history.
- Page 3 uses `reports/historical_demand_stats.csv` as a fallback for historical demand variability.
- Full local historical data takes priority when available.

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/karanbhilare58/-Demand-Forecasting-Inventory.git
cd -Demand-Forecasting-Inventory
```

### 2. Create a Virtual Environment

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run the Dashboard

```bash
streamlit run dashboard/app.py
```

Open the local URL displayed by Streamlit in your browser.

## Inventory Risk: How to Use It

The repository includes a blank 500-row inventory template:

`data/templates/replenishment_inputs_template.csv`

Fill it with real operational values before uploading it on the **Inventory Risk** page.

Required fields:

- `inventory_snapshot_date`
- `store`
- `item`
- `on_hand`
- `on_order`
- `backorders`
- `lead_time_days`
- `service_level`

The current benchmark is anchored to **31 December 2017** and supports lead times from **1 to 28 days**.

Do not use invented stock or supplier values. The dashboard validates uploaded data and stops when required information is missing or invalid.

The replenishment calculation uses:

- Forecast demand during lead time
- Historical demand variability
- Service-level Z-score
- Safety stock
- Reorder point
- Inventory position

The suggested order quantity is calculated from the reorder point and inventory position.

## Re-Running the Forecasting Workflow

To rerun the notebooks or model pipeline:

1. Download the Kaggle dataset.
2. Place `train.csv` and `test.csv` inside `data/raw/`.
3. Run notebooks `02_data_cleaning.ipynb` and `04_feature_engineering.ipynb`.

Then execute the pipeline commands:

```bash
# Model evaluation and selection
python -m src.evaluation.model_selection

# Recursive backtesting and January 2018 benchmark forecasts
python -m src.forecasting.backtesting

# Forecast error analysis
python scripts/run_forecast_error_analysis.py

# Inventory replenishment using completed operational inputs
python scripts/run_replenishment.py --input path/to/completed_replenishment_inputs.csv
```

## Run Tests

```bash
python -m pytest tests/ -v
```

The project currently has **31 automated tests** covering forecasting, error analysis, replenishment, and dashboard services.

## Repository Structure

```text
├── dashboard/
│   ├── app.py
│   ├── pages/
│   ├── components/
│   └── services/
│
├── data/
│   └── templates/
│
├── notebooks/
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_baseline_forecasting.ipynb
│   ├── 06_random_forest_model.ipynb
│   ├── 07_xgboost_model.ipynb
│   └── 08_model_comparison.ipynb
│
├── reports/
│   ├── figures/
│   ├── model_evaluation.csv
│   ├── recursive_backtest_metrics.csv
│   ├── future_forecasts.csv
│   ├── historical_demand_stats.csv
│   ├── final_project_completion_report.md
│   └── final_project_presentation.pptx
│
├── scripts/
├── src/
│   ├── evaluation/
│   ├── forecasting/
│   └── inventory/
│
├── tests/
└── requirements.txt
```

## Technologies Used

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Scientific Computing:** SciPy
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Dashboard:** Streamlit
- **Development & Testing:** Jupyter Notebook, Git, GitHub, pytest

## Important Limitations

- The dataset contains sales only. It does not include actual stock levels, purchase orders, backorders, supplier lead times, promotions, or stockout records.
- Replenishment calculations require real inventory and supplier inputs.
- The safety-stock calculation uses simplifying assumptions, including independent daily demand and a fixed lead time.
- January 2018 forecasts are historical benchmark outputs, not current forecasts.
- No REST API or FastAPI service is implemented.

## Final Project Documents

- [Final Project Completion Report](reports/final_project_completion_report.md)
- [Final Project Presentation – 15 Slides](reports/final_project_presentation.pptx)
- [Dataset Documentation and Data Dictionary](reports/data_dictionary_and_dataset_documentation.md)

## Repository

[GitHub – Demand Forecasting & Inventory Optimization](https://github.com/karanbhilare58/-Demand-Forecasting-Inventory)
