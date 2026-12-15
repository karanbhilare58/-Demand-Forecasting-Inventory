# Week 3 Stage 4 — Inventory Replenishment Methodology & Operational Requirements

## 1. Overview & Data Readiness Boundary

The replenishment calculator in `src/inventory/replenishment.py` (executed via `scripts/run_replenishment.py`) translates store-item multi-day demand forecasts and historical demand variability into reorder-point (`ROP`) and suggested order quantity (`Q`) recommendations.

> **Critical Data Limitation:** The source Kaggle dataset (`data/raw/train.csv`) contains only historical unit sales (`date`, `store`, `item`, `sales`). It does **not** include current on-hand stock, incoming purchase orders (`on_order`), `backorders`, supplier lead times, or target service levels. Accordingly, no operational quantities are fabricated, and **real replenishment recommendations cannot be generated until real operational inputs are supplied** in a completed copy of `data/templates/replenishment_inputs_template.csv`.

---

## 2. Input Requirements

The blank template at `data/templates/replenishment_inputs_template.csv` contains **500 rows** (one per unique `(store, item)` pair across Stores `1–10` and Items `1–50`), with `inventory_snapshot_date` set to `2017-12-31` and all operational fields intentionally blank:

| Column | Type / Constraint | Description |
|---|---|---|
| `inventory_snapshot_date` | Date (`2017-12-31`) | Must equal the forecast origin (`2017-12-31`) for the current 28-day forecast run. |
| `store` | Integer (`1–10`) | Store identifier matching `future_forecasts.csv`. |
| `item` | Integer (`1–50`) | Item identifier matching `future_forecasts.csv`. |
| `on_hand` | Float/Int `>= 0` | Current sellable physical inventory at the end of `2017-12-31`. |
| `on_order` | Float/Int `>= 0` | Confirmed open replenishment units already ordered and in transit. |
| `backorders` | Float/Int `>= 0` | Unfulfilled customer demand committed against inventory. |
| `lead_time_days` | Integer (`1–28`) | Deterministic supplier replenishment lead time $L$ in whole days. |
| `service_level` | Float (`0.50 < SL < 1.00`) | Target cycle service level (probability of no stockout during lead time). |

All fields are strictly validated: blank/missing values, negative quantities, non-integer or out-of-range lead times, invalid service levels, duplicate `(store, item)` rows, unknown SKUs, missing forecast dates, and missing historical sales are rejected without silent imputation.

---

## 3. Replenishment Formulas & Variables

1. **Forecast Demand During Lead Time ($D_{\text{LT}}$):**
   $$D_{\text{LT}} = \sum_{h=1}^{L} \hat{y}_{T_0 + h}$$
   where $\hat{y}_{T_0 + h}$ is the recursive forecast from `reports/future_forecasts.csv` for days `2018-01-01` through `2018-01-L`, and $L \in \{1, \dots, 28\}$.

2. **Historical Daily Demand Variability ($\sigma_d$):**
   Sample standard deviation (`ddof=1`) of historical daily unit sales from `data/processed/sales_cleaned.csv` using **only** observations dated on or before `inventory_snapshot_date` (`<= 2017-12-31`). Requires at least 2 observations per series.

3. **Service-Level Z-Score ($Z$):**
   $$Z = \Phi^{-1}(\text{service\_level})$$
   computed via `scipy.stats.norm.ppf(service_level)` for `0.50 < service_level < 1.00`.

4. **Safety Stock ($\text{SS}$):**
   $$\text{SS} = Z \times \sigma_d \times \sqrt{L}$$

5. **Reorder Point ($\text{ROP}$):**
   $$\text{ROP} = D_{\text{LT}} + \text{SS}$$

6. **Inventory Position ($\text{IP}$):**
   $$\text{IP} = \text{on\_hand} + \text{on\_order} - \text{backorders}$$

7. **Suggested Order Quantity ($Q$):**
   $$Q = \max\left(0,\ \lceil \text{ROP} - \text{IP} \rceil\right)$$
   Returns `0` whenever $\text{IP} \ge \text{ROP}$.

---

## 4. Modeling Assumptions & Limitations

### Square-Root Lead-Time Safety Stock Assumptions
The formula $\text{SS} = Z \times \sigma_d \times \sqrt{L}$ relies on the following simplifying assumptions, which are **modeling assumptions rather than verified supplier or operational facts**:
- Daily demand is treated as statistically independent across days.
- Daily demand variability ($\sigma_d$) is assumed approximately stable over the lead-time window.
- Supplier lead time ($L$) is assumed constant and deterministic (lead-time variance is zero).
- Historical daily sales sample standard deviation (`ddof=1`) is used as a demand variability proxy.

### Additional System Limitations
- **28-day horizon restriction:** `reports/future_forecasts.csv` covers 28 days (`2018-01-01` to `2018-01-28`), so `lead_time_days` is restricted to `1–28`. Suppliers with lead times exceeding 28 days require extending the Stage 2 forecast horizon first.
- **Fixed snapshot date (`2017-12-31`):** Calculations align strictly with the `2017-12-31` forecast origin. Running replenishment for a newer operational date requires re-running recursive forecasting from that new origin.
- **Historical demand standard deviation vs. forecast error standard deviation:** `sigma_d` measures unconditional historical daily variation (which mixes weekday/seasonal swings with random noise) rather than horizon-specific forecast residual error, and historical sales may understate true demand if unrecorded stockouts occurred.
- **Missing commercial constraints:** Supplier minimum order quantities (MOQs), pack-size multiples, warehouse capacity limits, shelf-life/perishability, and holding/ordering costs are not enforced in this Stage 4 baseline calculator.

---

## 5. How to Run After Supplying Real Inventory Data

1. Copy `data/templates/replenishment_inputs_template.csv` to a local working path (for example `data/processed/completed_replenishment_inputs.csv`, keeping real operational inventory files out of Git) and populate `on_hand`, `on_order`, `backorders`, `lead_time_days` (`1–28`), and `service_level` (`0.50 < SL < 1.00`) for all 500 rows.
2. Execute:
   ```bash
   python scripts/run_replenishment.py --input data/processed/completed_replenishment_inputs.csv
   ```
3. Validated recommendations will be exported to `reports/replenishment_recommendations.csv` with schema:
   `inventory_snapshot_date, store, item, lead_time_days, service_level, forecast_demand_lead_time, historical_daily_demand_std, z_score, safety_stock, reorder_point, inventory_position, suggested_order_quantity`.
4. Running `python scripts/run_replenishment.py` against the blank template safely rejects execution with a clear diagnostic message and creates no recommendations file.
