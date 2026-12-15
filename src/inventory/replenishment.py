"""Stage 4 inventory replenishment decision-support calculator.

This module implements a standard continuous-review reorder-point (s, Q) style
replenishment calculator using multi-step demand forecasts and historical daily
demand variability.

Modeling assumptions for Safety Stock = Z * sigma_d * sqrt(L):
- Daily demand is treated as independent across days.
- Daily demand variability (sigma_d) is assumed approximately stable over the
  replenishment lead time.
- Supplier lead time (L) is assumed constant and deterministic in whole days.
- Historical daily sales sample standard deviation (ddof=1, up to the snapshot
  date) is used as a variability proxy in the absence of observed stockout logs
  or real-time error-variance telemetry across all future horizons.

These are modeling assumptions, not verified supplier or operational facts.
Real operational inputs (on-hand, on-order, backorders, lead time, service
level) are not present in the Kaggle sales dataset and must be supplied
explicitly via a completed input CSV.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.evaluation.model_selection import PROJECT_ROOT, REPORTS_DIR

CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "sales_cleaned.csv"
FUTURE_FORECASTS_PATH = REPORTS_DIR / "future_forecasts.csv"
TEMPLATE_PATH = PROJECT_ROOT / "data" / "templates" / "replenishment_inputs_template.csv"
RECOMMENDATIONS_PATH = REPORTS_DIR / "replenishment_recommendations.csv"

SNAPSHOT_DATE = "2017-12-31"
MIN_LEAD_TIME_DAYS = 1
MAX_LEAD_TIME_DAYS = 28

INPUT_COLUMNS: tuple[str, ...] = (
    "inventory_snapshot_date",
    "store",
    "item",
    "on_hand",
    "on_order",
    "backorders",
    "lead_time_days",
    "service_level",
)

OUTPUT_COLUMNS: tuple[str, ...] = (
    "inventory_snapshot_date",
    "store",
    "item",
    "lead_time_days",
    "service_level",
    "forecast_demand_lead_time",
    "historical_daily_demand_std",
    "z_score",
    "safety_stock",
    "reorder_point",
    "inventory_position",
    "suggested_order_quantity",
)


class ReplenishmentInputError(ValueError):
    """Raised when operational, forecast, or historical replenishment inputs are invalid."""


def _require_non_bool_finite(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ReplenishmentInputError(f"{name} must be numeric, not boolean ({value!r}).")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ReplenishmentInputError(f"{name} must be numeric; got {value!r}.") from exc
    if not np.isfinite(num):
        raise ReplenishmentInputError(f"{name} must be finite; got {value!r}.")
    return num


def validate_lead_time_days(lead_time_days: Any) -> int:
    """Validate that lead_time_days is an integer within [1, 28]."""
    if isinstance(lead_time_days, (bool, np.bool_)):
        raise ReplenishmentInputError(
            f"lead_time_days must be an integer, not boolean ({lead_time_days!r})."
        )
    if isinstance(lead_time_days, str):
        raise ReplenishmentInputError(
            f"lead_time_days must be an integer, not string ({lead_time_days!r})."
        )
    num = _require_non_bool_finite(lead_time_days, "lead_time_days")
    if not num.is_integer():
        raise ReplenishmentInputError(
            f"lead_time_days must be an integer; got {lead_time_days!r}."
        )
    days = int(num)
    if days < MIN_LEAD_TIME_DAYS or days > MAX_LEAD_TIME_DAYS:
        raise ReplenishmentInputError(
            f"lead_time_days must be between {MIN_LEAD_TIME_DAYS} and {MAX_LEAD_TIME_DAYS}; "
            f"got {days}."
        )
    return days


def calculate_z_score(service_level: float) -> float:
    """Compute inverse standard normal CDF (Z-score) for service_level in (0.50, 1.00)."""
    sl = _require_non_bool_finite(service_level, "service_level")
    if sl <= 0.50 or sl >= 1.00:
        raise ReplenishmentInputError(
            f"service_level must be strictly between 0.50 and 1.00; got {service_level!r}."
        )
    return float(norm.ppf(sl))


def calculate_forecast_demand_lead_time(
    series_forecast_df: pd.DataFrame,
    lead_time_days: int,
    snapshot_date: str | pd.Timestamp = SNAPSHOT_DATE,
) -> float:
    """Sum predicted daily sales over the first ``L`` forecast days after snapshot_date."""
    days = validate_lead_time_days(lead_time_days)
    required_cols = {"date", "predicted_sales"}
    missing = required_cols - set(series_forecast_df.columns)
    if missing:
        raise ReplenishmentInputError(
            f"Forecast data missing required columns: {sorted(missing)}."
        )
    if series_forecast_df.empty:
        raise ReplenishmentInputError("Forecast data for store-item series is empty.")

    df = series_forecast_df[["date", "predicted_sales"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    if df["date"].isna().any() or df["predicted_sales"].isna().any():
        raise ReplenishmentInputError("Forecast data contains missing dates or predictions.")
    if df.duplicated(subset=["date"]).any():
        raise ReplenishmentInputError("Forecast data contains duplicate dates for a series.")

    snap_ts = pd.Timestamp(snapshot_date).normalize()
    expected_dates = pd.date_range(
        snap_ts + pd.Timedelta(days=1),
        snap_ts + pd.Timedelta(days=days),
        freq="D",
    )
    window = df[df["date"].isin(expected_dates)].sort_values("date")
    if len(window) != days:
        raise ReplenishmentInputError(
            f"Incomplete forecast horizon for lead_time_days={days} after {snap_ts.date()}: "
            f"expected {days} dates, found {len(window)}."
        )

    preds = window["predicted_sales"].to_numpy(dtype=float)
    if not np.all(np.isfinite(preds)) or np.any(preds < 0.0):
        raise ReplenishmentInputError(
            "Forecast predictions must be finite and non-negative."
        )
    return float(np.sum(preds))


def calculate_historical_daily_demand_std(
    series_history_df: pd.DataFrame,
    snapshot_date: str | pd.Timestamp = SNAPSHOT_DATE,
) -> float:
    """Compute sample standard deviation (ddof=1) of historical daily sales <= snapshot_date."""
    required_cols = {"date", "sales"}
    missing = required_cols - set(series_history_df.columns)
    if missing:
        raise ReplenishmentInputError(
            f"Historical data missing required columns: {sorted(missing)}."
        )

    df = series_history_df[["date", "sales"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    snap_ts = pd.Timestamp(snapshot_date).normalize()
    df = df[df["date"] <= snap_ts]

    if len(df) < 2:
        raise ReplenishmentInputError(
            f"At least 2 historical observations on or before {snap_ts.date()} are required "
            f"for sample standard deviation (ddof=1); got {len(df)}."
        )
    if df["sales"].isna().any():
        raise ReplenishmentInputError("Historical sales contain missing/NaN values.")

    sales = df["sales"].to_numpy(dtype=float)
    if not np.all(np.isfinite(sales)) or np.any(sales < 0.0):
        raise ReplenishmentInputError("Historical sales must be finite and non-negative.")
    return float(np.std(sales, ddof=1))


def calculate_safety_stock(
    z_score: float,
    daily_demand_std: float,
    lead_time_days: int,
) -> float:
    """Compute safety stock: ``SS = Z * sigma_d * sqrt(L)``."""
    z = _require_non_bool_finite(z_score, "z_score")
    if z <= 0.0:
        raise ReplenishmentInputError(f"z_score must be positive; got {z}.")
    sigma_d = _require_non_bool_finite(daily_demand_std, "daily_demand_std")
    if sigma_d < 0.0:
        raise ReplenishmentInputError(f"daily_demand_std cannot be negative; got {sigma_d}.")
    days = validate_lead_time_days(lead_time_days)
    return float(z * sigma_d * math.sqrt(days))


def calculate_reorder_point(
    forecast_demand_lead_time: float,
    safety_stock: float,
) -> float:
    """Compute reorder point: ``ROP = D_LT + SS``."""
    d_lt = _require_non_bool_finite(forecast_demand_lead_time, "forecast_demand_lead_time")
    ss = _require_non_bool_finite(safety_stock, "safety_stock")
    if d_lt < 0.0 or ss < 0.0:
        raise ReplenishmentInputError("Demand and safety stock must be non-negative.")
    return float(d_lt + ss)


def calculate_inventory_position(
    on_hand: float,
    on_order: float,
    backorders: float,
) -> float:
    """Compute inventory position: ``IP = on_hand + on_order - backorders``."""
    oh = _require_non_bool_finite(on_hand, "on_hand")
    oo = _require_non_bool_finite(on_order, "on_order")
    bo = _require_non_bool_finite(backorders, "backorders")
    if oh < 0.0 or oo < 0.0 or bo < 0.0:
        raise ReplenishmentInputError(
            f"Inventory quantities must be non-negative; got on_hand={oh}, on_order={oo}, backorders={bo}."
        )
    return float(oh + oo - bo)


def calculate_suggested_order_quantity(
    reorder_point: float,
    inventory_position: float,
) -> int:
    """Compute suggested replenishment quantity: ``Q = max(0, ceil(ROP - IP))``."""
    rop = _require_non_bool_finite(reorder_point, "reorder_point")
    ip = _require_non_bool_finite(inventory_position, "inventory_position")
    gap = rop - ip
    if gap <= 0.0:
        return 0
    return int(math.ceil(gap))


def generate_replenishment_template(
    forecasts_path: Path = FUTURE_FORECASTS_PATH,
    output_path: Path = TEMPLATE_PATH,
    snapshot_date: str = SNAPSHOT_DATE,
) -> pd.DataFrame:
    """Create the 500-row blank operational input template from forecast store-items."""
    if not forecasts_path.exists():
        raise FileNotFoundError(f"Future forecasts file not found at {forecasts_path}.")
    forecasts_df = pd.read_csv(forecasts_path)
    pairs = (
        forecasts_df[["store", "item"]]
        .drop_duplicates()
        .sort_values(["store", "item"])
        .reset_index(drop=True)
    )
    template_df = pd.DataFrame(
        {
            "inventory_snapshot_date": snapshot_date,
            "store": pairs["store"].astype(int),
            "item": pairs["item"].astype(int),
            "on_hand": "",
            "on_order": "",
            "backorders": "",
            "lead_time_days": "",
            "service_level": "",
        },
        columns=list(INPUT_COLUMNS),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    template_df.to_csv(output_path, index=False)
    return template_df


def validate_replenishment_inputs(
    inputs_df: pd.DataFrame,
    valid_series: set[tuple[int, int]],
    expected_snapshot_date: str = SNAPSHOT_DATE,
    require_all_series: bool = True,
) -> pd.DataFrame:
    """Strictly validate completed operational replenishment inputs."""
    missing_cols = [c for c in INPUT_COLUMNS if c not in inputs_df.columns]
    if missing_cols:
        raise ReplenishmentInputError(
            f"Input data is missing required columns: {missing_cols}."
        )
    if inputs_df.empty:
        raise ReplenishmentInputError("Input data is empty.")

    df = inputs_df[list(INPUT_COLUMNS)].copy()

    # Reject any blank/NaN values anywhere (never silently fill operational fields).
    for col in INPUT_COLUMNS:
        col_series = df[col]
        is_blank = col_series.isna()
        if col_series.dtype == object or pd.api.types.is_string_dtype(col_series):
            is_blank = is_blank | (col_series.astype(str).str.strip() == "")
        if is_blank.any():
            raise ReplenishmentInputError(
                f"Operational input column '{col}' contains {int(is_blank.sum())} missing/blank values. "
                "Supply completed real inventory inputs before running replenishment."
            )

    # Validate snapshot date strictly matches expected forecast origin.
    parsed_dates = pd.to_datetime(df["inventory_snapshot_date"], errors="coerce")
    if parsed_dates.isna().any():
        raise ReplenishmentInputError("Invalid inventory_snapshot_date format found.")
    expected_ts = pd.Timestamp(expected_snapshot_date).normalize()
    if (parsed_dates.dt.normalize() != expected_ts).any():
        bad_dates = sorted(parsed_dates.dt.strftime("%Y-%m-%d").unique().tolist())
        raise ReplenishmentInputError(
            f"All inventory_snapshot_date values must equal {expected_ts.date()}; got {bad_dates}."
        )
    df["inventory_snapshot_date"] = expected_ts.strftime("%Y-%m-%d")

    # Validate store & item integers and uniqueness.
    validated_stores: list[int] = []
    validated_items: list[int] = []
    for s_val, i_val in zip(df["store"], df["item"]):
        s_num = _require_non_bool_finite(s_val, "store")
        i_num = _require_non_bool_finite(i_val, "item")
        if not s_num.is_integer() or not i_num.is_integer():
            raise ReplenishmentInputError(
                f"store and item must be integers; got ({s_val!r}, {i_val!r})."
            )
        validated_stores.append(int(s_num))
        validated_items.append(int(i_num))
    df["store"] = validated_stores
    df["item"] = validated_items

    if df.duplicated(subset=["store", "item"]).any():
        raise ReplenishmentInputError("Duplicate (store, item) combinations found in inputs.")

    input_pairs = set(zip(df["store"], df["item"]))
    unknown_pairs = input_pairs - valid_series
    if unknown_pairs:
        raise ReplenishmentInputError(
            f"Unknown (store, item) combinations found: {sorted(unknown_pairs)[:5]}."
        )
    if require_all_series and input_pairs != valid_series:
        missing_pairs = sorted(valid_series - input_pairs)
        raise ReplenishmentInputError(
            f"Input must cover all {len(valid_series)} store-item combinations; "
            f"missing {len(missing_pairs)} (examples: {missing_pairs[:5]})."
        )

    # Validate operational quantities, integer lead times, and service levels row by row.
    on_hand_vals: list[float] = []
    on_order_vals: list[float] = []
    backorder_vals: list[float] = []
    lead_times: list[int] = []
    service_levels: list[float] = []

    for row in df.itertuples(index=False):
        oh = _require_non_bool_finite(row.on_hand, "on_hand")
        oo = _require_non_bool_finite(row.on_order, "on_order")
        bo = _require_non_bool_finite(row.backorders, "backorders")
        if oh < 0.0 or oo < 0.0 or bo < 0.0:
            raise ReplenishmentInputError(
                f"Negative inventory quantities are not allowed for store={row.store}, item={row.item}."
            )
        lt = validate_lead_time_days(row.lead_time_days)
        sl = _require_non_bool_finite(row.service_level, "service_level")
        calculate_z_score(sl)

        on_hand_vals.append(oh)
        on_order_vals.append(oo)
        backorder_vals.append(bo)
        lead_times.append(lt)
        service_levels.append(sl)

    df["on_hand"] = on_hand_vals
    df["on_order"] = on_order_vals
    df["backorders"] = backorder_vals
    df["lead_time_days"] = lead_times
    df["service_level"] = service_levels

    return df.sort_values(["store", "item"]).reset_index(drop=True)


def compute_replenishment_recommendations(
    inputs_df: pd.DataFrame,
    history_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    snapshot_date: str = SNAPSHOT_DATE,
    require_all_series: bool = True,
) -> pd.DataFrame:
    """Validate inputs and compute replenishment quantities across store-item series."""
    for name, frame, cols in [
        ("history_df", history_df, {"date", "store", "item", "sales"}),
        ("forecasts_df", forecasts_df, {"date", "store", "item", "predicted_sales"}),
    ]:
        missing = cols - set(frame.columns)
        if missing:
            raise ReplenishmentInputError(f"{name} missing required columns: {sorted(missing)}.")
        if frame.empty:
            raise ReplenishmentInputError(f"{name} is empty.")

    hist = history_df[["date", "store", "item", "sales"]].copy()
    hist["date"] = pd.to_datetime(hist["date"])

    fcst = forecasts_df[["date", "store", "item", "predicted_sales"]].copy()
    fcst["date"] = pd.to_datetime(fcst["date"])

    valid_series = {
        (int(r.store), int(r.item))
        for r in fcst[["store", "item"]].drop_duplicates().itertuples(index=False)
    }
    validated = validate_replenishment_inputs(
        inputs_df=inputs_df,
        valid_series=valid_series,
        expected_snapshot_date=snapshot_date,
        require_all_series=require_all_series,
    )

    hist_groups = {key: grp for key, grp in hist.groupby(["store", "item"], sort=False)}
    fcst_groups = {key: grp for key, grp in fcst.groupby(["store", "item"], sort=False)}

    records: list[dict[str, Any]] = []
    for row in validated.itertuples(index=False):
        key = (int(row.store), int(row.item))
        if key not in hist_groups:
            raise ReplenishmentInputError(f"Missing historical demand data for {key}.")
        if key not in fcst_groups:
            raise ReplenishmentInputError(f"Missing forecast data for {key}.")

        d_lt = calculate_forecast_demand_lead_time(
            fcst_groups[key],
            lead_time_days=int(row.lead_time_days),
            snapshot_date=snapshot_date,
        )
        sigma_d = calculate_historical_daily_demand_std(
            hist_groups[key],
            snapshot_date=snapshot_date,
        )
        z_score = calculate_z_score(float(row.service_level))
        safety_stock = calculate_safety_stock(z_score, sigma_d, int(row.lead_time_days))
        rop = calculate_reorder_point(d_lt, safety_stock)
        ip = calculate_inventory_position(
            float(row.on_hand),
            float(row.on_order),
            float(row.backorders),
        )
        qty = calculate_suggested_order_quantity(rop, ip)

        records.append(
            {
                "inventory_snapshot_date": row.inventory_snapshot_date,
                "store": int(row.store),
                "item": int(row.item),
                "lead_time_days": int(row.lead_time_days),
                "service_level": float(row.service_level),
                "forecast_demand_lead_time": d_lt,
                "historical_daily_demand_std": sigma_d,
                "z_score": z_score,
                "safety_stock": safety_stock,
                "reorder_point": rop,
                "inventory_position": ip,
                "suggested_order_quantity": qty,
            }
        )

    return pd.DataFrame(records, columns=list(OUTPUT_COLUMNS)).sort_values(
        ["store", "item"]
    ).reset_index(drop=True)
