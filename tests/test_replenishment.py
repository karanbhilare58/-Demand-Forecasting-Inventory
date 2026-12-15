"""Automated unit tests for Stage 4 inventory replenishment module.

All operational inputs constructed inside these tests (stock on hand, on order,
backorders, lead times, service levels) are synthetic test fixtures used solely
to verify mathematical formulas and validation logic — never real operational data.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from scripts.run_replenishment import run_cli
from src.inventory.replenishment import (
    INPUT_COLUMNS,
    OUTPUT_COLUMNS,
    SNAPSHOT_DATE,
    ReplenishmentInputError,
    calculate_forecast_demand_lead_time,
    calculate_historical_daily_demand_std,
    calculate_inventory_position,
    calculate_reorder_point,
    calculate_safety_stock,
    calculate_suggested_order_quantity,
    calculate_z_score,
    compute_replenishment_recommendations,
)


def _synthetic_history(stores: range, items: range, n_days: int = 30) -> pd.DataFrame:
    dates = pd.date_range("2017-12-02", periods=n_days, freq="D")
    rows = []
    for s in stores:
        for i in items:
            for idx, dt in enumerate(dates):
                rows.append({"date": dt, "store": s, "item": i, "sales": 10.0 + (idx % 5) + s + i})
    return pd.DataFrame(rows)


def _synthetic_forecasts(stores: range, items: range, horizon: int = 28) -> pd.DataFrame:
    dates = pd.date_range("2018-01-01", periods=horizon, freq="D")
    rows = []
    for s in stores:
        for i in items:
            for idx, dt in enumerate(dates):
                rows.append(
                    {
                        "date": dt,
                        "store": s,
                        "item": i,
                        "predicted_sales": 20.0 + (idx % 3) + 0.5 * s,
                    }
                )
    return pd.DataFrame(rows)


def _synthetic_inputs(
    stores: range,
    items: range,
    on_hand: float = 50.0,
    on_order: float = 20.0,
    backorders: float = 5.0,
    lead_time_days: int = 7,
    service_level: float = 0.95,
) -> pd.DataFrame:
    rows = []
    for s in stores:
        for i in items:
            rows.append(
                {
                    "inventory_snapshot_date": SNAPSHOT_DATE,
                    "store": s,
                    "item": i,
                    "on_hand": on_hand,
                    "on_order": on_order,
                    "backorders": backorders,
                    "lead_time_days": lead_time_days,
                    "service_level": service_level,
                }
            )
    return pd.DataFrame(rows)


def test_z_score_common_service_levels_and_bounds() -> None:
    """Verify inverse standard normal CDF Z-scores and strict (0.50, 1.00) bounds."""
    for sl in (0.80, 0.90, 0.95, 0.99):
        assert np.isclose(calculate_z_score(sl), float(norm.ppf(sl)), atol=1e-12)

    for bad_sl in (0.50, 0.40, 1.00, 1.05, np.nan, True):
        with pytest.raises(ReplenishmentInputError):
            calculate_z_score(bad_sl)


def test_forecast_demand_summation_for_multiple_lead_times() -> None:
    """Verify lead-time demand sums strictly the first L days after snapshot_date."""
    fcst = pd.DataFrame(
        {
            "date": pd.date_range("2018-01-01", periods=28, freq="D"),
            "predicted_sales": np.arange(1.0, 29.0),
        }
    )
    assert np.isclose(calculate_forecast_demand_lead_time(fcst, 1), 1.0)
    assert np.isclose(calculate_forecast_demand_lead_time(fcst, 7), sum(range(1, 8)))
    assert np.isclose(calculate_forecast_demand_lead_time(fcst, 14), sum(range(1, 15)))
    assert np.isclose(calculate_forecast_demand_lead_time(fcst, 28), sum(range(1, 29)))

    for bad_lt in (0, -3, 29, 7.5, "7", True):
        with pytest.raises(ReplenishmentInputError):
            calculate_forecast_demand_lead_time(fcst, bad_lt)  # type: ignore[arg-type]


def test_sample_std_uses_ddof1_and_snapshot_cutoff() -> None:
    """Verify ddof=1 sample std and exclusion of post-snapshot dates."""
    hist = pd.DataFrame(
        {
            "date": pd.to_datetime(["2017-12-29", "2017-12-30", "2017-12-31", "2018-01-01"]),
            "sales": [10.0, 14.0, 12.0, 999.0],
        }
    )
    expected_std = float(np.std([10.0, 14.0, 12.0], ddof=1))
    assert np.isclose(calculate_historical_daily_demand_std(hist, SNAPSHOT_DATE), expected_std)

    too_short = hist.iloc[[0]]
    with pytest.raises(ReplenishmentInputError, match="At least 2"):
        calculate_historical_daily_demand_std(too_short, SNAPSHOT_DATE)


def test_safety_stock_rop_ip_and_order_quantity_cases() -> None:
    """Verify SS, ROP, IP, positive order ceiling, and zero-order coverage."""
    z = calculate_z_score(0.95)
    sigma_d = 4.0
    lead_time = 9
    ss = calculate_safety_stock(z, sigma_d, lead_time)
    assert np.isclose(ss, z * 4.0 * 3.0, atol=1e-12)

    d_lt = 100.2
    rop = calculate_reorder_point(d_lt, ss)
    assert np.isclose(rop, d_lt + ss, atol=1e-12)

    ip = calculate_inventory_position(on_hand=40.0, on_order=25.0, backorders=10.0)
    assert np.isclose(ip, 55.0)

    qty = calculate_suggested_order_quantity(rop, ip)
    assert qty == math.ceil(rop - ip)
    assert isinstance(qty, int)

    # Zero-order case when IP already covers ROP
    assert calculate_suggested_order_quantity(rop, rop) == 0
    assert calculate_suggested_order_quantity(rop, rop + 15.0) == 0


def test_input_validation_rejects_invalid_and_duplicate_inputs() -> None:
    """Verify rejection of missing, negative, duplicate, unknown, and wrong-date inputs."""
    hist = _synthetic_history(range(1, 2), range(1, 3))
    fcst = _synthetic_forecasts(range(1, 2), range(1, 3))
    base_inputs = _synthetic_inputs(range(1, 2), range(1, 3))

    # Missing NaN field
    nan_df = base_inputs.copy()
    nan_df.loc[0, "on_hand"] = np.nan
    with pytest.raises(ReplenishmentInputError, match="missing/blank"):
        compute_replenishment_recommendations(nan_df, hist, fcst)

    # Missing blank string field (as loaded from keep_default_na=False CSV)
    blank_df = base_inputs.copy()
    blank_df["on_hand"] = blank_df["on_hand"].astype(object)
    blank_df.loc[0, "on_hand"] = ""
    with pytest.raises(ReplenishmentInputError, match="missing/blank"):
        compute_replenishment_recommendations(blank_df, hist, fcst)

    # Negative quantity
    neg_df = base_inputs.copy()
    neg_df.loc[0, "backorders"] = -1.0
    with pytest.raises(ReplenishmentInputError, match="Negative"):
        compute_replenishment_recommendations(neg_df, hist, fcst)

    # Duplicate combination
    dup_df = pd.concat([base_inputs, base_inputs.iloc[[0]]], ignore_index=True)
    with pytest.raises(ReplenishmentInputError, match="Duplicate"):
        compute_replenishment_recommendations(dup_df, hist, fcst)

    # Unknown store-item combination
    unk_df = base_inputs.copy()
    unk_df.loc[0, "item"] = 999
    with pytest.raises(ReplenishmentInputError, match="Unknown"):
        compute_replenishment_recommendations(unk_df, hist, fcst)

    # Wrong snapshot date
    bad_date_df = base_inputs.copy()
    bad_date_df["inventory_snapshot_date"] = "2018-01-01"
    with pytest.raises(ReplenishmentInputError, match="inventory_snapshot_date"):
        compute_replenishment_recommendations(bad_date_df, hist, fcst)

    # Incomplete forecast horizon (only 10 days provided for lead_time_days=14)
    short_fcst = _synthetic_forecasts(range(1, 2), range(1, 3), horizon=10)
    lt14_inputs = _synthetic_inputs(range(1, 2), range(1, 3), lead_time_days=14)
    with pytest.raises(ReplenishmentInputError, match="Incomplete forecast horizon"):
        compute_replenishment_recommendations(lt14_inputs, hist, short_fcst)


def test_500_combination_template_coverage_and_cli_rejection(tmp_path: Path) -> None:
    """Verify real 500-row template schema/uniqueness and safe CLI rejection."""
    template_path = Path("data/templates/replenishment_inputs_template.csv")
    assert template_path.exists()
    tpl = pd.read_csv(template_path, keep_default_na=False)

    assert tuple(tpl.columns) == INPUT_COLUMNS
    assert len(tpl) == 500
    assert not tpl.duplicated(subset=["store", "item"]).any()
    assert set(tpl["inventory_snapshot_date"].unique()) == {SNAPSHOT_DATE}
    for blank_col in ("on_hand", "on_order", "backorders", "lead_time_days", "service_level"):
        assert (tpl[blank_col] == "").all()

    # CLI run with blank template must refuse to create recommendations CSV
    out_csv = tmp_path / "should_not_exist.csv"
    exit_code = run_cli(input_path=template_path, output_path=out_csv)
    assert exit_code == 1
    assert not out_csv.exists()


def test_500_series_reproducibility_with_synthetic_fixtures() -> None:
    """Verify full 500-series batch computation reproducibility on synthetic inputs."""
    hist = _synthetic_history(range(1, 11), range(1, 51), n_days=30)
    fcst = _synthetic_forecasts(range(1, 11), range(1, 51), horizon=28)
    inputs = _synthetic_inputs(range(1, 11), range(1, 51))

    res_1 = compute_replenishment_recommendations(inputs, hist, fcst)
    res_2 = compute_replenishment_recommendations(inputs, hist, fcst)

    assert len(res_1) == 500
    assert tuple(res_1.columns) == OUTPUT_COLUMNS
    assert (res_1["suggested_order_quantity"] >= 0).all()
    pd.testing.assert_frame_equal(res_1, res_2)
