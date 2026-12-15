"""Automated unit tests for Stage 2 recursive forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.model_selection import FEATURE_COLUMNS
from src.forecasting.recursive import (
    build_calendar_features,
    build_selected_estimator,
    build_step_features,
    load_selected_model_config,
    prepare_series_history,
    recursive_forecast,
)


class _LagOnePlusDeltaModel:
    """Lightweight dummy regressor predicting lag_1 + delta."""

    def __init__(self, delta: float = 1.0) -> None:
        self.delta = delta

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert list(X.columns) == FEATURE_COLUMNS
        return X["lag_1"].to_numpy(dtype=float) + self.delta


class _NegativePredictorModel:
    """Dummy regressor emitting negative predictions on step 1, then echoing lag_1."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert list(X.columns) == FEATURE_COLUMNS
        self.calls += 1
        if self.calls == 1:
            return np.full(len(X), -5.0, dtype=float)
        return X["lag_1"].to_numpy(dtype=float) + 2.0


class _NonFinitePredictorModel:
    """Dummy regressor returning NaN to verify finiteness validation."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), np.nan, dtype=float)


def _make_synthetic_history(
    stores: range = range(1, 3),
    items: range = range(1, 4),
    start_date: str = "2017-01-01",
    n_days: int = 40,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=n_days, freq="D")
    rows: list[dict[str, object]] = []
    for store in stores:
        for item in items:
            vals = rng.integers(10, 80, size=n_days)
            for dt, val in zip(dates, vals):
                rows.append({"date": dt, "store": store, "item": item, "sales": int(val)})
    return pd.DataFrame(rows)


def test_lag_and_rolling_features_match_week2_definitions() -> None:
    """Verify calendar, lag, and shifted rolling features match 04_feature_engineering."""
    history_df = _make_synthetic_history(stores=range(1, 2), items=range(1, 3), n_days=35)
    df = history_df.sort_values(["store", "item", "date"]).reset_index(drop=True)

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.day_of_week
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["quarter"] = df["date"].dt.quarter
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    grouped = df.groupby(["store", "item"])["sales"]
    df["lag_1"] = grouped.shift(1)
    df["lag_7"] = grouped.shift(7)
    df["lag_14"] = grouped.shift(14)
    df["lag_28"] = grouped.shift(28)
    df["rolling_mean_7"] = grouped.transform(lambda s: s.shift(1).rolling(window=7).mean())
    df["rolling_mean_28"] = grouped.transform(lambda s: s.shift(1).rolling(window=28).mean())

    origin = pd.Timestamp("2017-02-03")
    target_date = origin + pd.Timedelta(days=1)

    series_keys, sales_history, _ = prepare_series_history(history_df, forecast_origin=origin)
    step_features = build_step_features(series_keys, sales_history, target_date)

    expected = (
        df[df["date"] == target_date]
        .sort_values(["store", "item"])[FEATURE_COLUMNS]
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(step_features, expected, check_dtype=False, rtol=1e-12, atol=1e-12)


def test_recursive_predictions_update_history_correctly() -> None:
    """Step h+1 must consume step h's predicted value in lag_1 and rolling means."""
    dates = pd.date_range("2017-01-01", periods=30, freq="D")
    history_df = pd.DataFrame(
        {"date": dates, "store": 1, "item": 1, "sales": np.arange(1, 31, dtype=float)}
    )
    origin = "2017-01-30"
    model = _LagOnePlusDeltaModel(delta=1.5)

    out = recursive_forecast(model, history_df, forecast_origin=origin, horizon=7)
    expected_preds = [30.0 + 1.5 * step for step in range(1, 8)]
    np.testing.assert_allclose(out["predicted_sales"].to_numpy(), expected_preds, atol=1e-12)
    assert out["step_ahead"].tolist() == [1, 2, 3, 4, 5, 6, 7]


def test_no_future_actual_sales_leak_into_forecast_loop() -> None:
    """Corrupting future actual sales after forecast_origin must not change forecasts."""
    history_df = _make_synthetic_history(stores=range(1, 3), items=range(1, 4), n_days=60)
    origin = pd.Timestamp("2017-02-01")

    strict_history = history_df[history_df["date"] <= origin].copy()
    corrupted_future = history_df.copy()
    corrupted_future.loc[corrupted_future["date"] > origin, "sales"] = 999_999

    model = _LagOnePlusDeltaModel(delta=2.0)
    out_strict = recursive_forecast(model, strict_history, forecast_origin=origin, horizon=14)
    out_with_future = recursive_forecast(model, corrupted_future, forecast_origin=origin, horizon=14)

    pd.testing.assert_frame_equal(out_strict, out_with_future)


@pytest.mark.parametrize("horizon", [7, 14, 28])
def test_horizon_boundaries_and_date_continuity(horizon: int) -> None:
    """Verify exact step_ahead bounds and consecutive dates for 7/14/28-day horizons."""
    history_df = _make_synthetic_history(stores=range(1, 3), items=range(1, 3), n_days=35)
    origin = pd.Timestamp("2017-02-01")
    out = recursive_forecast(_LagOnePlusDeltaModel(), history_df, forecast_origin=origin, horizon=horizon)

    assert len(out) == horizon * 4
    assert out["step_ahead"].min() == 1
    assert out["step_ahead"].max() == horizon
    assert out["date"].min() == origin + pd.Timedelta(days=1)
    assert out["date"].max() == origin + pd.Timedelta(days=horizon)
    assert not out.duplicated(subset=["date", "store", "item"]).any()


def test_all_500_store_item_combinations_represented() -> None:
    """Verify recursive_forecast scales cleanly across all 10x50=500 store-item pairs."""
    history_df = _make_synthetic_history(stores=range(1, 11), items=range(1, 51), n_days=30)
    origin = "2017-01-30"
    out = recursive_forecast(_LagOnePlusDeltaModel(delta=0.5), history_df, forecast_origin=origin, horizon=28)

    assert len(out) == 28 * 500
    assert out[["store", "item"]].drop_duplicates().shape[0] == 500
    assert not out.duplicated(subset=["date", "store", "item"]).any()
    assert np.all(np.isfinite(out["predicted_sales"].to_numpy()))
    assert (out["predicted_sales"] >= 0.0).all()


def test_negative_clipping_and_nonfinite_validation() -> None:
    """Verify negative predictions are clipped at zero before recursive append."""
    history_df = _make_synthetic_history(stores=range(1, 2), items=range(1, 2), n_days=30)
    origin = "2017-01-30"

    out = recursive_forecast(_NegativePredictorModel(), history_df, forecast_origin=origin, horizon=3)
    assert out["predicted_sales"].tolist() == [0.0, 2.0, 4.0]
    assert out["clipped_at_zero"].tolist() == [True, False, False]

    with pytest.raises(ValueError, match="Non-finite"):
        recursive_forecast(_NonFinitePredictorModel(), history_df, forecast_origin=origin, horizon=2)


def test_missing_or_insufficient_history_raises() -> None:
    """Verify explicit validation errors for short, gapped, or invalid history."""
    short_df = _make_synthetic_history(stores=range(1, 2), items=range(1, 2), n_days=20)
    with pytest.raises(ValueError, match="Insufficient or gapped"):
        recursive_forecast(_LagOnePlusDeltaModel(), short_df, forecast_origin="2017-01-20", horizon=7)

    # Gap inside trailing 28 days
    gapped_df = _make_synthetic_history(stores=range(1, 2), items=range(1, 2), n_days=30)
    gapped_df = gapped_df[gapped_df["date"] != pd.Timestamp("2017-01-15")]
    with pytest.raises(ValueError, match="Insufficient or gapped"):
        recursive_forecast(_LagOnePlusDeltaModel(), gapped_df, forecast_origin="2017-01-30", horizon=7)

    with pytest.raises(ValueError, match="horizon"):
        recursive_forecast(_LagOnePlusDeltaModel(), short_df, forecast_origin="2017-01-20", horizon=0)


def test_reproducibility_and_selected_config_parity() -> None:
    """Verify repeated runs match identically and Stage 1 config stays fixed."""
    config = load_selected_model_config()
    estimator = build_selected_estimator(config)
    assert estimator.get_params()["random_state"] == 42
    assert config["feature_columns"] == FEATURE_COLUMNS

    history_df = _make_synthetic_history(stores=range(1, 3), items=range(1, 3), n_days=32)
    model = _LagOnePlusDeltaModel(delta=1.0)
    run_1 = recursive_forecast(model, history_df, forecast_origin="2017-02-01", horizon=14)
    run_2 = recursive_forecast(model, history_df, forecast_origin="2017-02-01", horizon=14)
    pd.testing.assert_frame_equal(run_1, run_2)

    cal = build_calendar_features(pd.Timestamp("2018-01-06"))
    assert cal["day_of_week"] == 5 and cal["is_weekend"] == 1
