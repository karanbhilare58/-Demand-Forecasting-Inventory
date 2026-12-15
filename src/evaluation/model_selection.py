"""Stage 1 model evaluation, rolling one-step-ahead validation, and selection."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

from src.evaluation.metrics import (
    BIAS_CONVENTION,
    compute_forecast_metrics,
    evaluate_by_group,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "sales_features.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

EXISTING_RF_PATH = MODELS_DIR / "random_forest_model.pkl"
EXISTING_XGB_PATH = MODELS_DIR / "xgboost_model.pkl"
SELECTED_MODEL_PATH = MODELS_DIR / "selected_model.pkl"

EVALUATION_CSV_PATH = REPORTS_DIR / "model_evaluation.csv"
SUMMARY_MD_PATH = REPORTS_DIR / "model_selection_summary.md"
CONFIG_JSON_PATH = REPORTS_DIR / "selected_model_config.json"

FEATURE_COLUMNS: list[str] = [
    "store",
    "item",
    "year",
    "month",
    "day",
    "day_of_week",
    "week_of_year",
    "quarter",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
]
TARGET_COLUMN = "sales"

TRAIN_END = "2016-12-31"
VAL_START = "2017-01-01"
VAL_END = "2017-06-30"
TEST_START = "2017-07-01"
TEST_END = "2017-12-31"


@dataclass(frozen=True)
class RollingFold:
    """Expanding-window one-step-ahead validation fold definition."""

    name: str
    train_end: str
    val_start: str
    val_end: str


ROLLING_FOLDS: tuple[RollingFold, ...] = (
    RollingFold(
        name="fold_1",
        train_end="2016-12-31",
        val_start="2017-01-01",
        val_end="2017-03-01",
    ),
    RollingFold(
        name="fold_2",
        train_end="2017-03-01",
        val_start="2017-03-02",
        val_end="2017-04-30",
    ),
    RollingFold(
        name="fold_3",
        train_end="2017-04-30",
        val_start="2017-05-01",
        val_end="2017-06-29",
    ),
)


@dataclass(frozen=True)
class ModelCandidate:
    """Bounded hyperparameter candidate specification."""

    name: str
    family: str
    params: dict[str, Any]
    description: str


CANDIDATES: tuple[ModelCandidate, ...] = (
    ModelCandidate(
        name="rf_compact",
        family="RandomForestRegressor",
        params={
            "n_estimators": 50,
            "max_depth": 12,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "n_jobs": -1,
            "random_state": 42,
        },
        description="Bounded Random Forest (50 trees, depth 12, min_samples_leaf 5, sqrt features).",
    ),
    ModelCandidate(
        name="xgb_week2_baseline",
        family="XGBRegressor",
        params={
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 8,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "reg:squarederror",
            "eval_metric": "mae",
            "tree_method": "hist",
            "n_jobs": -1,
            "random_state": 42,
        },
        description="Week 2 XGBoost configuration (500 trees, depth 8, lr 0.05, min_child_weight 5).",
    ),
    ModelCandidate(
        name="xgb_depth6_lr05",
        family="XGBRegressor",
        params={
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "objective": "reg:squarederror",
            "eval_metric": "mae",
            "tree_method": "hist",
            "n_jobs": -1,
            "random_state": 42,
        },
        description="Shallower XGBoost (500 trees, depth 6, lr 0.05, L2 reg_lambda=1.0).",
    ),
    ModelCandidate(
        name="xgb_depth6_lr08_reg",
        family="XGBRegressor",
        params={
            "n_estimators": 400,
            "learning_rate": 0.08,
            "max_depth": 6,
            "min_child_weight": 10,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 2.0,
            "objective": "reg:squarederror",
            "eval_metric": "mae",
            "tree_method": "hist",
            "n_jobs": -1,
            "random_state": 42,
        },
        description="Regularized faster XGBoost (400 trees, depth 6, lr 0.08, min_child_weight 10).",
    ),
    ModelCandidate(
        name="xgb_depth7_lr05_reg",
        family="XGBRegressor",
        params={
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
            "random_state": 42,
        },
        description="Mid-depth regularized XGBoost (500 trees, depth 7, lr 0.05, reg_alpha 0.1, reg_lambda 2.0).",
    ),
)


def load_feature_dataset(path: Path = FEATURES_DATA_PATH) -> pd.DataFrame:
    """Load the engineered sales feature dataset sorted chronologically."""
    if not path.exists():
        raise FileNotFoundError(
            f"Feature dataset not found at {path}. Run Week 1/2 feature engineering first."
        )
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "store", "item"]).reset_index(drop=True)
    missing_cols = [c for c in [*FEATURE_COLUMNS, TARGET_COLUMN] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")
    return df


def build_estimator(candidate: ModelCandidate) -> RandomForestRegressor | xgb.XGBRegressor:
    """Instantiate an estimator from a ModelCandidate specification."""
    if candidate.family == "RandomForestRegressor":
        return RandomForestRegressor(**candidate.params)
    if candidate.family == "XGBRegressor":
        return xgb.XGBRegressor(**candidate.params)
    raise ValueError(f"Unsupported model family: {candidate.family}")


def verify_existing_models() -> dict[str, dict[str, Any]]:
    """Verify saved Week 2 model artifacts, feature order, and parameters."""
    verification: dict[str, dict[str, Any]] = {}
    for label, path in [
        ("week2_random_forest_saved", EXISTING_RF_PATH),
        ("week2_xgboost_saved", EXISTING_XGB_PATH),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Expected saved Week 2 model not found at {path}")
        model = joblib.load(path)
        feature_names = list(getattr(model, "feature_names_in_", []))
        if feature_names != FEATURE_COLUMNS:
            raise ValueError(
                f"Feature order mismatch for {label}: {feature_names} != {FEATURE_COLUMNS}"
            )
        verification[label] = {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "estimator_type": type(model).__name__,
            "feature_order_verified": True,
            "n_features": len(feature_names),
        }
    return verification


def _overall_row(
    evaluation_type: str,
    split_or_fold: str,
    model_name: str,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, Any]:
    metrics = compute_forecast_metrics(actual, predicted)
    return {
        "evaluation_type": evaluation_type,
        "split_or_fold": split_or_fold,
        "group_type": "overall",
        "group_id": "all",
        "model": model_name,
        **metrics,
    }


def evaluate_week2_reproduction(
    df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, pd.DataFrame]]:
    """Reproduce Week 2 baselines and saved models on validation and historical test."""
    val_df = df[(df["date"] >= VAL_START) & (df["date"] <= VAL_END)].copy()
    test_df = df[(df["date"] >= TEST_START) & (df["date"] <= TEST_END)].copy()

    rf_saved = joblib.load(EXISTING_RF_PATH)
    xgb_saved = joblib.load(EXISTING_XGB_PATH)

    val_preds = {
        "Naive (lag_1)": val_df["lag_1"].to_numpy(),
        "Seasonal Naive (lag_7)": val_df["lag_7"].to_numpy(),
        "Random Forest (Week 2 saved)": rf_saved.predict(val_df[FEATURE_COLUMNS]),
        "XGBoost (Week 2 saved)": xgb_saved.predict(val_df[FEATURE_COLUMNS]),
    }
    test_preds = {
        "Naive (lag_1)": test_df["lag_1"].to_numpy(),
        "Seasonal Naive (lag_7)": test_df["lag_7"].to_numpy(),
        "Random Forest (Week 2 saved)": rf_saved.predict(test_df[FEATURE_COLUMNS]),
        "XGBoost (Week 2 saved)": xgb_saved.predict(test_df[FEATURE_COLUMNS]),
    }

    rows: list[dict[str, Any]] = []
    for model_name, preds in val_preds.items():
        rows.append(
            _overall_row(
                "week2_validation_reproduction",
                f"validation ({VAL_START} to {VAL_END})",
                model_name,
                val_df[TARGET_COLUMN].to_numpy(),
                preds,
            )
        )
    for model_name, preds in test_preds.items():
        rows.append(
            _overall_row(
                "historical_test_exposed",
                f"test ({TEST_START} to {TEST_END})",
                model_name,
                test_df[TARGET_COLUMN].to_numpy(),
                preds,
            )
        )

    # Keep validation prediction frames for store/item breakdowns
    val_pred_frames: dict[str, pd.DataFrame] = {}
    for model_name in ("Random Forest (Week 2 saved)", "XGBoost (Week 2 saved)"):
        frame = val_df[["date", "store", "item", TARGET_COLUMN]].copy()
        frame["predicted_sales"] = val_preds[model_name]
        val_pred_frames[model_name] = frame

    return rows, val_pred_frames


def run_rolling_origin_validation(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Run expanding-window one-step-ahead validation across the 3 defined folds."""
    rows: list[dict[str, Any]] = []
    per_model_fold_metrics: dict[str, list[dict[str, float | int]]] = {}

    for fold in ROLLING_FOLDS:
        fold_label = f"{fold.name} (train<={fold.train_end}; val {fold.val_start}..{fold.val_end})"
        train_df = df[df["date"] <= fold.train_end]
        val_df = df[(df["date"] >= fold.val_start) & (df["date"] <= fold.val_end)]

        X_train = train_df[FEATURE_COLUMNS]
        y_train = train_df[TARGET_COLUMN]
        X_val = val_df[FEATURE_COLUMNS]
        y_val = val_df[TARGET_COLUMN].to_numpy()

        # Baselines
        for baseline_name, lag_col in [
            ("Naive (lag_1)", "lag_1"),
            ("Seasonal Naive (lag_7)", "lag_7"),
        ]:
            preds = val_df[lag_col].to_numpy()
            row = _overall_row(
                "rolling_one_step_validation",
                fold_label,
                baseline_name,
                y_val,
                preds,
            )
            rows.append(row)
            per_model_fold_metrics.setdefault(baseline_name, []).append(row)

        # ML candidates
        for candidate in CANDIDATES:
            t0 = time.perf_counter()
            estimator = build_estimator(candidate)
            estimator.fit(X_train, y_train)
            preds = estimator.predict(X_val)
            elapsed = time.perf_counter() - t0

            row = _overall_row(
                "rolling_one_step_validation",
                fold_label,
                candidate.name,
                y_val,
                preds,
            )
            rows.append(row)
            per_model_fold_metrics.setdefault(candidate.name, []).append(row)
            print(
                f"[{fold.name}] {candidate.name}: "
                f"MAE={row['mae']:.4f}, RMSE={row['rmse']:.4f}, "
                f"WAPE={row['wape']:.4f}%, Bias={row['forecast_bias']:+.4f} "
                f"({elapsed:.1f}s)"
            )

    # Mean across the 3 folds
    for model_name, fold_rows in per_model_fold_metrics.items():
        rows.append(
            {
                "evaluation_type": "rolling_one_step_validation_mean",
                "split_or_fold": "mean_3_folds (2017-01-01..2017-06-29)",
                "group_type": "overall",
                "group_id": "all",
                "model": model_name,
                "mae": float(np.mean([r["mae"] for r in fold_rows])),
                "rmse": float(np.mean([r["rmse"] for r in fold_rows])),
                "wape": float(np.mean([r["wape"] for r in fold_rows])),
                "forecast_bias": float(np.mean([r["forecast_bias"] for r in fold_rows])),
                "n_samples": int(sum(r["n_samples"] for r in fold_rows)),
                "mean_actual": float(np.mean([r["mean_actual"] for r in fold_rows])),
                "mean_predicted": float(np.mean([r["mean_predicted"] for r in fold_rows])),
            }
        )

    return rows


def select_best_candidate(rolling_rows: list[dict[str, Any]]) -> ModelCandidate:
    """Select the candidate with the lowest mean rolling-origin MAE."""
    candidate_map = {c.name: c for c in CANDIDATES}
    mean_rows = [
        r
        for r in rolling_rows
        if r["evaluation_type"] == "rolling_one_step_validation_mean"
        and r["model"] in candidate_map
    ]
    if not mean_rows:
        raise RuntimeError("No candidate rolling-origin mean rows available for selection.")

    best_row = min(mean_rows, key=lambda r: (r["mae"], r["wape"], r["rmse"]))
    return candidate_map[best_row["model"]]


def fit_and_evaluate_selected_model(
    df: pd.DataFrame,
    selected: ModelCandidate,
    val_pred_frames: dict[str, pd.DataFrame],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Train the selected configuration on <=2016-12-31, save locally, and evaluate."""
    train_df = df[df["date"] <= TRAIN_END]
    val_df = df[(df["date"] >= VAL_START) & (df["date"] <= VAL_END)].copy()
    test_df = df[(df["date"] >= TEST_START) & (df["date"] <= TEST_END)].copy()

    estimator = build_estimator(selected)
    t0 = time.perf_counter()
    estimator.fit(train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN])
    fit_seconds = time.perf_counter() - t0

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, SELECTED_MODEL_PATH)

    val_pred = estimator.predict(val_df[FEATURE_COLUMNS])
    test_pred = estimator.predict(test_df[FEATURE_COLUMNS])

    selected_label = f"Selected ({selected.name})"
    rows: list[dict[str, Any]] = [
        _overall_row(
            "selected_model_validation",
            f"validation ({VAL_START} to {VAL_END})",
            selected_label,
            val_df[TARGET_COLUMN].to_numpy(),
            val_pred,
        ),
        _overall_row(
            "historical_test_exposed",
            f"test ({TEST_START} to {TEST_END})",
            selected_label,
            test_df[TARGET_COLUMN].to_numpy(),
            test_pred,
        ),
    ]

    val_frame = val_df[["date", "store", "item", TARGET_COLUMN]].copy()
    val_frame["predicted_sales"] = val_pred
    val_pred_frames[selected_label] = val_frame

    # Store-level and item-level validation breakdowns for Week 2 saved models + Selected model
    for model_name, frame in val_pred_frames.items():
        rows.extend(
            evaluate_by_group(
                frame,
                group_col="store",
                model_name=model_name,
                evaluation_type="validation_by_store",
                split_name=f"validation ({VAL_START} to {VAL_END})",
            )
        )
        rows.extend(
            evaluate_by_group(
                frame,
                group_col="item",
                model_name=model_name,
                evaluation_type="validation_by_item",
                split_name=f"validation ({VAL_START} to {VAL_END})",
            )
        )

    val_metrics = compute_forecast_metrics(val_df[TARGET_COLUMN].to_numpy(), val_pred)
    test_metrics = compute_forecast_metrics(test_df[TARGET_COLUMN].to_numpy(), test_pred)
    return rows, val_metrics, {"test_metrics": test_metrics, "fit_seconds": fit_seconds}


def _format_markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells: list[str] = []
        for col in columns:
            val = row[col]
            if isinstance(val, float):
                cells.append(f"{val:.6f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_outputs(
    eval_df: pd.DataFrame,
    verification: dict[str, dict[str, Any]],
    selected: ModelCandidate,
    val_metrics: dict[str, float | int],
    extra_info: dict[str, Any],
) -> None:
    """Write evaluation CSV, model config JSON, and markdown selection summary."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(EVALUATION_CSV_PATH, index=False)

    rolling_means = (
        eval_df[eval_df["evaluation_type"] == "rolling_one_step_validation_mean"]
        .sort_values("mae")
        .copy()
    )
    rolling_folds = eval_df[
        eval_df["evaluation_type"] == "rolling_one_step_validation"
    ].copy()
    week2_val = eval_df[
        eval_df["evaluation_type"].isin(
            ["week2_validation_reproduction", "selected_model_validation"]
        )
    ].sort_values("mae")
    hist_test = eval_df[
        eval_df["evaluation_type"] == "historical_test_exposed"
    ].sort_values("mae")

    selected_label = f"Selected ({selected.name})"
    store_df = eval_df[
        (eval_df["evaluation_type"] == "validation_by_store")
        & (eval_df["model"] == selected_label)
    ].copy()
    store_df["store_int"] = store_df["group_id"].astype(int)
    store_df = store_df.sort_values("store_int")

    item_df = eval_df[
        (eval_df["evaluation_type"] == "validation_by_item")
        & (eval_df["model"] == selected_label)
    ].copy()
    item_df["item_int"] = item_df["group_id"].astype(int)
    best_items = item_df.sort_values("wape").head(5)
    worst_items = item_df.sort_values("wape", ascending=False).head(5)

    # Save JSON configuration
    config_payload = {
        "selected_candidate": selected.name,
        "estimator_family": selected.family,
        "parameters": selected.params,
        "description": selected.description,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "training_cutoff_for_saved_artifact": TRAIN_END,
        "saved_model_path": str(SELECTED_MODEL_PATH.relative_to(PROJECT_ROOT)),
        "selection_method": "Rolling one-step-ahead expanding-window validation (3 folds, lowest mean MAE)",
        "rolling_folds": [
            {
                "name": f.name,
                "train_end": f.train_end,
                "val_start": f.val_start,
                "val_end": f.val_end,
            }
            for f in ROLLING_FOLDS
        ],
        "bias_convention": BIAS_CONVENTION,
        "rolling_mean_metrics": rolling_means[
            rolling_means["model"] == selected.name
        ][["mae", "rmse", "wape", "forecast_bias"]].iloc[0].to_dict(),
        "validation_metrics_2017_h1": val_metrics,
        "historical_test_metrics_2017_h2_exposed": extra_info["test_metrics"],
        "historical_test_caveat": (
            "The 2017-07-01 to 2017-12-31 test split was previously evaluated in Week 2. "
            "It was NOT used for hyperparameter tuning or selection in Stage 1 and is reported "
            "strictly as a post-selection historical comparison."
        ),
        "week2_artifact_verification": verification,
    }
    CONFIG_JSON_PATH.write_text(
        json.dumps(config_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    # Save Markdown summary
    md_lines = [
        "# Week 3 Stage 1 — Model Evaluation & Selection Summary",
        "",
        "## 1. Evaluation Scope & Methodology",
        "",
        "- **Evaluation Type:** All metrics in Stage 1 are **one-step-ahead** evaluations using engineered historical lag (`lag_1`, `lag_7`, `lag_14`, `lag_28`) and trailing rolling mean (`rolling_mean_7`, `rolling_mean_28`) features from `data/processed/sales_features.csv`.",
        "- **Rolling-Origin Caveat:** The 3 expanding-window folds below measure **rolling one-step-ahead validation**, **not** recursive multi-day forecasting (which is implemented separately in Stage 2).",
        f"- **Forecast Bias Convention:** `{BIAS_CONVENTION}`.",
        f"- **Verified Feature Order ({len(FEATURE_COLUMNS)} features):** `{', '.join(FEATURE_COLUMNS)}`.",
        f"- **Target Column:** `{TARGET_COLUMN}`.",
        "",
        "### Rolling One-Step-Ahead Folds (Pre-Test Only)",
        "",
        "- **Fold 1:** Train through `2016-12-31`; validate `2017-01-01` to `2017-03-01`.",
        "- **Fold 2:** Train through `2017-03-01`; validate `2017-03-02` to `2017-04-30`.",
        "- **Fold 3:** Train through `2017-04-30`; validate `2017-05-01` to `2017-06-29`.",
        "",
        "## 2. Week 2 Reproduction & Full Validation Comparison (`2017-01-01` to `2017-06-30`)",
        "",
        _format_markdown_table(
            week2_val,
            ["model", "mae", "rmse", "wape", "forecast_bias", "n_samples"],
        ),
        "",
        "## 3. Rolling One-Step-Ahead Validation Results (Mean Across 3 Folds)",
        "",
        _format_markdown_table(
            rolling_means,
            ["model", "mae", "rmse", "wape", "forecast_bias", "n_samples"],
        ),
        "",
        "### Per-Fold Breakdown",
        "",
        _format_markdown_table(
            rolling_folds,
            ["split_or_fold", "model", "mae", "rmse", "wape", "forecast_bias"],
        ),
        "",
        "## 4. Selected Model & Rationale",
        "",
        f"- **Selected Candidate:** `{selected.name}` (`{selected.family}`)",
        f"- **Description:** {selected.description}",
        "- **Selection Criterion:** Lowest mean rolling one-step-ahead validation MAE across Folds 1–3, strictly without consulting the 2017 H2 test set.",
        f"- **Saved Artifact (local, git-ignored):** `models/selected_model.pkl` (trained through `{TRAIN_END}`; fit time `{extra_info['fit_seconds']:.2f}s`).",
        f"- **Configuration Document:** `reports/selected_model_config.json`.",
        "",
        "## 5. Store-Level Validation Performance (`2017-01-01` to `2017-06-30`, Selected Model)",
        "",
        _format_markdown_table(
            store_df.rename(columns={"group_id": "store"}),
            ["store", "mae", "rmse", "wape", "forecast_bias", "mean_actual", "mean_predicted"],
        ),
        "",
        "## 6. Item-Level Validation Highlights (`2017-01-01` to `2017-06-30`, Selected Model)",
        "",
        f"Across all 50 items (full rows in `reports/model_evaluation.csv`), validation WAPE ranges from **{item_df['wape'].min():.2f}%** to **{item_df['wape'].max():.2f}%** (median **{item_df['wape'].median():.2f}%**).",
        "",
        "### Top 5 Items by Lowest Validation WAPE",
        "",
        _format_markdown_table(
            best_items.rename(columns={"group_id": "item"}),
            ["item", "mae", "rmse", "wape", "forecast_bias", "mean_actual"],
        ),
        "",
        "### Bottom 5 Items by Highest Validation WAPE",
        "",
        _format_markdown_table(
            worst_items.rename(columns={"group_id": "item"}),
            ["item", "mae", "rmse", "wape", "forecast_bias", "mean_actual"],
        ),
        "",
        "## 7. Historical Test Period Comparison (`2017-07-01` to `2017-12-31` — Exposure Caveat)",
        "",
        "> **Disclosure:** The `2017-07-01` to `2017-12-31` test partition was previously evaluated during Week 2 (`reports/model_comparison.csv`). Consequently, these figures are reported solely as a post-selection historical comparison and **not** as an untouched holdout benchmark.",
        "",
        _format_markdown_table(
            hist_test,
            ["model", "mae", "rmse", "wape", "forecast_bias", "n_samples"],
        ),
        "",
    ]
    SUMMARY_MD_PATH.write_text("\n".join(md_lines), encoding="utf-8")


def main() -> None:
    """Execute the full Stage 1 evaluation and model selection pipeline."""
    print("Loading feature dataset...")
    df = load_feature_dataset()
    print(f"Loaded {len(df):,} rows ({df['date'].min().date()} to {df['date'].max().date()}).")

    print("Verifying existing Week 2 model artifacts and feature schema...")
    verification = verify_existing_models()
    print("Verified:", list(verification.keys()))

    print("Reproducing Week 2 validation and historical test evaluations...")
    repro_rows, val_pred_frames = evaluate_week2_reproduction(df)

    print("Running 3-fold rolling one-step-ahead validation...")
    rolling_rows = run_rolling_origin_validation(df)

    selected = select_best_candidate(rolling_rows)
    print(f"\nSelected model based on rolling validation MAE: {selected.name} ({selected.family})")

    print(f"Training selected model ({selected.name}) through {TRAIN_END} and computing breakdowns...")
    selected_rows, val_metrics, extra_info = fit_and_evaluate_selected_model(
        df, selected, val_pred_frames
    )

    all_rows = repro_rows + rolling_rows + selected_rows
    eval_df = pd.DataFrame(all_rows)

    write_outputs(eval_df, verification, selected, val_metrics, extra_info)
    print(f"Saved evaluation table: {EVALUATION_CSV_PATH}")
    print(f"Saved selection summary: {SUMMARY_MD_PATH}")
    print(f"Saved model config: {CONFIG_JSON_PATH}")
    print(f"Saved selected model artifact: {SELECTED_MODEL_PATH}")


if __name__ == "__main__":
    main()
