from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "grip_dataset.csv"
DEFAULT_SUMMARY = PROJECT_ROOT / "data" / "grip_trial_summary.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "artifacts"

CLASSIFICATION_FEATURES = [
    "finger_target",
    "finger_position_final",
    "object_mass",
    "object_height",
    "object_half_size",
    "object_friction",
    "disturbance_force",
    "object_lateral_offset",
    "contact_count_mean",
    "contact_count_max",
    "total_contact_count_mean",
    "object_speed_mean",
    "object_speed_final",
]
CLASSIFICATION_TARGET = "success"

REGRESSION_FEATURES = [
    "object_mass",
    "object_height",
    "object_half_size",
    "object_friction",
    "disturbance_force",
    "object_lateral_offset",
]
REGRESSION_TARGET = "optimal_finger_target"


def _check_columns(df: pd.DataFrame, columns: list[str], df_name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {df_name}: {missing}")


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = math.nan
    return metrics


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_success_models(
    dataset_df: pd.DataFrame,
    test_size: float,
    random_seed: int,
) -> Tuple[Dict[str, Pipeline | RandomForestClassifier], Dict[str, Dict[str, float]]]:
    _check_columns(dataset_df, CLASSIFICATION_FEATURES + [CLASSIFICATION_TARGET], "dataset")

    model_df = dataset_df.dropna(subset=CLASSIFICATION_FEATURES + [CLASSIFICATION_TARGET]).copy()
    X = model_df[CLASSIFICATION_FEATURES].to_numpy(dtype=float)
    y = model_df[CLASSIFICATION_TARGET].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_seed,
        stratify=y,
    )

    baseline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2500, class_weight="balanced")),
        ]
    )
    advanced = RandomForestClassifier(
        n_estimators=450,
        max_depth=14,
        min_samples_leaf=2,
        random_state=random_seed,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )

    baseline.fit(X_train, y_train)
    advanced.fit(X_train, y_train)

    baseline_pred = baseline.predict(X_test)
    baseline_prob = baseline.predict_proba(X_test)[:, 1]

    advanced_pred = advanced.predict(X_test)
    advanced_prob = advanced.predict_proba(X_test)[:, 1]

    metrics = {
        "logistic_regression": _classification_metrics(y_test, baseline_pred, baseline_prob),
        "random_forest": _classification_metrics(y_test, advanced_pred, advanced_prob),
        "test_size": float(test_size),
        "num_train": int(len(X_train)),
        "num_test": int(len(X_test)),
        "positive_rate_test": float(np.mean(y_test)),
    }

    return {"logistic_regression": baseline, "random_forest": advanced}, metrics


def train_optimal_target_models(
    summary_df: pd.DataFrame,
    test_size: float,
    random_seed: int,
) -> Tuple[Dict[str, Pipeline | RandomForestRegressor], Dict[str, Dict[str, float]]]:
    _check_columns(summary_df, REGRESSION_FEATURES + [REGRESSION_TARGET], "trial summary")

    model_df = summary_df.dropna(subset=REGRESSION_FEATURES + [REGRESSION_TARGET]).copy()
    model_df = model_df[np.isfinite(model_df[REGRESSION_TARGET])]

    if len(model_df) < 20:
        raise ValueError("Not enough feasible trial samples for regression. Collect more data first.")

    X = model_df[REGRESSION_FEATURES].to_numpy(dtype=float)
    y = model_df[REGRESSION_TARGET].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_seed,
    )

    baseline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )
    advanced = RandomForestRegressor(
        n_estimators=500,
        max_depth=16,
        min_samples_leaf=2,
        random_state=random_seed,
        n_jobs=-1,
    )

    baseline.fit(X_train, y_train)
    advanced.fit(X_train, y_train)

    baseline_pred = baseline.predict(X_test)
    advanced_pred = advanced.predict(X_test)

    metrics = {
        "linear_regression": _regression_metrics(y_test, baseline_pred),
        "random_forest_regressor": _regression_metrics(y_test, advanced_pred),
        "test_size": float(test_size),
        "num_train": int(len(X_train)),
        "num_test": int(len(X_test)),
    }

    return {"linear_regression": baseline, "random_forest_regressor": advanced}, metrics


def save_artifacts(
    output_dir: Path,
    success_models: Dict[str, Pipeline | RandomForestClassifier],
    optimal_models: Dict[str, Pipeline | RandomForestRegressor],
    metrics: Dict[str, Dict[str, float]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(success_models["logistic_regression"], output_dir / "logistic_success_model.joblib")
    joblib.dump(success_models["random_forest"], output_dir / "rf_success_model.joblib")

    joblib.dump(optimal_models["linear_regression"], output_dir / "linear_optimal_model.joblib")
    joblib.dump(optimal_models["random_forest_regressor"], output_dir / "rf_optimal_model.joblib")

    with (output_dir / "training_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train supervised grip-force models.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to sample-level dataset CSV")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY, help="Path to trial-level summary CSV")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for model artifacts")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction used as holdout test set")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_df = pd.read_csv(args.dataset)
    summary_df = pd.read_csv(args.summary)

    success_models, success_metrics = train_success_models(
        dataset_df=dataset_df,
        test_size=args.test_size,
        random_seed=args.seed,
    )
    optimal_models, optimal_metrics = train_optimal_target_models(
        summary_df=summary_df,
        test_size=args.test_size,
        random_seed=args.seed,
    )

    report = {
        "classification_task": {
            "target": CLASSIFICATION_TARGET,
            "features": CLASSIFICATION_FEATURES,
            "metrics": success_metrics,
        },
        "regression_task": {
            "target": REGRESSION_TARGET,
            "features": REGRESSION_FEATURES,
            "metrics": optimal_metrics,
        },
    }

    save_artifacts(
        output_dir=args.output_dir,
        success_models=success_models,
        optimal_models=optimal_models,
        metrics=report,
    )

    print("Saved model artifacts to", args.output_dir)
    print("Classification metrics:")
    print(json.dumps(success_metrics, indent=2))
    print("Regression metrics:")
    print(json.dumps(optimal_metrics, indent=2))


if __name__ == "__main__":
    main()
