from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "grip_dataset.csv"
DEFAULT_SUMMARY = PROJECT_ROOT / "data" / "grip_trial_summary.csv"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "models" / "artifacts"
DEFAULT_REPORT = DEFAULT_ARTIFACT_DIR / "evaluation_metrics.json"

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


def _classification_eval(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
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

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics["tn"] = int(tn)
    metrics["fp"] = int(fp)
    metrics["fn"] = int(fn)
    metrics["tp"] = int(tp)
    return metrics


def _regression_eval(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _prepare_classification_split(
    dataset_df: pd.DataFrame, test_size: float, random_seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    model_df = dataset_df.dropna(subset=CLASSIFICATION_FEATURES + [CLASSIFICATION_TARGET]).copy()
    X = model_df[CLASSIFICATION_FEATURES].to_numpy(dtype=float)
    y = model_df[CLASSIFICATION_TARGET].to_numpy(dtype=int)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_seed,
        stratify=y,
    )
    return X_test, y_test


def _prepare_regression_split(summary_df: pd.DataFrame, test_size: float, random_seed: int) -> Tuple[np.ndarray, np.ndarray]:
    model_df = summary_df.dropna(subset=REGRESSION_FEATURES + [REGRESSION_TARGET]).copy()
    model_df = model_df[np.isfinite(model_df[REGRESSION_TARGET])]

    X = model_df[REGRESSION_FEATURES].to_numpy(dtype=float)
    y = model_df[REGRESSION_TARGET].to_numpy(dtype=float)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_seed,
    )
    return X_test, y_test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained grip-force models.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to sample-level dataset CSV")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY, help="Path to trial-level summary CSV")
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR, help="Directory with saved model files")
    parser.add_argument("--output-report", type=Path, default=DEFAULT_REPORT, help="Path to JSON evaluation report")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_df = pd.read_csv(args.dataset)
    summary_df = pd.read_csv(args.summary)

    Xc_test, yc_test = _prepare_classification_split(
        dataset_df=dataset_df,
        test_size=args.test_size,
        random_seed=args.seed,
    )
    Xr_test, yr_test = _prepare_regression_split(
        summary_df=summary_df,
        test_size=args.test_size,
        random_seed=args.seed,
    )

    logistic_model = joblib.load(args.artifact_dir / "logistic_success_model.joblib")
    rf_success_model = joblib.load(args.artifact_dir / "rf_success_model.joblib")

    linear_model = joblib.load(args.artifact_dir / "linear_optimal_model.joblib")
    rf_reg_model = joblib.load(args.artifact_dir / "rf_optimal_model.joblib")

    logistic_pred = logistic_model.predict(Xc_test)
    logistic_prob = logistic_model.predict_proba(Xc_test)[:, 1]

    rf_pred = rf_success_model.predict(Xc_test)
    rf_prob = rf_success_model.predict_proba(Xc_test)[:, 1]

    linear_pred = linear_model.predict(Xr_test)
    rf_reg_pred = rf_reg_model.predict(Xr_test)

    report = {
        "classification": {
            "logistic_regression": _classification_eval(yc_test, logistic_pred, logistic_prob),
            "random_forest": _classification_eval(yc_test, rf_pred, rf_prob),
            "num_test_samples": int(len(yc_test)),
        },
        "regression": {
            "linear_regression": _regression_eval(yr_test, linear_pred),
            "random_forest_regressor": _regression_eval(yr_test, rf_reg_pred),
            "num_test_samples": int(len(yr_test)),
        },
    }

    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    with args.output_report.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("Saved evaluation report to", args.output_report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
