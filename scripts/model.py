"""
scripts/model.py
----------------
Fraud detection model training and evaluation.

Usage:
    python scripts/model.py --dataset fraud_data --model RandomForest
    python scripts/model.py --dataset creditdata  --model XGBoost
    python scripts/model.py --dataset fraud_data --model all

Datasets (place in data/ before running):
    fraud_data  -> reads data/fraud_transformed.csv   (output of EDA notebook)
    creditdata  -> reads data/credit_transformed.csv  (output of EDA notebook)
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

# Ensure repo root is on sys.path when executed as `python scripts/model.py`
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Optional MLflow — code runs fine without an MLflow server
# ---------------------------------------------------------------------------
try:
    import mlflow
    import mlflow.sklearn

    _MLFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover
    _MLFLOW_AVAILABLE = False

# ---------------------------------------------------------------------------
# Model registry — one place to change hyperparameters
# ---------------------------------------------------------------------------
# fraud_data class balance: 136 961 neg / 14 151 pos -> ratio ≈ 9.68
# creditcard class balance: 284 315 neg /    492 pos -> ratio ≈ 578
_FRAUD_POS_WEIGHT = 136_961 / 14_151          # ≈ 9.68
_CREDIT_POS_WEIGHT = 284_315 / 492            # ≈ 578

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "fraud_data": {
        "LogisticRegression": {
            "cls": LogisticRegression,
            "params": {
                "C": 1.0,
                "max_iter": 1000,
                "solver": "lbfgs",
                "class_weight": "balanced",
                "random_state": 42,
            },
            "needs_scaling": True,
        },
        "DecisionTree": {
            "cls": DecisionTreeClassifier,
            "params": {
                "max_depth": 10,
                "min_samples_leaf": 10,
                "max_leaf_nodes": 100,
                "class_weight": "balanced",
                "random_state": 42,
            },
            "needs_scaling": False,
        },
        "RandomForest": {
            "cls": RandomForestClassifier,
            "params": {
                "max_depth": 10,
                "n_estimators": 100,
                "class_weight": "balanced",
                "random_state": 42,
                "n_jobs": -1,
            },
            "needs_scaling": False,
        },
        "XGBoost": {
            "cls": XGBClassifier,
            "params": {
                "max_depth": 4,
                "n_estimators": 200,
                "learning_rate": 0.05,
                "min_child_weight": 10,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 5.0,
                "scale_pos_weight": _FRAUD_POS_WEIGHT,
                "eval_metric": "aucpr",
                "random_state": 42,
                "n_jobs": -1,
            },
            "needs_scaling": False,
        },
        "MLP": {
            "cls": MLPClassifier,
            "params": {
                "hidden_layer_sizes": (128, 64),
                "activation": "relu",
                "max_iter": 300,
                "random_state": 42,
                "early_stopping": True,
                "validation_fraction": 0.1,
            },
            "needs_scaling": True,
        },
    },
    "creditdata": {
        "LogisticRegression": {
            "cls": LogisticRegression,
            "params": {
                "C": 0.1,
                "max_iter": 1000,
                "solver": "lbfgs",
                "class_weight": "balanced",
                "random_state": 42,
            },
            "needs_scaling": True,
        },
        "DecisionTree": {
            "cls": DecisionTreeClassifier,
            "params": {
                "max_depth": 10,
                "class_weight": "balanced",
                "random_state": 42,
            },
            "needs_scaling": False,
        },
        "RandomForest": {
            "cls": RandomForestClassifier,
            "params": {
                "max_depth": 10,
                "n_estimators": 100,
                "class_weight": "balanced",
                "random_state": 42,
                "n_jobs": -1,
            },
            "needs_scaling": False,
        },
        "XGBoost": {
            "cls": XGBClassifier,
            "params": {
                "max_depth": 5,
                "n_estimators": 300,
                "learning_rate": 0.05,
                "min_child_weight": 3,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 2.0,
                "scale_pos_weight": _CREDIT_POS_WEIGHT,
                "eval_metric": "aucpr",
                "random_state": 42,
                "n_jobs": -1,
            },
            "needs_scaling": False,
        },
        "MLP": {
            "cls": MLPClassifier,
            "params": {
                "hidden_layer_sizes": (128, 64),
                "activation": "relu",
                "max_iter": 300,
                "random_state": 42,
                "early_stopping": True,
                "validation_fraction": 0.1,
            },
            "needs_scaling": True,
        },
    },
}

# ---------------------------------------------------------------------------
# Dataset paths and configuration
# ---------------------------------------------------------------------------
DATASET_CONFIG = {
    "fraud_data": {
        "path": "data/fraud_transformed.csv",
        "target_col": "class",
        "drop_cols": ["Unnamed: 0"],
        "split_col": "purchase_time",
        "test_size": 0.3,
        "mlflow_experiment": "Fraud Detection — Fraud Dataset",
    },
    "creditdata": {
        "path": "data/credit_transformed.csv",
        "target_col": "Class",
        "drop_cols": ["Unnamed: 0"],
        "split_col": "Time",
        "test_size": 0.2,
        "mlflow_experiment": "Fraud Detection — Credit Dataset",
    },
}

# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Compute a comprehensive fraud-detection metric suite.

    Parameters
    ----------
    y_true : array-like of 0/1
    y_pred : hard label predictions
    y_prob : predicted probability of the positive class (required for AUC metrics)

    Returns
    -------
    dict with keys: accuracy, precision, recall, f1, roc_auc, pr_auc, confusion_matrix
    """
    zero_division_val = 0  # do not crash on all-negative predictions

    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=zero_division_val)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=zero_division_val)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=zero_division_val)), 6),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    if y_prob is not None:
        try:
            metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 6)
            metrics["pr_auc"] = round(float(average_precision_score(y_true, y_prob)), 6)
        except ValueError:
            # Edge case: only one class present in y_true (e.g. tiny test sets)
            metrics["roc_auc"] = float("nan")
            metrics["pr_auc"] = float("nan")
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")

    return metrics


def print_metrics(metrics: dict[str, Any], dataset_name: str, model_name: str) -> None:
    """Pretty-print the metric dict including train/test gap, CV, and threshold tuning."""
    sep = "-" * 52
    print(f"\n{sep}")
    print(f"  Dataset : {dataset_name}  |  Model : {model_name}")
    print(sep)
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        val = metrics.get(key, float("nan"))
        print(f"  {key:<18} {val:.6f}")

    if "train_pr_auc" in metrics:
        print(
            f"  {'train_pr_auc':<18} {metrics['train_pr_auc']:.6f}"
            f"  (gap: {metrics['pr_auc_gap']:+.6f}, {metrics['overfit_status']})"
        )
    if "train_roc_auc" in metrics:
        print(
            f"  {'train_roc_auc':<18} {metrics['train_roc_auc']:.6f}"
            f"  (gap: {metrics['roc_auc_gap']:+.6f})"
        )
    if "cv_pr_auc_mean" in metrics:
        print(
            f"  {'cv_pr_auc':<18} {metrics['cv_pr_auc_mean']:.6f} +/- {metrics['cv_pr_auc_std']:.6f}"
        )
    if "tuned_threshold" in metrics:
        print(
            f"  {'tuned_threshold':<18} {metrics['tuned_threshold']:.2f}"
            f"  (test P={metrics['tuned_precision']:.4f}, R={metrics['tuned_recall']:.4f}, F1={metrics['tuned_f1']:.4f})"
        )

    cm = metrics.get("confusion_matrix")
    if cm:
        print(f"  Confusion matrix (TN FP / FN TP): {cm}")
    print(sep)


# ---------------------------------------------------------------------------
# Phase 1 modular helpers: Pipeline, Overfitting Audit, CV, Threshold Tuning
# ---------------------------------------------------------------------------

def build_pipeline(
    model_cls: type,
    params: dict[str, Any],
    needs_scaling: bool,
) -> Pipeline:
    """Build a scikit-learn Pipeline so scaling is fit strictly inside each fold."""
    steps: list[tuple[str, Any]] = []
    if needs_scaling:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model_cls(**params)))
    return Pipeline(steps)


def get_positive_scores(estimator: Any, X: Any) -> np.ndarray | None:
    """Extract positive-class probabilities or decision scores from a fitted estimator."""
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X)
    return None


def evaluate_overfitting(
    pipeline: Pipeline,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
) -> dict[str, Any]:
    """
    Compare Train vs. Test PR-AUC and ROC-AUC on a fitted pipeline to detect overfitting.

    Overfit thresholds on PR-AUC gap (train_pr_auc - test_pr_auc):
      - gap > 0.10 -> 'Overfitting'
      - gap > 0.05 -> 'Mild'
      - otherwise  -> 'OK'
    """
    y_tr_prob = get_positive_scores(pipeline, X_train)
    y_te_prob = get_positive_scores(pipeline, X_test)

    if y_tr_prob is None or y_te_prob is None:
        return {}

    try:
        train_pr = float(average_precision_score(y_train, y_tr_prob))
        test_pr = float(average_precision_score(y_test, y_te_prob))
        train_roc = float(roc_auc_score(y_train, y_tr_prob))
        test_roc = float(roc_auc_score(y_test, y_te_prob))
    except ValueError:
        return {}

    pr_gap = round(train_pr - test_pr, 6)
    roc_gap = round(train_roc - test_roc, 6)

    if pr_gap > 0.10:
        status = "Overfitting"
    elif pr_gap > 0.05:
        status = "Mild"
    else:
        status = "OK"

    return {
        "train_pr_auc": round(train_pr, 6),
        "train_roc_auc": round(train_roc, 6),
        "pr_auc_gap": pr_gap,
        "roc_auc_gap": roc_gap,
        "overfit_status": status,
    }


def run_cross_validation(
    pipeline: Pipeline,
    X_train: Any,
    y_train: Any,
    cv_splits: int = 5,
) -> dict[str, float]:
    """Run StratifiedKFold CV on X_train and return mean/std PR-AUC and ROC-AUC."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
        n_jobs=1,  # avoid Windows nested-parallelism contention with XGBoost/RF n_jobs=-1
    )
    return {
        "cv_pr_auc_mean": round(float(np.mean(scores["test_pr_auc"])), 6),
        "cv_pr_auc_std": round(float(np.std(scores["test_pr_auc"])), 6),
        "cv_roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 6),
        "cv_roc_auc_std": round(float(np.std(scores["test_roc_auc"])), 6),
    }


def tune_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    min_precision: float | None = None,
) -> dict[str, float]:
    """
    Sweep probability thresholds to find the optimal cutoff on training/OOF scores.

    If *min_precision* is None, maximizes F1. Otherwise maximizes recall
    subject to precision >= min_precision (falling back to best F1 if none meet it).
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return {"threshold": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1s = np.where(denom > 0, 2 * p * r / denom, 0.0)

    if min_precision is not None:
        mask = p >= min_precision
        if np.any(mask):
            masked_r = np.where(mask, r, -1.0)
            best_idx = int(np.argmax(masked_r))
        else:
            best_idx = int(np.argmax(f1s))
    else:
        best_idx = int(np.argmax(f1s))

    return {
        "threshold": round(float(thresholds[best_idx]), 4),
        "precision": round(float(p[best_idx]), 6),
        "recall": round(float(r[best_idx]), 6),
        "f1": round(float(f1s[best_idx]), 6),
    }


# ---------------------------------------------------------------------------
# Core training helper
# ---------------------------------------------------------------------------

def train_and_evaluate(
    dataset: str,
    model_name: str,
    use_mlflow: bool = True,
    split_strategy: str = "stratified",
    use_raw: bool = False,
    cv_splits: int = 0,
    tune_thresh: bool = False,
) -> dict[str, Any]:
    """
    Load a dataset (preprocessed or raw leakage-free), split it, train model(s)
    inside a scikit-learn Pipeline, evaluate Train vs. Test (overfitting check),
    optionally run StratifiedKFold CV and threshold tuning, and log to MLflow.
    """
    if dataset not in DATASET_CONFIG:
        raise ValueError(
            f"Unknown dataset '{dataset}'. Choose from: {list(DATASET_CONFIG.keys())}"
        )
    if split_strategy not in ("stratified", "time"):
        raise ValueError(
            f"Unknown split_strategy '{split_strategy}'. Choose 'stratified' or 'time'."
        )

    cfg = DATASET_CONFIG[dataset]
    registry = MODEL_REGISTRY[dataset]

    if model_name == "all":
        model_names = list(registry.keys())
    elif model_name not in registry:
        raise ValueError(
            f"Unknown model '{model_name}' for dataset '{dataset}'. "
            f"Choose from: {list(registry.keys())} or 'all'."
        )
    else:
        model_names = [model_name]

    if use_raw:
        from scripts.preprocessing import prepare_raw_train_test

        X_train, X_test, y_train, y_test = prepare_raw_train_test(
            dataset=dataset,
            split_strategy=split_strategy,
            test_size=cfg["test_size"],
        )
    else:
        csv_path = cfg["path"]
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"Preprocessed file not found: {csv_path}\n"
                f"Run the EDA notebook or pass --raw to use raw CSVs."
            )
        data = pd.read_csv(csv_path)

        target_col = cfg["target_col"]
        drop_cols = [c for c in cfg["drop_cols"] if c in data.columns]
        split_col = cfg.get("split_col")

        if split_strategy == "time":
            if split_col and split_col in data.columns:
                data = data.sort_values(split_col).reset_index(drop=True)
            non_num_split = [
                c for c in [split_col]
                if c and c in data.columns and not pd.api.types.is_numeric_dtype(data[c])
            ]
            X = data.drop(columns=[target_col] + drop_cols + non_num_split)
            y = data[target_col]
            split_idx = int(len(data) * (1.0 - cfg["test_size"]))
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        else:
            non_num_split = [
                c for c in [split_col]
                if c and c in data.columns and not pd.api.types.is_numeric_dtype(data[c])
            ]
            X = data.drop(columns=[target_col] + drop_cols + non_num_split)
            y = data[target_col]
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=cfg["test_size"],
                random_state=42,
                stratify=y,
            )

    results: dict[str, Any] = {}
    mlflow_active = use_mlflow and _MLFLOW_AVAILABLE
    if mlflow_active:
        mlflow.set_experiment(cfg["mlflow_experiment"])

    for m_name in model_names:
        m_cfg = registry[m_name]
        params = m_cfg["params"].copy()
        pipeline = build_pipeline(m_cfg["cls"], params, m_cfg["needs_scaling"])
        run_name = f"{m_name} | {dataset}"

        if mlflow_active:
            with mlflow.start_run(run_name=run_name):
                metrics = _evaluate_single_model(
                    pipeline, m_name, params, X_train, X_test, y_train, y_test,
                    dataset, cv_splits=cv_splits, tune_thresh=tune_thresh, log_mlflow=True,
                )
        else:
            metrics = _evaluate_single_model(
                pipeline, m_name, params, X_train, X_test, y_train, y_test,
                dataset, cv_splits=cv_splits, tune_thresh=tune_thresh, log_mlflow=False,
            )
        results[m_name] = metrics

    return results


# ---------------------------------------------------------------------------
# Internal helper (single code path for MLflow / non-MLflow)
# ---------------------------------------------------------------------------

def _evaluate_single_model(
    pipeline: Pipeline,
    m_name: str,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    dataset: str,
    cv_splits: int = 0,
    tune_thresh: bool = False,
    log_mlflow: bool = False,
) -> dict[str, Any]:
    """Fit pipeline, evaluate test + train/test gap + optional CV/threshold, and optionally log."""
    cv_metrics: dict[str, float] = {}
    if cv_splits and cv_splits >= 2:
        cv_metrics = run_cross_validation(pipeline, X_train, y_train, cv_splits=cv_splits)

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = get_positive_scores(pipeline, X_test)

    metrics = compute_metrics(y_test.values, y_pred, y_prob)
    metrics.update(evaluate_overfitting(pipeline, X_train, y_train, X_test, y_test))
    metrics.update(cv_metrics)

    if tune_thresh and y_prob is not None:
        # Tune threshold on out-of-fold training predictions (no test leakage)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        if hasattr(pipeline, "predict_proba"):
            oof_prob = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        else:
            oof_prob = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="decision_function", n_jobs=1)
        best = tune_threshold(y_train.values, oof_prob)
        tuned_pred = (y_prob >= best["threshold"]).astype(int)
        metrics["tuned_threshold"] = best["threshold"]
        metrics["tuned_precision"] = round(float(precision_score(y_test.values, tuned_pred, zero_division=0)), 6)
        metrics["tuned_recall"] = round(float(recall_score(y_test.values, tuned_pred, zero_division=0)), 6)
        metrics["tuned_f1"] = round(float(f1_score(y_test.values, tuned_pred, zero_division=0)), 6)

    metrics["model"] = m_name
    metrics["dataset"] = dataset
    print_metrics(metrics, dataset, m_name)

    if log_mlflow:
        mlflow.log_params(params)
        for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "train_pr_auc", "pr_auc_gap", "cv_pr_auc_mean"):
            val = metrics.get(k)
            if isinstance(val, (int, float)) and not np.isnan(val):
                mlflow.log_metric(k, val)
        mlflow.sklearn.log_model(pipeline, f"{m_name}_{dataset}")

    return metrics


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate fraud detection models."
    )
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_CONFIG.keys()),
        required=True,
        help="Which preprocessed dataset to use.",
    )
    parser.add_argument(
        "--model",
        default="all",
        help=(
            "Model to train: LogisticRegression | DecisionTree | RandomForest | "
            "XGBoost | MLP | all  (default: all)"
        ),
    )
    parser.add_argument(
        "--split-strategy",
        choices=["stratified", "time"],
        default="stratified",
        help="Train/test split strategy: 'stratified' (default) or 'time' (chronological).",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Use leakage-free raw preprocessing (data/Fraud_Data.csv or data/creditcard.csv).",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=0,
        help="Number of StratifiedKFold CV splits on X_train (e.g. 5). Default 0 (disabled).",
    )
    parser.add_argument(
        "--tune-threshold",
        action="store_true",
        help="Tune decision threshold via OOF training predictions and evaluate on test.",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow logging even if mlflow is installed.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train_and_evaluate(
        dataset=args.dataset,
        model_name=args.model,
        use_mlflow=not args.no_mlflow,
        split_strategy=args.split_strategy,
        use_raw=args.raw,
        cv_splits=args.cv,
        tune_thresh=args.tune_threshold,
    )
