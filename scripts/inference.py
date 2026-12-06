"""
scripts/inference.py
--------------------
Phase 3: Export trained leakage-free pipelines with joblib and run
single-transaction fraud inference (used by CLI tests and the Streamlit app).

Usage:
    # Export winning pipelines to models/
    python scripts/inference.py --train --dataset fraud_data --model XGBoost
    python scripts/inference.py --train --dataset creditdata --model XGBoost

    # Quick smoke-test prediction on a sample e-commerce transaction
    python scripts/inference.py --predict-sample
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.model import (
    DATASET_CONFIG,
    MODEL_REGISTRY,
    build_pipeline,
    compute_metrics,
    get_positive_scores,
    tune_threshold,
)
from scripts.preprocessing import prepare_raw_train_test
from scripts.utils import country as lookup_country


DEFAULT_WINNERS = {
    "fraud_data": "XGBoost",
    "creditdata": "XGBoost",
}


def train_and_save_artifact(
    dataset: str,
    model_name: str | None = None,
    output_dir: str = "models",
) -> str:
    """
    Train a leakage-free pipeline on *dataset*, tune the decision threshold via
    OOF training predictions, evaluate on test, and save a joblib bundle.

    Returns the path to the saved ``.joblib`` file.
    """
    if dataset not in DATASET_CONFIG:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from: {list(DATASET_CONFIG.keys())}")

    m_name = model_name or DEFAULT_WINNERS[dataset]
    registry = MODEL_REGISTRY[dataset]
    if m_name not in registry:
        raise ValueError(f"Unknown model '{m_name}' for '{dataset}'. Choose from: {list(registry.keys())}")

    cfg = DATASET_CONFIG[dataset]
    X_train, X_test, y_train, y_test = prepare_raw_train_test(
        dataset=dataset,
        split_strategy="stratified",
        test_size=cfg["test_size"],
    )

    m_cfg = registry[m_name]
    pipeline = build_pipeline(m_cfg["cls"], m_cfg["params"].copy(), m_cfg["needs_scaling"])

    # Tune threshold on OOF training predictions (zero test leakage)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof_prob = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    tuned = tune_threshold(y_train.values, oof_prob)
    threshold = tuned["threshold"]

    # Fit on full X_train and evaluate on X_test
    pipeline.fit(X_train, y_train)
    y_pred_default = pipeline.predict(X_test)
    y_prob = get_positive_scores(pipeline, X_test)
    metrics = compute_metrics(y_test.values, y_pred_default, y_prob)

    tuned_pred = (y_prob >= threshold).astype(int)
    metrics["tuned_threshold"] = threshold
    metrics["tuned_precision"] = round(float(precision_score(y_test.values, tuned_pred, zero_division=0)), 6)
    metrics["tuned_recall"] = round(float(recall_score(y_test.values, tuned_pred, zero_division=0)), 6)
    metrics["tuned_f1"] = round(float(f1_score(y_test.values, tuned_pred, zero_division=0)), 6)

    os.makedirs(output_dir, exist_ok=True)
    artifact_path = os.path.join(output_dir, f"{dataset}_pipeline.joblib")
    artifact = {
        "dataset": dataset,
        "model_name": m_name,
        "pipeline": pipeline,
        "feature_columns": list(X_train.columns),
        "threshold": threshold,
        "metrics": metrics,
    }
    joblib.dump(artifact, artifact_path, compress=3)
    size_mb = os.path.getsize(artifact_path) / 1_048_576
    print(
        f"Saved {artifact_path} ({size_mb:.2f} MB) | {m_name} | "
        f"Test PR-AUC={metrics['pr_auc']:.4f}, ROC-AUC={metrics['roc_auc']:.4f}, "
        f"Tuned Thresh={threshold:.2f} (P={metrics['tuned_precision']:.4f}, "
        f"R={metrics['tuned_recall']:.4f}, F1={metrics['tuned_f1']:.4f})"
    )
    return artifact_path


def load_artifact(artifact_path: str) -> dict[str, Any]:
    """Load a saved joblib pipeline bundle."""
    if not os.path.exists(artifact_path):
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
    return joblib.load(artifact_path)


def build_fraud_feature_row(
    tx: dict[str, Any],
    feature_columns: list[str],
    ip_lookup: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, str, float, list[str]]:
    """
    Convert a single raw e-commerce transaction dict into a 1-row DataFrame
    aligned to *feature_columns*.

    Returns (aligned_df, resolved_country, time_since_signup_sec, risk_signals).
    """
    purchase_dt = pd.to_datetime(tx["purchase_time"])
    signup_dt = pd.to_datetime(tx["signup_time"])
    time_since_signup = float((purchase_dt - signup_dt).total_seconds())

    resolved_country = tx.get("country")
    if not resolved_country and ip_lookup is not None and tx.get("ip_address") is not None:
        resolved_country = lookup_country(tx["ip_address"], ip_lookup)
    resolved_country = resolved_country or "Other"

    pv = float(tx["purchase_value"])
    freq = float(tx.get("transaction_frequency", 1.0))
    total_pv = float(tx.get("total_purchase_value", pv * freq))
    vel = float(tx.get("transaction_velocity", total_pv / max(freq, 1.0)))

    row = pd.DataFrame([{
        "purchase_value": pv,
        "age": float(tx["age"]),
        "dayofweek": purchase_dt.dayofweek,
        "month": purchase_dt.month,
        "day": purchase_dt.day,
        "hour": purchase_dt.hour,
        "time_since_signup": time_since_signup,
        "transaction_frequency": freq,
        "total_purchase_value": total_pv,
        "transaction_velocity": vel,
        "sex": str(tx.get("sex", "M")),
        "browser": str(tx.get("browser", "Chrome")),
        "source": str(tx.get("source", "SEO")),
        "country": str(resolved_country),
    }])

    encoded = pd.get_dummies(row, columns=["sex", "browser", "source", "country"])
    aligned = encoded.reindex(columns=feature_columns, fill_value=0)

    risk_signals: list[str] = []
    if time_since_signup <= 60:
        risk_signals.append(f"Instant purchase ({time_since_signup:.0f}s after signup)")
    if freq >= 3:
        risk_signals.append(f"High device velocity ({int(freq)} transactions)")
    if resolved_country == "Other":
        risk_signals.append("Unmapped / proxy IP country ('Other')")
    if pv >= 80:
        risk_signals.append(f"Elevated purchase value (${pv:.2f})")

    return aligned, resolved_country, time_since_signup, risk_signals


def predict_fraud_transaction(
    tx: dict[str, Any],
    artifact: dict[str, Any],
    ip_lookup: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Score a single e-commerce transaction using a saved fraud_data artifact."""
    X_row, resolved_country, tss, signals = build_fraud_feature_row(
        tx, artifact["feature_columns"], ip_lookup=ip_lookup
    )
    prob = float(get_positive_scores(artifact["pipeline"], X_row)[0])
    threshold = float(artifact["threshold"])
    return {
        "fraud_probability": round(prob, 4),
        "is_fraud": prob >= threshold,
        "threshold": threshold,
        "country": resolved_country,
        "time_since_signup_sec": tss,
        "risk_signals": signals,
    }


def predict_credit_transaction(
    tx: dict[str, Any],
    artifact: dict[str, Any],
) -> dict[str, Any]:
    """Score a single credit-card transaction (Time, V1..V28, Amount)."""
    row = pd.DataFrame([tx]).reindex(columns=artifact["feature_columns"], fill_value=0.0)
    prob = float(get_positive_scores(artifact["pipeline"], row)[0])
    threshold = float(artifact["threshold"])
    return {
        "fraud_probability": round(prob, 4),
        "is_fraud": prob >= threshold,
        "threshold": threshold,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export pipelines & run fraud inference.")
    parser.add_argument("--train", action="store_true", help="Train and save joblib artifact.")
    parser.add_argument("--dataset", choices=list(DATASET_CONFIG.keys()), default="fraud_data")
    parser.add_argument("--model", default=None, help="Model name (defaults to best per dataset).")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--predict-sample", action="store_true", help="Run sample prediction.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.train:
        train_and_save_artifact(
            dataset=args.dataset,
            model_name=args.model,
            output_dir=args.output_dir,
        )
    if args.predict_sample:
        art = load_artifact(os.path.join(args.output_dir, "fraud_data_pipeline.joblib"))
        sample = {
            "purchase_value": 45.0,
            "age": 29,
            "source": "SEO",
            "browser": "Chrome",
            "sex": "M",
            "country": "United States",
            "signup_time": "2015-01-01 12:00:00",
            "purchase_time": "2015-01-01 12:00:01",
            "transaction_frequency": 4,
        }
        print("Sample fraud_data prediction:", predict_fraud_transaction(sample, art))
