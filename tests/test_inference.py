"""
tests/test_inference.py
-----------------------
Unit tests for Phase 3 inference & joblib packaging in scripts/inference.py.
Uses tiny synthetic pipelines — no real CSVs required.
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.inference import (
    build_fraud_feature_row,
    load_artifact,
    predict_credit_transaction,
    predict_fraud_transaction,
)
from scripts.utils import build_ip_lookup_table


def _make_dummy_fraud_artifact(tmp_path) -> tuple[str, dict]:
    feature_cols = [
        "purchase_value", "age", "dayofweek", "month", "day", "hour",
        "time_since_signup", "transaction_frequency", "total_purchase_value",
        "transaction_velocity", "sex_M", "browser_Chrome", "source_SEO",
        "country_United States",
    ]
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(40, len(feature_cols))), columns=feature_cols)
    y = np.array([0] * 30 + [1] * 10)
    pipe = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression())]).fit(X, y)

    artifact = {
        "dataset": "fraud_data",
        "model_name": "LogisticRegression",
        "pipeline": pipe,
        "feature_columns": feature_cols,
        "threshold": 0.5,
        "metrics": {"pr_auc": 0.8},
    }
    path = str(tmp_path / "fraud_data_pipeline.joblib")
    joblib.dump(artifact, path)
    return path, artifact


def test_load_artifact_and_predict_fraud_with_ip_lookup(tmp_path):
    path, _ = _make_dummy_fraud_artifact(tmp_path)
    loaded = load_artifact(path)

    ip_df = pd.DataFrame({
        "lower_bound_ip_address": ["1.0.0.0"],
        "upper_bound_ip_address": ["1.0.0.255"],
        "country": ["Australia"],  # unseen in feature_cols -> should align cleanly with fill_value=0
    })
    ip_lookup = build_ip_lookup_table(ip_df)

    tx = {
        "purchase_value": 120.0,
        "age": 30,
        "source": "SEO",
        "browser": "Firefox",  # unseen browser -> fill_value=0
        "sex": "M",
        "ip_address": "1.0.0.42",
        "signup_time": "2015-01-01 10:00:00",
        "purchase_time": "2015-01-01 10:00:05",
        "transaction_frequency": 4,
    }
    res = predict_fraud_transaction(tx, loaded, ip_lookup=ip_lookup)
    assert 0.0 <= res["fraud_probability"] <= 1.0
    assert isinstance(res["is_fraud"], bool)
    assert res["country"] == "Australia"
    assert res["time_since_signup_sec"] == 5.0
    assert len(res["risk_signals"]) >= 2


def test_predict_credit_transaction(tmp_path):
    cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(30, len(cols))), columns=cols)
    y = np.array([0] * 25 + [1] * 5)
    pipe = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression())]).fit(X, y)

    artifact = {
        "dataset": "creditdata",
        "model_name": "LogisticRegression",
        "pipeline": pipe,
        "feature_columns": cols,
        "threshold": 0.5,
    }
    res = predict_credit_transaction({"Time": 100.0, "Amount": 250.0, "V1": -2.5}, artifact)
    assert 0.0 <= res["fraud_probability"] <= 1.0
    assert isinstance(res["is_fraud"], bool)
