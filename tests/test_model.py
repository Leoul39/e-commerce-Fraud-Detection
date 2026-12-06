"""
tests/test_model.py
-------------------
Real unit tests for scripts/model.py.

Uses tiny synthetic datasets — no real CSVs required.
MLflow is disabled for all tests (--no-mlflow equivalent).

Run with:
    pytest tests/ -v
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

# Allow running from repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.model import (
    DATASET_CONFIG,
    MODEL_REGISTRY,
    build_pipeline,
    compute_metrics,
    evaluate_overfitting,
    run_cross_validation,
    train_and_evaluate,
    tune_threshold,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_synthetic_csv(
    n: int = 200,
    fraud_frac: float = 0.05,
    target_col: str = "class",
    extra_cols: dict | None = None,
    tmp_dir: str = "",
    filename: str = "test_data.csv",
) -> str:
    """Write a tiny synthetic CSV and return its path."""
    rng = np.random.default_rng(seed=0)
    n_fraud = max(2, int(n * fraud_frac))
    n_legit = n - n_fraud

    y = np.array([1] * n_fraud + [0] * n_legit)
    # 5 numeric features
    X = rng.standard_normal((n, 5))

    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    df[target_col] = y
    if extra_cols:
        for col, val in extra_cols.items():
            df[col] = val

    path = os.path.join(tmp_dir, filename)
    df.to_csv(path, index_label="Unnamed: 0")
    return path


# ---------------------------------------------------------------------------
# compute_metrics()
# ---------------------------------------------------------------------------

class TestComputeMetrics:
    def test_perfect_predictions(self):
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = y_true.copy()
        y_prob = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
        m = compute_metrics(y_true, y_pred, y_prob)
        assert m["accuracy"] == pytest.approx(1.0)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)
        assert m["f1"] == pytest.approx(1.0)
        assert m["roc_auc"] == pytest.approx(1.0)
        assert m["pr_auc"] == pytest.approx(1.0)

    def test_all_negative_predictions_on_imbalanced_data(self):
        """
        On a dataset where 95% are negative, a model that predicts all-0 gets
        95% accuracy — but precision, recall, and f1 for the positive class
        should be 0, not 0.95.  This shows why accuracy is a misleading metric
        for fraud detection.
        """
        n = 200
        n_fraud = 10  # 5%
        y_true = np.array([1] * n_fraud + [0] * (n - n_fraud))
        y_pred = np.zeros(n, dtype=int)   # always predict 0
        m = compute_metrics(y_true, y_pred)
        assert m["accuracy"] == pytest.approx((n - n_fraud) / n)  # 0.95
        assert m["precision"] == pytest.approx(0.0)
        assert m["recall"] == pytest.approx(0.0)
        assert m["f1"] == pytest.approx(0.0)

    def test_no_positive_predictions_does_not_crash(self):
        """precision_score with zero_division=0 must not crash on all-zero predictions."""
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 0, 0, 0])
        m = compute_metrics(y_true, y_pred)
        assert m["precision"] == 0.0
        assert m["recall"] == 0.0

    def test_missing_prob_gives_nan_auc(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        m = compute_metrics(y_true, y_pred, y_prob=None)
        assert np.isnan(m["roc_auc"])
        assert np.isnan(m["pr_auc"])

    def test_confusion_matrix_shape(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1])
        m = compute_metrics(y_true, y_pred)
        cm = m["confusion_matrix"]
        assert len(cm) == 2 and len(cm[0]) == 2

    def test_required_keys_present(self):
        y_true = np.array([0, 1])
        y_pred = np.array([0, 1])
        m = compute_metrics(y_true, y_pred)
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "confusion_matrix"):
            assert key in m, f"Missing key: {key}"


# ---------------------------------------------------------------------------
# train_and_evaluate() — integration test on tiny synthetic data
# ---------------------------------------------------------------------------

class TestTrainAndEvaluate:
    @pytest.fixture(autouse=True)
    def patch_dataset_paths(self, tmp_path):
        """
        Redirect DATASET_CONFIG paths to tiny synthetic CSVs in a temp dir.
        Restores the original paths after the test.
        """
        originals = {k: v["path"] for k, v in DATASET_CONFIG.items()}

        # fraud_data: target col 'class'
        fraud_path = _make_synthetic_csv(
            n=200, fraud_frac=0.1, target_col="class",
            tmp_dir=str(tmp_path), filename="fraud_transformed.csv",
        )
        # creditdata: target col 'Class'
        credit_path = _make_synthetic_csv(
            n=200, fraud_frac=0.05, target_col="Class",
            tmp_dir=str(tmp_path), filename="credit_transformed.csv",
        )

        DATASET_CONFIG["fraud_data"]["path"] = fraud_path
        DATASET_CONFIG["creditdata"]["path"] = credit_path

        yield

        # Restore
        for k, v in originals.items():
            DATASET_CONFIG[k]["path"] = v

    def _run(self, dataset: str, model_name: str) -> dict:
        return train_and_evaluate(dataset=dataset, model_name=model_name, use_mlflow=False)

    # -- fraud_data --

    def test_fraud_logistic_regression_returns_metrics(self):
        results = self._run("fraud_data", "LogisticRegression")
        m = results["LogisticRegression"]
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
            assert key in m

    def test_fraud_decision_tree_returns_metrics(self):
        results = self._run("fraud_data", "DecisionTree")
        assert "DecisionTree" in results

    def test_fraud_random_forest_returns_metrics(self):
        results = self._run("fraud_data", "RandomForest")
        assert "RandomForest" in results

    def test_fraud_xgboost_returns_metrics(self):
        results = self._run("fraud_data", "XGBoost")
        assert "XGBoost" in results

    def test_fraud_all_runs_all_models(self):
        results = self._run("fraud_data", "all")
        for model_name in MODEL_REGISTRY["fraud_data"]:
            assert model_name in results, f"Missing results for {model_name}"

    # -- creditdata --

    def test_credit_logistic_regression_returns_metrics(self):
        results = self._run("creditdata", "LogisticRegression")
        assert "LogisticRegression" in results

    def test_credit_xgboost_returns_metrics(self):
        results = self._run("creditdata", "XGBoost")
        assert "XGBoost" in results

    # -- error handling --

    def test_invalid_dataset_raises(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            train_and_evaluate("bad_dataset", "LogisticRegression", use_mlflow=False)

    def test_invalid_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            train_and_evaluate("fraud_data", "GradientBoosting", use_mlflow=False)

    def test_missing_csv_raises_file_not_found(self, tmp_path):
        DATASET_CONFIG["fraud_data"]["path"] = str(tmp_path / "nonexistent.csv")
        with pytest.raises(FileNotFoundError):
            train_and_evaluate("fraud_data", "RandomForest", use_mlflow=False)

    # -- metric sanity --

    def test_accuracy_is_between_0_and_1(self):
        results = self._run("fraud_data", "RandomForest")
        acc = results["RandomForest"]["accuracy"]
        assert 0.0 <= acc <= 1.0

    def test_all_negative_model_still_does_not_crash(self):
        """Even if a model predicts all-0 on a tiny set, we should not crash."""
        results = self._run("fraud_data", "LogisticRegression")
        m = results["LogisticRegression"]
        # precision/recall/f1 may be 0.0 on tiny data — just check they exist
        assert "precision" in m
        assert "recall" in m

    def test_time_split_strategy_runs(self):
        results = train_and_evaluate(
            dataset="fraud_data",
            model_name="RandomForest",
            use_mlflow=False,
            split_strategy="time",
        )
        assert "RandomForest" in results
        assert 0.0 <= results["RandomForest"]["accuracy"] <= 1.0

    def test_invalid_split_strategy_raises(self):
        with pytest.raises(ValueError, match="Unknown split_strategy"):
            train_and_evaluate(
                dataset="fraud_data",
                model_name="RandomForest",
                use_mlflow=False,
                split_strategy="random",
            )

    def test_overfitting_and_cv_and_threshold_fields_returned(self):
        results = train_and_evaluate(
            dataset="fraud_data",
            model_name="RandomForest",
            use_mlflow=False,
            cv_splits=3,
            tune_thresh=True,
        )
        m = results["RandomForest"]
        for key in (
            "train_pr_auc", "train_roc_auc", "pr_auc_gap", "roc_auc_gap",
            "overfit_status", "cv_pr_auc_mean", "cv_pr_auc_std",
            "tuned_threshold", "tuned_precision", "tuned_recall", "tuned_f1",
        ):
            assert key in m, f"Missing Phase 1 metric: {key}"
        assert m["overfit_status"] in ("OK", "Mild", "Overfitting")

    def test_tune_threshold_returns_valid_cutoff(self):
        y_true = np.array([0, 0, 0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
        res = tune_threshold(y_true, y_prob)
        assert 0.0 <= res["threshold"] <= 1.0
        assert res["f1"] == pytest.approx(1.0)
