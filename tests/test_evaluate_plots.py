"""
tests/test_evaluate_plots.py
----------------------------
Unit tests for Phase 2 plotting helpers in scripts/evaluate_plots.py.
Uses tiny synthetic data — no real CSVs required.
"""

import os
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.evaluate_plots import (
    plot_confusion_matrices,
    plot_feature_importance,
    plot_pr_and_roc_curves,
    plot_threshold_tuning,
    plot_train_vs_test_pr_auc,
)


def test_plot_pr_and_roc_curves_writes_png(tmp_path):
    y_test = np.array([0, 0, 0, 1, 1, 0, 1, 0])
    probs = {
        "ModelA": np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.2, 0.7, 0.1]),
        "ModelB": np.array([0.2, 0.3, 0.4, 0.6, 0.7, 0.3, 0.5, 0.2]),
    }
    out = str(tmp_path / "pr_roc.png")
    plot_pr_and_roc_curves(y_test, probs, "test_ds", save_path=out)
    assert os.path.exists(out) and os.path.getsize(out) > 1000


def test_plot_confusion_matrices_writes_png(tmp_path):
    y_test = np.array([0, 0, 1, 1])
    preds = {
        "ModelA": np.array([0, 0, 1, 1]),
        "ModelB": np.array([0, 1, 0, 1]),
    }
    out = str(tmp_path / "cm.png")
    plot_confusion_matrices(y_test, preds, "test_ds", save_path=out)
    assert os.path.exists(out) and os.path.getsize(out) > 1000


def test_plot_train_vs_test_pr_auc_writes_png(tmp_path):
    results = {
        "LR": {"train_pr_auc": 0.70, "pr_auc": 0.68},
        "XGB": {"train_pr_auc": 0.85, "pr_auc": 0.80},
    }
    out = str(tmp_path / "bar.png")
    plot_train_vs_test_pr_auc(results, "test_ds", save_path=out)
    assert os.path.exists(out) and os.path.getsize(out) > 1000


def test_plot_threshold_tuning_writes_png(tmp_path):
    y_test = np.array([0, 0, 0, 1, 1, 0, 1, 0])
    y_prob = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.2, 0.7, 0.1])
    out = str(tmp_path / "thresh.png")
    plot_threshold_tuning(y_test, y_prob, "XGBoost", "test_ds", chosen_threshold=0.55, save_path=out)
    assert os.path.exists(out) and os.path.getsize(out) > 1000


def test_plot_feature_importance_writes_png(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 4))
    y = (X[:, 0] > 0).astype(int)
    rf = RandomForestClassifier(n_estimators=5, random_state=42).fit(X, y)
    out = str(tmp_path / "fi.png")
    plot_feature_importance(rf, ["f0", "f1", "f2", "f3"], "RandomForest", "test_ds", save_path=out)
    assert os.path.exists(out) and os.path.getsize(out) > 1000
