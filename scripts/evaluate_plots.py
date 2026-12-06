"""
scripts/evaluate_plots.py
-------------------------
Phase 2: Visual model evaluation and diagnostics for fraud detection.

Generates 5 portfolio-grade plots per dataset:
  1. pr_roc_curves.png       — Overlaid Precision-Recall & ROC curves (all models)
  2. confusion_matrices.png  — Side-by-side confusion matrix heatmaps
  3. train_vs_test_pr_auc.png — Train vs. Test PR-AUC bar chart (overfitting check)
  4. threshold_tuning.png    — Precision / Recall / F1 vs. threshold for best model
  5. feature_importance.png  — Top-N feature importances for XGBoost

Usage:
    python scripts/evaluate_plots.py --dataset fraud_data --raw
    python scripts/evaluate_plots.py --dataset creditdata --raw
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Safe headless backend for CLI / CI; notebooks can still display PNGs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

# Ensure repo root is on sys.path when executed as `python scripts/evaluate_plots.py`
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.model import (
    DATASET_CONFIG,
    MODEL_REGISTRY,
    build_pipeline,
    compute_metrics,
    evaluate_overfitting,
    get_positive_scores,
    tune_threshold,
)
from scripts.preprocessing import prepare_raw_train_test


def _finalize_fig(fig: plt.Figure, save_path: str | None) -> None:
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pr_and_roc_curves(
    y_test: np.ndarray | pd.Series,
    model_probs: dict[str, np.ndarray],
    dataset_name: str,
    save_path: str | None = None,
) -> None:
    """Plot overlaid Precision-Recall and ROC curves for all evaluated models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Baseline positive rate for PR curve
    pos_rate = float(np.mean(y_test))
    axes[0].axhline(pos_rate, linestyle="--", color="grey", label=f"No-skill ({pos_rate:.4f})")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random (0.500)")

    for name, prob in model_probs.items():
        prec, rec, _ = precision_recall_curve(y_test, prob)
        pr_auc = average_precision_score(y_test, prob)
        axes[0].plot(rec, prec, linewidth=2, label=f"{name} (PR-AUC={pr_auc:.4f})")

        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_auc = roc_auc_score(y_test, prob)
        axes[1].plot(fpr, tpr, linewidth=2, label=f"{name} (ROC-AUC={roc_auc:.4f})")

    axes[0].set_title(f"{dataset_name} — Precision-Recall Curves")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend(loc="best", fontsize=9)
    axes[0].grid(alpha=0.3)

    axes[1].set_title(f"{dataset_name} — ROC Curves")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].legend(loc="best", fontsize=9)
    axes[1].grid(alpha=0.3)

    _finalize_fig(fig, save_path)


def plot_confusion_matrices(
    y_test: np.ndarray | pd.Series,
    model_preds: dict[str, np.ndarray],
    dataset_name: str,
    save_path: str | None = None,
) -> None:
    """Plot side-by-side confusion matrix heatmaps for each model."""
    n_models = len(model_preds)
    fig, axes = plt.subplots(1, n_models, figsize=(4.0 * n_models, 3.8))
    if n_models == 1:
        axes = [axes]

    for ax, (name, pred) in zip(axes, model_preds.items()):
        cm = confusion_matrix(y_test, pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Legit (0)", "Fraud (1)"],
            yticklabels=["Legit (0)", "Fraud (1)"],
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle(f"{dataset_name} — Confusion Matrices (Test Set)", y=1.03, fontsize=13)
    _finalize_fig(fig, save_path)


def plot_train_vs_test_pr_auc(
    results: dict[str, dict[str, Any]],
    dataset_name: str,
    save_path: str | None = None,
) -> None:
    """Bar chart comparing Train PR-AUC vs. Test PR-AUC to visualize overfitting."""
    names = list(results.keys())
    train_scores = [results[m].get("train_pr_auc", np.nan) for m in names]
    test_scores = [results[m].get("pr_auc", np.nan) for m in names]

    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - width / 2, train_scores, width, label="Train PR-AUC", color="#4c72b0")
    b2 = ax.bar(x + width / 2, test_scores, width, label="Test PR-AUC", color="#55a868")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )

    ax.set_title(f"{dataset_name} — Train vs. Test PR-AUC (Overfitting Check)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0, 1.08)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    _finalize_fig(fig, save_path)


def plot_threshold_tuning(
    y_test: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    model_name: str,
    dataset_name: str,
    chosen_threshold: float | None = None,
    save_path: str | None = None,
) -> None:
    """Plot Precision, Recall, and F1 across decision thresholds."""
    prec, rec, thresh = precision_recall_curve(y_test, y_prob)
    if len(thresh) == 0:
        return

    p = prec[:-1]
    r = rec[:-1]
    denom = p + r
    f1s = np.where(denom > 0, 2 * p * r / denom, 0.0)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresh, p, label="Precision", linewidth=2)
    ax.plot(thresh, r, label="Recall", linewidth=2)
    ax.plot(thresh, f1s, label="F1 Score", linewidth=2, linestyle="--")

    if chosen_threshold is not None:
        ax.axvline(
            chosen_threshold,
            color="red",
            linestyle=":",
            linewidth=2,
            label=f"OOF Tuned Threshold = {chosen_threshold:.2f}",
        )

    ax.set_title(f"{dataset_name} ({model_name}) — Threshold Trade-off")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)

    _finalize_fig(fig, save_path)


def plot_feature_importance(
    pipeline: Any,
    feature_names: list[str],
    model_name: str,
    dataset_name: str,
    top_n: int = 15,
    save_path: str | None = None,
) -> None:
    """Plot top-N feature importances from a fitted Pipeline's estimator."""
    estimator = pipeline.named_steps["model"] if hasattr(pipeline, "named_steps") else pipeline
    if not hasattr(estimator, "feature_importances_"):
        return

    importances = estimator.feature_importances_
    idx = np.argsort(importances)[-top_n:]
    top_features = [feature_names[i] for i in idx]
    top_vals = importances[idx]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_features, top_vals, color="#4c72b0")
    ax.set_title(f"{dataset_name} ({model_name}) — Top {len(top_features)} Feature Importances")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.3)

    _finalize_fig(fig, save_path)


def generate_all_plots(
    dataset: str,
    use_raw: bool = True,
    split_strategy: str = "stratified",
    output_dir: str = "reports/figures",
) -> dict[str, dict[str, Any]]:
    """
    Train all 5 models on *dataset*, print summary, and save all 5 diagnostic plots
    into ``<output_dir>/<dataset>/``.
    """
    if dataset not in DATASET_CONFIG:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from: {list(DATASET_CONFIG.keys())}")

    cfg = DATASET_CONFIG[dataset]
    registry = MODEL_REGISTRY[dataset]

    if use_raw:
        X_train, X_test, y_train, y_test = prepare_raw_train_test(
            dataset=dataset, split_strategy=split_strategy, test_size=cfg["test_size"]
        )
    else:
        data = pd.read_csv(cfg["path"])
        target_col = cfg["target_col"]
        drop_cols = [c for c in cfg["drop_cols"] if c in data.columns]
        split_col = cfg.get("split_col")
        non_num = [c for c in [split_col] if c and c in data.columns and not pd.api.types.is_numeric_dtype(data[c])]
        X = data.drop(columns=[target_col] + drop_cols + non_num)
        y = data[target_col]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=cfg["test_size"], random_state=42, stratify=y
        )

    out_dir = os.path.join(output_dir, dataset)
    os.makedirs(out_dir, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    model_probs: dict[str, np.ndarray] = {}
    model_preds: dict[str, np.ndarray] = {}
    fitted_pipelines: dict[str, Any] = {}

    for m_name, m_cfg in registry.items():
        pipe = build_pipeline(m_cfg["cls"], m_cfg["params"].copy(), m_cfg["needs_scaling"])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = get_positive_scores(pipe, X_test)

        m = compute_metrics(y_test.values, y_pred, y_prob)
        m.update(evaluate_overfitting(pipe, X_train, y_train, X_test, y_test))
        results[m_name] = m
        model_preds[m_name] = y_pred
        if y_prob is not None:
            model_probs[m_name] = y_prob
        fitted_pipelines[m_name] = pipe

    # Identify best model by Test PR-AUC
    best_model = max(results, key=lambda k: results[k].get("pr_auc", -1.0))

    # OOF threshold tuning for the best model
    best_pipe = fitted_pipelines[best_model]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof_prob = cross_val_predict(best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    tuned = tune_threshold(y_train.values, oof_prob)

    # Save all 5 plots
    plot_pr_and_roc_curves(y_test.values, model_probs, dataset, os.path.join(out_dir, "pr_roc_curves.png"))
    plot_confusion_matrices(y_test.values, model_preds, dataset, os.path.join(out_dir, "confusion_matrices.png"))
    plot_train_vs_test_pr_auc(results, dataset, os.path.join(out_dir, "train_vs_test_pr_auc.png"))
    plot_threshold_tuning(
        y_test.values,
        model_probs[best_model],
        best_model,
        dataset,
        chosen_threshold=tuned["threshold"],
        save_path=os.path.join(out_dir, "threshold_tuning.png"),
    )

    fi_model = "XGBoost" if "XGBoost" in fitted_pipelines else best_model
    plot_feature_importance(
        fitted_pipelines[fi_model],
        list(X_train.columns),
        fi_model,
        dataset,
        save_path=os.path.join(out_dir, "feature_importance.png"),
    )

    # Save metrics summary CSV
    summary_rows = []
    for m_name, m in results.items():
        summary_rows.append({
            "model": m_name,
            "test_pr_auc": m.get("pr_auc"),
            "train_pr_auc": m.get("train_pr_auc"),
            "pr_auc_gap": m.get("pr_auc_gap"),
            "overfit_status": m.get("overfit_status"),
            "test_roc_auc": m.get("roc_auc"),
            "precision": m.get("precision"),
            "recall": m.get("recall"),
            "f1": m.get("f1"),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)

    print(f"\nSaved all plots & metrics_summary.csv to: {out_dir}")
    print(f"Best model by Test PR-AUC: {best_model} (PR-AUC={results[best_model]['pr_auc']:.4f}, OOF tuned threshold={tuned['threshold']:.2f})")
    print(summary_df.to_string(index=False))

    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Phase 2 evaluation plots.")
    parser.add_argument("--dataset", choices=list(DATASET_CONFIG.keys()), required=True)
    parser.add_argument("--raw", action="store_true", help="Use leakage-free raw preprocessing.")
    parser.add_argument("--split-strategy", choices=["stratified", "time"], default="stratified")
    parser.add_argument("--output-dir", default="reports/figures")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    generate_all_plots(
        dataset=args.dataset,
        use_raw=args.raw,
        split_strategy=args.split_strategy,
        output_dir=args.output_dir,
    )
