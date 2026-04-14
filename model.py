"""
model.py — Machine learning classifiers for per-pair HIV-1 Nef detection.

Trains LogisticRegression, RandomForest, and GradientBoosting classifiers
on each pair's dataset. Evaluates on the test split and saves models and
evaluation reports.

DISCLAIMER: Classifiers trained on synthetic simulation data only.
Results do not represent clinical performance.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import SimulationConfig
from dataset import (
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    get_features_labels,
    get_active_feature_columns,
)


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------

def _make_logistic_regression(seed: int) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=2000, C=1.0, class_weight="balanced",
            random_state=seed, solver="lbfgs",
        )),
    ])


def _make_random_forest(seed: int) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight="balanced",
            random_state=seed, n_jobs=-1,
        )),
    ])


def _make_gradient_boosting(seed: int) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=seed,
        )),
    ])


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate_model(
    model: Pipeline,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
) -> dict[str, Any]:
    """Evaluate a fitted model on the test set.

    Returns
    -------
    dict with accuracy, precision, recall, f1, roc_auc, confusion_matrix,
    classification_report, and ROC curve arrays.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    return {
        "model": model_name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, target_names=["Negative", "Positive"]
        ),
        "roc_fpr": fpr.tolist(),
        "roc_tpr": tpr.tolist(),
        "roc_thresholds": thresholds.tolist(),
    }


def print_evaluation(metrics: dict[str, Any]) -> None:
    """Pretty-print evaluation metrics."""
    print(f"    {metrics['model']:25s}  AUC={metrics['roc_auc']:.4f}  "
          f"F1={metrics['f1_score']:.4f}  Acc={metrics['accuracy']:.4f}")


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------

def get_feature_importance(
    model: Pipeline,
    feature_names: list[str],
) -> pd.DataFrame | None:
    """Extract feature importances from a fitted Pipeline.

    Returns Gini importances for tree models, absolute coefficients for LR.
    Returns None if the estimator has neither attribute.
    """
    clf = model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        return None

    # Use available feature names only
    n = min(len(feature_names), len(importances))
    return (
        pd.DataFrame({
            "feature": feature_names[:n],
            "importance": importances[:n],
        })
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Per-pair training
# ---------------------------------------------------------------------------

def train_pair(
    pair_id: str,
    datasets: dict,
    cfg: SimulationConfig,
    features: list[str] | None = None,
) -> dict[str, Any]:
    """Train and evaluate all three classifiers for one pair.

    Parameters
    ----------
    pair_id:
        Pair identifier string.
    datasets:
        Dict with keys "train", "val", "test" -> DataFrames.
    cfg:
        Master SimulationConfig.
    features:
        Feature column list; defaults to FEATURE_COLUMNS.

    Returns
    -------
    dict with keys: results, models, best_model_name, best_model,
    feature_importances.
    """
    if features is None:
        # Use active feature list (includes structure features when enabled)
        features = get_active_feature_columns(cfg)

    seed = cfg.dataset.random_seed

    train_val = pd.concat([datasets["train"], datasets["val"]], ignore_index=True)
    X_train, y_train = get_features_labels(train_val, features, cfg=cfg)
    X_test, y_test = get_features_labels(datasets["test"], features, cfg=cfg)

    # Determine actual feature names from available columns
    available_features = [c for c in features if c in train_val.columns]

    model_factories = {
        "LogisticRegression": _make_logistic_regression(seed),
        "RandomForest": _make_random_forest(seed),
        "GradientBoosting": _make_gradient_boosting(seed),
    }

    results: list[dict] = []
    models: dict[str, Pipeline] = {}
    feature_importances: dict[str, pd.DataFrame | None] = {}

    for name, model in model_factories.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test, name)
        print_evaluation(metrics)
        results.append(metrics)
        models[name] = model
        feature_importances[name] = get_feature_importance(model, available_features)

    best = max(results, key=lambda m: m["roc_auc"])
    best_name = best["model"]

    return {
        "pair_id": pair_id,
        "results": results,
        "models": models,
        "best_model_name": best_name,
        "best_model": models[best_name],
        "feature_importances": feature_importances,
    }


def train_all_pairs(
    all_datasets: dict[str, dict],
    cfg: SimulationConfig,
) -> dict[str, dict]:
    """Train classifiers for every pair.

    Parameters
    ----------
    all_datasets:
        Output of dataset.build_all_datasets().
    cfg:
        Master SimulationConfig.

    Returns
    -------
    dict[pair_id -> training_output_dict]
    """
    model_dir = cfg.output_path / "models"
    report_dir = cfg.output_path / "reports"
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    all_training: dict[str, dict] = {}

    for pair_id, datasets in all_datasets.items():
        print(f"\n  [ML] Pair: {pair_id}")
        training = train_pair(pair_id, datasets, cfg)
        all_training[pair_id] = training

        # Save models
        pair_model_dir = model_dir / pair_id
        pair_model_dir.mkdir(parents=True, exist_ok=True)
        for name, model in training["models"].items():
            p = pair_model_dir / f"{name}.joblib"
            joblib.dump(model, p)

        # Save evaluation report
        pair_report_dir = report_dir / pair_id
        pair_report_dir.mkdir(parents=True, exist_ok=True)

        report_results = []
        for m in training["results"]:
            entry = {k: v for k, v in m.items()
                     if k not in ("roc_fpr", "roc_tpr", "roc_thresholds")}
            report_results.append(entry)

        report = {
            "pair_id": pair_id,
            "best_model": training["best_model_name"],
            "results": report_results,
        }
        report_path = pair_report_dir / "evaluation.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

    return all_training
