"""
spectral_ml.py - Reuse the existing classifier family on spectral features
without touching the original model.py workflow.
"""
from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import SimulationConfig
from model import evaluate_model, get_feature_importance, print_evaluation
from spectral_dataset import LABEL_COLUMN


def _get_features_labels(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract X/y arrays from a spectral dataset."""
    available = [column for column in feature_columns if column in df.columns]
    X = df[available].to_numpy(dtype=float)
    y = df[LABEL_COLUMN].to_numpy(dtype=int)
    return X, y


def _make_logistic_regression(seed: int) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=2000,
            C=1.0,
            class_weight="balanced",
            random_state=seed,
            solver="lbfgs",
        )),
    ])


def _make_random_forest(seed: int) -> Pipeline:
    """Use a single worker to avoid Windows thread-pool permission issues."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )),
    ])


def _make_gradient_boosting(seed: int) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            random_state=seed,
        )),
    ])


def train_pair_spectral(
    pair_id: str,
    datasets: dict[str, pd.DataFrame],
    cfg: SimulationConfig,
    feature_columns: list[str],
) -> dict[str, Any]:
    """Train the spectral classifiers for one pair."""
    seed = cfg.dataset.random_seed
    train_val = pd.concat([datasets["train"], datasets["val"]], ignore_index=True)
    X_train, y_train = _get_features_labels(train_val, feature_columns)
    X_test, y_test = _get_features_labels(datasets["test"], feature_columns)
    available_features = [column for column in feature_columns if column in train_val.columns]

    factories = {
        "LogisticRegression": _make_logistic_regression(seed),
        "RandomForest": _make_random_forest(seed),
        "GradientBoosting": _make_gradient_boosting(seed),
    }

    results: list[dict[str, Any]] = []
    models: dict[str, Pipeline] = {}
    feature_importances: dict[str, pd.DataFrame | None] = {}

    for name, fitted in factories.items():
        fitted.fit(X_train, y_train)
        metrics = evaluate_model(fitted, X_test, y_test, name)
        print_evaluation(metrics)
        results.append(metrics)
        models[name] = fitted
        feature_importances[name] = get_feature_importance(fitted, available_features)

    best = max(results, key=lambda metric: metric["roc_auc"])
    best_name = best["model"]
    return {
        "pair_id": pair_id,
        "results": results,
        "models": models,
        "best_model_name": best_name,
        "best_model": models[best_name],
        "feature_importances": feature_importances,
    }


def train_all_pairs_spectral(
    all_datasets: dict[str, dict],
    cfg: SimulationConfig,
    feature_columns: list[str],
) -> dict[str, dict[str, Any]]:
    """Train and persist spectral models for every pair."""
    model_dir = cfg.output_path / "models"
    report_dir = cfg.output_path / "reports"
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    all_training: dict[str, dict[str, Any]] = {}

    for pair_id, datasets in all_datasets.items():
        print(f"\n  [Spectral ML] Pair: {pair_id}")
        training = train_pair_spectral(pair_id, datasets, cfg, feature_columns)
        all_training[pair_id] = training

        pair_model_dir = model_dir / pair_id
        pair_report_dir = report_dir / pair_id
        pair_model_dir.mkdir(parents=True, exist_ok=True)
        pair_report_dir.mkdir(parents=True, exist_ok=True)

        for name, fitted in training["models"].items():
            joblib.dump(fitted, pair_model_dir / f"{name}.joblib")

        serializable = {
            "pair_id": pair_id,
            "best_model_name": training["best_model_name"],
            "results": training["results"],
            "feature_columns": feature_columns,
        }
        with open(pair_report_dir / "evaluation.json", "w", encoding="utf-8") as fh:
            json.dump(serializable, fh, indent=2)

    return all_training
