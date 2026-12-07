"""Candidate frame-quality classifiers and stratified cross-validation."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

from .config import RANDOM_STATE
from .features import build_pipeline


def build_models(random_state: int = RANDOM_STATE) -> dict:
    return {
        "logistic_regression": build_pipeline(
            LogisticRegression(
                C=10.0,
                max_iter=2_000,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "random_forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=280,
                max_depth=14,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            )
        ),
        "extra_trees": build_pipeline(
            ExtraTreesClassifier(
                n_estimators=280,
                max_depth=14,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            )
        ),
        "gradient_boosting": build_pipeline(
            HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.08,
                max_leaf_nodes=15,
                random_state=random_state,
            )
        ),
    }


def cross_validate_models(models: dict, images, target, cv_folds: int = 3) -> dict:
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "macro_f1": "f1_macro"}
    results = {}
    for name, model in models.items():
        scores = cross_validate(model, images, target, cv=folds, scoring=scoring, n_jobs=-1)
        results[name] = {
            "accuracy": round(float(np.mean(scores["test_accuracy"])), 4),
            "macro_f1": round(float(np.mean(scores["test_macro_f1"])), 4),
            "macro_f1_std": round(float(np.std(scores["test_macro_f1"])), 4),
            "fit_seconds": round(float(np.mean(scores["fit_time"])), 3),
        }
    return results


def select_best_model(scores: dict, metric: str = "macro_f1") -> str:
    if not scores:
        raise ValueError("no cross-validation scores available")
    return max(scores, key=lambda name: scores[name][metric])
