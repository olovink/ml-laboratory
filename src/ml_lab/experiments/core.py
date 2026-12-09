from __future__ import annotations

import copy
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from ..metrics import (
    classification_metrics,
    probability_scores,
    regression_metrics,
    roc_auc_score,
)
from ..model_selection import repeated_cross_validate
from ..stat_tools import confidence_interval

PreprocessFactory = Callable[[], Any] | None


def metric_template(task: str) -> dict[str, float]:
    nan = float("nan")
    if task == "classification":
        return {
            "accuracy": nan,
            "precision_macro": nan,
            "recall_macro": nan,
            "f1_macro": nan,
            "roc_auc_holdout": nan,
            "brier_score": nan,
            "ece": nan,
            "cv_accuracy_mean": nan,
            "cv_accuracy_std": nan,
            "cv_accuracy_ci": nan,
            "cv_f1_macro_mean": nan,
            "cv_f1_macro_std": nan,
            "cv_f1_macro_ci": nan,
        }
    if task == "regression":
        return {
            "mae": nan,
            "mse": nan,
            "rmse": nan,
            "r2": nan,
            "cv_rmse_mean": nan,
            "cv_rmse_std": nan,
            "cv_rmse_ci": nan,
            "cv_r2_mean": nan,
            "cv_r2_std": nan,
            "cv_r2_ci": nan,
        }
    raise ValueError(f"Unknown task: {task}")


def _fill_cv(
    row: dict[str, Any],
    cv_scores: dict[str, np.ndarray],
    metric: str,
    confidence: float,
) -> None:
    interval = confidence_interval(cv_scores[metric], confidence=confidence)
    row[f"cv_{metric}_mean"] = interval["mean"]
    row[f"cv_{metric}_std"] = interval["std"]
    row[f"cv_{metric}_ci"] = interval["half_width"]


def evaluate_models(
    models: Sequence[tuple[str, Any]],
    X: Any,
    y: np.ndarray | list[int] | list[float],
    task: str,
    *,
    cv_folds: int = 5,
    n_repeats: int = 3,
    random_state: int = 42,
    test_size: float = 0.25,
    preprocess_factory: PreprocessFactory = None,
    stratify: bool = True,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Holdout evaluation plus repeated K-fold CV for every model."""
    y_arr = np.asarray(y)
    stratify_values = y_arr if stratify and task == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_arr,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_values,
    )
    rows: list[dict[str, Any]] = []
    predictions: dict[str, np.ndarray] = {}
    probabilities: dict[str, np.ndarray] = {}
    for name, estimator in models:
        row: dict[str, Any] = {
            "model": name,
            "status": "ok",
            "error": "",
            "cv_error": "",
            **metric_template(task),
            "fit_time_seconds": float("nan"),
            "predict_time_seconds": float("nan"),
        }
        holdout_model = copy.deepcopy(estimator)
        try:
            preprocessor = preprocess_factory() if preprocess_factory is not None else None
            X_train_h = preprocessor.fit_transform(X_train) if preprocessor is not None else X_train
            X_test_h = preprocessor.transform(X_test) if preprocessor is not None else X_test
            start = time.perf_counter()
            holdout_model.fit(X_train_h, y_train)
            fit_time = time.perf_counter() - start
            start = time.perf_counter()
            y_pred = np.asarray(holdout_model.predict(X_test_h))
            predict_time = time.perf_counter() - start
            row.update(
                classification_metrics(y_test, y_pred)
                if task == "classification"
                else regression_metrics(y_test, y_pred)
            )
            row["fit_time_seconds"] = float(fit_time)
            row["predict_time_seconds"] = float(predict_time)
            predictions[name] = y_pred
            if task == "classification" and hasattr(holdout_model, "predict_proba"):
                try:
                    proba = np.asarray(holdout_model.predict_proba(X_test_h), dtype=float)
                    probabilities[name] = proba
                    row["roc_auc_holdout"] = roc_auc_score(y_test, proba)
                    calibration = probability_scores(y_test, proba)
                    row["brier_score"] = calibration["brier"]
                    row["ece"] = calibration["ece"]
                except Exception:
                    pass
        except Exception as exc:  # Keep comparing other models, but report failures honestly.
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {exc}"
        try:
            cv_scores = repeated_cross_validate(
                estimator,
                X_train,
                y_train,
                cv=cv_folds,
                n_repeats=n_repeats,
                task=task,  # type: ignore[arg-type]
                preprocess_factory=preprocess_factory,
                random_state=random_state,
            )
            if task == "classification":
                _fill_cv(row, cv_scores, "accuracy", confidence)
                _fill_cv(row, cv_scores, "f1_macro", confidence)
            else:
                _fill_cv(row, cv_scores, "rmse", confidence)
                _fill_cv(row, cv_scores, "r2", confidence)
        except Exception as exc:
            row["cv_error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return {
        "rows": rows,
        "predictions": predictions,
        "probabilities": probabilities,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }
