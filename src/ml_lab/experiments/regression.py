from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from ..datasets import load_diabetes, make_regression_dataset
from ..jsonutil import write_json
from ..knn import KNNRegressorScratch
from ..linear_model import (
    LinearRegressionGDScratch,
    LinearRegressionScratch,
    RidgeRegressionScratch,
)
from ..pipeline import Pipeline
from ..plotting import (
    plot_metric_comparison,
    plot_regression_predictions,
    plot_residuals,
)
from ..preprocessing import StandardScaler
from ..tracking import save_model
from ..tree import DecisionTreeRegressorScratch
from .core import evaluate_models

CV_FOLDS = 5
N_REPEATS = 3


def build_regression_models(random_state: int = 42) -> list[tuple[str, Any]]:
    """Scratch implementations plus scikit-learn baselines."""
    return [
        ("Linear Regression scratch", LinearRegressionScratch()),
        ("Ridge scratch alpha=1", RidgeRegressionScratch(alpha=1.0)),
        (
            "Linear Regression GD scratch",
            LinearRegressionGDScratch(learning_rate=0.01, n_epochs=2000, tol=1e-10),
        ),
        ("KNN Regressor scratch k=5", KNNRegressorScratch(k=5)),
        (
            "Decision Tree Regressor scratch depth=4",
            DecisionTreeRegressorScratch(max_depth=4, min_samples_leaf=3),
        ),
        ("sklearn LinearRegression", LinearRegression()),
        ("sklearn Ridge alpha=1", Ridge(alpha=1.0)),
        ("sklearn KNN k=5", KNeighborsRegressor(n_neighbors=5)),
        (
            "sklearn Decision Tree depth=4",
            DecisionTreeRegressor(max_depth=4, min_samples_leaf=3, random_state=random_state),
        ),
        (
            "sklearn Random Forest",
            RandomForestRegressor(n_estimators=200, random_state=random_state),
        ),
        (
            "sklearn Gradient Boosting",
            GradientBoostingRegressor(random_state=random_state),
        ),
        ("sklearn SVR", SVR()),
    ]


def run_regression_experiment(
    dataset_name: str = "diabetes",
    reports_dir: Path = Path("reports"),
    random_state: int = 42,
    cv_folds: int = CV_FOLDS,
    n_repeats: int = N_REPEATS,
    confidence: float = 0.95,
    save_best_model: bool = True,
) -> dict[str, Any]:
    normalized = dataset_name.strip().lower().replace("-", "_")
    if normalized in {"synthetic", "synthetic_regression"}:
        dataset = make_regression_dataset(random_state=random_state)
    elif normalized == "diabetes":
        dataset = load_diabetes()
    else:
        raise ValueError(
            f"Unknown regression dataset: {dataset_name}. Available: diabetes, synthetic"
        )

    X = np.asarray(dataset.X, dtype=float)
    y = np.asarray(dataset.y, dtype=float)
    models = build_regression_models(random_state)
    evaluation = evaluate_models(
        models,
        X,
        y,
        "regression",
        cv_folds=cv_folds,
        n_repeats=n_repeats,
        random_state=random_state,
        test_size=0.25,
        preprocess_factory=StandardScaler,
        confidence=confidence,
    )
    y_test = evaluation["y_test"]
    results = [
        {
            "dataset": dataset.name,
            "n_train": len(evaluation["y_train"]),
            "n_test": len(y_test),
            "n_features": int(X.shape[1]),
            **row,
        }
        for row in evaluation["rows"]
    ]

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_csv = reports_dir / "regression_results.csv"
    pd.DataFrame(results).to_csv(results_csv, index=False)

    ok_results = [
        row for row in results if row["status"] == "ok" and np.isfinite(float(row["rmse"]))
    ]
    if not ok_results:
        write_json(reports_dir / "regression_results.json", {"results": results})
        raise RuntimeError("No regression model completed successfully. See regression_results.csv")

    def selection_score(row: dict[str, Any]) -> float:
        cv_score = float(row.get("cv_rmse_mean", float("nan")))
        if np.isfinite(cv_score):
            return cv_score
        return float(row["rmse"])

    best = min(ok_results, key=selection_score)
    best_name = str(best["model"])
    best_pred = evaluation["predictions"][best_name]
    write_json(reports_dir / "regression_best_model.json", best)

    model_path = None
    models_by_name = dict(models)
    if save_best_model and best_name in models_by_name:
        final_pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", copy.deepcopy(models_by_name[best_name])),
            ]
        )
        final_pipeline.fit(X, y)
        model_path = save_model(
            reports_dir / "models" / "regression_best.joblib",
            final_pipeline,
            {
                "task": "regression",
                "dataset": dataset.name,
                "model_name": best_name,
                "feature_names": dataset.feature_names,
                "target_names": None,
                "metrics": {
                    key: best.get(key)
                    for key in ("rmse", "r2", "mae", "cv_rmse_mean", "cv_rmse_ci")
                },
            },
        )

    figure_paths = {
        "cv_rmse": plot_metric_comparison(
            results,
            "cv_rmse_mean",
            figures_dir / "regression_cv_rmse.png",
            title=f"Regression: repeated {cv_folds}-fold CV RMSE",
            higher_is_better=False,
        ),
        "rmse": plot_metric_comparison(
            results,
            "rmse",
            figures_dir / "regression_rmse.png",
            title="Regression: holdout RMSE",
            higher_is_better=False,
        ),
        "r2": plot_metric_comparison(
            results,
            "r2",
            figures_dir / "regression_r2.png",
            title="Regression: holdout R²",
            higher_is_better=True,
        ),
        "predictions": plot_regression_predictions(
            y_test,
            best_pred,
            figures_dir / "regression_predictions_best.png",
            title=f"Truth vs prediction: {best_name}",
        ),
        "residuals": plot_residuals(
            y_test,
            best_pred,
            figures_dir / "regression_residuals_best.png",
            title=f"Residuals: {best_name}",
        ),
    }

    summary = {
        "dataset": dataset.name,
        "dataset_description": dataset.description,
        "n_samples": len(X),
        "n_features": int(X.shape[1]),
        "test_size": 0.25,
        "cv_folds": cv_folds,
        "n_repeats": n_repeats,
        "confidence": confidence,
        "random_state": random_state,
        "results": results,
        "best_model": best,
        "best_model_name": best_name,
        "selection_metric": (
            f"mean RMSE over {cv_folds}x{n_repeats} CV folds (fallback: holdout RMSE)"
        ),
        "figures": {key: str(path) for key, path in figure_paths.items()},
        "results_csv": str(results_csv),
        "model_path": str(model_path) if model_path is not None else None,
    }
    write_json(reports_dir / "regression_results.json", summary)
    return summary
