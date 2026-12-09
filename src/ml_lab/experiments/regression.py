from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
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
from ..metrics import regression_metrics
from ..model_selection import cross_validate
from ..plotting import (
    plot_metric_comparison,
    plot_regression_predictions,
    plot_residuals,
)
from ..preprocessing import StandardScaler
from ..tree import DecisionTreeRegressorScratch

CV_FOLDS = 5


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


def _nan_metrics() -> dict[str, float]:
    return {
        "mae": float("nan"),
        "mse": float("nan"),
        "rmse": float("nan"),
        "r2": float("nan"),
        "cv_rmse_mean": float("nan"),
        "cv_rmse_std": float("nan"),
        "cv_r2_mean": float("nan"),
        "cv_r2_std": float("nan"),
    }


def run_regression_experiment(
    dataset_name: str = "diabetes",
    reports_dir: Path = Path("reports"),
    random_state: int = 42,
    cv_folds: int = CV_FOLDS,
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
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results: list[dict[str, Any]] = []
    predictions_by_model: dict[str, np.ndarray] = {}
    for name, model in build_regression_models(random_state):
        row: dict[str, Any] = {
            "dataset": dataset.name,
            "model": name,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_features": X.shape[1],
            "status": "ok",
            "error": "",
            "cv_error": "",
            **_nan_metrics(),
            "fit_time_seconds": float("nan"),
            "predict_time_seconds": float("nan"),
        }
        try:
            start = time.perf_counter()
            model.fit(X_train_s, y_train)
            fit_time = time.perf_counter() - start
            start = time.perf_counter()
            y_pred = np.asarray(model.predict(X_test_s), dtype=float)
            predict_time = time.perf_counter() - start
            if not np.all(np.isfinite(y_pred)):
                raise ValueError("Model returned NaN or infinite predictions")
            row.update(regression_metrics(y_test, y_pred))
            row["fit_time_seconds"] = float(fit_time)
            row["predict_time_seconds"] = float(predict_time)
            predictions_by_model[name] = y_pred
        except Exception as exc:  # Keep comparing other models, but report failures honestly.
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {exc}"
        try:
            cv_scores = cross_validate(
                model,
                X_train,
                y_train,
                cv=cv_folds,
                task="regression",
                preprocess_factory=StandardScaler,
                random_state=random_state,
            )
            row["cv_rmse_mean"] = float(np.mean(cv_scores["rmse"]))
            row["cv_rmse_std"] = float(np.std(cv_scores["rmse"]))
            row["cv_r2_mean"] = float(np.mean(cv_scores["r2"]))
            row["cv_r2_std"] = float(np.std(cv_scores["r2"]))
        except Exception as exc:
            row["cv_error"] = f"{type(exc).__name__}: {exc}"
        results.append(row)

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_csv = reports_dir / "regression_results.csv"
    results_df = pd.DataFrame(results)
    results_df.to_csv(results_csv, index=False)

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
    best_pred = predictions_by_model[best_name]
    write_json(reports_dir / "regression_best_model.json", best)

    figure_paths = {
        "rmse": plot_metric_comparison(
            results,
            "rmse",
            figures_dir / "regression_rmse.png",
            title="Regression: holdout RMSE",
            higher_is_better=False,
        ),
        "cv_rmse": plot_metric_comparison(
            results,
            "cv_rmse_mean",
            figures_dir / "regression_cv_rmse.png",
            title=f"Regression: {cv_folds}-fold CV RMSE",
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
        "random_state": random_state,
        "results": results,
        "best_model": best,
        "best_model_name": best_name,
        "selection_metric": f"{cv_folds}-fold CV RMSE (fallback: holdout RMSE)",
        "figures": {key: str(path) for key, path in figure_paths.items()},
        "results_csv": str(results_csv),
    }
    write_json(reports_dir / "regression_results.json", summary)
    return summary
