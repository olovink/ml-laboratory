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
from ..plotting import (
    plot_metric_comparison,
    plot_regression_predictions,
    plot_residuals,
)
from ..preprocessing import StandardScaler
from ..tree import DecisionTreeRegressorScratch


def _nan_metrics() -> dict[str, float]:
    return {
        "mae": float("nan"),
        "mse": float("nan"),
        "rmse": float("nan"),
        "r2": float("nan"),
    }


def run_regression_experiment(
    dataset_name: str = "diabetes",
    reports_dir: Path = Path("reports"),
    random_state: int = 42,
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

    models: list[tuple[str, Any]] = [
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
            DecisionTreeRegressor(
                max_depth=4, min_samples_leaf=3, random_state=random_state
            ),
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

    results: list[dict[str, Any]] = []
    predictions_by_model: dict[str, np.ndarray] = {}
    for name, model in models:
        row: dict[str, Any] = {
            "dataset": dataset.name,
            "model": name,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_features": X.shape[1],
            "status": "ok",
            "error": "",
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
        except (
            Exception
        ) as exc:  # Keep comparing other models, but report failures honestly.
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {exc}"
        results.append(row)

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_csv = reports_dir / "regression_results.csv"
    results_df = pd.DataFrame(results)
    results_df.to_csv(results_csv, index=False)

    ok_results = [
        row
        for row in results
        if row["status"] == "ok" and np.isfinite(float(row["rmse"]))
    ]
    if not ok_results:
        write_json(reports_dir / "regression_results.json", {"results": results})
        raise RuntimeError(
            "No regression model completed successfully. See regression_results.csv"
        )

    best = min(ok_results, key=lambda row: float(row["rmse"]))
    best_name = str(best["model"])
    best_pred = predictions_by_model[best_name]
    write_json(reports_dir / "regression_best_model.json", best)

    figure_paths = {
        "rmse": plot_metric_comparison(
            results,
            "rmse",
            figures_dir / "regression_rmse.png",
            title="Regression: RMSE",
            higher_is_better=False,
        ),
        "r2": plot_metric_comparison(
            results,
            "r2",
            figures_dir / "regression_r2.png",
            title="Regression: R²",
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
        "random_state": random_state,
        "results": results,
        "best_model": best,
        "best_model_name": best_name,
        "figures": {key: str(path) for key, path in figure_paths.items()},
        "results_csv": str(results_csv),
    }
    write_json(reports_dir / "regression_results.json", summary)
    return summary
