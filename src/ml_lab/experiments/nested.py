from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..datasets import load_classification_dataset, load_diabetes, make_regression_dataset
from ..jsonutil import write_json
from ..knn import KNNClassifierScratch, KNNRegressorScratch
from ..linear_model import LogisticRegressionScratch, RidgeRegressionScratch
from ..model_selection import nested_cross_validate
from ..preprocessing import StandardScaler
from ..stat_tools import confidence_interval
from ..tree import DecisionTreeClassifierScratch, DecisionTreeRegressorScratch


def _classification_setups() -> list[tuple[str, Any, dict[str, list[Any]]]]:
    return [
        ("KNN scratch", KNNClassifierScratch(k=3), {"k": [1, 3, 5, 7]}),
        (
            "Decision Tree scratch",
            DecisionTreeClassifierScratch(max_depth=3),
            {"max_depth": [2, 3, 4, 6], "min_samples_leaf": [1, 3]},
        ),
        (
            "Logistic Regression scratch",
            LogisticRegressionScratch(),
            {"regularization": [1e-4, 1e-2, 1.0]},
        ),
    ]


def _regression_setups() -> list[tuple[str, Any, dict[str, list[Any]]]]:
    return [
        ("Ridge scratch", RidgeRegressionScratch(), {"alpha": [0.1, 1.0, 10.0]}),
        ("KNN Regressor scratch", KNNRegressorScratch(k=5), {"k": [3, 5, 7, 11]}),
        (
            "Decision Tree Regressor scratch",
            DecisionTreeRegressorScratch(max_depth=4),
            {"max_depth": [2, 3, 4, 6], "min_samples_leaf": [1, 3]},
        ),
    ]


def run_nested_experiment(
    dataset_name: str = "iris",
    task: str = "classification",
    reports_dir: Path = Path("reports"),
    random_state: int = 42,
    outer_cv: int = 5,
    inner_cv: int = 3,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Nested CV for a few scratch models: unbiased scores + selected params."""
    if task == "classification":
        dataset = load_classification_dataset(dataset_name)
        setups = _classification_setups()
        metric = "f1_macro"
    elif task == "regression":
        dataset = (
            load_diabetes()
            if dataset_name.strip().lower() == "diabetes"
            else make_regression_dataset(random_state=random_state)
        )
        setups = _regression_setups()
        metric = "rmse"
    else:
        raise ValueError(f"Unknown task: {task}. Available: classification, regression")

    X = np.asarray(dataset.X, dtype=float)
    y = np.asarray(dataset.y)

    rows: list[dict[str, Any]] = []
    for name, estimator, grid in setups:
        result = nested_cross_validate(
            estimator,
            grid,
            X,
            y,
            outer_cv=outer_cv,
            inner_cv=inner_cv,
            task=task,  # type: ignore[arg-type]
            scoring=metric,
            preprocess_factory=StandardScaler,
            random_state=random_state,
        )
        interval = confidence_interval(result["scores"][metric], confidence)
        param_counts = Counter(
            tuple(sorted(params.items())) for params in result["selected_params"]
        )
        most_common, count = param_counts.most_common(1)[0]
        rows.append(
            {
                "model": name,
                "metric": metric,
                "score_mean": interval["mean"],
                "score_ci": interval["half_width"],
                "score_low": interval["low"],
                "score_high": interval["high"],
                "outer_folds": outer_cv,
                "inner_folds": inner_cv,
                "most_common_params": dict(most_common),
                "most_common_params_count": count,
                "selected_params": result["selected_params"],
            }
        )

    reports_dir.mkdir(parents=True, exist_ok=True)
    results_csv = reports_dir / "nested_results.csv"
    pd.DataFrame(
        [{key: value for key, value in row.items() if key != "selected_params"} for row in rows]
    ).to_csv(results_csv, index=False)

    table_rows = [
        [
            row["model"],
            row["metric"],
            f"{row['score_mean']:.4f} ± {row['score_ci']:.4f}",
            ", ".join(f"{key}={value}" for key, value in row["most_common_params"].items()),
            f"{row['most_common_params_count']}/{row['outer_folds']}",
        ]
        for row in rows
    ]
    markdown = "\n".join(
        [
            "# Nested cross-validation",
            "",
            f"Dataset: **{dataset.name}**, task: **{task}**. "
            f"Outer {outer_cv}-fold CV, inner {inner_cv}-fold grid search, "
            f"preprocessing fitted inside every fold. Scores are the outer-fold "
            f"mean ± {int(confidence * 100)}% CI half-width.",
            "",
            "| Model | Metric | Mean ± CI | Most selected params | Folds |",
            "|---|---|---|---|---|",
            *("| " + " | ".join(cells) + " |" for cells in table_rows),
            "",
        ]
    )
    markdown_path = reports_dir / "nested.md"
    markdown_path.write_text(markdown, encoding="utf-8")

    summary = {
        "dataset": dataset.name,
        "task": task,
        "outer_cv": outer_cv,
        "inner_cv": inner_cv,
        "confidence": confidence,
        "random_state": random_state,
        "results": rows,
        "results_csv": str(results_csv),
        "markdown": str(markdown_path),
    }
    write_json(reports_dir / "nested_results.json", summary)
    return summary
