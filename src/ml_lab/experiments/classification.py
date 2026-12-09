from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ..datasets import load_classification_dataset
from ..jsonutil import write_json
from ..knn import KNNClassifierScratch
from ..linear_model import LogisticRegressionScratch
from ..metrics import classification_report, confusion_matrix
from ..naive_bayes import GaussianNBScratch
from ..neural_network import MLPClassifierScratch
from ..pipeline import Pipeline
from ..plotting import (
    plot_calibration_curves,
    plot_confusion_matrix,
    plot_metric_comparison,
    plot_roc_curves,
)
from ..preprocessing import StandardScaler
from ..tracking import save_model
from ..tree import DecisionTreeClassifierScratch
from .core import evaluate_models

CV_FOLDS = 5
N_REPEATS = 3


def build_classification_models(random_state: int = 42) -> list[tuple[str, Any]]:
    """Scratch implementations plus scikit-learn baselines."""
    return [
        ("KNN scratch k=3", KNNClassifierScratch(k=3)),
        (
            "Logistic Regression scratch",
            LogisticRegressionScratch(learning_rate=0.1, n_epochs=1000, regularization=1e-4),
        ),
        ("Gaussian Naive Bayes scratch", GaussianNBScratch()),
        (
            "Decision Tree scratch depth=4",
            DecisionTreeClassifierScratch(max_depth=4, min_samples_leaf=2),
        ),
        (
            "MLP scratch 16 hidden",
            MLPClassifierScratch(hidden_layer_size=16, random_state=random_state),
        ),
        ("sklearn KNN k=3", KNeighborsClassifier(n_neighbors=3)),
        (
            "sklearn Logistic Regression",
            LogisticRegression(max_iter=1000, random_state=random_state),
        ),
        ("sklearn GaussianNB", GaussianNB()),
        (
            "sklearn Decision Tree depth=4",
            DecisionTreeClassifier(max_depth=4, min_samples_leaf=2, random_state=random_state),
        ),
        (
            "sklearn Random Forest",
            RandomForestClassifier(n_estimators=200, random_state=random_state),
        ),
        (
            "sklearn Gradient Boosting",
            GradientBoostingClassifier(random_state=random_state),
        ),
        ("sklearn SVM RBF", SVC(kernel="rbf", random_state=random_state)),
        ("sklearn LDA", LinearDiscriminantAnalysis()),
    ]


def run_classification_experiment(
    dataset_name: str = "iris",
    reports_dir: Path = Path("reports"),
    random_state: int = 42,
    cv_folds: int = CV_FOLDS,
    n_repeats: int = N_REPEATS,
    confidence: float = 0.95,
    save_best_model: bool = True,
) -> dict[str, Any]:
    dataset = load_classification_dataset(dataset_name)
    X = np.asarray(dataset.X, dtype=float)
    y = np.asarray(dataset.y, dtype=int)
    target_names = dataset.target_names or [f"class_{i}" for i in range(len(np.unique(y)))]
    n_classes = len(np.unique(y))
    models = build_classification_models(random_state)

    evaluation = evaluate_models(
        models,
        X,
        y,
        "classification",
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
            "n_classes": int(n_classes),
            **row,
        }
        for row in evaluation["rows"]
    ]

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_csv = reports_dir / "classification_results.csv"
    results_json = reports_dir / "classification_results.json"
    pd.DataFrame(results).to_csv(results_csv, index=False)

    ok_results = [
        row for row in results if row["status"] == "ok" and np.isfinite(float(row["f1_macro"]))
    ]
    if not ok_results:
        write_json(results_json, {"results": results})
        raise RuntimeError(
            "No classification model completed successfully. See classification_results.json"
        )

    def selection_score(row: dict[str, Any]) -> float:
        cv_score = float(row.get("cv_f1_macro_mean", float("nan")))
        if np.isfinite(cv_score):
            return cv_score
        return float(row["f1_macro"])

    best = max(ok_results, key=selection_score)
    best_name = str(best["model"])
    best_pred = evaluation["predictions"][best_name]
    labels = list(range(n_classes))
    cm = confusion_matrix(y_test, best_pred, labels=labels)
    cm_path = reports_dir / "classification_confusion_matrix.csv"
    pd.DataFrame(cm, index=target_names, columns=target_names).to_csv(cm_path)
    write_json(
        reports_dir / "classification_best_model.json",
        {**best, "confusion_matrix": cm.tolist(), "target_names": target_names},
    )
    write_json(
        reports_dir / "classification_report_best.json",
        classification_report(y_test, best_pred, target_names=target_names),
    )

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
            reports_dir / "models" / "classification_best.joblib",
            final_pipeline,
            {
                "task": "classification",
                "dataset": dataset.name,
                "model_name": best_name,
                "feature_names": dataset.feature_names,
                "target_names": target_names,
                "metrics": {
                    key: best.get(key)
                    for key in (
                        "accuracy",
                        "f1_macro",
                        "cv_f1_macro_mean",
                        "cv_f1_macro_ci",
                    )
                },
            },
        )

    figure_paths = {
        "cv_f1_macro": plot_metric_comparison(
            results,
            "cv_f1_macro_mean",
            figures_dir / "classification_cv_f1_macro.png",
            title=f"Classification: repeated {cv_folds}-fold CV F1 macro",
            higher_is_better=True,
        ),
        "f1_macro": plot_metric_comparison(
            results,
            "f1_macro",
            figures_dir / "classification_f1_macro.png",
            title="Classification: holdout F1 macro",
            higher_is_better=True,
        ),
        "accuracy": plot_metric_comparison(
            results,
            "accuracy",
            figures_dir / "classification_accuracy.png",
            title="Classification: holdout accuracy",
            higher_is_better=True,
        ),
        "confusion_matrix": plot_confusion_matrix(
            cm,
            target_names,
            figures_dir / "classification_confusion_matrix.png",
            title=f"Confusion matrix: {best_name}",
        ),
    }
    if best_name in evaluation["probabilities"]:
        figure_paths["roc_curves"] = plot_roc_curves(
            y_test,
            evaluation["probabilities"][best_name],
            target_names,
            figures_dir / "classification_roc_curves.png",
            title=f"ROC curves: {best_name}",
        )
        figure_paths["calibration"] = plot_calibration_curves(
            y_test,
            evaluation["probabilities"][best_name],
            target_names,
            figures_dir / "classification_calibration.png",
            title=f"Calibration: {best_name}",
        )

    summary = {
        "dataset": dataset.name,
        "dataset_description": dataset.description,
        "n_samples": len(X),
        "n_features": int(X.shape[1]),
        "n_classes": int(n_classes),
        "target_names": target_names,
        "test_size": 0.25,
        "cv_folds": cv_folds,
        "n_repeats": n_repeats,
        "confidence": confidence,
        "random_state": random_state,
        "results": results,
        "best_model": best,
        "best_model_name": best_name,
        "selection_metric": (
            f"mean F1 macro over {cv_folds}x{n_repeats} CV folds (fallback: holdout F1 macro)"
        ),
        "figures": {key: str(path) for key, path in figure_paths.items()},
        "results_csv": str(results_csv),
        "confusion_matrix_csv": str(cm_path),
        "model_path": str(model_path) if model_path is not None else None,
    }
    write_json(results_json, summary)
    return summary
