from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ..datasets import load_classification_dataset
from ..jsonutil import write_json
from ..knn import KNNClassifierScratch
from ..linear_model import LogisticRegressionScratch
from ..metrics import (
    classification_metrics,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from ..model_selection import cross_validate
from ..naive_bayes import GaussianNBScratch
from ..neural_network import MLPClassifierScratch
from ..plotting import (
    plot_confusion_matrix,
    plot_metric_comparison,
    plot_roc_curves,
)
from ..preprocessing import StandardScaler
from ..tree import DecisionTreeClassifierScratch

CV_FOLDS = 5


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
            MLPClassifierScratch(
                hidden_layer_size=16,
                learning_rate=0.2,
                n_epochs=400,
                regularization=1e-4,
                random_state=random_state,
            ),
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


def _nan_metrics() -> dict[str, float]:
    return {
        "accuracy": float("nan"),
        "precision_macro": float("nan"),
        "recall_macro": float("nan"),
        "f1_macro": float("nan"),
        "roc_auc_holdout": float("nan"),
        "cv_accuracy_mean": float("nan"),
        "cv_accuracy_std": float("nan"),
        "cv_f1_macro_mean": float("nan"),
        "cv_f1_macro_std": float("nan"),
    }


def run_classification_experiment(
    dataset_name: str = "iris",
    reports_dir: Path = Path("reports"),
    random_state: int = 42,
    cv_folds: int = CV_FOLDS,
) -> dict[str, Any]:
    dataset = load_classification_dataset(dataset_name)
    X = np.asarray(dataset.X, dtype=float)
    y = np.asarray(dataset.y, dtype=int)
    target_names = dataset.target_names or [f"class_{i}" for i in range(len(np.unique(y)))]
    n_classes = len(np.unique(y))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results: list[dict[str, Any]] = []
    predictions_by_model: dict[str, np.ndarray] = {}
    proba_by_model: dict[str, np.ndarray] = {}
    for name, model in build_classification_models(random_state):
        row: dict[str, Any] = {
            "dataset": dataset.name,
            "model": name,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_features": X.shape[1],
            "n_classes": n_classes,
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
            y_pred = np.asarray(model.predict(X_test_s), dtype=int)
            predict_time = time.perf_counter() - start
            row.update(classification_metrics(y_test, y_pred))
            row["fit_time_seconds"] = float(fit_time)
            row["predict_time_seconds"] = float(predict_time)
            predictions_by_model[name] = y_pred
            if hasattr(model, "predict_proba"):
                proba = np.asarray(model.predict_proba(X_test_s), dtype=float)
                proba_by_model[name] = proba
                row["roc_auc_holdout"] = roc_auc_score(y_test, proba)
        except Exception as exc:  # Keep comparing other models, but report failures honestly.
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {exc}"
        try:
            cv_scores = cross_validate(
                model,
                X_train,
                y_train,
                cv=cv_folds,
                task="classification",
                preprocess_factory=StandardScaler,
                random_state=random_state,
            )
            row["cv_accuracy_mean"] = float(np.mean(cv_scores["accuracy"]))
            row["cv_accuracy_std"] = float(np.std(cv_scores["accuracy"]))
            row["cv_f1_macro_mean"] = float(np.mean(cv_scores["f1_macro"]))
            row["cv_f1_macro_std"] = float(np.std(cv_scores["f1_macro"]))
        except Exception as exc:
            row["cv_error"] = f"{type(exc).__name__}: {exc}"
        results.append(row)

    results_df = pd.DataFrame(results)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    results_csv = reports_dir / "classification_results.csv"
    results_json = reports_dir / "classification_results.json"
    results_df.to_csv(results_csv, index=False)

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
    best_pred = predictions_by_model[best_name]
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

    figure_paths = {
        "f1_macro": plot_metric_comparison(
            results,
            "f1_macro",
            figures_dir / "classification_f1_macro.png",
            title="Classification: holdout F1 macro",
            higher_is_better=True,
        ),
        "cv_f1_macro": plot_metric_comparison(
            results,
            "cv_f1_macro_mean",
            figures_dir / "classification_cv_f1_macro.png",
            title=f"Classification: {cv_folds}-fold CV F1 macro",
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
    if best_name in proba_by_model:
        figure_paths["roc_curves"] = plot_roc_curves(
            y_test,
            proba_by_model[best_name],
            target_names,
            figures_dir / "classification_roc_curves.png",
            title=f"ROC curves: {best_name}",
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
        "random_state": random_state,
        "results": results,
        "best_model": best,
        "best_model_name": best_name,
        "selection_metric": f"{cv_folds}-fold CV F1 macro (fallback: holdout F1 macro)",
        "figures": {key: str(path) for key, path in figure_paths.items()},
        "results_csv": str(results_csv),
        "confusion_matrix_csv": str(cm_path),
    }
    write_json(results_json, summary)
    return summary
