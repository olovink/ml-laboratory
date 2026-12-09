from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pandas as pd

from ..jsonutil import write_json
from ..metrics import confusion_matrix
from ..pipeline import Pipeline
from ..plotting import (
    plot_confusion_matrix,
    plot_metric_comparison,
    plot_regression_predictions,
    plot_residuals,
    plot_roc_curves,
)
from ..reporting import (
    render_classification_section,
    render_regression_section,
)
from ..schema import validate_tabular
from ..tabular import build_tabular_preprocessor
from ..tracking import save_model
from .classification import build_classification_models
from .core import evaluate_models
from .regression import build_regression_models

CV_FOLDS = 5
N_REPEATS = 3


def run_tabular_experiment(
    csv_path: Path | str,
    target: str,
    task: str = "classification",
    reports_dir: Path = Path("reports"),
    random_state: int = 42,
    cv_folds: int = CV_FOLDS,
    n_repeats: int = N_REPEATS,
    confidence: float = 0.95,
    imputation: str = "median",
    test_size: float = 0.25,
    save_best_model: bool = True,
) -> dict[str, Any]:
    """Train and compare models on a CSV file with mixed column types."""
    csv_path = Path(csv_path)
    frame = pd.read_csv(csv_path)
    schema = validate_tabular(frame, target=target, task=task)
    frame = frame.dropna(subset=[target]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("No rows left after dropping missing targets")

    X = frame.drop(columns=[target])
    target_names: list[str] | None
    if task == "classification":
        raw_target = frame[target]
        classes = sorted(raw_target.unique().tolist(), key=str)
        mapping = {value: index for index, value in enumerate(classes)}
        y = raw_target.map(mapping).to_numpy(dtype=int)
        target_names = [str(value) for value in classes]
        models = build_classification_models(random_state)
        n_classes = len(classes)
    elif task == "regression":
        y = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=float)
        target_names = None
        models = build_regression_models(random_state)
        n_classes = 0
    else:
        raise ValueError(f"Unknown task: {task}. Available: classification, regression")

    numeric_columns = schema["numeric_columns"]
    categorical_columns = schema["categorical_columns"]

    def preprocess_factory():
        return build_tabular_preprocessor(
            numeric_columns, categorical_columns, imputation=imputation
        )

    evaluation = evaluate_models(
        models,
        X,
        y,
        task,
        cv_folds=cv_folds,
        n_repeats=n_repeats,
        random_state=random_state,
        test_size=test_size,
        preprocess_factory=preprocess_factory,
        stratify=task == "classification",
        confidence=confidence,
    )
    y_test = evaluation["y_test"]
    results = [
        {
            "dataset": csv_path.stem,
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
    results_csv = reports_dir / f"tabular_{csv_path.stem}_results.csv"
    pd.DataFrame(results).to_csv(results_csv, index=False)

    ok_results = [row for row in results if row["status"] == "ok"]
    if not ok_results:
        write_json(
            reports_dir / f"tabular_{csv_path.stem}_results.json",
            {"schema": schema, "results": results},
        )
        raise RuntimeError(
            f"No model completed successfully for {csv_path}. See {results_csv.name}"
        )

    if task == "classification":
        best = max(
            ok_results,
            key=lambda row: float(row.get("cv_f1_macro_mean") or -1),
        )
        metric_key = "cv_f1_macro_mean"
    else:
        best = min(
            ok_results,
            key=lambda row: float(row.get("cv_rmse_mean") or float("inf")),
        )
        metric_key = "cv_rmse_mean"
    best_name = str(best["model"])
    models_by_name = dict(models)

    figure_paths: dict[str, Path] = {}
    if task == "classification":
        best_pred = evaluation["predictions"][best_name]
        labels = list(range(n_classes))
        cm = confusion_matrix(y_test, best_pred, labels=labels)
        class_names = target_names or [str(i) for i in labels]
        pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
            reports_dir / f"tabular_{csv_path.stem}_confusion_matrix.csv"
        )
        figure_paths["confusion_matrix"] = plot_confusion_matrix(
            cm,
            class_names,
            figures_dir / f"tabular_{csv_path.stem}_confusion_matrix.png",
            title=f"Confusion matrix: {best_name}",
        )
        figure_paths["cv_f1_macro"] = plot_metric_comparison(
            results,
            "cv_f1_macro_mean",
            figures_dir / f"tabular_{csv_path.stem}_cv_f1_macro.png",
            title=f"{csv_path.stem}: repeated {cv_folds}-fold CV F1 macro",
            higher_is_better=True,
        )
        if best_name in evaluation["probabilities"]:
            figure_paths["roc_curves"] = plot_roc_curves(
                y_test,
                evaluation["probabilities"][best_name],
                class_names,
                figures_dir / f"tabular_{csv_path.stem}_roc_curves.png",
                title=f"ROC curves: {best_name}",
            )
    else:
        best_pred = evaluation["predictions"][best_name]
        figure_paths["cv_rmse"] = plot_metric_comparison(
            results,
            "cv_rmse_mean",
            figures_dir / f"tabular_{csv_path.stem}_cv_rmse.png",
            title=f"{csv_path.stem}: repeated {cv_folds}-fold CV RMSE",
            higher_is_better=False,
        )
        figure_paths["predictions"] = plot_regression_predictions(
            y_test,
            best_pred,
            figures_dir / f"tabular_{csv_path.stem}_predictions.png",
            title=f"Truth vs prediction: {best_name}",
        )
        figure_paths["residuals"] = plot_residuals(
            y_test,
            best_pred,
            figures_dir / f"tabular_{csv_path.stem}_residuals.png",
            title=f"Residuals: {best_name}",
        )

    model_path = None
    if save_best_model and best_name in models_by_name:
        final_pipeline = Pipeline(
            [
                ("preprocessor", preprocess_factory()),
                ("model", copy.deepcopy(models_by_name[best_name])),
            ]
        )
        final_pipeline.fit(X, y)
        model_path = save_model(
            reports_dir / "models" / f"tabular_{csv_path.stem}_best.joblib",
            final_pipeline,
            {
                "task": task,
                "dataset": csv_path.stem,
                "model_name": best_name,
                "feature_names": [str(column) for column in X.columns],
                "target_names": target_names,
                "target_column": target,
                "imputation": imputation,
                "metrics": {metric_key: best.get(metric_key)},
            },
        )

    summary: dict[str, Any] = {
        "dataset": csv_path.stem,
        "csv_path": str(csv_path),
        "task": task,
        "schema": schema,
        "n_samples": int(schema["n_rows"]),
        "n_features": int(schema["n_features"]),
        "n_classes": int(n_classes),
        "target_names": target_names,
        "target_column": target,
        "test_size": test_size,
        "cv_folds": cv_folds,
        "n_repeats": n_repeats,
        "confidence": confidence,
        "imputation": imputation,
        "random_state": random_state,
        "results": results,
        "best_model": best,
        "best_model_name": best_name,
        "selection_metric": (
            f"mean F1 macro over {cv_folds}x{n_repeats} CV folds"
            if task == "classification"
            else f"mean RMSE over {cv_folds}x{n_repeats} CV folds"
        ),
        "figures": {key: str(path) for key, path in figure_paths.items()},
        "results_csv": str(results_csv),
        "model_path": str(model_path) if model_path is not None else None,
    }
    write_json(reports_dir / f"tabular_{csv_path.stem}_results.json", summary)

    section = (
        render_classification_section(summary, reports_dir)
        if task == "classification"
        else render_regression_section(summary, reports_dir)
    )
    markdown_path = reports_dir / f"tabular_{csv_path.stem}.md"
    markdown_path.write_text(
        "\n".join(
            [
                f"# Tabular experiment: {csv_path.name}",
                "",
                f"Target: **{target}** · task: **{task}** · imputation: **{imputation}**",
                "",
                section,
                "",
            ]
        ),
        encoding="utf-8",
    )
    summary["markdown"] = str(markdown_path)
    return summary
