from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..datasets import load_classification_dataset
from ..jsonutil import write_json
from ..model_selection import cross_validate
from ..plotting import plot_benchmark_heatmap
from ..preprocessing import StandardScaler
from .classification import build_classification_models

DEFAULT_DATASETS = ("iris", "wine", "breast_cancer")
CV_FOLDS = 5


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def run_benchmark_experiment(
    datasets: tuple[str, ...] | list[str] = DEFAULT_DATASETS,
    reports_dir: Path = Path("reports"),
    random_state: int = 42,
    cv_folds: int = CV_FOLDS,
) -> dict[str, Any]:
    """Compare every classification model across several datasets with CV."""
    dataset_names = [str(name) for name in datasets]
    rows: list[dict[str, Any]] = []
    for dataset_name in dataset_names:
        dataset = load_classification_dataset(dataset_name)
        X = np.asarray(dataset.X, dtype=float)
        y = np.asarray(dataset.y, dtype=int)
        for model_name, model in build_classification_models(random_state):
            row: dict[str, Any] = {
                "dataset": dataset.name,
                "model": model_name,
                "status": "ok",
                "error": "",
                "accuracy_mean": float("nan"),
                "accuracy_std": float("nan"),
                "f1_macro_mean": float("nan"),
                "f1_macro_std": float("nan"),
            }
            try:
                scores = cross_validate(
                    model,
                    X,
                    y,
                    cv=cv_folds,
                    task="classification",
                    preprocess_factory=StandardScaler,
                    random_state=random_state,
                )
                row["accuracy_mean"] = float(np.mean(scores["accuracy"]))
                row["accuracy_std"] = float(np.std(scores["accuracy"]))
                row["f1_macro_mean"] = float(np.mean(scores["f1_macro"]))
                row["f1_macro_std"] = float(np.std(scores["f1_macro"]))
            except Exception as exc:
                row["status"] = "error"
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_csv = reports_dir / "benchmark_results.csv"
    results_df = pd.DataFrame(rows)
    results_df.to_csv(results_csv, index=False)

    pivot = results_df.pivot(index="model", columns="dataset", values="f1_macro_mean")
    pivot = pivot.reindex(columns=[name for name in dataset_names if name in pivot.columns])
    ranks = pivot.rank(axis=0, ascending=False, method="min")
    ranking = pd.DataFrame(
        {
            "mean_rank": ranks.mean(axis=1),
            "mean_f1_macro": pivot.mean(axis=1),
        }
    ).sort_values(["mean_rank", "mean_f1_macro"], ascending=[True, False])
    ranking_csv = reports_dir / "benchmark_ranking.csv"
    ranking.to_csv(ranking_csv, index_label="model")

    model_order = list(ranking.index)
    dataset_order = list(pivot.columns)
    matrix = pivot.loc[model_order, dataset_order].to_numpy(dtype=float)
    heatmap_path = plot_benchmark_heatmap(
        model_order,
        dataset_order,
        matrix,
        figures_dir / "benchmark_f1_heatmap.png",
    )

    ranking_rows = [
        [
            str(i + 1),
            str(model),
            f"{ranking.loc[model, 'mean_rank']:.2f}",
            f"{ranking.loc[model, 'mean_f1_macro']:.4f}",
        ]
        for i, model in enumerate(ranking.index)
    ]
    matrix_rows = [
        [str(model)] + [f"{value:.4f}" for value in row]
        for model, row in zip(model_order, matrix, strict=True)
    ]
    markdown = "\n".join(
        [
            "# Benchmark: classification models across datasets",
            "",
            f"Datasets: {', '.join(dataset_order)}. "
            f"{cv_folds}-fold stratified cross-validation, `StandardScaler` fitted inside each fold, `random_state={random_state}`.",
            "",
            "## Ranking (by mean rank across datasets)",
            "",
            _markdown_table(["#", "Model", "Mean rank", "Mean F1 macro"], ranking_rows),
            "",
            "## F1 macro matrix",
            "",
            _markdown_table(["Model", *dataset_order], matrix_rows),
            "",
            "![F1 macro heatmap](figures/benchmark_f1_heatmap.png)",
            "",
        ]
    )
    markdown_path = reports_dir / "benchmark.md"
    markdown_path.write_text(markdown, encoding="utf-8")

    summary = {
        "datasets": dataset_order,
        "cv_folds": cv_folds,
        "random_state": random_state,
        "results": rows,
        "ranking": ranking.reset_index().to_dict(orient="records"),
        "top_model": str(ranking.index[0]) if len(ranking) else None,
        "figures": {"heatmap": str(heatmap_path)},
        "results_csv": str(results_csv),
        "ranking_csv": str(ranking_csv),
        "markdown": str(markdown_path),
    }
    write_json(reports_dir / "benchmark_results.json", summary)
    return summary
