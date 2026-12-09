from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..datasets import load_classification_dataset
from ..jsonutil import write_json
from ..model_selection import repeated_cross_validate
from ..plotting import (
    plot_benchmark_heatmap,
    plot_critical_difference,
    plot_significance_heatmap,
)
from ..preprocessing import StandardScaler
from ..stat_tools import (
    confidence_interval,
    friedman_test,
    nemenyi_critical_difference,
    pairwise_wilcoxon,
    rank_groups,
)
from .classification import build_classification_models

DEFAULT_DATASETS = (
    "iris",
    "wine",
    "breast_cancer",
    "moons",
    "circles",
    "synthetic",
)
CV_FOLDS = 5
N_REPEATS = 3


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
    n_repeats: int = N_REPEATS,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compare every classification model across several datasets with repeated CV."""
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
                "accuracy_ci": float("nan"),
                "f1_macro_mean": float("nan"),
                "f1_macro_std": float("nan"),
                "f1_macro_ci": float("nan"),
            }
            try:
                scores = repeated_cross_validate(
                    model,
                    X,
                    y,
                    cv=cv_folds,
                    n_repeats=n_repeats,
                    task="classification",
                    preprocess_factory=StandardScaler,
                    random_state=random_state,
                )
                accuracy_interval = confidence_interval(scores["accuracy"], confidence)
                f1_interval = confidence_interval(scores["f1_macro"], confidence)
                row["accuracy_mean"] = accuracy_interval["mean"]
                row["accuracy_std"] = accuracy_interval["std"]
                row["accuracy_ci"] = accuracy_interval["half_width"]
                row["f1_macro_mean"] = f1_interval["mean"]
                row["f1_macro_std"] = f1_interval["std"]
                row["f1_macro_ci"] = f1_interval["half_width"]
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
    dataset_order = list(dict.fromkeys(results_df["dataset"].astype(str)))
    pivot = pivot.reindex(columns=dataset_order)
    pivot_ci = results_df.pivot(index="model", columns="dataset", values="f1_macro_ci")
    pivot_ci = pivot_ci.reindex(columns=dataset_order)
    complete = pivot.dropna(axis=0, how="any").dropna(axis=1, how="any")

    significance: dict[str, Any] | None = None
    p_matrix: np.ndarray | None = None
    model_order: list[str] = []
    if complete.shape[0] >= 2 and complete.shape[1] >= 2:
        model_order = list(complete.index)
        score_matrix = complete.to_numpy(dtype=float)  # models x datasets
        friedman = friedman_test(score_matrix.T)  # datasets x models
        pairwise = pairwise_wilcoxon(score_matrix.T)
        mean_ranks = np.asarray(friedman["mean_ranks"], dtype=float)
        ranking = pd.DataFrame(
            {
                "mean_rank": mean_ranks,
                "mean_f1_macro": complete.mean(axis=1).to_numpy(),
            },
            index=model_order,
        ).sort_values(["mean_rank", "mean_f1_macro"], ascending=[True, False])
        ranking.index.name = "model"
        p_matrix = np.asarray(pairwise["adjusted_p_values"], dtype=float)
        pair_rows = [
            {
                "model_a": model_order[int(pair["model_a"])],
                "model_b": model_order[int(pair["model_b"])],
                "raw_p": float(pair["raw_p"]),
                "adjusted_p": float(pair["adjusted_p"]),
            }
            for pair in pairwise["pairs"]
        ]
        pd.DataFrame(p_matrix, index=model_order, columns=model_order).to_csv(
            reports_dir / "benchmark_significance.csv"
        )
        nemenyi = nemenyi_critical_difference(mean_ranks, int(friedman["n_datasets"]))
        groups = rank_groups(mean_ranks, nemenyi["critical_difference"])
        significance = {
            "friedman": {
                "statistic": float(friedman["statistic"]),
                "p_value": float(friedman["p_value"]),
                "n_datasets": int(friedman["n_datasets"]),
                "n_models": int(friedman["n_models"]),
            },
            "pairwise_wilcoxon_holm": pair_rows,
            "nemenyi": {
                **nemenyi,
                "groups": [[model_order[index] for index in group] for group in groups],
            },
            "correction": "holm",
            "confidence": confidence,
        }
        write_json(reports_dir / "benchmark_significance.json", significance)
    else:
        ranking = pd.DataFrame(
            {
                "mean_rank": float("nan"),
                "mean_f1_macro": pivot.mean(axis=1),
            }
        ).sort_values("mean_f1_macro", ascending=False)
        ranking.index.name = "model"

    ranking_csv = reports_dir / "benchmark_ranking.csv"
    ranking.to_csv(ranking_csv, index_label="model")

    heatmap_models = list(ranking.index)
    heatmap_datasets = list(pivot.columns)
    heatmap_matrix = pivot.loc[heatmap_models, heatmap_datasets].to_numpy(dtype=float)
    heatmap_path = plot_benchmark_heatmap(
        heatmap_models,
        heatmap_datasets,
        heatmap_matrix,
        figures_dir / "benchmark_f1_heatmap.png",
        title=f"Repeated {cv_folds}x{n_repeats} CV F1 macro",
    )
    figure_paths = {"heatmap": str(heatmap_path)}
    if significance is not None:
        ranks_for_plot = np.asarray(
            [ranking.loc[model, "mean_rank"] for model in model_order], dtype=float
        )
        cd_path = plot_critical_difference(
            model_order,
            ranks_for_plot,
            float(significance["nemenyi"]["critical_difference"]),
            figures_dir / "benchmark_critical_difference.png",
        )
        figure_paths["critical_difference"] = str(cd_path)
    if p_matrix is not None and len(model_order) >= 2:
        significance_path = plot_significance_heatmap(
            model_order,
            p_matrix,
            figures_dir / "benchmark_significance.png",
        )
        figure_paths["significance"] = str(significance_path)

    ranking_rows = [
        [
            str(position + 1),
            str(model),
            f"{ranking.loc[model, 'mean_rank']:.2f}",
            f"{ranking.loc[model, 'mean_f1_macro']:.4f}",
        ]
        for position, model in enumerate(ranking.index)
    ]
    matrix_rows = [
        [str(model)] + [f"{mean:.4f} ± {ci:.4f}" for mean, ci in zip(row, ci_row, strict=True)]
        for model, row, ci_row in zip(
            heatmap_models,
            heatmap_matrix,
            pivot_ci.loc[heatmap_models, heatmap_datasets].to_numpy(dtype=float),
            strict=True,
        )
    ]
    markdown_lines = [
        "# Benchmark: classification models across datasets",
        "",
        f"Datasets: {', '.join(heatmap_datasets)}. "
        f"Repeated {cv_folds}-fold stratified CV with {n_repeats} repeats, "
        f"`StandardScaler` fitted inside each fold, "
        f"{int(confidence * 100)}% confidence intervals, `random_state={random_state}`.",
        "",
    ]
    if significance is not None:
        friedman = significance["friedman"]
        markdown_lines.extend(
            [
                f"Friedman test: chi-square={friedman['statistic']:.4f}, "
                f"p={friedman['p_value']:.4g} "
                f"({friedman['n_datasets']} datasets, {friedman['n_models']} models).",
                "",
                "Pairwise two-sided Wilcoxon with Holm correction is shown in the "
                "significance heatmap (`*` marks adjusted p < 0.05).",
                "",
                f"Nemenyi critical difference: CD={significance['nemenyi']['critical_difference']:.3f} "
                f"(alpha={significance['nemenyi']['alpha']}); models within CD are "
                "connected by bars in the critical-difference diagram.",
                "",
            ]
        )
    markdown_lines.extend(
        [
            "## Ranking (by mean rank across datasets)",
            "",
            _markdown_table(["#", "Model", "Mean rank", "Mean F1 macro"], ranking_rows),
            "",
            "## F1 macro matrix (mean ± 95% CI half-width)",
            "",
            _markdown_table(["Model", *heatmap_datasets], matrix_rows),
            "",
            f"![F1 macro heatmap](figures/{Path(figure_paths['heatmap']).name})",
            "",
        ]
    )
    if "significance" in figure_paths:
        markdown_lines.extend(
            [
                f"![Significance heatmap](figures/{Path(figure_paths['significance']).name})",
                "",
            ]
        )
    if "critical_difference" in figure_paths:
        markdown_lines.extend(
            [
                f"![Critical difference](figures/{Path(figure_paths['critical_difference']).name})",
                "",
            ]
        )
    markdown_path = reports_dir / "benchmark.md"
    markdown_path.write_text("\n".join(markdown_lines), encoding="utf-8")

    summary = {
        "datasets": heatmap_datasets,
        "cv_folds": cv_folds,
        "n_repeats": n_repeats,
        "confidence": confidence,
        "random_state": random_state,
        "results": rows,
        "ranking": ranking.reset_index().to_dict(orient="records"),
        "top_model": str(ranking.index[0]) if len(ranking) else None,
        "significance": significance,
        "figures": figure_paths,
        "results_csv": str(results_csv),
        "ranking_csv": str(ranking_csv),
        "markdown": str(markdown_path),
    }
    write_json(reports_dir / "benchmark_results.json", summary)
    return summary
