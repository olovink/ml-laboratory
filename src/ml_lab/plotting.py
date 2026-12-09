from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_metric_comparison(
    results: list[dict[str, Any]],
    metric: str,
    output_path: Path,
    title: str | None = None,
    higher_is_better: bool = True,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        row
        for row in results
        if isinstance(row.get(metric), int | float) and np.isfinite(float(row[metric]))
    ]
    rows.sort(key=lambda row: float(row[metric]), reverse=higher_is_better)
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(rows) + 4), 5))
    if not rows:
        ax.text(0.5, 0.5, f"No values for {metric}", ha="center", va="center")
        ax.axis("off")
    else:
        names = [str(row.get("model", row.get("name", "model"))) for row in rows]
        values = [float(row[metric]) for row in rows]
        colors = ["#4C78A8"] * len(rows)
        if rows:
            colors[0] = "#59A14F" if higher_is_better else "#F28E2B"
        ax.barh(names[::-1], values[::-1], color=colors[::-1])
        ax.set_xlabel(metric)
        ax.set_title(title or f"Model comparison: {metric}")
        for i, value in enumerate(values[::-1]):
            ax.text(value, i, f" {value:.4g}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    matrix: np.ndarray,
    labels: list[str],
    output_path: Path,
    title: str = "Confusion matrix",
    normalize: bool = False,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix_arr = np.asarray(matrix, dtype=float)
    if normalize:
        row_sums = matrix_arr.sum(axis=1, keepdims=True)
        shown = np.divide(matrix_arr, row_sums, out=np.zeros_like(matrix_arr), where=row_sums != 0)
    else:
        shown = matrix_arr
    fig, ax = plt.subplots(figsize=(max(5, 0.45 * len(labels) + 3), max(4, 0.45 * len(labels) + 3)))
    image = ax.imshow(shown, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Ground truth")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, shrink=0.8)
    threshold = shown.max() / 2.0 if shown.size else 0.0
    for i in range(shown.shape[0]):
        for j in range(shown.shape[1]):
            text = f"{shown[i, j]:.2f}" if normalize else f"{int(matrix_arr[i, j])}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if shown[i, j] > threshold else "black",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_regression_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    title: str = "Truth vs prediction",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(true, pred, alpha=0.65, color="#4C78A8", edgecolor="white", linewidth=0.3)
    low = float(min(true.min(), pred.min()))
    high = float(max(true.max(), pred.max()))
    ax.plot(
        [low, high],
        [low, high],
        color="#E15759",
        linestyle="--",
        label="perfect prediction",
    )
    ax.set_xlabel("True value")
    ax.set_ylabel("Prediction")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    title: str = "Model residuals",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    residuals = true - pred
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(pred, residuals, alpha=0.65, color="#4C78A8", edgecolor="white", linewidth=0.3)
    ax.axhline(0.0, color="#E15759", linestyle="--")
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Residual (truth - prediction)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_loss(loss_history: list[float], output_path: Path, title: str = "Loss per epoch") -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(loss_history, color="#4C78A8")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_clustering(
    X: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    title: str = "Clusters",
    true_labels: np.ndarray | None = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    X_arr = np.asarray(X, dtype=float)
    if X_arr.shape[1] > 2:
        from .decomposition import PCAScratch

        X_2d = PCAScratch(n_components=2).fit_transform(X_arr)
        x_label = "PC1"
        y_label = "PC2"
    else:
        X_2d = X_arr[:, :2]
        x_label = "x1"
        y_label = "x2"
    if true_labels is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].scatter(X_2d[:, 0], X_2d[:, 1], c=true_labels, cmap="tab10", s=18)
        axes[0].set_title("True labels")
        axes[1].scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap="tab10", s=18)
        axes[1].set_title("Predicted clusters")
        for ax in axes:
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
    else:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap="tab10", s=18)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_calibration_curves(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    classes: list[str],
    output_path: Path,
    title: str = "Calibration (reliability) curves",
    n_bins: int = 10,
) -> Path:
    from .metrics import calibration_curve, probability_scores

    output_path.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y_true)
    scores = np.asarray(y_scores, dtype=float)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], color="#9E9E9E", linestyle="--", label="perfectly calibrated")
    for column, class_value in enumerate(np.unique(y)):
        y_binary = (y == class_value).astype(float)
        prob_true, prob_pred, _ = calibration_curve(y_binary, scores[:, column], n_bins=n_bins)
        name = classes[column] if column < len(classes) else str(class_value)
        ax.plot(prob_pred, prob_true, marker="o", label=str(name))
    scores_summary = probability_scores(y, scores, n_bins=n_bins)
    ax.set_title(
        f"{title}\nmacro Brier={scores_summary['brier']:.3f}, macro ECE={scores_summary['ece']:.3f}"
    )
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_critical_difference(
    models: list[str],
    mean_ranks: np.ndarray,
    critical_difference: float,
    output_path: Path,
    title: str = "Critical difference (Nemenyi post-hoc after Friedman)",
) -> Path:
    from .stat_tools import rank_groups

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ranks = np.asarray(mean_ranks, dtype=float)
    order = np.argsort(ranks, kind="stable")
    n_models = len(order)
    groups = rank_groups(ranks, critical_difference)
    fig, ax = plt.subplots(figsize=(12, max(4.5, 0.38 * n_models + 2.2)))
    ax.set_xlim(0.5, n_models + 0.5)
    ax.set_ylim(-len(groups) - 1.5, n_models + 1.0)
    ax.invert_yaxis()
    ax.hlines(0, 1, n_models, color="black")
    for tick in range(1, n_models + 1):
        ax.vlines(tick, -0.12, 0.12, color="black")
        ax.text(tick, -0.4, str(tick), ha="center", va="center", fontsize=8)
    for position, model_index in enumerate(order):
        row = position + 1
        ax.text(
            0.45,
            row,
            models[model_index],
            ha="right",
            va="center",
            fontsize=8,
            clip_on=False,
        )
        ax.plot(ranks[model_index], row, marker="o", color="#4C78A8")
        ax.hlines(
            row,
            ranks[model_index],
            0.5,
            color="#DDDDDD",
            linewidth=0.7,
            zorder=0,
        )
    for level, group in enumerate(groups):
        y = n_models + 1.0 + level
        low = float(min(ranks[index] for index in group))
        high = float(max(ranks[index] for index in group))
        ax.hlines(y, low, high, linewidth=4, color="#E15759")
    if critical_difference < n_models:
        ax.hlines(
            n_models + 0.5,
            n_models - critical_difference,
            n_models,
            color="black",
            linewidth=1.5,
        )
        ax.text(
            n_models - critical_difference / 2.0,
            n_models + 0.25,
            f"CD={critical_difference:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_title(title)
    ax.axis("off")
    fig.subplots_adjust(left=0.28, top=0.92, bottom=0.05)
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_significance_heatmap(
    models: list[str],
    p_matrix: np.ndarray,
    output_path: Path,
    alpha: float = 0.05,
    title: str = "Pairwise Wilcoxon (Holm-adjusted p)",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(p_matrix, dtype=float)
    n_models = len(models)
    values = -np.log10(np.clip(matrix, 1e-12, 1.0))
    np.fill_diagonal(values, 0.0)
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * n_models + 3), max(5, 0.55 * n_models + 2)))
    image = ax.imshow(values, cmap="magma", vmin=0.0)
    ax.set_xticks(range(n_models), labels=models, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n_models), labels=models, fontsize=8)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, shrink=0.8, label="-log10(adjusted p)")
    threshold = float(np.nanmax(values)) / 2.0
    for i in range(n_models):
        for j in range(n_models):
            if i == j or not np.isfinite(matrix[i, j]):
                continue
            p_value = float(matrix[i, j])
            text = "<.001" if p_value < 0.001 else f"{p_value:.3f}"
            marker = "*" if p_value < alpha else ""
            ax.text(
                j,
                i,
                text + marker,
                ha="center",
                va="center",
                fontsize=6,
                color="white" if values[i, j] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_roc_curves(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    classes: list[str],
    output_path: Path,
    title: str = "ROC curves (one-vs-rest)",
) -> Path:
    from .metrics import roc_auc_score, roc_curve

    output_path.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y_true)
    scores = np.asarray(y_scores, dtype=float)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    if scores.shape[1] == 2:
        positive = 1
        fpr, tpr, _ = roc_curve(y, scores[:, positive], pos_label=np.unique(y)[-1])
        auc = roc_auc_score(y, scores)
        ax.plot(fpr, tpr, color="#4C78A8", label=f"{classes[-1]} (AUC={auc:.3f})")
    else:
        for i, class_name in enumerate(classes):
            y_binary = (y == np.unique(y)[i]).astype(int)
            fpr, tpr, _ = roc_curve(y_binary, scores[:, i], pos_label=1)
            auc = roc_auc_score(y_binary, scores[:, i])
            ax.plot(fpr, tpr, label=f"{class_name} (AUC={auc:.3f})")
        macro_auc = roc_auc_score(y, scores)
        ax.set_title(f"{title}\nmacro AUC={macro_auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#9E9E9E", linestyle="--", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    if scores.shape[1] == 2:
        ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_k_sweep(
    k_values: list[int],
    inertia: list[float],
    silhouette: list[float],
    output_path: Path,
    chosen_k: int,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(k_values, inertia, marker="o", color="#4C78A8")
    axes[0].set_title("Elbow: inertia vs k")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia")
    axes[1].plot(k_values, silhouette, marker="o", color="#59A14F")
    axes[1].set_title("Silhouette vs k")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette")
    for ax in axes:
        ax.axvline(chosen_k, color="#E15759", linestyle="--", label=f"chosen k={chosen_k}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_benchmark_heatmap(
    models: list[str],
    datasets: list[str],
    values: np.ndarray,
    output_path: Path,
    title: str = "Cross-validated F1 macro",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(values, dtype=float)
    fig, ax = plt.subplots(
        figsize=(max(6, 1.2 * len(datasets) + 3), max(5, 0.45 * len(models) + 2))
    )
    image = ax.imshow(matrix, cmap="viridis", vmin=np.nanmin(matrix), vmax=np.nanmax(matrix))
    ax.set_xticks(range(len(datasets)), labels=datasets)
    ax.set_yticks(range(len(models)), labels=models, fontsize=8)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, shrink=0.8)
    threshold = (np.nanmin(matrix) + np.nanmax(matrix)) / 2.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i, j]):
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:.3f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if matrix[i, j] < threshold else "black",
                )
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path
