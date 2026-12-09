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
        shown = np.divide(
            matrix_arr, row_sums, out=np.zeros_like(matrix_arr), where=row_sums != 0
        )
    else:
        shown = matrix_arr
    fig, ax = plt.subplots(
        figsize=(max(5, 0.45 * len(labels) + 3), max(4, 0.45 * len(labels) + 3))
    )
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
    ax.scatter(
        true, pred, alpha=0.65, color="#4C78A8", edgecolor="white", linewidth=0.3
    )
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
    ax.scatter(
        pred, residuals, alpha=0.65, color="#4C78A8", edgecolor="white", linewidth=0.3
    )
    ax.axhline(0.0, color="#E15759", linestyle="--")
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Residual (truth - prediction)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_loss(
    loss_history: list[float], output_path: Path, title: str = "Loss per epoch"
) -> Path:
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
        from sklearn.decomposition import PCA

        X_2d = PCA(n_components=2, random_state=42).fit_transform(X_arr)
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
