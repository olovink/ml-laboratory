from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

AverageKind = Literal["macro", "micro", "weighted", "binary"]


def _check_1d(
    y_true: Sequence[int] | np.ndarray, y_pred: Sequence[int] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    if true.ndim != 1 or pred.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional arrays")
    if len(true) != len(pred):
        raise ValueError("y_true and y_pred have different lengths")
    if len(true) == 0:
        raise ValueError("Cannot compute metrics for an empty array")
    return true, pred


def accuracy_score(y_true: Sequence[int] | np.ndarray, y_pred: Sequence[int] | np.ndarray) -> float:
    true, pred = _check_1d(y_true, y_pred)
    return float(np.mean(true == pred))


def confusion_matrix(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    labels: Sequence[int] | None = None,
) -> np.ndarray:
    true, pred = _check_1d(y_true, y_pred)
    if labels is None:
        label_values = np.unique(np.concatenate([true, pred])).tolist()
    else:
        label_values = list(labels)
    label_to_idx = {label: i for i, label in enumerate(label_values)}
    matrix = np.zeros((len(label_values), len(label_values)), dtype=int)
    for actual, predicted in zip(true, pred, strict=True):
        if actual in label_to_idx and predicted in label_to_idx:
            matrix[label_to_idx[actual], label_to_idx[predicted]] += 1
    return matrix


def _per_class_prf(
    y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    matrix = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    tp = np.diag(matrix)
    predicted_positive = matrix.sum(axis=0)
    actual_positive = matrix.sum(axis=1)
    precision = np.divide(
        tp, predicted_positive, out=np.zeros_like(tp), where=predicted_positive != 0
    )
    recall = np.divide(tp, actual_positive, out=np.zeros_like(tp), where=actual_positive != 0)
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(tp),
        where=denominator != 0,
    )
    support = actual_positive
    return precision, recall, f1, support


def _average(
    values: np.ndarray,
    support: np.ndarray,
    average: AverageKind,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pos_label: int = 1,
    label_values: list[int] | None = None,
) -> float:
    if average == "macro":
        return float(np.mean(values))
    if average == "weighted":
        if support.sum() == 0:
            return 0.0
        return float(np.dot(values, support) / support.sum())
    if average == "micro":
        # Micro precision, recall and F1 coincide for single-label multiclass
        # data; callers dispatch to explicit micro calculations before reaching
        # this helper. Keep a defensive fallback.
        return _micro_prf(y_true, y_pred, "f1")
    if average == "binary":
        labels = (
            label_values
            if label_values is not None
            else sorted(np.unique(np.concatenate([y_true, y_pred])).tolist())
        )
        if pos_label not in labels:
            return 0.0
        idx = labels.index(pos_label)
        return float(values[idx]) if idx < len(values) else 0.0
    raise ValueError(f"Unknown average={average}")


def _labels_from_data(
    y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int] | None
) -> list[int]:
    if labels is not None:
        return list(labels)
    return sorted(np.unique(np.concatenate([y_true, y_pred])).tolist())


def _micro_prf(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    matrix = confusion_matrix(y_true, y_pred).astype(float)
    tp = np.diag(matrix).sum()
    predicted_positive = matrix.sum(axis=0).sum()
    actual_positive = matrix.sum(axis=1).sum()
    if metric == "precision":
        return float(tp / predicted_positive) if predicted_positive else 0.0
    if metric == "recall":
        return float(tp / actual_positive) if actual_positive else 0.0
    if metric == "f1":
        precision = tp / predicted_positive if predicted_positive else 0.0
        recall = tp / actual_positive if actual_positive else 0.0
        return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    raise ValueError(metric)


def precision_score(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    average: AverageKind = "macro",
    labels: Sequence[int] | None = None,
    pos_label: int = 1,
) -> float:
    true, pred = _check_1d(y_true, y_pred)
    if average == "micro":
        return _micro_prf(true, pred, "precision")
    label_values = _labels_from_data(true, pred, labels)
    precision, _, _, support = _per_class_prf(true, pred, label_values)
    return _average(
        precision,
        support,
        average,
        true,
        pred,
        pos_label=pos_label,
        label_values=label_values,
    )


def recall_score(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    average: AverageKind = "macro",
    labels: Sequence[int] | None = None,
    pos_label: int = 1,
) -> float:
    true, pred = _check_1d(y_true, y_pred)
    if average == "micro":
        return _micro_prf(true, pred, "recall")
    label_values = _labels_from_data(true, pred, labels)
    _, recall, _, support = _per_class_prf(true, pred, label_values)
    return _average(
        recall,
        support,
        average,
        true,
        pred,
        pos_label=pos_label,
        label_values=label_values,
    )


def f1_score(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    average: AverageKind = "macro",
    labels: Sequence[int] | None = None,
    pos_label: int = 1,
) -> float:
    true, pred = _check_1d(y_true, y_pred)
    if average == "micro":
        return _micro_prf(true, pred, "f1")
    label_values = _labels_from_data(true, pred, labels)
    _, _, f1, support = _per_class_prf(true, pred, label_values)
    return _average(
        f1, support, average, true, pred, pos_label=pos_label, label_values=label_values
    )


def classification_report(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    target_names: Sequence[str] | None = None,
) -> dict[str, dict[str, float]]:
    true, pred = _check_1d(y_true, y_pred)
    label_values = _labels_from_data(true, pred, None)
    precision, recall, f1, support = _per_class_prf(true, pred, label_values)
    names = list(target_names) if target_names is not None else [str(v) for v in label_values]
    report: dict[str, dict[str, float]] = {}
    for i, name in enumerate(names[: len(label_values)]):
        report[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1-score": float(f1[i]),
            "support": float(support[i]),
        }
    report["accuracy"] = {
        "precision": accuracy_score(true, pred),
        "recall": accuracy_score(true, pred),
        "f1-score": accuracy_score(true, pred),
        "support": float(len(true)),
    }
    report["macro avg"] = {
        "precision": float(np.mean(precision)),
        "recall": float(np.mean(recall)),
        "f1-score": float(np.mean(f1)),
        "support": float(len(true)),
    }
    report["weighted avg"] = {
        "precision": float(np.dot(precision, support) / support.sum()) if support.sum() else 0.0,
        "recall": float(np.dot(recall, support) / support.sum()) if support.sum() else 0.0,
        "f1-score": float(np.dot(f1, support) / support.sum()) if support.sum() else 0.0,
        "support": float(len(true)),
    }
    return report


def classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }


def mean_absolute_error(
    y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray
) -> float:
    true, pred = _check_1d(y_true, y_pred)
    true_f = true.astype(float)
    pred_f = pred.astype(float)
    return float(np.mean(np.abs(true_f - pred_f)))


def mean_squared_error(
    y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray
) -> float:
    true, pred = _check_1d(y_true, y_pred)
    true_f = true.astype(float)
    pred_f = pred.astype(float)
    return float(np.mean((true_f - pred_f) ** 2))


def root_mean_squared_error(
    y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray
) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def r2_score(y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray) -> float:
    true, pred = _check_1d(y_true, y_pred)
    true_f = true.astype(float)
    pred_f = pred.astype(float)
    ss_res = float(np.sum((true_f - pred_f) ** 2))
    ss_tot = float(np.sum((true_f - np.mean(true_f)) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return float(1.0 - ss_res / ss_tot)


def regression_metrics(
    y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray
) -> dict[str, float]:
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "mse": mean_squared_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), with ties receiving their mean rank."""
    values_arr = np.asarray(values, dtype=float)
    order = np.argsort(values_arr, kind="mergesort")
    ranks = np.empty(len(values_arr), dtype=float)
    sorted_values = values_arr[order]
    i = 0
    while i < len(values_arr):
        j = i
        while j + 1 < len(values_arr) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        average_rank = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = average_rank
        i = j + 1
    return ranks


def _binary_roc_auc(y_binary: np.ndarray, scores: np.ndarray) -> float:
    n_pos = int(y_binary.sum())
    n_neg = len(y_binary) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _rankdata(scores)
    return float((ranks[y_binary == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def roc_auc_score(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    average: Literal["macro", "weighted"] = "macro",
) -> float:
    """Area under the ROC curve.

    Binary: ``y_score`` is the score of the positive (larger) class, or a
    two-column probability matrix whose last column is the positive class.
    Multiclass: ``y_score`` must be an (n_samples, n_classes) matrix with
    columns ordered like ``np.unique(y_true)``; one-vs-rest AUCs are averaged.
    """
    y = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)
    if y.ndim != 1:
        raise ValueError("y_true must be one-dimensional")
    if len(y) != len(scores):
        raise ValueError("y_true and y_score have different lengths")
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError("roc_auc_score needs at least two classes")
    if scores.ndim == 2:
        if scores.shape[1] != len(classes):
            raise ValueError("y_score columns must match the number of classes")
        if len(classes) == 2:
            scores = scores[:, 1]
    elif len(classes) > 2:
        raise ValueError("multiclass roc_auc_score requires a probability matrix")
    if len(classes) == 2:
        return _binary_roc_auc((y == classes[-1]).astype(int), scores)
    aucs = np.array(
        [_binary_roc_auc((y == c).astype(int), scores[:, i]) for i, c in enumerate(classes)]
    )
    if average == "weighted":
        weights = np.array([np.mean(y == c) for c in classes])
        valid = np.isfinite(aucs)
        if not np.any(valid):
            return float("nan")
        return float(np.sum(aucs[valid] * weights[valid]) / np.sum(weights[valid]))
    if average == "macro":
        return float(np.nanmean(aucs))
    raise ValueError(f"Unknown average={average}")


def roc_curve(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    pos_label: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute false-positive rate, true-positive rate and thresholds."""
    y = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)
    if y.ndim != 1 or scores.ndim != 1 or len(y) != len(scores):
        raise ValueError("y_true and y_score must be one-dimensional and of equal length")
    if pos_label is None:
        pos_label = int(np.unique(y)[-1])
    y_binary = (y == pos_label).astype(int)
    n_pos = int(y_binary.sum())
    n_neg = len(y_binary) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("roc_curve needs both positive and negative samples")
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_y = y_binary[order]
    tps = np.cumsum(sorted_y)
    fps = np.cumsum(1 - sorted_y)
    tpr = tps / n_pos
    fpr = fps / n_neg
    return (
        np.concatenate([[0.0], fpr]),
        np.concatenate([[0.0], tpr]),
        np.concatenate([[float("inf")], sorted_scores]),
    )


def _proba_matrix(
    y_true: Sequence[int] | np.ndarray, y_proba: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    proba = np.asarray(y_proba, dtype=float)
    if y.ndim != 1:
        raise ValueError("y_true must be one-dimensional")
    classes = np.unique(y)
    if proba.ndim == 1:
        if len(classes) != 2:
            raise ValueError("one-dimensional y_proba is only valid for two classes")
        if len(proba) != len(y):
            raise ValueError("y_true and y_proba have different lengths")
        proba = np.column_stack([1.0 - proba, proba])
    if proba.ndim != 2 or proba.shape != (len(y), len(classes)):
        raise ValueError("y_proba must have shape (n_samples, n_classes) matching y_true")
    return y, proba, classes


def brier_score_loss(
    y_true: Sequence[int] | np.ndarray,
    y_proba: Sequence[float] | np.ndarray,
    pos_label: int | None = None,
) -> float:
    """Brier score for binary probabilities (lower is better)."""
    y, proba, classes = _proba_matrix(y_true, y_proba)
    if len(classes) != 2:
        raise ValueError("brier_score_loss is binary; use probability_scores for multiclass")
    if pos_label is None:
        pos_label = int(classes[-1])
    column = int(np.flatnonzero(classes == pos_label)[0])
    y_binary = (y == pos_label).astype(float)
    return float(np.mean((y_binary - proba[:, column]) ** 2))


def calibration_curve(
    y_true: Sequence[int] | np.ndarray,
    y_proba: Sequence[float] | np.ndarray,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reliability curve: fraction of positives vs mean predicted probability.

    ``y_true`` must be binary (0/1 or boolean) and ``y_proba`` one-dimensional.
    Returns ``(prob_true, prob_pred, counts)`` with empty bins removed.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    y = np.asarray(y_true)
    proba = np.asarray(y_proba, dtype=float)
    if y.ndim != 1 or proba.ndim != 1 or len(y) != len(proba):
        raise ValueError("y_true and y_proba must be one-dimensional and of equal length")
    y_binary = y.astype(float)
    if strategy == "uniform":
        bins = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        bins = np.quantile(proba, np.linspace(0.0, 1.0, n_bins + 1))
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    bin_ids = np.searchsorted(bins[1:-1], proba)
    bin_sums = np.bincount(bin_ids, weights=proba, minlength=n_bins)
    bin_true = np.bincount(bin_ids, weights=y_binary, minlength=n_bins)
    bin_total = np.bincount(bin_ids, minlength=n_bins).astype(float)
    nonzero = bin_total != 0
    prob_true = bin_true[nonzero] / bin_total[nonzero]
    prob_pred = bin_sums[nonzero] / bin_total[nonzero]
    return prob_true, prob_pred, bin_total[nonzero]


def expected_calibration_error(
    y_true: Sequence[int] | np.ndarray,
    y_proba: Sequence[float] | np.ndarray,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> float:
    """Weighted gap between confidence and accuracy (ECE)."""
    prob_true, prob_pred, counts = calibration_curve(
        y_true, y_proba, n_bins=n_bins, strategy=strategy
    )
    total = counts.sum()
    if total == 0:
        return float("nan")
    return float(np.sum(counts / total * np.abs(prob_true - prob_pred)))


def probability_scores(
    y_true: Sequence[int] | np.ndarray,
    y_proba: Sequence[float] | np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Macro one-vs-rest Brier score and expected calibration error."""
    y, proba, classes = _proba_matrix(y_true, y_proba)
    brier_scores: list[float] = []
    calibration_errors: list[float] = []
    for column, class_value in enumerate(classes):
        y_binary = (y == class_value).astype(float)
        brier_scores.append(float(np.mean((y_binary - proba[:, column]) ** 2)))
        prob_true, prob_pred, counts = calibration_curve(y_binary, proba[:, column], n_bins=n_bins)
        total = counts.sum()
        calibration_errors.append(
            float(np.sum(counts / total * np.abs(prob_true - prob_pred))) if total else 0.0
        )
    return {
        "brier": float(np.mean(brier_scores)),
        "ece": float(np.mean(calibration_errors)),
    }


def clustering_metrics(
    X: np.ndarray, labels: np.ndarray, true_labels: np.ndarray | None = None
) -> dict[str, float]:
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    X_arr = np.asarray(X, dtype=float)
    labels_arr = np.asarray(labels)
    result: dict[str, float] = {}
    if len(np.unique(labels_arr)) > 1 and len(np.unique(labels_arr)) < len(labels_arr):
        result["silhouette"] = float(silhouette_score(X_arr, labels_arr))
    else:
        result["silhouette"] = float("nan")
    if true_labels is not None:
        result["adjusted_rand"] = float(adjusted_rand_score(np.asarray(true_labels), labels_arr))
    return result
