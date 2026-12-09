from __future__ import annotations

import numpy as np
from scipy import stats


def confidence_interval(
    values: np.ndarray | list[float], confidence: float = 0.95
) -> dict[str, float]:
    """Student-t confidence interval for the mean of ``values``."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    mean = float(arr.mean()) if n else float("nan")
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    if n > 1:
        sem = std / np.sqrt(n)
        critical = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
        half_width = critical * sem
    else:
        half_width = float("nan")
    return {
        "mean": mean,
        "std": std,
        "half_width": float(half_width),
        "low": mean - half_width,
        "high": mean + half_width,
        "n": float(n),
        "confidence": float(confidence),
    }


def friedman_test(scores: np.ndarray) -> dict[str, object]:
    """Friedman test for comparing models over multiple datasets.

    ``scores`` has shape (n_datasets, n_models): one score per model per
    dataset (higher is better, e.g. mean CV F1 macro).
    """
    matrix = np.asarray(scores, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("scores must be a two-dimensional array")
    n_datasets, n_models = matrix.shape
    if n_datasets < 2 or n_models < 2:
        raise ValueError("friedman_test needs at least 2 datasets and 2 models")
    ranks = stats.rankdata(matrix, axis=1)
    # rankdata ranks ascending; invert so a higher score gets a better (lower) rank.
    ranks = n_models + 1 - ranks
    mean_ranks = ranks.mean(axis=0)
    statistic = (
        12.0
        * n_datasets
        / (n_models * (n_models + 1))
        * (float(np.sum(mean_ranks**2)) - n_models * (n_models + 1) ** 2 / 4.0)
    )
    p_value = float(stats.chi2.sf(statistic, df=n_models - 1))
    return {
        "statistic": float(statistic),
        "p_value": p_value,
        "mean_ranks": mean_ranks,
        "n_datasets": int(n_datasets),
        "n_models": int(n_models),
    }


def holm_bonferroni(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Holm step-down correction, monotone and capped at 1."""
    values = np.asarray(p_values, dtype=float)
    m = len(values)
    adjusted = np.empty(m, dtype=float)
    order = np.argsort(values)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, float(m - rank) * float(values[index]))
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def pairwise_wilcoxon(scores: np.ndarray, correction: str = "holm") -> dict[str, object]:
    """Pairwise two-sided Wilcoxon signed-rank tests.

    ``scores`` has shape (n_datasets, n_models), the same layout as for
    :func:`friedman_test`. Returns raw and corrected p-value matrices plus one
    row per model pair. Datasets are the paired observations.
    """
    matrix = np.asarray(scores, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("scores must be a two-dimensional array")
    n_datasets, n_models = matrix.shape
    if n_datasets < 2 or n_models < 2:
        raise ValueError("pairwise_wilcoxon needs at least 2 datasets and 2 models")
    raw_p = np.full((n_models, n_models), np.nan)
    pairs: list[tuple[int, int]] = []
    raw_values: list[float] = []
    for i in range(n_models):
        for j in range(i + 1, n_models):
            differences = matrix[:, i] - matrix[:, j]
            if np.allclose(differences, 0.0):
                p_value = 1.0
            else:
                p_value = float(
                    stats.wilcoxon(matrix[:, i], matrix[:, j], zero_method="wilcox").pvalue
                )
            if not np.isfinite(p_value):
                p_value = 1.0
            pairs.append((i, j))
            raw_values.append(p_value)
            raw_p[i, j] = p_value
            raw_p[j, i] = p_value

    if correction == "holm":
        adjusted_values = holm_bonferroni(np.asarray(raw_values))
    elif correction == "none":
        adjusted_values = np.asarray(raw_values)
    else:
        raise ValueError(f"Unknown correction: {correction}")

    adjusted_p = np.full((n_models, n_models), np.nan)
    pair_rows: list[dict[str, float]] = []
    for (i, j), raw, adjusted in zip(pairs, raw_values, adjusted_values, strict=True):
        adjusted_p[i, j] = float(adjusted)
        adjusted_p[j, i] = float(adjusted)
        pair_rows.append(
            {
                "model_a": i,
                "model_b": j,
                "raw_p": float(raw),
                "adjusted_p": float(adjusted),
            }
        )
    return {
        "raw_p_values": raw_p,
        "adjusted_p_values": adjusted_p,
        "pairs": pair_rows,
        "correction": correction,
    }


def nemenyi_critical_difference(
    mean_ranks: np.ndarray | list[float],
    n_datasets: int,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Critical difference for the Nemenyi post-hoc test after Friedman.

    Models whose mean ranks differ by at most the critical difference are not
    significantly different at level ``alpha``.
    """
    ranks = np.asarray(mean_ranks, dtype=float)
    n_models = len(ranks)
    if n_models < 2:
        raise ValueError("nemenyi_critical_difference needs at least 2 models")
    if n_datasets < 2:
        raise ValueError("nemenyi_critical_difference needs at least 2 datasets")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    q_alpha = float(stats.studentized_range.ppf(1.0 - alpha, n_models, np.inf) / np.sqrt(2.0))
    critical_difference = q_alpha * np.sqrt(n_models * (n_models + 1) / (6.0 * n_datasets))
    return {
        "critical_difference": float(critical_difference),
        "q_alpha": q_alpha,
        "alpha": float(alpha),
        "n_datasets": int(n_datasets),
        "n_models": int(n_models),
    }


def rank_groups(
    mean_ranks: np.ndarray | list[float], critical_difference: float
) -> list[list[int]]:
    """Maximal groups of models whose ranks differ by <= critical difference."""
    ranks = np.asarray(mean_ranks, dtype=float)
    order = np.argsort(ranks, kind="stable")
    n_models = len(order)
    groups: list[list[int]] = []
    for start in range(n_models):
        end = start
        while (
            end + 1 < n_models
            and ranks[order[end + 1]] - ranks[order[start]] <= critical_difference
        ):
            end += 1
        if end > start:
            group = sorted(int(index) for index in order[start : end + 1])
            if group not in groups:
                groups.append(group)
    return groups
