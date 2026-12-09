from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from itertools import product
from typing import Any, Literal

import numpy as np

from .metrics import classification_metrics, regression_metrics
from .preprocessing import check_X, check_y

TaskKind = Literal["classification", "regression"]
PreprocessFactory = Callable[[], Any] | None


class KFold:
    """K-fold splitter with optional shuffling."""

    def __init__(
        self, n_splits: int = 5, shuffle: bool = True, random_state: int | None = None
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = int(n_splits)
        self.shuffle = bool(shuffle)
        self.random_state = random_state

    def split(self, n_samples: int) -> list[tuple[np.ndarray, np.ndarray]]:
        if n_samples < self.n_splits:
            raise ValueError("n_samples must be >= n_splits")
        indices = np.arange(n_samples)
        if self.shuffle:
            np.random.default_rng(self.random_state).shuffle(indices)
        folds = [fold for fold in np.array_split(indices, self.n_splits) if len(fold)]
        splits: list[tuple[np.ndarray, np.ndarray]] = []
        for i in range(len(folds)):
            test_idx = np.sort(folds[i])
            train_idx = np.sort(np.concatenate([folds[j] for j in range(len(folds)) if j != i]))
            splits.append((train_idx, test_idx))
        return splits


class StratifiedKFold:
    """K-fold splitter that keeps class proportions in every fold."""

    def __init__(
        self, n_splits: int = 5, shuffle: bool = True, random_state: int | None = None
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = int(n_splits)
        self.shuffle = bool(shuffle)
        self.random_state = random_state

    def split(self, y: np.ndarray | Sequence[int]) -> list[tuple[np.ndarray, np.ndarray]]:
        y_arr = np.asarray(y)
        if y_arr.ndim != 1:
            raise ValueError("y must be a one-dimensional array")
        if len(y_arr) < self.n_splits:
            raise ValueError("n_samples must be >= n_splits")
        rng = np.random.default_rng(self.random_state)
        folds: list[list[int]] = [[] for _ in range(self.n_splits)]
        for class_value in np.unique(y_arr):
            class_indices = np.flatnonzero(y_arr == class_value)
            if self.shuffle:
                rng.shuffle(class_indices)
            for position, index in enumerate(class_indices):
                folds[position % self.n_splits].append(int(index))
        splits: list[tuple[np.ndarray, np.ndarray]] = []
        for i in range(self.n_splits):
            test_idx = np.sort(np.asarray(folds[i], dtype=int))
            train_idx = np.sort(
                np.concatenate(
                    [np.asarray(folds[j], dtype=int) for j in range(self.n_splits) if j != i]
                )
            )
            splits.append((train_idx, test_idx))
        return splits


def _splits(
    task: TaskKind, cv: int, y: np.ndarray, random_state: int | None
) -> list[tuple[np.ndarray, np.ndarray]]:
    if task == "classification":
        return StratifiedKFold(n_splits=cv, random_state=random_state).split(y)
    if task == "regression":
        return KFold(n_splits=cv, random_state=random_state).split(len(y))
    raise ValueError(f"Unknown task: {task}")


def cross_validate(
    estimator: Any,
    X: np.ndarray | list[list[float]],
    y: np.ndarray | list[int] | list[float],
    cv: int = 5,
    task: TaskKind = "classification",
    preprocess_factory: PreprocessFactory = None,
    random_state: int | None = 42,
) -> dict[str, np.ndarray]:
    """Evaluate an estimator with K-fold cross-validation.

    ``preprocess_factory`` is called inside every fold (e.g. ``StandardScaler``)
    so preprocessing is fitted on the fold's training part only, avoiding
    leakage.

    Returns a dict mapping metric name to per-fold scores.
    """
    X_arr = check_X(X)
    y_arr = check_y(y, n_samples=len(X_arr))
    scores: dict[str, list[float]] = {}
    for train_idx, test_idx in _splits(task, cv, y_arr, random_state):
        X_train, X_test = X_arr[train_idx], X_arr[test_idx]
        y_train, y_test = y_arr[train_idx], y_arr[test_idx]
        if preprocess_factory is not None:
            preprocessor = preprocess_factory()
            X_train = preprocessor.fit_transform(X_train)
            X_test = preprocessor.transform(X_test)
        model = copy.deepcopy(estimator)
        model.fit(X_train, y_train)
        predictions = np.asarray(model.predict(X_test))
        fold_metrics = (
            classification_metrics(y_test, predictions)
            if task == "classification"
            else regression_metrics(y_test, predictions)
        )
        for name, value in fold_metrics.items():
            scores.setdefault(name, []).append(float(value))
    return {name: np.asarray(values, dtype=float) for name, values in scores.items()}


def grid_search(
    estimator: Any,
    param_grid: dict[str, Sequence[Any]],
    X: np.ndarray | list[list[float]],
    y: np.ndarray | list[int] | list[float],
    cv: int = 5,
    task: TaskKind = "classification",
    scoring: str | None = None,
    preprocess_factory: PreprocessFactory = None,
    random_state: int | None = 42,
) -> dict[str, Any]:
    """Exhaustive hyperparameter search with cross-validation.

    Returns best parameters, best score and one row per parameter combination.
    """
    if not param_grid:
        raise ValueError("param_grid must not be empty")
    metric = scoring or ("f1_macro" if task == "classification" else "rmse")
    maximize = task == "classification"
    keys = list(param_grid)
    results: list[dict[str, Any]] = []
    best_params: dict[str, Any] | None = None
    best_score = -float("inf") if maximize else float("inf")
    for values in product(*(param_grid[key] for key in keys)):
        params = dict(zip(keys, values, strict=True))
        candidate = copy.deepcopy(estimator)
        for name, value in params.items():
            setattr(candidate, name, value)
        fold_scores = cross_validate(
            candidate,
            X,
            y,
            cv=cv,
            task=task,
            preprocess_factory=preprocess_factory,
            random_state=random_state,
        )
        mean = float(np.mean(fold_scores[metric]))
        std = float(np.std(fold_scores[metric]))
        results.append({"params": params, f"mean_{metric}": mean, f"std_{metric}": std})
        better = mean > best_score if maximize else mean < best_score
        if better:
            best_score = mean
            best_params = params
    return {
        "best_params": best_params,
        "best_score": float(best_score),
        "scoring": metric,
        "results": results,
    }
