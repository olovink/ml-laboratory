from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from itertools import product
from typing import Any, Literal

import numpy as np

from .metrics import classification_metrics, regression_metrics
from .preprocessing import check_y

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


def _subset_rows(X: Any, indices: np.ndarray) -> Any:
    """Index rows of a NumPy array or a pandas DataFrame."""
    return X.iloc[indices] if hasattr(X, "iloc") else X[indices]


def _validate_cv_X(X: Any, allow_non_finite: bool) -> Any:
    if hasattr(X, "iloc"):  # pandas DataFrame
        if len(X) == 0:
            raise ValueError("X must not be empty")
        if not allow_non_finite:
            numeric = np.asarray(X, dtype=float)
            if not np.all(np.isfinite(numeric)):
                raise ValueError("X contains NaN or infinite values")
        return X
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2:
        raise ValueError("X must be a two-dimensional array")
    if arr.shape[0] == 0:
        raise ValueError("X must not be empty")
    if not allow_non_finite and not np.all(np.isfinite(arr)):
        raise ValueError("X contains NaN or infinite values")
    return arr


def cross_validate(
    estimator: Any,
    X: Any,
    y: np.ndarray | list[int] | list[float],
    cv: int = 5,
    task: TaskKind = "classification",
    preprocess_factory: PreprocessFactory = None,
    random_state: int | None = 42,
) -> dict[str, np.ndarray]:
    """Evaluate an estimator with K-fold cross-validation.

    ``preprocess_factory`` is called inside every fold (e.g. ``StandardScaler``)
    so preprocessing is fitted on the fold's training part only, avoiding
    leakage. When a preprocessing factory is supplied, X may be a pandas
    DataFrame (including missing values) that the preprocessor understands;
    otherwise X must be a finite numeric array.

    Returns a dict mapping metric name to per-fold scores.
    """
    X_valid = _validate_cv_X(X, allow_non_finite=preprocess_factory is not None)
    y_arr = check_y(y, n_samples=len(X_valid))
    scores: dict[str, list[float]] = {}
    for train_idx, test_idx in _splits(task, cv, y_arr, random_state):
        X_train = _subset_rows(X_valid, train_idx)
        X_test = _subset_rows(X_valid, test_idx)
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


def repeated_cross_validate(
    estimator: Any,
    X: Any,
    y: np.ndarray | list[int] | list[float],
    cv: int = 5,
    n_repeats: int = 3,
    task: TaskKind = "classification",
    preprocess_factory: PreprocessFactory = None,
    random_state: int | None = 42,
) -> dict[str, np.ndarray]:
    """Run K-fold CV several times with different shuffling seeds.

    Returns a dict mapping metric name to the concatenated per-fold scores
    (length ``cv * n_repeats``); use :func:`ml_lab.stat_tools.confidence_interval`
    for confidence intervals.
    """
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")
    collected: dict[str, list[float]] = {}
    for repeat in range(n_repeats):
        seed = None if random_state is None else int(random_state) + repeat
        scores = cross_validate(
            estimator,
            X,
            y,
            cv=cv,
            task=task,
            preprocess_factory=preprocess_factory,
            random_state=seed,
        )
        for name, values in scores.items():
            collected.setdefault(name, []).extend(float(v) for v in values)
    return {name: np.asarray(values, dtype=float) for name, values in collected.items()}


def grid_search(
    estimator: Any,
    param_grid: dict[str, Sequence[Any]],
    X: Any,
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


def nested_cross_validate(
    estimator: Any,
    param_grid: dict[str, Sequence[Any]],
    X: Any,
    y: np.ndarray | list[int] | list[float],
    outer_cv: int = 5,
    inner_cv: int = 3,
    task: TaskKind = "classification",
    scoring: str | None = None,
    preprocess_factory: PreprocessFactory = None,
    random_state: int | None = 42,
) -> dict[str, Any]:
    """Unbiased estimate: hyperparameter search inside every outer fold.

    For each outer fold, :func:`grid_search` selects parameters with inner CV on
    the outer training part; the selected model is then evaluated once on the
    untouched outer test part. This separates model selection from performance
    estimation.
    """
    X_valid = _validate_cv_X(X, allow_non_finite=preprocess_factory is not None)
    y_arr = check_y(y, n_samples=len(X_valid))
    metric = scoring or ("f1_macro" if task == "classification" else "rmse")
    fold_scores: dict[str, list[float]] = {}
    selected_params: list[dict[str, Any]] = []
    for train_idx, test_idx in _splits(task, outer_cv, y_arr, random_state):
        X_train = _subset_rows(X_valid, train_idx)
        X_test = _subset_rows(X_valid, test_idx)
        y_train, y_test = y_arr[train_idx], y_arr[test_idx]
        search = grid_search(
            estimator,
            param_grid,
            X_train,
            y_train,
            cv=inner_cv,
            task=task,
            scoring=metric,
            preprocess_factory=preprocess_factory,
            random_state=random_state,
        )
        best_params = search["best_params"] or {}
        selected_params.append(dict(best_params))
        model = copy.deepcopy(estimator)
        for name, value in best_params.items():
            setattr(model, name, value)
        preprocessor = preprocess_factory() if preprocess_factory is not None else None
        X_train_t = preprocessor.fit_transform(X_train) if preprocessor is not None else X_train
        X_test_t = preprocessor.transform(X_test) if preprocessor is not None else X_test
        model.fit(X_train_t, y_train)
        predictions = np.asarray(model.predict(X_test_t))
        fold_metrics = (
            classification_metrics(y_test, predictions)
            if task == "classification"
            else regression_metrics(y_test, predictions)
        )
        for name, value in fold_metrics.items():
            fold_scores.setdefault(name, []).append(float(value))
    return {
        "scores": {name: np.asarray(values, dtype=float) for name, values in fold_scores.items()},
        "selected_params": selected_params,
        "scoring": metric,
        "outer_cv": outer_cv,
        "inner_cv": inner_cv,
    }
