from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .linear_model import RidgeRegressionScratch
from .preprocessing import as_2d

STRATEGIES = {"mean", "median", "most_frequent", "constant"}


def _maybe_numeric(arr: np.ndarray) -> np.ndarray:
    try:
        return arr.astype(float)
    except (TypeError, ValueError):
        return arr


def _as_2d_float_allow_nan(X: Any) -> np.ndarray:
    if hasattr(X, "to_numpy"):
        arr = X.to_numpy(dtype=float)
    else:
        arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("X must be a two-dimensional array")
    if arr.shape[0] == 0:
        raise ValueError("X must not be empty")
    if np.isinf(arr).any():
        raise ValueError("X contains infinite values")
    return arr


class SimpleImputerScratch:
    """Replace missing values with a per-column statistic.

    Supports numeric and categorical columns. ``mean``/``median`` coerce the
    observed values to numbers; ``most_frequent`` works for any dtype.
    """

    def __init__(self, strategy: str = "mean", fill_value: Any = None) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}. Available: {sorted(STRATEGIES)}")
        if strategy == "constant" and fill_value is None:
            raise ValueError("fill_value is required for strategy='constant'")
        self.strategy = strategy
        self.fill_value = fill_value
        self.statistics_: np.ndarray | None = None
        self.n_features_in_: int = 0

    def fit(self, X: Any, y: Any = None) -> SimpleImputerScratch:
        arr = as_2d(X)
        statistics: list[Any] = []
        for column_index in range(arr.shape[1]):
            column = arr[:, column_index]
            observed = column[~pd.isna(column)]
            if self.strategy == "constant":
                value: Any = self.fill_value
            elif len(observed) == 0:
                value = np.nan
            elif self.strategy in {"mean", "median"}:
                numeric = pd.to_numeric(pd.Series(observed), errors="coerce").dropna()
                if len(numeric) == 0:
                    value = np.nan
                elif self.strategy == "mean":
                    value = float(numeric.mean())
                else:
                    value = float(numeric.median())
            else:
                counts = pd.Series(observed).value_counts()
                value = counts.index[0]
            statistics.append(value)
        self.statistics_ = np.asarray(statistics, dtype=object)
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        if self.statistics_ is None:
            raise RuntimeError("SimpleImputerScratch is not fitted: call fit first")
        arr = as_2d(X).astype(object).copy()
        if arr.shape[1] != self.n_features_in_:
            raise ValueError("Number of features does not match fit")
        for column_index, value in enumerate(self.statistics_):
            missing = pd.isna(arr[:, column_index])
            arr[missing, column_index] = value
        return _maybe_numeric(arr)

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class IterativeImputerScratch:
    """Round-robin regression imputation for numeric data.

    Each feature with missing values is modelled as a linear function of the
    other features, fitted on rows where that feature is observed. The process
    repeats until convergence or ``max_iter``.
    """

    def __init__(
        self,
        max_iter: int = 10,
        tol: float = 1e-3,
        estimator_factory: Any = None,
    ) -> None:
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        if tol < 0:
            raise ValueError("tol must be non-negative")
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.estimator_factory = estimator_factory or (lambda: RidgeRegressionScratch(alpha=1.0))
        self.initial_: np.ndarray | None = None
        self.n_features_in_: int = 0
        self.n_iter_: int = 0

    def fit(self, X: Any, y: Any = None) -> IterativeImputerScratch:
        arr = _as_2d_float_allow_nan(X)
        initial = np.nanmedian(arr, axis=0)
        if np.isnan(initial).any():
            raise ValueError("Every column needs at least one observed value")
        self.initial_ = initial
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        if self.initial_ is None:
            raise RuntimeError("IterativeImputerScratch is not fitted: call fit first")
        arr = _as_2d_float_allow_nan(X).copy()
        if arr.shape[1] != self.n_features_in_:
            raise ValueError("Number of features does not match fit")
        missing_mask = np.isnan(arr)
        if not missing_mask.any():
            return arr
        for column_index in range(arr.shape[1]):
            rows = missing_mask[:, column_index]
            arr[rows, column_index] = self.initial_[column_index]
        self.n_iter_ = 0
        for iteration in range(self.max_iter):
            previous = arr.copy()
            for column_index in range(arr.shape[1]):
                rows = missing_mask[:, column_index]
                if not rows.any():
                    continue
                other_columns = [i for i in range(arr.shape[1]) if i != column_index]
                estimator = self.estimator_factory()
                estimator.fit(arr[~rows][:, other_columns], arr[~rows, column_index])
                arr[rows, column_index] = estimator.predict(arr[rows][:, other_columns])
            self.n_iter_ = iteration + 1
            if float(np.max(np.abs(arr - previous))) < self.tol:
                break
        return arr

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.fit(X, y).transform(X)
