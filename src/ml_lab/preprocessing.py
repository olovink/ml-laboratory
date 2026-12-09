from __future__ import annotations

import numpy as np


def check_X(X: np.ndarray | list[list[float]] | list[float]) -> np.ndarray:
    """Return X as a finite two-dimensional float array."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("X must be a one-dimensional or two-dimensional array")
    if arr.shape[0] == 0:
        raise ValueError("X must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("X contains NaN or infinite values")
    return arr


def as_2d(X: object) -> np.ndarray:
    """Return X as a two-dimensional array without coercing dtypes.

    Accepts NumPy arrays and pandas DataFrames/Series. Missing values and
    non-numeric dtypes are preserved, so this is suitable for imputers and
    encoders that run before numeric conversion.
    """
    if hasattr(X, "to_numpy"):
        arr = X.to_numpy()  # type: ignore[union-attr]
    else:
        arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("X must be a one-dimensional or two-dimensional array")
    if arr.shape[0] == 0:
        raise ValueError("X must not be empty")
    return arr


def check_y(y: np.ndarray | list[int] | list[float], n_samples: int | None = None) -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError("y must be a one-dimensional array")
    if len(arr) == 0:
        raise ValueError("y must not be empty")
    if n_samples is not None and len(arr) != n_samples:
        raise ValueError(f"X and y have different lengths: {n_samples} != {len(arr)}")
    return arr


def check_X_y(
    X: np.ndarray | list[list[float]], y: np.ndarray | list[int] | list[float]
) -> tuple[np.ndarray, np.ndarray]:
    X_arr = check_X(X)
    y_arr = check_y(y, n_samples=X_arr.shape[0])
    return X_arr, y_arr


class StandardScaler:
    """Standardize features to zero mean and unit variance.

    Fitted only on training data. Features with zero variance are left with
    scale=1, so transform does not create NaNs.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.n_features_in_: int | None = None

    def fit(self, X: np.ndarray | list[list[float]]) -> StandardScaler:
        X_arr = check_X(X)
        self.mean_ = X_arr.mean(axis=0)
        scale = X_arr.std(axis=0)
        scale = np.where(scale == 0.0, 1.0, scale)
        self.scale_ = scale
        self.n_features_in_ = X_arr.shape[1]
        return self

    def transform(self, X: np.ndarray | list[list[float]]) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler is not fitted: call fit first")
        X_arr = check_X(X)
        if X_arr.shape[1] != len(self.mean_):
            raise ValueError("Number of features does not match fit")
        return (X_arr - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray | list[list[float]], y: object = None) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray | list[list[float]]) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler is not fitted: call fit first")
        X_arr = check_X(X)
        return X_arr * self.scale_ + self.mean_


def add_intercept(X: np.ndarray) -> np.ndarray:
    X_arr = check_X(X)
    return np.column_stack([np.ones(X_arr.shape[0]), X_arr])


def softmax(Z: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    Z_arr = np.asarray(Z, dtype=float)
    shifted = Z_arr - np.max(Z_arr, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def sigmoid(Z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    Z_arr = np.asarray(Z, dtype=float)
    out = np.empty_like(Z_arr, dtype=float)
    positive = Z_arr >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-Z_arr[positive]))
    exp_z = np.exp(Z_arr[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out
