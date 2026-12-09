from __future__ import annotations

import numpy as np

from .preprocessing import check_X


class PCAScratch:
    """Principal Component Analysis via singular value decomposition.

    The data is centered but not scaled; standardize first when features have
    different units. Components are sorted by explained variance.
    """

    def __init__(self, n_components: int | None = None) -> None:
        if n_components is not None and n_components < 1:
            raise ValueError("n_components must be >= 1 or None")
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.singular_values_: np.ndarray | None = None
        self.n_features_in_: int = 0

    def fit(self, X: np.ndarray | list[list[float]]) -> PCAScratch:
        X_arr = check_X(X)
        n_samples, n_features = X_arr.shape
        n_components = self.n_components or min(n_samples, n_features)
        if n_components > min(n_samples, n_features):
            raise ValueError("n_components cannot exceed min(n_samples, n_features)")
        self.mean_ = X_arr.mean(axis=0)
        centered = X_arr - self.mean_
        _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
        variance = (singular_values**2) / max(n_samples - 1, 1)
        total_variance = float(variance.sum())
        self.components_ = vt[:n_components]
        self.explained_variance_ = variance[:n_components]
        self.explained_variance_ratio_ = (
            self.explained_variance_ / total_variance
            if total_variance > 0.0
            else np.zeros(n_components, dtype=float)
        )
        self.singular_values_ = singular_values[:n_components]
        self.n_features_in_ = n_features
        return self

    def transform(self, X: np.ndarray | list[list[float]]) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCAScratch is not fitted: call fit first")
        X_arr = check_X(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError("Number of features does not match fit")
        return (X_arr - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray | list[list[float]]) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray | list[list[float]]) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCAScratch is not fitted: call fit first")
        Z = np.asarray(X, dtype=float)
        if Z.ndim != 2 or Z.shape[1] != len(self.components_):
            raise ValueError("X must have shape (n_samples, n_components)")
        return Z @ self.components_ + self.mean_
