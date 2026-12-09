from __future__ import annotations

import numpy as np

from .base import BaseClassifier, BaseRegressor


def _check_k(k: int) -> int:
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    return k


def _euclidean_distances(X: np.ndarray, query: np.ndarray) -> np.ndarray:
    return np.linalg.norm(X - query, axis=1)


class KNNClassifierScratch(BaseClassifier):
    """k-nearest neighbors classifier with uniform voting."""

    def __init__(self, k: int = 3) -> None:
        self.k = _check_k(k)
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None  # integer class ids
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNNClassifierScratch:
        X_arr, y_arr = self._validate_X_y(X, y)
        classes, y_idx = np.unique(y_arr, return_inverse=True)
        self.classes_ = classes
        self.X_train_ = X_arr.copy()
        self.y_train_ = y_idx.astype(int)
        return self

    def _neighbor_ids(self, query: np.ndarray, k_eff: int) -> np.ndarray:
        assert self.X_train_ is not None
        distances = _euclidean_distances(self.X_train_, query)
        return np.argsort(distances, kind="stable")[:k_eff]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.X_train_ is None or self.y_train_ is None or self.classes_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        X_arr = self._validate_X(X)
        n_classes = len(self.classes_)
        k_eff = min(self.k, len(self.X_train_))
        probabilities = np.zeros((X_arr.shape[0], n_classes), dtype=float)
        for i, query in enumerate(X_arr):
            neighbor_ids = self._neighbor_ids(query, k_eff)
            counts = np.bincount(
                self.y_train_[neighbor_ids], minlength=n_classes
            ).astype(float)
            probabilities[i, :] = counts / counts.sum()
        return probabilities

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]


class KNNRegressorScratch(BaseRegressor):
    """k-nearest neighbors regressor with uniform averaging."""

    def __init__(self, k: int = 3) -> None:
        self.k = _check_k(k)
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNNRegressorScratch:
        X_arr, y_arr = self._validate_X_y(X, y)
        self.X_train_ = X_arr.copy()
        self.y_train_ = np.asarray(y_arr, dtype=float).copy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.X_train_ is None or self.y_train_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        X_arr = self._validate_X(X)
        k_eff = min(self.k, len(self.X_train_))
        predictions = np.zeros(X_arr.shape[0], dtype=float)
        for i, query in enumerate(X_arr):
            distances = _euclidean_distances(self.X_train_, query)
            neighbor_ids = np.argsort(distances, kind="stable")[:k_eff]
            predictions[i] = float(np.mean(self.y_train_[neighbor_ids]))
        return predictions
