from __future__ import annotations

import numpy as np

from .preprocessing import check_X


def _squared_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances, shape (n_samples, n_centers)."""
    return np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)


def _assign(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return np.argmin(_squared_distances(X, centers), axis=1).astype(int)


def _kmeans_plus_plus(X: np.ndarray, n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    n_samples = len(X)
    first_idx = int(rng.integers(0, n_samples))
    centers = [X[first_idx].copy()]
    while len(centers) < n_clusters:
        current_centers = np.vstack(centers)
        closest_dist_sq = np.min(_squared_distances(X, current_centers), axis=1)
        total = float(closest_dist_sq.sum())
        if total == 0.0 or not np.isfinite(total):
            centers.append(X[int(rng.integers(0, n_samples))].copy())
        else:
            probabilities = closest_dist_sq / total
            next_idx = int(rng.choice(n_samples, p=probabilities))
            centers.append(X[next_idx].copy())
    return np.vstack(centers)


class KMeansScratch:
    """K-means clustering with k-means++ initialization and multiple restarts."""

    def __init__(
        self,
        n_clusters: int = 8,
        max_iter: int = 300,
        n_init: int = 10,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        if not isinstance(n_clusters, int) or n_clusters < 1:
            raise ValueError("n_clusters must be a positive integer")
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        if n_init < 1:
            raise ValueError("n_init must be >= 1")
        if tol < 0:
            raise ValueError("tol must be non-negative")
        self.n_clusters = n_clusters
        self.max_iter = int(max_iter)
        self.n_init = int(n_init)
        self.tol = float(tol)
        self.random_state = random_state
        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float | None = None
        self.n_iter_: int = 0
        self.n_features_in_: int = 0

    def _run_once(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        n_samples = len(X)
        centers = _kmeans_plus_plus(X, self.n_clusters, rng)
        labels = np.zeros(n_samples, dtype=int)
        n_iter = 0
        for iteration in range(self.max_iter):
            n_iter = iteration + 1
            labels = _assign(X, centers)
            new_centers = centers.copy()
            closest_dist_sq = np.min(_squared_distances(X, centers), axis=1)
            for cluster_idx in range(self.n_clusters):
                mask = labels == cluster_idx
                if np.any(mask):
                    new_centers[cluster_idx] = X[mask].mean(axis=0)
                else:
                    # Re-seed empty clusters at the currently worst-served point.
                    new_centers[cluster_idx] = X[int(np.argmax(closest_dist_sq))].copy()
            shift = float(np.max(np.linalg.norm(new_centers - centers, axis=1)))
            centers = new_centers
            if shift <= self.tol:
                break
        labels = _assign(X, centers)
        distances_sq = _squared_distances(X, centers)
        inertia = float(np.sum(np.min(distances_sq, axis=1)))
        return centers, labels, inertia, n_iter

    def fit(self, X: np.ndarray | list[list[float]], y: object = None) -> KMeansScratch:
        X_arr = check_X(X)
        if self.n_clusters > len(X_arr):
            raise ValueError("n_clusters must not exceed n_samples")
        rng = np.random.default_rng(self.random_state)
        self.n_features_in_ = X_arr.shape[1]
        best_centers: np.ndarray | None = None
        best_labels: np.ndarray | None = None
        best_inertia = float("inf")
        best_n_iter = 0
        for _ in range(self.n_init):
            centers, labels, inertia, n_iter = self._run_once(X_arr, rng)
            if inertia < best_inertia:
                best_centers = centers
                best_labels = labels
                best_inertia = inertia
                best_n_iter = n_iter
        assert best_centers is not None and best_labels is not None
        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = float(best_inertia)
        self.n_iter_ = int(best_n_iter)
        return self

    def predict(self, X: np.ndarray | list[list[float]]) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        X_arr = check_X(X)
        return _assign(X_arr, self.cluster_centers_)

    def transform(self, X: np.ndarray | list[list[float]]) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        X_arr = check_X(X)
        return np.sqrt(_squared_distances(X_arr, self.cluster_centers_))

    def fit_predict(self, X: np.ndarray | list[list[float]], y: object = None) -> np.ndarray:
        return self.fit(X).predict(X)
