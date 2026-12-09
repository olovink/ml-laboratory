from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import BaseClassifier, BaseRegressor


@dataclass(slots=True)
class _Node:
    value: int | float
    proba: np.ndarray | None = None
    feature: int | None = None
    threshold: float | None = None
    left: _Node | None = None
    right: _Node | None = None
    n_samples: int = 0
    impurity_decrease: float = 0.0

    @property
    def is_leaf(self) -> bool:
        return self.left is None or self.right is None


def _candidate_thresholds(values: np.ndarray, max_thresholds: int = 32) -> list[float]:
    unique_values = np.unique(values[np.isfinite(values)])
    if len(unique_values) < 2:
        return []
    midpoints = (unique_values[:-1] + unique_values[1:]) / 2.0
    midpoints = np.unique(midpoints)
    if len(midpoints) > max_thresholds:
        ids = np.linspace(0, len(midpoints) - 1, max_thresholds).astype(int)
        midpoints = midpoints[ids]
    return [float(v) for v in midpoints]


def _gini(y: np.ndarray, n_classes: int) -> float:
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y.astype(int), minlength=n_classes).astype(float)
    probabilities = counts / counts.sum()
    return float(1.0 - np.sum(probabilities**2))


def _sse(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    centered = y.astype(float) - float(np.mean(y))
    return float(np.sum(centered**2))


def _check_max_depth(max_depth: int | None) -> int | None:
    if max_depth is not None and max_depth < 1:
        raise ValueError("max_depth must be >= 1 or None")
    return max_depth


class DecisionTreeClassifierScratch(BaseClassifier):
    """CART-style binary decision tree for classification with Gini impurity."""

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_thresholds_per_feature: int = 32,
    ) -> None:
        _check_max_depth(max_depth)
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be >= 2")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be >= 1")
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_thresholds_per_feature = int(max_thresholds_per_feature)
        self.root_: _Node | None = None
        self.classes_: np.ndarray | None = None
        self.n_classes_: int = 0
        self.n_features_in_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeClassifierScratch:
        X_arr, y_arr = self._validate_X_y(X, y)
        classes, y_idx = np.unique(y_arr, return_inverse=True)
        self.classes_ = classes
        self.n_classes_ = len(classes)
        self.n_features_in_ = X_arr.shape[1]
        self.root_ = self._fit_node(X_arr, y_idx.astype(int), depth=0)
        return self

    def _leaf(self, y: np.ndarray, n_samples: int) -> _Node:
        counts = np.bincount(y.astype(int), minlength=self.n_classes_).astype(float)
        total = counts.sum()
        proba = (
            counts / total if total else np.full(self.n_classes_, 1.0 / self.n_classes_)
        )
        return _Node(value=int(np.argmax(proba)), proba=proba, n_samples=n_samples)

    def _fit_node(self, X: np.ndarray, y: np.ndarray, depth: int) -> _Node:
        n_samples = len(y)
        node = self._leaf(y, n_samples)
        if n_samples < self.min_samples_split:
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            return node
        if len(np.unique(y)) == 1:
            return node

        parent_impurity = _gini(y, self.n_classes_)
        best_gain = -float("inf")
        best_feature: int | None = None
        best_threshold: float | None = None
        n_features = X.shape[1]

        for feature in range(n_features):
            for threshold in _candidate_thresholds(
                X[:, feature], self.max_thresholds_per_feature
            ):
                left_mask = X[:, feature] <= threshold
                n_left = int(left_mask.sum())
                n_right = n_samples - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                left_impurity = _gini(y[left_mask], self.n_classes_)
                right_impurity = _gini(y[~left_mask], self.n_classes_)
                weighted_impurity = (
                    n_left * left_impurity + n_right * right_impurity
                ) / n_samples
                gain = parent_impurity - weighted_impurity
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        if best_feature is None or best_threshold is None or best_gain < -1e-12:
            return node

        left_mask = X[:, best_feature] <= best_threshold
        node.feature = best_feature
        node.threshold = best_threshold
        node.left = self._fit_node(X[left_mask], y[left_mask], depth + 1)
        node.right = self._fit_node(X[~left_mask], y[~left_mask], depth + 1)
        node.impurity_decrease = float(best_gain * n_samples)
        return node

    def _predict_proba_one(self, query: np.ndarray) -> np.ndarray:
        assert self.root_ is not None
        node = self.root_
        while not node.is_leaf:
            assert node.feature is not None and node.threshold is not None
            if query[node.feature] <= node.threshold:
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        if node.proba is None:
            proba = np.zeros(self.n_classes_, dtype=float)
            proba[int(node.value)] = 1.0
            return proba
        return node.proba

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.root_ is None or self.classes_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        X_arr = self._validate_X(X)
        return np.vstack([self._predict_proba_one(query) for query in X_arr])

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class DecisionTreeRegressorScratch(BaseRegressor):
    """CART-style binary regression tree minimizing squared error."""

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_thresholds_per_feature: int = 32,
    ) -> None:
        _check_max_depth(max_depth)
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be >= 2")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be >= 1")
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_thresholds_per_feature = int(max_thresholds_per_feature)
        self.root_: _Node | None = None
        self.n_features_in_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeRegressorScratch:
        X_arr, y_arr = self._validate_X_y(X, y)
        y_float = np.asarray(y_arr, dtype=float)
        self.n_features_in_ = X_arr.shape[1]
        self.root_ = self._fit_node(X_arr, y_float, depth=0)
        return self

    def _fit_node(self, X: np.ndarray, y: np.ndarray, depth: int) -> _Node:
        n_samples = len(y)
        value = float(np.mean(y)) if n_samples else 0.0
        node = _Node(value=value, n_samples=n_samples)
        if n_samples < self.min_samples_split:
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            return node
        if np.all(y == y[0]):
            return node

        parent_score = _sse(y)
        if parent_score == 0.0:
            return node
        best_gain = 1e-12
        best_feature: int | None = None
        best_threshold: float | None = None

        for feature in range(X.shape[1]):
            for threshold in _candidate_thresholds(
                X[:, feature], self.max_thresholds_per_feature
            ):
                left_mask = X[:, feature] <= threshold
                n_left = int(left_mask.sum())
                n_right = n_samples - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                score = _sse(y[left_mask]) + _sse(y[~left_mask])
                gain = parent_score - score
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        if best_feature is None or best_threshold is None:
            return node

        left_mask = X[:, best_feature] <= best_threshold
        node.feature = best_feature
        node.threshold = best_threshold
        node.left = self._fit_node(X[left_mask], y[left_mask], depth + 1)
        node.right = self._fit_node(X[~left_mask], y[~left_mask], depth + 1)
        node.impurity_decrease = float(best_gain)
        return node

    def _predict_one(self, query: np.ndarray) -> float:
        assert self.root_ is not None
        node = self.root_
        while not node.is_leaf:
            assert node.feature is not None and node.threshold is not None
            if query[node.feature] <= node.threshold:
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        return float(node.value)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.root_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        X_arr = self._validate_X(X)
        return np.array([self._predict_one(query) for query in X_arr], dtype=float)
