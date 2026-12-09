from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .base import BaseClassifier, BaseRegressor

CLASSIFICATION_CRITERIA = {"gini", "entropy"}
REGRESSION_CRITERIA = {"squared_error", "absolute_error"}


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


def _entropy(y: np.ndarray, n_classes: int) -> float:
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y.astype(int), minlength=n_classes).astype(float)
    probabilities = counts / counts.sum()
    probabilities = probabilities[probabilities > 0.0]
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _classification_impurity(y: np.ndarray, n_classes: int, criterion: str) -> float:
    if criterion == "gini":
        return _gini(y, n_classes)
    if criterion == "entropy":
        return _entropy(y, n_classes)
    raise ValueError(f"Unknown classification criterion: {criterion}")


def _sse(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    centered = y.astype(float) - float(np.mean(y))
    return float(np.sum(centered**2))


def _absolute_error(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    median = float(np.median(y))
    return float(np.sum(np.abs(y.astype(float) - median)))


def _regression_impurity(y: np.ndarray, criterion: str) -> float:
    if criterion == "squared_error":
        return _sse(y)
    if criterion == "absolute_error":
        return _absolute_error(y)
    raise ValueError(f"Unknown regression criterion: {criterion}")


def _resolve_max_features(max_features: Any, n_features: int) -> int:
    if max_features is None:
        return n_features
    if max_features == "sqrt":
        return max(1, int(np.sqrt(n_features)))
    if max_features == "log2":
        return max(1, int(np.log2(n_features)))
    if isinstance(max_features, int) and max_features >= 1:
        return min(max_features, n_features)
    raise ValueError("max_features must be None, 'sqrt', 'log2' or a positive integer")


def _check_max_depth(max_depth: int | None) -> int | None:
    if max_depth is not None and max_depth < 1:
        raise ValueError("max_depth must be >= 1 or None")
    return max_depth


def _check_common(
    min_samples_split: int,
    min_samples_leaf: int,
    max_thresholds_per_feature: int,
    min_impurity_decrease: float,
) -> None:
    if min_samples_split < 2:
        raise ValueError("min_samples_split must be >= 2")
    if min_samples_leaf < 1:
        raise ValueError("min_samples_leaf must be >= 1")
    if max_thresholds_per_feature < 1:
        raise ValueError("max_thresholds_per_feature must be >= 1")
    if min_impurity_decrease < 0:
        raise ValueError("min_impurity_decrease must be non-negative")


class DecisionTreeClassifierScratch(BaseClassifier):
    """CART-style binary decision tree for classification.

    Supports Gini/entropy impurity, random feature subsets per split
    (``max_features``), a minimum impurity decrease and feature importances.
    """

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_thresholds_per_feature: int = 32,
        criterion: str = "gini",
        max_features: Any = None,
        min_impurity_decrease: float = 0.0,
        random_state: int | None = None,
    ) -> None:
        _check_max_depth(max_depth)
        _check_common(
            min_samples_split,
            min_samples_leaf,
            max_thresholds_per_feature,
            min_impurity_decrease,
        )
        if criterion not in CLASSIFICATION_CRITERIA:
            raise ValueError(
                f"Unknown criterion={criterion}. Available: {sorted(CLASSIFICATION_CRITERIA)}"
            )
        _resolve_max_features(max_features, n_features=2)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_thresholds_per_feature = int(max_thresholds_per_feature)
        self.criterion = criterion
        self.max_features = max_features
        self.min_impurity_decrease = float(min_impurity_decrease)
        self.random_state = random_state
        self.root_: _Node | None = None
        self.classes_: np.ndarray | None = None
        self.n_classes_: int = 0
        self.n_features_in_: int = 0
        self.n_samples_: int = 0
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeClassifierScratch:
        X_arr, y_arr = self._validate_X_y(X, y)
        classes, y_idx = np.unique(y_arr, return_inverse=True)
        self.classes_ = classes
        self.n_classes_ = len(classes)
        self.n_features_in_ = X_arr.shape[1]
        self.n_samples_ = len(y_idx)
        self.feature_importances_ = np.zeros(self.n_features_in_, dtype=float)
        rng = np.random.default_rng(self.random_state)
        self.root_ = self._fit_node(X_arr, y_idx.astype(int), depth=0, rng=rng)
        total_importance = float(self.feature_importances_.sum())
        if total_importance > 0.0:
            self.feature_importances_ /= total_importance
        return self

    def _leaf(self, y: np.ndarray, n_samples: int) -> _Node:
        counts = np.bincount(y.astype(int), minlength=self.n_classes_).astype(float)
        total = counts.sum()
        proba = counts / total if total else np.full(self.n_classes_, 1.0 / self.n_classes_)
        return _Node(value=int(np.argmax(proba)), proba=proba, n_samples=n_samples)

    def _fit_node(
        self, X: np.ndarray, y: np.ndarray, depth: int, rng: np.random.Generator
    ) -> _Node:
        n_samples = len(y)
        node = self._leaf(y, n_samples)
        if n_samples < self.min_samples_split:
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            return node
        if len(np.unique(y)) == 1:
            return node

        parent_impurity = _classification_impurity(y, self.n_classes_, self.criterion)
        best_gain = -float("inf")
        best_feature: int | None = None
        best_threshold: float | None = None
        n_features = X.shape[1]
        n_selected = _resolve_max_features(self.max_features, n_features)
        features = (
            np.arange(n_features)
            if n_selected == n_features
            else rng.choice(n_features, size=n_selected, replace=False)
        )

        for feature in features:
            for threshold in _candidate_thresholds(X[:, feature], self.max_thresholds_per_feature):
                left_mask = X[:, feature] <= threshold
                n_left = int(left_mask.sum())
                n_right = n_samples - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                left_impurity = _classification_impurity(
                    y[left_mask], self.n_classes_, self.criterion
                )
                right_impurity = _classification_impurity(
                    y[~left_mask], self.n_classes_, self.criterion
                )
                weighted_impurity = (n_left * left_impurity + n_right * right_impurity) / n_samples
                gain = parent_impurity - weighted_impurity
                normalized_gain = gain * n_samples / self.n_samples_
                if normalized_gain < self.min_impurity_decrease:
                    continue
                if gain > best_gain:
                    best_gain = gain
                    best_feature = int(feature)
                    best_threshold = threshold

        if best_feature is None or best_threshold is None or best_gain < -1e-12:
            return node

        left_mask = X[:, best_feature] <= best_threshold
        node.feature = best_feature
        node.threshold = best_threshold
        node.left = self._fit_node(X[left_mask], y[left_mask], depth + 1, rng)
        node.right = self._fit_node(X[~left_mask], y[~left_mask], depth + 1, rng)
        node.impurity_decrease = float(best_gain * n_samples)
        if self.feature_importances_ is not None:
            self.feature_importances_[best_feature] += n_samples / self.n_samples_ * best_gain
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
    """CART-style binary regression tree.

    Supports squared error (leaf = mean) and absolute error (leaf = median),
    random feature subsets, minimum impurity decrease and feature importances.
    """

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_thresholds_per_feature: int = 32,
        criterion: str = "squared_error",
        max_features: Any = None,
        min_impurity_decrease: float = 0.0,
        random_state: int | None = None,
    ) -> None:
        _check_max_depth(max_depth)
        _check_common(
            min_samples_split,
            min_samples_leaf,
            max_thresholds_per_feature,
            min_impurity_decrease,
        )
        if criterion not in REGRESSION_CRITERIA:
            raise ValueError(
                f"Unknown criterion={criterion}. Available: {sorted(REGRESSION_CRITERIA)}"
            )
        _resolve_max_features(max_features, n_features=2)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_thresholds_per_feature = int(max_thresholds_per_feature)
        self.criterion = criterion
        self.max_features = max_features
        self.min_impurity_decrease = float(min_impurity_decrease)
        self.random_state = random_state
        self.root_: _Node | None = None
        self.n_features_in_: int = 0
        self.n_samples_: int = 0
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeRegressorScratch:
        X_arr, y_arr = self._validate_X_y(X, y)
        y_float = np.asarray(y_arr, dtype=float)
        self.n_features_in_ = X_arr.shape[1]
        self.n_samples_ = len(y_float)
        self.feature_importances_ = np.zeros(self.n_features_in_, dtype=float)
        rng = np.random.default_rng(self.random_state)
        self.root_ = self._fit_node(X_arr, y_float, depth=0, rng=rng)
        total_importance = float(self.feature_importances_.sum())
        if total_importance > 0.0:
            self.feature_importances_ /= total_importance
        return self

    def _leaf_value(self, y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        if self.criterion == "absolute_error":
            return float(np.median(y))
        return float(np.mean(y))

    def _fit_node(
        self, X: np.ndarray, y: np.ndarray, depth: int, rng: np.random.Generator
    ) -> _Node:
        n_samples = len(y)
        node = _Node(value=self._leaf_value(y), n_samples=n_samples)
        if n_samples < self.min_samples_split:
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            return node
        if np.all(y == y[0]):
            return node

        parent_score = _regression_impurity(y, self.criterion)
        if parent_score == 0.0:
            return node
        best_gain = -float("inf")
        best_feature: int | None = None
        best_threshold: float | None = None
        n_features = X.shape[1]
        n_selected = _resolve_max_features(self.max_features, n_features)
        features = (
            np.arange(n_features)
            if n_selected == n_features
            else rng.choice(n_features, size=n_selected, replace=False)
        )

        for feature in features:
            for threshold in _candidate_thresholds(X[:, feature], self.max_thresholds_per_feature):
                left_mask = X[:, feature] <= threshold
                n_left = int(left_mask.sum())
                n_right = n_samples - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                score = _regression_impurity(y[left_mask], self.criterion) + _regression_impurity(
                    y[~left_mask], self.criterion
                )
                gain = parent_score - score
                normalized_gain = gain / self.n_samples_
                if normalized_gain < self.min_impurity_decrease:
                    continue
                if gain > best_gain:
                    best_gain = gain
                    best_feature = int(feature)
                    best_threshold = threshold

        if best_feature is None or best_threshold is None or best_gain < -1e-12:
            return node

        left_mask = X[:, best_feature] <= best_threshold
        node.feature = best_feature
        node.threshold = best_threshold
        node.left = self._fit_node(X[left_mask], y[left_mask], depth + 1, rng)
        node.right = self._fit_node(X[~left_mask], y[~left_mask], depth + 1, rng)
        node.impurity_decrease = float(best_gain)
        if self.feature_importances_ is not None:
            self.feature_importances_[best_feature] += best_gain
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
