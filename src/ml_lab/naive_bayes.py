from __future__ import annotations

import numpy as np

from .base import BaseClassifier


class GaussianNBScratch(BaseClassifier):
    """Gaussian Naive Bayes classifier implemented from scratch."""

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        if var_smoothing < 0:
            raise ValueError("var_smoothing must be non-negative")
        self.var_smoothing = float(var_smoothing)
        self.classes_: np.ndarray | None = None
        self.class_prior_: np.ndarray | None = None
        self.theta_: np.ndarray | None = None  # per-class feature means
        self.var_: np.ndarray | None = None  # per-class feature variances
        self.epsilon_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> GaussianNBScratch:
        X_arr, y_arr = self._validate_X_y(X, y)
        classes = np.unique(y_arr)
        n_classes = len(classes)
        n_features = X_arr.shape[1]
        theta = np.zeros((n_classes, n_features), dtype=float)
        var = np.zeros((n_classes, n_features), dtype=float)
        priors = np.zeros(n_classes, dtype=float)
        for class_idx, class_value in enumerate(classes):
            X_class = X_arr[y_arr == class_value]
            theta[class_idx, :] = X_class.mean(axis=0)
            var[class_idx, :] = X_class.var(axis=0)
            priors[class_idx] = len(X_class) / len(X_arr)
        max_variance = float(np.max(var)) if var.size else 0.0
        epsilon = self.var_smoothing * max_variance
        if epsilon == 0.0:
            epsilon = self.var_smoothing
        var += epsilon
        self.classes_ = classes
        self.class_prior_ = priors
        self.theta_ = theta
        self.var_ = var
        self.epsilon_ = epsilon
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if (
            self.classes_ is None
            or self.class_prior_ is None
            or self.theta_ is None
            or self.var_ is None
        ):
            raise RuntimeError("Model is not fitted: call fit first")
        X_arr = self._validate_X(X)
        log_prior = np.log(np.clip(self.class_prior_, 1e-15, None))
        log_likelihood = -0.5 * (
            np.log(2.0 * np.pi * self.var_)[None, :, :]
            + ((X_arr[:, None, :] - self.theta_[None, :, :]) ** 2)
            / self.var_[None, :, :]
        )
        joint_log_likelihood = log_prior[None, :] + log_likelihood.sum(axis=2)
        shifted = joint_log_likelihood - np.max(
            joint_log_likelihood, axis=1, keepdims=True
        )
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
