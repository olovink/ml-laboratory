from __future__ import annotations

import numpy as np

from .base import BaseClassifier, BaseRegressor
from .preprocessing import add_intercept, softmax


class LinearRegressionScratch(BaseRegressor):
    """Ordinary least squares solved with the Moore-Penrose pseudoinverse."""

    def __init__(self, fit_intercept: bool = True) -> None:
        self.fit_intercept = fit_intercept
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearRegressionScratch:
        X_arr, y_arr = self._validate_X_y(X, y)
        y_float = np.asarray(y_arr, dtype=float)
        if self.fit_intercept:
            design = add_intercept(X_arr)
        else:
            design = X_arr
        weights = np.linalg.pinv(design) @ y_float
        if self.fit_intercept:
            self.intercept_ = float(weights[0])
            self.coef_ = weights[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = weights
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        X_arr = self._validate_X(X)
        return X_arr @ self.coef_ + self.intercept_


class RidgeRegressionScratch(BaseRegressor):
    """Ridge regression (L2 regularization), closed form.

    The intercept is not penalized. `alpha=0` reduces to OLS in full-rank data.
    """

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True) -> None:
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.alpha = float(alpha)
        self.fit_intercept = fit_intercept
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> RidgeRegressionScratch:
        X_arr, y_arr = self._validate_X_y(X, y)
        y_float = np.asarray(y_arr, dtype=float)
        if self.fit_intercept:
            design = add_intercept(X_arr)
        else:
            design = X_arr
        n_features = design.shape[1]
        penalty = np.eye(n_features) * self.alpha
        if self.fit_intercept:
            penalty[0, 0] = 0.0
        lhs = design.T @ design + penalty
        rhs = design.T @ y_float
        # Tiny diagonal stabilization keeps solve() safe for rank-deficient X;
        # with alpha > 0 it is numerically negligible. Use pinv for alpha=0.
        if self.alpha == 0:
            weights = np.linalg.pinv(design) @ y_float
        else:
            weights = np.linalg.solve(lhs + np.eye(n_features) * 1e-12, rhs)
        if self.fit_intercept:
            self.intercept_ = float(weights[0])
            self.coef_ = weights[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = weights
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        X_arr = self._validate_X(X)
        return X_arr @ self.coef_ + self.intercept_


class LinearRegressionGDScratch(BaseRegressor):
    """Linear regression trained by full-batch gradient descent."""

    def __init__(
        self,
        learning_rate: float = 0.05,
        n_epochs: int = 1000,
        fit_intercept: bool = True,
        tol: float = 1e-10,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if n_epochs < 1:
            raise ValueError("n_epochs must be >= 1")
        self.learning_rate = float(learning_rate)
        self.n_epochs = int(n_epochs)
        self.fit_intercept = fit_intercept
        self.tol = float(tol)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.loss_history_: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearRegressionGDScratch:
        X_arr, y_arr = self._validate_X_y(X, y)
        y_float = np.asarray(y_arr, dtype=float)
        if self.fit_intercept:
            design = add_intercept(X_arr)
        else:
            design = X_arr
        n_samples, n_weights = design.shape
        weights = np.zeros(n_weights, dtype=float)
        self.loss_history_ = []
        previous_loss = float("inf")
        for epoch in range(self.n_epochs):
            predictions = design @ weights
            residuals = predictions - y_float
            loss = float(np.mean(residuals**2))
            self.loss_history_.append(loss)
            gradient = (2.0 / n_samples) * (design.T @ residuals)
            weights -= self.learning_rate * gradient
            if abs(previous_loss - loss) < self.tol and epoch > 10:
                break
            previous_loss = loss
        if self.fit_intercept:
            self.intercept_ = float(weights[0])
            self.coef_ = weights[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = weights
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        X_arr = self._validate_X(X)
        return X_arr @ self.coef_ + self.intercept_


class LogisticRegressionScratch(BaseClassifier):
    """Multiclass logistic regression with softmax and L2 regularization.

    Full-batch gradient descent. Features should be standardized. The intercept
    is not regularized. `regularization` is the L2 penalty strength added to the
    mean cross-entropy loss.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        n_epochs: int = 1000,
        regularization: float = 1e-4,
        tol: float = 1e-8,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if n_epochs < 1:
            raise ValueError("n_epochs must be >= 1")
        if regularization < 0:
            raise ValueError("regularization must be non-negative")
        self.learning_rate = float(learning_rate)
        self.n_epochs = int(n_epochs)
        self.regularization = float(regularization)
        self.tol = float(tol)
        self.classes_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None  # shape: n_features x n_classes
        self.intercept_: np.ndarray | None = None  # shape: n_classes
        self.loss_history_: list[float] = []
        self.n_iter_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegressionScratch:
        X_arr, y_arr = self._validate_X_y(X, y)
        classes, y_idx = np.unique(y_arr, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("LogisticRegressionScratch requires at least two classes")
        self.classes_ = classes
        n_samples, n_features = X_arr.shape
        n_classes = len(classes)
        # Use an intercept column and regularize only non-intercept weights.
        design = add_intercept(X_arr)
        weights = np.zeros((n_features + 1, n_classes), dtype=float)
        targets = np.eye(n_classes)[y_idx]
        penalty_mask = np.ones((n_features + 1, n_classes), dtype=float)
        penalty_mask[0, :] = 0.0
        self.loss_history_ = []
        previous_loss = float("inf")
        self.n_iter_ = 0
        for epoch in range(self.n_epochs):
            logits = design @ weights
            probabilities = softmax(logits)
            eps = 1e-15
            cross_entropy = -float(
                np.mean(
                    np.sum(targets * np.log(np.clip(probabilities, eps, 1.0)), axis=1)
                )
            )
            l2 = (
                0.5 * self.regularization * float(np.sum((weights * penalty_mask) ** 2))
            )
            loss = cross_entropy + l2
            self.loss_history_.append(loss)
            gradient = (design.T @ (probabilities - targets)) / n_samples
            gradient += self.regularization * weights * penalty_mask
            weights -= self.learning_rate * gradient
            self.n_iter_ = epoch + 1
            if abs(previous_loss - loss) < self.tol and epoch > 10:
                break
            previous_loss = loss
        self.intercept_ = weights[0, :].copy()
        self.coef_ = weights[1:, :].copy()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None or self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        X_arr = self._validate_X(X)
        return softmax(X_arr @ self.coef_ + self.intercept_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]
