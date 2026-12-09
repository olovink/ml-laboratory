from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .preprocessing import check_X, check_X_y


class BaseEstimator(ABC):
    """Small scikit-learn-style estimator base class."""

    def _validate_X(self, X: np.ndarray | list[list[float]]) -> np.ndarray:
        return check_X(X)

    def _validate_X_y(
        self, X: np.ndarray | list[list[float]], y: np.ndarray | list[int] | list[float]
    ) -> tuple[np.ndarray, np.ndarray]:
        return check_X_y(X, y)

    def _check_fitted(self, attr: str) -> None:
        if not hasattr(self, attr):
            raise RuntimeError(f"Model is not fitted: missing {attr}; call fit first")


class BaseClassifier(BaseEstimator):
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> BaseClassifier:
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class BaseRegressor(BaseEstimator):
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> BaseRegressor:
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError
