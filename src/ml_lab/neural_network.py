from __future__ import annotations

import numpy as np

from .base import BaseClassifier
from .preprocessing import sigmoid, softmax


class MLPClassifierScratch(BaseClassifier):
    """Small one-hidden-layer neural network for multiclass classification.

    Architecture: numeric input -> sigmoid hidden layer -> softmax output.
    Loss: mean cross-entropy + L2 regularization on weights (not biases).
    Training: full-batch gradient descent implemented from scratch with NumPy.
    """

    def __init__(
        self,
        hidden_layer_size: int = 16,
        learning_rate: float = 0.2,
        n_epochs: int = 500,
        regularization: float = 1e-4,
        random_state: int | None = 42,
        tol: float = 1e-8,
    ) -> None:
        if not isinstance(hidden_layer_size, int) or hidden_layer_size < 1:
            raise ValueError("hidden_layer_size must be a positive integer")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if n_epochs < 1:
            raise ValueError("n_epochs must be >= 1")
        if regularization < 0:
            raise ValueError("regularization must be non-negative")
        self.hidden_layer_size = hidden_layer_size
        self.learning_rate = float(learning_rate)
        self.n_epochs = int(n_epochs)
        self.regularization = float(regularization)
        self.random_state = random_state
        self.tol = float(tol)
        self.classes_: np.ndarray | None = None
        self.W1_: np.ndarray | None = None
        self.b1_: np.ndarray | None = None
        self.W2_: np.ndarray | None = None
        self.b2_: np.ndarray | None = None
        self.loss_history_: list[float] = []
        self.n_iter_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> MLPClassifierScratch:
        X_arr, y_arr = self._validate_X_y(X, y)
        classes, y_idx = np.unique(y_arr, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("MLPClassifierScratch requires at least two classes")
        self.classes_ = classes
        n_samples, n_features = X_arr.shape
        n_classes = len(classes)
        n_hidden = self.hidden_layer_size
        rng = np.random.default_rng(self.random_state)

        W1 = rng.normal(0.0, np.sqrt(1.0 / n_features), size=(n_features, n_hidden))
        b1 = np.zeros(n_hidden, dtype=float)
        W2 = rng.normal(0.0, np.sqrt(1.0 / n_hidden), size=(n_hidden, n_classes))
        b2 = np.zeros(n_classes, dtype=float)
        targets = np.eye(n_classes)[y_idx]
        self.loss_history_ = []
        previous_loss = float("inf")

        for epoch in range(self.n_epochs):
            # Forward pass.
            Z1 = X_arr @ W1 + b1
            A1 = sigmoid(Z1)
            Z2 = A1 @ W2 + b2
            probabilities = softmax(Z2)

            eps = 1e-15
            cross_entropy = -float(
                np.mean(
                    np.sum(targets * np.log(np.clip(probabilities, eps, 1.0)), axis=1)
                )
            )
            l2 = 0.5 * self.regularization * float(np.sum(W1**2) + np.sum(W2**2))
            loss = cross_entropy + l2
            self.loss_history_.append(loss)

            # Backpropagation.
            dZ2 = (probabilities - targets) / n_samples
            dW2 = A1.T @ dZ2 + self.regularization * W2
            db2 = dZ2.sum(axis=0)
            dA1 = dZ2 @ W2.T
            dZ1 = dA1 * A1 * (1.0 - A1)
            dW1 = X_arr.T @ dZ1 + self.regularization * W1
            db1 = dZ1.sum(axis=0)

            W1 -= self.learning_rate * dW1
            b1 -= self.learning_rate * db1
            W2 -= self.learning_rate * dW2
            b2 -= self.learning_rate * db2
            self.n_iter_ = epoch + 1
            if abs(previous_loss - loss) < self.tol and epoch > 20:
                break
            previous_loss = loss

        self.W1_ = W1
        self.b1_ = b1
        self.W2_ = W2
        self.b2_ = b2
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if (
            self.classes_ is None
            or self.W1_ is None
            or self.b1_ is None
            or self.W2_ is None
            or self.b2_ is None
        ):
            raise RuntimeError("Model is not fitted: call fit first")
        X_arr = self._validate_X(X)
        A1 = sigmoid(X_arr @ self.W1_ + self.b1_)
        return softmax(A1 @ self.W2_ + self.b2_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
