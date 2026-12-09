from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from .base import BaseClassifier
from .preprocessing import sigmoid, softmax

ACTIVATIONS = {"relu", "sigmoid"}
SOLVERS = {"adam", "sgd"}


def _activate(Z: np.ndarray, activation: str) -> np.ndarray:
    if activation == "relu":
        return np.maximum(Z, 0.0)
    if activation == "sigmoid":
        return sigmoid(Z)
    raise ValueError(f"Unknown activation: {activation}")


def _activation_grad(Z: np.ndarray, A: np.ndarray, activation: str) -> np.ndarray:
    if activation == "relu":
        return (Z > 0.0).astype(float)
    if activation == "sigmoid":
        return A * (1.0 - A)
    raise ValueError(f"Unknown activation: {activation}")


class MLPClassifierScratch(BaseClassifier):
    """One-hidden-layer neural network for multiclass classification.

    Architecture: input -> hidden (ReLU or sigmoid) -> softmax output.
    Loss: mean cross-entropy + L2 regularization on weights (not biases).
    Training: mini-batch or full-batch gradient descent with Adam or plain SGD,
    optional early stopping on a validation split.
    """

    def __init__(
        self,
        hidden_layer_size: int = 16,
        activation: str = "relu",
        solver: str = "adam",
        learning_rate: float = 0.01,
        n_epochs: int = 300,
        batch_size: int | None = None,
        regularization: float = 1e-4,
        random_state: int | None = 42,
        tol: float = 1e-8,
        early_stopping: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 10,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        if not isinstance(hidden_layer_size, int) or hidden_layer_size < 1:
            raise ValueError("hidden_layer_size must be a positive integer")
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation={activation}. Available: {sorted(ACTIVATIONS)}")
        if solver not in SOLVERS:
            raise ValueError(f"Unknown solver={solver}. Available: {sorted(SOLVERS)}")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if n_epochs < 1:
            raise ValueError("n_epochs must be >= 1")
        if batch_size is not None and batch_size < 1:
            raise ValueError("batch_size must be >= 1 or None")
        if regularization < 0:
            raise ValueError("regularization must be non-negative")
        if not 0.0 < validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between 0 and 1")
        if n_iter_no_change < 1:
            raise ValueError("n_iter_no_change must be >= 1")
        self.hidden_layer_size = hidden_layer_size
        self.activation = activation
        self.solver = solver
        self.learning_rate = float(learning_rate)
        self.n_epochs = int(n_epochs)
        self.batch_size = batch_size
        self.regularization = float(regularization)
        self.random_state = random_state
        self.tol = float(tol)
        self.early_stopping = bool(early_stopping)
        self.validation_fraction = float(validation_fraction)
        self.n_iter_no_change = int(n_iter_no_change)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.classes_: np.ndarray | None = None
        self.W1_: np.ndarray | None = None
        self.b1_: np.ndarray | None = None
        self.W2_: np.ndarray | None = None
        self.b2_: np.ndarray | None = None
        self.loss_history_: list[float] = []
        self.validation_loss_history_: list[float] = []
        self.n_iter_: int = 0

    def _forward(self, X: np.ndarray, params: list[np.ndarray]):
        W1, b1, W2, b2 = params
        Z1 = X @ W1 + b1
        A1 = _activate(Z1, self.activation)
        Z2 = A1 @ W2 + b2
        probabilities = softmax(Z2)
        return Z1, A1, Z2, probabilities

    def _loss(self, X: np.ndarray, targets: np.ndarray, params: list[np.ndarray]) -> float:
        _, _, _, probabilities = self._forward(X, params)
        eps = 1e-15
        cross_entropy = -float(
            np.mean(np.sum(targets * np.log(np.clip(probabilities, eps, 1.0)), axis=1))
        )
        W1, _, W2, _ = params
        return cross_entropy + 0.5 * self.regularization * float(np.sum(W1**2) + np.sum(W2**2))

    def _gradients(
        self,
        X: np.ndarray,
        targets: np.ndarray,
        params: list[np.ndarray],
    ) -> list[np.ndarray]:
        W1, _, W2, _ = params
        Z1, A1, _, probabilities = self._forward(X, params)
        n_samples = len(X)
        dZ2 = (probabilities - targets) / n_samples
        dW2 = A1.T @ dZ2 + self.regularization * W2
        db2 = dZ2.sum(axis=0)
        dA1 = dZ2 @ W2.T
        dZ1 = dA1 * _activation_grad(Z1, A1, self.activation)
        dW1 = X.T @ dZ1 + self.regularization * W1
        db1 = dZ1.sum(axis=0)
        return [dW1, db1, dW2, db2]

    def fit(self, X: np.ndarray, y: np.ndarray) -> MLPClassifierScratch:
        X_arr, y_arr = self._validate_X_y(X, y)
        classes, y_idx = np.unique(y_arr, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("MLPClassifierScratch requires at least two classes")
        self.classes_ = classes
        n_classes = len(classes)
        targets_all = np.eye(n_classes)[y_idx]

        if self.early_stopping and len(X_arr) >= 5:
            X_fit, X_val, y_fit, y_val = train_test_split(
                X_arr,
                targets_all,
                test_size=self.validation_fraction,
                random_state=self.random_state,
                stratify=y_idx,
            )
        else:
            X_fit, y_fit = X_arr, targets_all
            X_val = y_val = None

        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X_fit.shape
        n_hidden = self.hidden_layer_size
        if self.activation == "relu":
            scale1 = np.sqrt(2.0 / n_features)
            scale2 = np.sqrt(2.0 / n_hidden)
        else:
            scale1 = np.sqrt(1.0 / n_features)
            scale2 = np.sqrt(1.0 / n_hidden)
        params: list[np.ndarray] = [
            rng.normal(0.0, scale1, size=(n_features, n_hidden)),
            np.zeros(n_hidden, dtype=float),
            rng.normal(0.0, scale2, size=(n_hidden, n_classes)),
            np.zeros(n_classes, dtype=float),
        ]
        moments = [np.zeros_like(p) for p in params]
        velocities = [np.zeros_like(p) for p in params]
        step = 0
        self.loss_history_ = []
        self.validation_loss_history_ = []
        best_loss = float("inf")
        best_params = [p.copy() for p in params]
        epochs_without_improvement = 0
        batch_size = self.batch_size or n_samples

        for epoch in range(self.n_epochs):
            permutation = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                batch = permutation[start : start + batch_size]
                gradients = self._gradients(X_fit[batch], y_fit[batch], params)
                step += 1
                for index, (parameter, gradient) in enumerate(zip(params, gradients, strict=True)):
                    if self.solver == "adam":
                        moments[index] = self.beta1 * moments[index] + (1.0 - self.beta1) * gradient
                        velocities[index] = (
                            self.beta2 * velocities[index] + (1.0 - self.beta2) * gradient**2
                        )
                        moment_hat = moments[index] / (1.0 - self.beta1**step)
                        velocity_hat = velocities[index] / (1.0 - self.beta2**step)
                        update = moment_hat / (np.sqrt(velocity_hat) + self.epsilon)
                    else:
                        update = gradient
                    parameter -= self.learning_rate * update
            train_loss = self._loss(X_fit, y_fit, params)
            self.loss_history_.append(train_loss)
            self.n_iter_ = epoch + 1
            if X_val is not None and y_val is not None:
                validation_loss = self._loss(X_val, y_val, params)
                self.validation_loss_history_.append(validation_loss)
                if validation_loss < best_loss - self.tol:
                    best_loss = validation_loss
                    best_params = [p.copy() for p in params]
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= self.n_iter_no_change:
                        break
            elif len(self.loss_history_) > 20:
                if abs(self.loss_history_[-2] - train_loss) < self.tol:
                    break

        if X_val is not None and self.early_stopping:
            params = best_params
        self.W1_, self.b1_, self.W2_, self.b2_ = params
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
        _, _, _, probabilities = self._forward(X_arr, [self.W1_, self.b1_, self.W2_, self.b2_])
        return probabilities

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model is not fitted: call fit first")
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
