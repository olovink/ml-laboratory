from __future__ import annotations

import numpy as np
import pytest

from ml_lab.metrics import accuracy_score
from ml_lab.neural_network import MLPClassifierScratch
from ml_lab.preprocessing import StandardScaler


def _iris_split():
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split

    iris = load_iris()
    X = np.asarray(iris.data, dtype=float)
    y = np.asarray(iris.target, dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    return (
        scaler.fit_transform(X_train),
        scaler.transform(X_test),
        y_train,
        y_test,
    )


@pytest.mark.parametrize(
    ("activation", "solver", "batch_size"),
    [
        ("relu", "adam", None),
        ("sigmoid", "sgd", None),
        ("relu", "adam", 16),
        ("sigmoid", "sgd", 16),
    ],
)
def test_mlp_variants_learn_iris(activation: str, solver: str, batch_size: int | None) -> None:
    X_train, X_test, y_train, y_test = _iris_split()
    model = MLPClassifierScratch(
        hidden_layer_size=12,
        activation=activation,
        solver=solver,
        learning_rate=0.01 if solver == "adam" else 0.1,
        n_epochs=300,
        batch_size=batch_size,
        random_state=42,
    ).fit(X_train, y_train)
    assert model.loss_history_[-1] < model.loss_history_[0]
    assert accuracy_score(y_test, model.predict(X_test)) > 0.8
    probabilities = model.predict_proba(X_test)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-8)
    assert model.classes_ is not None
    np.testing.assert_array_equal(model.classes_, [0, 1, 2])


def test_mlp_early_stopping_records_validation_loss() -> None:
    X_train, _, y_train, _ = _iris_split()
    model = MLPClassifierScratch(
        hidden_layer_size=8,
        n_epochs=200,
        early_stopping=True,
        n_iter_no_change=5,
        random_state=0,
    ).fit(X_train, y_train)
    assert model.validation_loss_history_
    assert len(model.loss_history_) == model.n_iter_
    assert model.n_iter_ <= 200


def test_mlp_is_deterministic_with_fixed_seed() -> None:
    X_train, X_test, y_train, _ = _iris_split()
    first = MLPClassifierScratch(hidden_layer_size=8, n_epochs=50, random_state=7).fit(
        X_train, y_train
    )
    second = MLPClassifierScratch(hidden_layer_size=8, n_epochs=50, random_state=7).fit(
        X_train, y_train
    )
    np.testing.assert_array_equal(first.predict(X_test), second.predict(X_test))


def test_mlp_rejects_unknown_activation() -> None:
    with pytest.raises(ValueError, match="activation"):
        MLPClassifierScratch(activation="tanh")
