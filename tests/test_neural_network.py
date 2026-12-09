from __future__ import annotations

import numpy as np

from ml_lab.metrics import accuracy_score
from ml_lab.neural_network import MLPClassifierScratch
from ml_lab.preprocessing import StandardScaler


def test_mlp_classifier_learns_iris_and_loss_decreases() -> None:
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split

    iris = load_iris()
    X = np.asarray(iris.data, dtype=float)
    y = np.asarray(iris.target, dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    model = MLPClassifierScratch(
        hidden_layer_size=12, learning_rate=0.2, n_epochs=300, random_state=42
    ).fit(X_train_s, y_train)
    assert model.loss_history_[-1] < model.loss_history_[0]
    accuracy = accuracy_score(y_test, model.predict(X_test_s))
    assert accuracy > 0.8
    probabilities = model.predict_proba(X_test_s)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-8)
    assert model.classes_ is not None
    np.testing.assert_array_equal(model.classes_, [0, 1, 2])
