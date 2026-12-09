from __future__ import annotations

import numpy as np

from ml_lab.metrics import accuracy_score
from ml_lab.tree import DecisionTreeClassifierScratch, DecisionTreeRegressorScratch


def test_decision_tree_classifier_learns_xor_with_enough_depth() -> None:
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    model = DecisionTreeClassifierScratch(max_depth=4).fit(X, y)
    assert accuracy_score(y, model.predict(X)) == 1.0
    proba = model.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_decision_tree_classifier_depth_one_stump() -> None:
    X = np.array([[0.0], [0.1], [0.9], [1.0]])
    y = np.array([0, 0, 1, 1])
    model = DecisionTreeClassifierScratch(max_depth=1).fit(X, y)
    assert accuracy_score(y, model.predict(X)) == 1.0
    assert model.root_ is not None
    assert not model.root_.is_leaf


def test_decision_tree_regressor_learns_step_function() -> None:
    X = np.array([[0.0], [0.1], [0.2], [0.8], [0.9], [1.0]])
    y = np.array([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
    model = DecisionTreeRegressorScratch(max_depth=2).fit(X, y)
    predictions = model.predict(X)
    assert np.mean((predictions - y) ** 2) < 1e-12


def test_decision_tree_regressor_constant_target() -> None:
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([5.0, 5.0, 5.0])
    model = DecisionTreeRegressorScratch().fit(X, y)
    np.testing.assert_allclose(model.predict(X), [5.0, 5.0, 5.0])
