from __future__ import annotations

import numpy as np
import pytest

from ml_lab.metrics import accuracy_score
from ml_lab.tree import DecisionTreeClassifierScratch, DecisionTreeRegressorScratch


def test_decision_tree_classifier_learns_xor_with_enough_depth() -> None:
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    model = DecisionTreeClassifierScratch(max_depth=4).fit(X, y)
    assert accuracy_score(y, model.predict(X)) == 1.0
    proba = model.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_decision_tree_criteria_learn_xor(criterion: str) -> None:
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    model = DecisionTreeClassifierScratch(max_depth=4, criterion=criterion).fit(X, y)
    assert accuracy_score(y, model.predict(X)) == 1.0


def test_decision_tree_classifier_depth_one_stump() -> None:
    X = np.array([[0.0], [0.1], [0.9], [1.0]])
    y = np.array([0, 0, 1, 1])
    model = DecisionTreeClassifierScratch(max_depth=1).fit(X, y)
    assert accuracy_score(y, model.predict(X)) == 1.0
    assert model.root_ is not None
    assert not model.root_.is_leaf


def test_feature_importances_sum_to_one_and_find_informative_feature() -> None:
    X = np.array([[0.0, 5.0], [1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    y = np.array([0, 0, 1, 1])
    model = DecisionTreeClassifierScratch().fit(X, y)
    assert model.feature_importances_ is not None
    assert model.feature_importances_.sum() == pytest.approx(1.0)
    assert model.feature_importances_[0] > model.feature_importances_[1]


def test_min_impurity_decrease_prevents_split() -> None:
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    model = DecisionTreeClassifierScratch(min_impurity_decrease=1.0).fit(X, y)
    assert model.root_ is not None
    assert model.root_.is_leaf


def test_max_features_limits_evaluated_features() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 5))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    model = DecisionTreeClassifierScratch(max_depth=3, max_features="sqrt", random_state=0).fit(
        X, y
    )
    assert accuracy_score(y, model.predict(X)) > 0.8


def test_decision_tree_regressor_learns_step_function() -> None:
    X = np.array([[0.0], [0.1], [0.2], [0.8], [0.9], [1.0]])
    y = np.array([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
    model = DecisionTreeRegressorScratch(max_depth=2).fit(X, y)
    predictions = model.predict(X)
    assert np.mean((predictions - y) ** 2) < 1e-12


def test_decision_tree_regressor_absolute_error_uses_median_leaf() -> None:
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0.0, 0.0, 0.0, 10.0])
    median_tree = DecisionTreeRegressorScratch(
        criterion="absolute_error", min_samples_split=100
    ).fit(X, y)
    mean_tree = DecisionTreeRegressorScratch(min_samples_split=100).fit(X, y)
    np.testing.assert_allclose(median_tree.predict(X), [0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(mean_tree.predict(X), [2.5, 2.5, 2.5, 2.5])


def test_decision_tree_regressor_constant_target() -> None:
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([5.0, 5.0, 5.0])
    model = DecisionTreeRegressorScratch().fit(X, y)
    np.testing.assert_allclose(model.predict(X), [5.0, 5.0, 5.0])


def test_unknown_criterion_is_rejected() -> None:
    with pytest.raises(ValueError, match="criterion"):
        DecisionTreeClassifierScratch(criterion="nope")
    with pytest.raises(ValueError, match="criterion"):
        DecisionTreeRegressorScratch(criterion="nope")
