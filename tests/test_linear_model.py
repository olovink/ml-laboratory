from __future__ import annotations

import numpy as np
import pytest

from ml_lab.linear_model import (
    LinearRegressionGDScratch,
    LinearRegressionScratch,
    LogisticRegressionScratch,
    RidgeRegressionScratch,
)
from ml_lab.metrics import accuracy_score
from ml_lab.preprocessing import StandardScaler


def test_linear_regression_recovers_coefficients() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 2))
    y = 3.0 + 2.0 * X[:, 0] - 4.0 * X[:, 1]
    model = LinearRegressionScratch().fit(X, y)
    assert model.intercept_ == pytest.approx(3.0)
    np.testing.assert_allclose(model.coef_, [2.0, -4.0], atol=1e-10)
    np.testing.assert_allclose(model.predict(X), y, atol=1e-10)


def test_linear_regression_matches_normal_equation_formula() -> None:
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1.0, 3.0, 5.0, 7.0])
    model = LinearRegressionScratch().fit(X, y)
    assert model.intercept_ == pytest.approx(1.0)
    np.testing.assert_allclose(model.coef_, [2.0], atol=1e-12)


def test_ridge_alpha_zero_matches_ols_on_full_rank_data() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(50, 3))
    y = X @ np.array([1.0, -2.0, 3.0]) + 0.5
    ols = LinearRegressionScratch().fit(X, y)
    ridge = RidgeRegressionScratch(alpha=0.0).fit(X, y)
    np.testing.assert_allclose(ridge.coef_, ols.coef_, atol=1e-8)
    assert ridge.intercept_ == pytest.approx(ols.intercept_)


def test_linear_regression_gradient_descent_converges() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    true_coef = np.array([1.5, -2.0, 3.0])
    y = 4.0 + X @ true_coef
    X_scaled = StandardScaler().fit_transform(X)
    # X was standardized; train on standardized data and compare loss reduction,
    # not original coefficients.
    model = LinearRegressionGDScratch(learning_rate=0.1, n_epochs=1000).fit(X_scaled, y)
    assert model.loss_history_[-1] < model.loss_history_[0]
    predictions = model.predict(X_scaled)
    assert np.mean((predictions - y) ** 2) < 1e-4


def test_logistic_regression_learns_iris() -> None:
    from sklearn.datasets import load_iris

    iris = load_iris()
    X = np.asarray(iris.data, dtype=float)
    y = np.asarray(iris.target, dtype=int)
    X_scaled = StandardScaler().fit_transform(X)
    model = LogisticRegressionScratch(learning_rate=0.1, n_epochs=1000, regularization=1e-4).fit(
        X_scaled, y
    )
    accuracy = accuracy_score(y, model.predict(X_scaled))
    assert accuracy > 0.85
    probabilities = model.predict_proba(X_scaled)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-8)
    assert model.classes_ is not None and len(model.classes_) == 3
