from __future__ import annotations

import numpy as np

from ml_lab.metrics import accuracy_score
from ml_lab.naive_bayes import GaussianNBScratch


def test_gaussian_nb_learns_simple_gaussian_classes() -> None:
    rng = np.random.default_rng(0)
    X0 = rng.normal(loc=0.0, scale=0.2, size=(50, 2))
    X1 = rng.normal(loc=5.0, scale=0.2, size=(50, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * 50 + [1] * 50)
    model = GaussianNBScratch().fit(X, y)
    assert accuracy_score(y, model.predict(X)) > 0.95
    proba = model.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-8)
    assert model.theta_ is not None
    np.testing.assert_allclose(model.theta_[0], X0.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(model.theta_[1], X1.mean(axis=0), atol=1e-12)
