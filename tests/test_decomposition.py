from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from ml_lab.decomposition import PCAScratch
from ml_lab.metrics import roc_auc_score
from ml_lab.preprocessing import StandardScaler


def test_pca_matches_sklearn_explained_variance() -> None:
    X = load_iris().data
    ours = PCAScratch().fit(X)
    theirs = PCA().fit(X)
    assert ours.explained_variance_ratio_ is not None
    np.testing.assert_allclose(
        ours.explained_variance_ratio_, theirs.explained_variance_ratio_, atol=1e-10
    )
    assert ours.components_ is not None
    np.testing.assert_allclose(np.abs(ours.components_), np.abs(theirs.components_), atol=1e-8)


def test_pca_transform_inverse_roundtrip() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4))
    pca = PCAScratch(n_components=4).fit(X)
    Z = pca.transform(X)
    np.testing.assert_allclose(pca.inverse_transform(Z), X, atol=1e-10)


def test_pca_two_components_shape() -> None:
    X = load_iris().data
    Z = PCAScratch(n_components=2).fit_transform(X)
    assert Z.shape == (150, 2)


def test_pca_rejects_too_many_components() -> None:
    with pytest.raises(ValueError):
        PCAScratch(n_components=10).fit(np.random.default_rng(0).normal(size=(5, 3)))


def test_roc_auc_binary_probabilities_match_sklearn() -> None:
    from sklearn.metrics import roc_auc_score as sk_roc_auc

    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    scores = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.9, 0.05, 0.6])
    assert roc_auc_score(y, scores) == pytest.approx(sk_roc_auc(y, scores))


def test_roc_auc_multiclass_ovr_matches_sklearn() -> None:
    from sklearn.metrics import roc_auc_score as sk_roc_auc

    iris = load_iris()
    X = StandardScaler().fit_transform(iris.data)
    proba = LogisticRegression(max_iter=1000).fit(X, iris.target).predict_proba(X)
    ours = roc_auc_score(iris.target, proba)
    per_class = [
        sk_roc_auc((iris.target == c).astype(int), proba[:, i])
        for i, c in enumerate(np.unique(iris.target))
    ]
    assert ours == pytest.approx(float(np.mean(per_class)))


def test_roc_curve_is_monotonic_and_anchored() -> None:
    from ml_lab.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
    assert fpr[0] == 0.0 and tpr[0] == 0.0
    assert fpr[-1] == 1.0 and tpr[-1] == 1.0
    assert np.all(np.diff(fpr) >= 0)
    assert np.all(np.diff(tpr) >= 0)
    assert len(fpr) == len(tpr) == len(thresholds)
