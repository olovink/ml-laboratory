from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_rand_score

from ml_lab.clustering import KMeansScratch


def test_kmeans_finds_two_blobs() -> None:
    rng = np.random.default_rng(0)
    X0 = rng.normal(loc=[0.0, 0.0], scale=0.08, size=(50, 2))
    X1 = rng.normal(loc=[5.0, 5.0], scale=0.08, size=(50, 2))
    X = np.vstack([X0, X1])
    true_labels = np.array([0] * 50 + [1] * 50)
    model = KMeansScratch(n_clusters=2, n_init=5, random_state=0).fit(X)
    assert model.cluster_centers_ is not None
    assert model.labels_ is not None
    assert model.inertia_ is not None
    assert adjusted_rand_score(true_labels, model.labels_) == 1.0
    assert model.inertia_ < 5.0
    np.testing.assert_array_equal(model.predict(X), model.labels_)
    distances = model.transform(X)
    assert distances.shape == (100, 2)


def test_kmeans_requires_enough_samples() -> None:
    try:
        KMeansScratch(n_clusters=3).fit([[0.0], [1.0]])
    except ValueError as exc:
        assert "n_clusters" in str(exc)
    else:
        raise AssertionError("n_clusters > n_samples must be rejected")
