from __future__ import annotations

import numpy as np

from ml_lab.knn import KNNClassifierScratch, KNNRegressorScratch


def test_knn_classifier_simple_votes_and_proba() -> None:
    X = np.array([[0.0], [0.1], [0.2], [10.0], [10.1], [10.2]])
    y = np.array([0, 0, 0, 1, 1, 1])
    model = KNNClassifierScratch(k=3).fit(X, y)
    predictions = model.predict(np.array([[0.05], [9.95]]))
    np.testing.assert_array_equal(predictions, [0, 1])
    probabilities = model.predict_proba(np.array([[0.05], [9.95]]))
    np.testing.assert_allclose(probabilities, [[1.0, 0.0], [0.0, 1.0]])


def test_knn_classifier_clamps_k_to_n_samples() -> None:
    X = np.array([[0.0], [1.0]])
    y = np.array([0, 1])
    model = KNNClassifierScratch(k=100).fit(X, y)
    prediction = model.predict(np.array([[0.4]]))
    assert prediction[0] in {0, 1}


def test_knn_regressor_averages_neighbors() -> None:
    X = np.array([[0.0], [1.0], [2.0], [10.0]])
    y = np.array([0.0, 2.0, 4.0, 100.0])
    model = KNNRegressorScratch(k=3).fit(X, y)
    assert model.predict(np.array([[0.1]]))[0] == 2.0


def test_knn_rejects_bad_k() -> None:
    try:
        KNNClassifierScratch(k=0)
    except ValueError:
        pass
    else:
        raise AssertionError("k=0 must be rejected")
