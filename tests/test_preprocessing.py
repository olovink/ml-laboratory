from __future__ import annotations

import numpy as np

from ml_lab.preprocessing import (
    StandardScaler,
    add_intercept,
    check_X,
    sigmoid,
    softmax,
)


def test_standard_scaler_fit_transform_and_inverse() -> None:
    X = np.array([[1.0, 10.0], [2.0, 10.0], [3.0, 10.0]])
    scaler = StandardScaler()
    transformed = scaler.fit_transform(X)
    np.testing.assert_allclose(transformed.mean(axis=0), [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(transformed[:, 0].std(), 1.0, atol=1e-12)
    np.testing.assert_allclose(transformed[:, 1], 0.0)
    np.testing.assert_allclose(scaler.inverse_transform(transformed), X)


def test_standard_scaler_zero_variance() -> None:
    X = np.array([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]])
    transformed = StandardScaler().fit_transform(X)
    np.testing.assert_allclose(transformed[:, 0], 0.0)


def test_add_intercept() -> None:
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(add_intercept(X), [[1.0, 1.0, 2.0], [1.0, 3.0, 4.0]])


def test_softmax_and_sigmoid() -> None:
    probs = softmax(np.array([[1000.0, 1001.0, 999.0], [0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert probs[0, 1] > probs[0, 0] > probs[0, 2]
    np.testing.assert_allclose(probs[1], [1 / 3, 1 / 3, 1 / 3])
    values = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(values, [0.0, 0.5, 1.0], atol=1e-12)


def test_check_X_rejects_nan() -> None:
    try:
        check_X([[1.0, np.nan]])
    except ValueError as exc:
        assert "NaN" in str(exc)
    else:
        raise AssertionError("check_X must reject NaN")
