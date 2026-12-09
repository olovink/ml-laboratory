from __future__ import annotations

import numpy as np
import pytest
from sklearn.calibration import calibration_curve as sk_calibration
from sklearn.metrics import accuracy_score as sk_accuracy
from sklearn.metrics import brier_score_loss as sk_brier
from sklearn.metrics import confusion_matrix as sk_confusion
from sklearn.metrics import f1_score as sk_f1
from sklearn.metrics import mean_absolute_error as sk_mae
from sklearn.metrics import mean_squared_error as sk_mse
from sklearn.metrics import precision_score as sk_precision
from sklearn.metrics import r2_score as sk_r2
from sklearn.metrics import recall_score as sk_recall

from ml_lab.metrics import (
    accuracy_score,
    brier_score_loss,
    calibration_curve,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    probability_scores,
    r2_score,
    recall_score,
    regression_metrics,
    root_mean_squared_error,
)


@pytest.mark.parametrize("average", ["macro", "micro", "weighted"])
def test_classification_metrics_match_sklearn(average: str) -> None:
    y_true = np.array([0, 1, 2, 2, 1, 0, 2, 1, 0, 2])
    y_pred = np.array([0, 2, 2, 2, 1, 0, 1, 1, 0, 2])
    assert accuracy_score(y_true, y_pred) == pytest.approx(sk_accuracy(y_true, y_pred))
    assert precision_score(y_true, y_pred, average=average) == pytest.approx(
        sk_precision(y_true, y_pred, average=average, zero_division=0)
    )  # type: ignore[arg-type]
    assert recall_score(y_true, y_pred, average=average) == pytest.approx(
        sk_recall(y_true, y_pred, average=average, zero_division=0)
    )  # type: ignore[arg-type]
    assert f1_score(y_true, y_pred, average=average) == pytest.approx(
        sk_f1(y_true, y_pred, average=average, zero_division=0)
    )  # type: ignore[arg-type]


def test_confusion_matrix_match_sklearn() -> None:
    y_true = [0, 1, 1, 2, 2, 2, 0]
    y_pred = [0, 1, 2, 2, 1, 2, 0]
    labels = [0, 1, 2]
    np.testing.assert_array_equal(
        confusion_matrix(y_true, y_pred, labels=labels),
        sk_confusion(y_true, y_pred, labels=labels),
    )


def test_regression_metrics_match_sklearn() -> None:
    y_true = np.array([3.0, -0.5, 2.0, 7.0, 4.2])
    y_pred = np.array([2.5, 0.0, 2.1, 7.8, 3.9])
    assert mean_absolute_error(y_true, y_pred) == pytest.approx(sk_mae(y_true, y_pred))
    assert mean_squared_error(y_true, y_pred) == pytest.approx(sk_mse(y_true, y_pred))
    assert root_mean_squared_error(y_true, y_pred) == pytest.approx(np.sqrt(sk_mse(y_true, y_pred)))
    assert r2_score(y_true, y_pred) == pytest.approx(sk_r2(y_true, y_pred))
    metrics = regression_metrics(y_true, y_pred)
    assert set(metrics) == {"mae", "mse", "rmse", "r2"}


def test_metrics_reject_bad_shapes() -> None:
    with pytest.raises(ValueError):
        accuracy_score([1, 2], [1])
    with pytest.raises(ValueError):
        mean_squared_error([], [])


def test_brier_score_matches_sklearn() -> None:
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_proba = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.9])
    assert brier_score_loss(y_true, y_proba) == pytest.approx(sk_brier(y_true, y_proba))


def test_calibration_curve_matches_sklearn() -> None:
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=200)
    y_proba = rng.uniform(size=200)
    prob_true, prob_pred, counts = calibration_curve(y_true, y_proba, n_bins=8)
    expected_true, expected_pred = sk_calibration(y_true, y_proba, n_bins=8, strategy="uniform")
    np.testing.assert_allclose(prob_true, expected_true)
    np.testing.assert_allclose(prob_pred, expected_pred)
    assert counts.sum() == 200


def test_probability_scores_are_zero_for_perfect_calibration() -> None:
    y_true = np.array([0, 1, 0, 1])
    y_proba = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    scores = probability_scores(y_true, y_proba)
    assert scores["brier"] == pytest.approx(0.0)
    assert scores["ece"] == pytest.approx(0.0)


def test_probability_scores_multiclass_shape() -> None:
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression

    iris = load_iris()
    proba = LogisticRegression(max_iter=1000).fit(iris.data, iris.target).predict_proba(iris.data)
    scores = probability_scores(iris.target, proba)
    assert 0.0 <= scores["brier"] <= 2.0
    assert 0.0 <= scores["ece"] <= 1.0
