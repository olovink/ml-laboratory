from __future__ import annotations

import numpy as np

from ml_lab.knn import KNNClassifierScratch
from ml_lab.linear_model import LinearRegressionScratch
from ml_lab.model_selection import (
    KFold,
    StratifiedKFold,
    cross_validate,
    grid_search,
    nested_cross_validate,
    repeated_cross_validate,
)
from ml_lab.preprocessing import StandardScaler


def test_kfold_covers_all_samples_exactly_once() -> None:
    splits = KFold(n_splits=5, random_state=0).split(20)
    assert len(splits) == 5
    all_test = np.concatenate([test for _, test in splits])
    assert sorted(all_test.tolist()) == list(range(20))
    for train, test in splits:
        assert len(np.intersect1d(train, test)) == 0
        assert len(np.union1d(train, test)) == 20


def test_stratified_fold_class_balance() -> None:
    y = np.array([0] * 30 + [1] * 10)
    splits = StratifiedKFold(n_splits=5, random_state=0).split(y)
    ratios = [float(np.mean(y[test])) for _, test in splits]
    np.testing.assert_allclose(ratios, 0.25, atol=0.01)
    for train, test in splits:
        assert len(np.intersect1d(train, test)) == 0


def test_cross_validate_classification_returns_fold_metrics() -> None:
    from sklearn.datasets import load_iris

    iris = load_iris()
    scores = cross_validate(
        KNNClassifierScratch(k=3),
        iris.data,
        iris.target,
        cv=5,
        task="classification",
        preprocess_factory=StandardScaler,
        random_state=0,
    )
    assert set(scores) == {"accuracy", "precision_macro", "recall_macro", "f1_macro"}
    for values in scores.values():
        assert values.shape == (5,)
        assert np.all(values >= 0)
    assert np.mean(scores["accuracy"]) > 0.9


def test_repeated_cross_validate_concatenates_folds() -> None:
    from sklearn.datasets import load_iris

    iris = load_iris()
    scores = repeated_cross_validate(
        KNNClassifierScratch(k=3),
        iris.data,
        iris.target,
        cv=3,
        n_repeats=2,
        task="classification",
        preprocess_factory=StandardScaler,
        random_state=0,
    )
    for values in scores.values():
        assert values.shape == (6,)
    assert np.mean(scores["accuracy"]) > 0.9


def test_cross_validate_regression_returns_fold_metrics() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = 2.0 * X[:, 0] - X[:, 1] + 0.5
    scores = cross_validate(
        LinearRegressionScratch(),
        X,
        y,
        cv=4,
        task="regression",
        preprocess_factory=StandardScaler,
        random_state=0,
    )
    assert set(scores) == {"mae", "mse", "rmse", "r2"}
    assert np.mean(scores["r2"]) > 0.9


def test_nested_cross_validate_separates_selection() -> None:
    from sklearn.datasets import load_iris

    iris = load_iris()
    result = nested_cross_validate(
        KNNClassifierScratch(k=3),
        {"k": [1, 3, 5]},
        iris.data,
        iris.target,
        outer_cv=3,
        inner_cv=3,
        task="classification",
        scoring="f1_macro",
        preprocess_factory=StandardScaler,
        random_state=0,
    )
    assert result["scores"]["f1_macro"].shape == (3,)
    assert len(result["selected_params"]) == 3
    assert all("k" in params for params in result["selected_params"])


def test_grid_search_selects_best_parameter() -> None:
    from sklearn.datasets import load_iris

    iris = load_iris()
    result = grid_search(
        KNNClassifierScratch(k=3),
        {"k": [1, 3, 15]},
        iris.data,
        iris.target,
        cv=5,
        task="classification",
        scoring="f1_macro",
        preprocess_factory=StandardScaler,
        random_state=0,
    )
    assert result["best_params"] is not None
    assert "k" in result["best_params"]
    assert len(result["results"]) == 3
    best = max(result["results"], key=lambda row: row["mean_f1_macro"])
    assert result["best_params"] == best["params"]


def test_cross_validate_rejects_unknown_task() -> None:
    try:
        cross_validate(KNNClassifierScratch(k=1), [[0.0], [1.0]], [0, 1], task="nope")  # type: ignore[arg-type]
    except ValueError:
        pass
    else:
        raise AssertionError("unknown task must be rejected")
