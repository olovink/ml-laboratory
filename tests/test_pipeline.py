from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from ml_lab.encode import OneHotEncoderScratch
from ml_lab.impute import IterativeImputerScratch, SimpleImputerScratch
from ml_lab.linear_model import RidgeRegressionScratch
from ml_lab.model_selection import cross_validate
from ml_lab.pipeline import ColumnTransformerScratch, Pipeline
from ml_lab.preprocessing import StandardScaler


def test_simple_imputer_median_matches_sklearn() -> None:
    X = np.array([[1.0, np.nan], [3.0, 2.0], [np.nan, 4.0], [7.0, 6.0]])
    ours = SimpleImputerScratch(strategy="median").fit_transform(X)
    theirs = SimpleImputer(strategy="median").fit_transform(X)
    np.testing.assert_allclose(ours, theirs)


def test_simple_imputer_most_frequent_for_categories() -> None:
    X = pd.DataFrame({"color": ["red", None, "blue", "red", "red"]})
    imputer = SimpleImputerScratch(strategy="most_frequent").fit(X)
    transformed = imputer.transform(X)
    assert transformed[1, 0] == "red"


def test_iterative_imputer_recovers_linear_relation() -> None:
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=200)
    x2 = 2.0 * x1 + rng.normal(scale=0.01, size=200)
    X = np.column_stack([x1, x2])
    X_missing = X.copy()
    missing_rows = rng.choice(200, size=40, replace=False)
    X_missing[missing_rows, 1] = np.nan
    imputed = IterativeImputerScratch(
        max_iter=10, tol=1e-6, estimator_factory=lambda: RidgeRegressionScratch(alpha=1e-6)
    ).fit_transform(X_missing)
    median_baseline = np.nanmedian(X_missing[:, 1])
    error_iterative = np.mean(np.abs(imputed[missing_rows, 1] - X[missing_rows, 1]))
    error_median = np.mean(np.abs(median_baseline - X[missing_rows, 1]))
    assert error_iterative < error_median
    assert not np.isnan(imputed).any()


def test_one_hot_encoder_matches_sklearn() -> None:
    X = pd.DataFrame({"a": ["x", "y", "x"], "b": [1, 2, 3]})
    ours = OneHotEncoderScratch().fit_transform(X)
    theirs = OneHotEncoder(sparse_output=False).fit_transform(X[["a"]])
    assert ours.shape == (3, 5)
    np.testing.assert_allclose(ours[:, :2], theirs)


def test_one_hot_encoder_drop_first_and_names() -> None:
    X = pd.DataFrame({"a": ["x", "y", "x"]})
    encoder = OneHotEncoderScratch(drop_first=True).fit(X)
    transformed = encoder.transform(X)
    assert transformed.shape == (3, 1)
    np.testing.assert_array_equal(encoder.get_feature_names_out(["a"]), ["a_y"])


def test_one_hot_encoder_unknown_category() -> None:
    encoder = OneHotEncoderScratch(handle_unknown="error").fit([["a"], ["b"]])
    with pytest.raises(ValueError):
        encoder.transform([["c"]])
    ignored = OneHotEncoderScratch(handle_unknown="ignore").fit([["a"], ["b"]])
    np.testing.assert_array_equal(ignored.transform([["c"]]), [[0.0, 0.0]])


def test_column_transformer_numeric_and_categorical() -> None:
    frame = pd.DataFrame(
        {
            "num": [1.0, np.nan, 3.0, 4.0],
            "cat": ["a", "b", "a", None],
            "unused": [10, 20, 30, 40],
        }
    )
    preprocessor = ColumnTransformerScratch(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputerScratch(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                ["num"],
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputerScratch(strategy="most_frequent")),
                        ("onehot", OneHotEncoderScratch()),
                    ]
                ),
                ["cat"],
            ),
        ],
        remainder="drop",
    )
    transformed = preprocessor.fit_transform(frame)
    assert transformed.shape == (4, 3)
    assert not np.isnan(transformed).any()
    names = preprocessor.get_feature_names_out()
    assert "cat__cat_a" in names
    assert "cat__cat_b" in names


def test_pipeline_with_estimator_matches_manual() -> None:
    from sklearn.datasets import load_iris

    iris = load_iris()
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    pipeline.fit(iris.data, iris.target)
    scaler = StandardScaler().fit(iris.data)
    manual = LogisticRegression(max_iter=1000).fit(scaler.transform(iris.data), iris.target)
    np.testing.assert_array_equal(
        pipeline.predict(iris.data), manual.predict(scaler.transform(iris.data))
    )
    np.testing.assert_allclose(
        pipeline.predict_proba(iris.data), manual.predict_proba(scaler.transform(iris.data))
    )


def test_cross_validate_with_dataframe_and_nan_preprocessing() -> None:
    from sklearn.datasets import load_iris

    iris = load_iris()
    frame = pd.DataFrame(iris.data, columns=["a", "b", "c", "d"])
    frame.iloc[::7, 0] = np.nan
    scores = cross_validate(
        _make_knn(),
        frame,
        iris.target,
        cv=3,
        task="classification",
        preprocess_factory=lambda: Pipeline(
            [
                ("imputer", SimpleImputerScratch(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        ),
        random_state=0,
    )
    assert np.mean(scores["accuracy"]) > 0.9


def _make_knn():
    from ml_lab.knn import KNNClassifierScratch

    return KNNClassifierScratch(k=3)
