from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

TaskKind = Literal["classification", "regression", "clustering"]


@dataclass(slots=True)
class Dataset:
    """Numeric dataset with metadata.

    X is always a two-dimensional float array. For classification, y contains
    non-negative integer class ids; for regression, y contains floats. For
    clustering, y may contain ground-truth labels when they are available.
    """

    X: np.ndarray
    y: np.ndarray | None
    feature_names: list[str]
    target_names: list[str] | None = None
    description: str = ""
    task: TaskKind = "classification"
    name: str = ""

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=float)
        if self.X.ndim != 2:
            raise ValueError("X must be a two-dimensional array")
        if len(self.feature_names) != self.X.shape[1]:
            raise ValueError("feature_names length does not match X.shape[1]")
        if self.y is not None:
            self.y = np.asarray(self.y)
            if len(self.y) != len(self.X):
                raise ValueError("X and y have different lengths")

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    def to_frame(self, target_column: str = "target") -> pd.DataFrame:
        frame = pd.DataFrame(self.X, columns=self.feature_names)
        if self.y is not None:
            if self.task == "classification" and self.target_names is not None:
                target_values = [self.target_names[int(v)] for v in self.y]
            else:
                target_values = self.y
            frame[target_column] = target_values
        return frame


def _safe_feature_names(names: list[str] | None, n_features: int) -> list[str]:
    if names is None:
        return [f"feature_{i}" for i in range(n_features)]
    return [str(name).replace(" ", "_") for name in names]


def load_iris() -> Dataset:
    from sklearn.datasets import load_iris as sklearn_load_iris

    bunch = sklearn_load_iris(as_frame=False)
    return Dataset(
        X=np.asarray(bunch.data, dtype=float),
        y=np.asarray(bunch.target, dtype=int),
        feature_names=_safe_feature_names(list(bunch.feature_names), bunch.data.shape[1]),
        target_names=[str(v) for v in bunch.target_names],
        description=str(bunch.DESCR),
        task="classification",
        name="iris",
    )


def load_wine() -> Dataset:
    from sklearn.datasets import load_wine as sklearn_load_wine

    bunch = sklearn_load_wine(as_frame=False)
    return Dataset(
        X=np.asarray(bunch.data, dtype=float),
        y=np.asarray(bunch.target, dtype=int),
        feature_names=_safe_feature_names(list(bunch.feature_names), bunch.data.shape[1]),
        target_names=[str(v) for v in bunch.target_names],
        description=str(bunch.DESCR),
        task="classification",
        name="wine",
    )


def load_breast_cancer() -> Dataset:
    from sklearn.datasets import load_breast_cancer as sklearn_load_breast_cancer

    bunch = sklearn_load_breast_cancer(as_frame=False)
    return Dataset(
        X=np.asarray(bunch.data, dtype=float),
        y=np.asarray(bunch.target, dtype=int),
        feature_names=_safe_feature_names(list(bunch.feature_names), bunch.data.shape[1]),
        target_names=[str(v) for v in bunch.target_names],
        description=str(bunch.DESCR),
        task="classification",
        name="breast_cancer",
    )


def load_digits() -> Dataset:
    from sklearn.datasets import load_digits as sklearn_load_digits

    bunch = sklearn_load_digits(as_frame=False)
    return Dataset(
        X=np.asarray(bunch.data, dtype=float),
        y=np.asarray(bunch.target, dtype=int),
        feature_names=[f"pixel_{i}" for i in range(bunch.data.shape[1])],
        target_names=[str(v) for v in bunch.target_names],
        description=str(bunch.DESCR),
        task="classification",
        name="digits",
    )


def load_diabetes() -> Dataset:
    from sklearn.datasets import load_diabetes as sklearn_load_diabetes

    bunch = sklearn_load_diabetes(as_frame=False)
    return Dataset(
        X=np.asarray(bunch.data, dtype=float),
        y=np.asarray(bunch.target, dtype=float),
        feature_names=_safe_feature_names(list(bunch.feature_names), bunch.data.shape[1]),
        target_names=None,
        description=str(bunch.DESCR),
        task="regression",
        name="diabetes",
    )


def make_classification_dataset(
    n_samples: int = 300,
    n_features: int = 8,
    n_informative: int = 5,
    n_classes: int = 3,
    random_state: int = 42,
) -> Dataset:
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=0,
        n_classes=n_classes,
        random_state=random_state,
    )
    return Dataset(
        X=np.asarray(X, dtype=float),
        y=np.asarray(y, dtype=int),
        feature_names=[f"feature_{i}" for i in range(n_features)],
        target_names=[f"class_{i}" for i in range(n_classes)],
        description="Synthetic classification task generated by scikit-learn.",
        task="classification",
        name="synthetic_classification",
    )


def make_regression_dataset(
    n_samples: int = 300,
    n_features: int = 8,
    noise: float = 10.0,
    random_state: int = 42,
) -> Dataset:
    from sklearn.datasets import make_regression

    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        noise=noise,
        random_state=random_state,
    )
    return Dataset(
        X=np.asarray(X, dtype=float),
        y=np.asarray(y, dtype=float),
        feature_names=[f"feature_{i}" for i in range(n_features)],
        target_names=None,
        description="Synthetic regression task generated by scikit-learn.",
        task="regression",
        name="synthetic_regression",
    )


def make_clustering_dataset(
    n_samples: int = 300,
    n_centers: int = 4,
    cluster_std: float = 0.65,
    random_state: int = 42,
) -> Dataset:
    from sklearn.datasets import make_blobs

    X, y = make_blobs(
        n_samples=n_samples,
        centers=n_centers,
        cluster_std=cluster_std,
        random_state=random_state,
    )
    return Dataset(
        X=np.asarray(X, dtype=float),
        y=np.asarray(y, dtype=int),
        feature_names=["x", "y"],
        target_names=[f"cluster_{i}" for i in range(n_centers)],
        description="Synthetic Gaussian clusters generated by scikit-learn.",
        task="clustering",
        name="synthetic_clustering",
    )


def make_moons_dataset(
    n_samples: int = 200,
    noise: float = 0.2,
    random_state: int = 42,
) -> Dataset:
    from sklearn.datasets import make_moons

    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    return Dataset(
        X=np.asarray(X, dtype=float),
        y=np.asarray(y, dtype=int),
        feature_names=["x1", "x2"],
        target_names=["outer", "inner"],
        description="Two interleaving moons generated by scikit-learn.",
        task="classification",
        name="moons",
    )


def make_circles_dataset(
    n_samples: int = 200,
    noise: float = 0.1,
    factor: float = 0.5,
    random_state: int = 42,
) -> Dataset:
    from sklearn.datasets import make_circles

    X, y = make_circles(
        n_samples=n_samples,
        noise=noise,
        factor=factor,
        random_state=random_state,
    )
    return Dataset(
        X=np.asarray(X, dtype=float),
        y=np.asarray(y, dtype=int),
        feature_names=["x1", "x2"],
        target_names=["outer", "inner"],
        description="Concentric circles generated by scikit-learn.",
        task="classification",
        name="circles",
    )


def load_classification_dataset(name: str = "iris") -> Dataset:
    normalized = name.strip().lower().replace("-", "_")
    loaders = {
        "iris": load_iris,
        "wine": load_wine,
        "breast_cancer": load_breast_cancer,
        "digits": load_digits,
        "synthetic": make_classification_dataset,
        "synthetic_classification": make_classification_dataset,
        "moons": make_moons_dataset,
        "circles": make_circles_dataset,
    }
    if normalized not in loaders:
        raise ValueError(f"Unknown classification dataset: {name}. Available: {sorted(loaders)}")
    return loaders[normalized]()


def available_datasets() -> dict[str, list[str]]:
    return {
        "classification": [
            "iris",
            "wine",
            "breast_cancer",
            "digits",
            "moons",
            "circles",
            "synthetic",
        ],
        "regression": ["diabetes", "synthetic"],
        "clustering": ["synthetic"],
    }
