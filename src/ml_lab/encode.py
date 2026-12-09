from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .preprocessing import as_2d

HANDLE_UNKNOWN = {"ignore", "error"}


class OneHotEncoderScratch:
    """One-hot encode every column of a 2D array or DataFrame."""

    def __init__(self, drop_first: bool = False, handle_unknown: str = "ignore") -> None:
        if handle_unknown not in HANDLE_UNKNOWN:
            raise ValueError(
                f"Unknown handle_unknown={handle_unknown}. Available: {sorted(HANDLE_UNKNOWN)}"
            )
        self.drop_first = bool(drop_first)
        self.handle_unknown = handle_unknown
        self.categories_: list[np.ndarray] | None = None
        self.n_features_in_: int = 0

    def fit(self, X: Any, y: Any = None) -> OneHotEncoderScratch:
        arr = as_2d(X)
        categories: list[np.ndarray] = []
        for column_index in range(arr.shape[1]):
            column = arr[:, column_index]
            observed = column[~pd.isna(column)]
            unique = pd.unique(observed)
            categories.append(np.asarray(sorted(unique, key=str), dtype=object))
        self.categories_ = categories
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        if self.categories_ is None:
            raise RuntimeError("OneHotEncoderScratch is not fitted: call fit first")
        arr = as_2d(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError("Number of features does not match fit")
        blocks: list[np.ndarray] = []
        for column_index, categories in enumerate(self.categories_):
            column = arr[:, column_index]
            block = np.zeros((len(column), len(categories)), dtype=float)
            for category_index, category in enumerate(categories):
                block[:, category_index] = (column == category).astype(float)
            if self.handle_unknown == "error":
                unknown = ~pd.isna(column) & ~np.isin(column, categories)
                if unknown.any():
                    raise ValueError(
                        f"Unknown categories in column {column_index}: "
                        f"{pd.unique(column[unknown]).tolist()}"
                    )
            if self.drop_first and len(categories) > 1:
                block = block[:, 1:]
            blocks.append(block)
        if not blocks:
            return np.empty((len(arr), 0), dtype=float)
        return np.hstack(blocks)

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if self.categories_ is None:
            raise RuntimeError("OneHotEncoderScratch is not fitted: call fit first")
        names: list[str] = []
        for column_index, categories in enumerate(self.categories_):
            prefix = (
                str(input_features[column_index])
                if input_features is not None
                else f"x{column_index}"
            )
            selected = categories[1:] if self.drop_first else categories
            names.extend(f"{prefix}_{category}" for category in selected)
        return np.asarray(names, dtype=object)
