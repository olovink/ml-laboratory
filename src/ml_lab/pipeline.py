from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _fit_transform(step: Any, X: Any, y: Any = None) -> Any:
    return step.fit_transform(X, y)


def _is_predictor(step: Any) -> bool:
    return hasattr(step, "predict")


class Pipeline:
    """Chain preprocessing steps and an optional final estimator.

    Every step except the last is fitted with ``fit_transform``. The last step
    is fitted with ``fit`` if it is a predictor, otherwise with
    ``fit_transform``. ``predict``/``predict_proba`` transform through the
    preprocessing steps and delegate to the final estimator.
    """

    def __init__(self, steps: list[tuple[str, Any]]) -> None:
        if not steps:
            raise ValueError("steps must not be empty")
        names = [name for name, _ in steps]
        if len(set(names)) != len(names):
            raise ValueError("step names must be unique")
        self.steps = list(steps)

    def _fit_until_last(self, X: Any, y: Any = None) -> Any:
        transformed = X
        for _, step in self.steps[:-1]:
            transformed = _fit_transform(step, transformed, y)
        return transformed

    def fit(self, X: Any, y: Any = None) -> Pipeline:
        transformed = self._fit_until_last(X, y)
        final = self.steps[-1][1]
        if _is_predictor(final):
            final.fit(transformed, y)
        else:
            final.fit_transform(transformed, y)
        self.named_steps_ = {name: step for name, step in self.steps}
        return self

    def _transform_until_last(self, X: Any) -> Any:
        transformed = X
        for _, step in self.steps[:-1]:
            transformed = step.transform(transformed)
        return transformed

    def transform(self, X: Any) -> Any:
        transformed = self._transform_until_last(X)
        final = self.steps[-1][1]
        if hasattr(final, "transform"):
            return final.transform(transformed)
        return transformed

    def fit_transform(self, X: Any, y: Any = None) -> Any:
        transformed = self._fit_until_last(X, y)
        final = self.steps[-1][1]
        if hasattr(final, "fit_transform"):
            return final.fit_transform(transformed, y)
        final.fit(transformed, y)
        return transformed

    def predict(self, X: Any) -> np.ndarray:
        final = self.steps[-1][1]
        if not hasattr(final, "predict"):
            raise TypeError("The final step of this Pipeline has no predict method")
        return final.predict(self._transform_until_last(X))

    def predict_proba(self, X: Any) -> np.ndarray:
        final = self.steps[-1][1]
        if not hasattr(final, "predict_proba"):
            raise TypeError("The final step of this Pipeline has no predict_proba method")
        return final.predict_proba(self._transform_until_last(X))

    @property
    def classes_(self) -> np.ndarray | None:
        final = self.steps[-1][1]
        return getattr(final, "classes_", None)

    def get_feature_names_out(self, input_features: Any = None) -> Any:
        names = input_features
        for _, step in self.steps:
            if hasattr(step, "get_feature_names_out"):
                names = step.get_feature_names_out(names)
        return names


class ColumnTransformerScratch:
    """Apply different transformers to different DataFrame columns.

    Transformers are ``(name, transformer, columns)`` tuples. The output is the
    horizontal concatenation of each transformer's output. ``remainder`` can be
    ``"drop"`` or ``"passthrough"`` (numeric columns only).
    """

    def __init__(
        self,
        transformers: list[tuple[str, Any, list[str]]],
        remainder: str = "drop",
    ) -> None:
        if not transformers:
            raise ValueError("transformers must not be empty")
        if remainder not in {"drop", "passthrough"}:
            raise ValueError("remainder must be 'drop' or 'passthrough'")
        names = [name for name, _, _ in transformers]
        if len(set(names)) != len(names):
            raise ValueError("transformer names must be unique")
        self.transformers = list(transformers)
        self.remainder = remainder
        self.transformers_: list[tuple[str, Any, list[str]]] | None = None
        self.remainder_columns_: list[str] = []
        self.feature_names_out_: np.ndarray | None = None

    @staticmethod
    def _check_frame(X: Any) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ColumnTransformerScratch expects a pandas DataFrame")
        if len(X) == 0:
            raise ValueError("X must not be empty")
        if X.columns.duplicated().any():
            raise ValueError("X has duplicate column names")
        return X

    def fit(self, X: Any, y: Any = None) -> ColumnTransformerScratch:
        frame = self._check_frame(X)
        used: list[str] = []
        fitted: list[tuple[str, Any, list[str]]] = []
        feature_names: list[str] = []
        for name, transformer, columns in self.transformers:
            column_list = [str(column) for column in columns]
            if not column_list:
                raise ValueError(f"Transformer '{name}' has no columns")
            missing = [column for column in column_list if column not in frame.columns]
            if missing:
                raise ValueError(f"Columns not found in X for '{name}': {missing}")
            if set(column_list) & set(used):
                raise ValueError(
                    f"Columns are used by more than one transformer: {sorted(set(column_list) & set(used))}"
                )
            used.extend(column_list)
            subset = frame.loc[:, column_list]
            _fit_transform(transformer, subset, y)
            fitted.append((name, transformer, column_list))
            if hasattr(transformer, "get_feature_names_out"):
                try:
                    names = transformer.get_feature_names_out(column_list)
                except TypeError:
                    names = transformer.get_feature_names_out()
            else:
                names = np.asarray(column_list, dtype=object)
            feature_names.extend(f"{name}__{value}" for value in names)
        self.remainder_columns_ = [column for column in frame.columns if column not in used]
        if self.remainder == "passthrough":
            for column in self.remainder_columns_:
                if not pd.api.types.is_numeric_dtype(frame[column]):
                    raise ValueError(
                        f"Remainder column '{column}' is not numeric; encode it explicitly"
                    )
                feature_names.append(str(column))
        self.transformers_ = fitted
        self.feature_names_out_ = np.asarray(feature_names, dtype=object)
        return self

    def transform(self, X: Any) -> np.ndarray:
        if self.transformers_ is None:
            raise RuntimeError("ColumnTransformerScratch is not fitted: call fit first")
        frame = self._check_frame(X)
        blocks: list[np.ndarray] = []
        for _, transformer, columns in self.transformers_:
            missing = [column for column in columns if column not in frame.columns]
            if missing:
                raise ValueError(f"Columns not found in X: {missing}")
            output = transformer.transform(frame.loc[:, columns])
            blocks.append(np.asarray(output, dtype=float))
        if self.remainder == "passthrough" and self.remainder_columns_:
            blocks.append(frame.loc[:, self.remainder_columns_].to_numpy(dtype=float))
        if not blocks:
            return np.empty((len(frame), 0), dtype=float)
        return np.hstack(blocks)

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def get_feature_names_out(self) -> np.ndarray:
        if self.feature_names_out_ is None:
            raise RuntimeError("ColumnTransformerScratch is not fitted: call fit first")
        return self.feature_names_out_
