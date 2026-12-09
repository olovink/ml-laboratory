from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class DataValidationError(ValueError):
    """Raised when tabular input data is not usable for an experiment."""


SUPPORTED_TASKS = {"classification", "regression"}


def _supported_feature_dtype(series: pd.Series) -> bool:
    return (
        pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def validate_tabular(
    df: pd.DataFrame,
    target: str | None = None,
    task: str = "classification",
    max_missing_fraction: float = 0.5,
    min_rows: int = 10,
    required_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Validate a tabular dataset before an experiment.

    Returns a schema profile with warnings. Raises :class:`DataValidationError`
    with an actionable message when the data cannot be used.
    """
    if task not in SUPPORTED_TASKS:
        raise DataValidationError(f"Unknown task '{task}'. Supported: {sorted(SUPPORTED_TASKS)}")
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError("Expected a pandas DataFrame")
    if df.empty:
        raise DataValidationError("The dataset contains no rows")
    duplicated = df.columns[df.columns.duplicated()].tolist()
    if duplicated:
        raise DataValidationError(f"Duplicate column names: {duplicated}")
    if required_columns:
        missing_required = [column for column in required_columns if column not in df.columns]
        if missing_required:
            raise DataValidationError(
                f"Required columns are missing: {missing_required}. "
                f"Available columns: {list(df.columns)}"
            )
    if len(df) < min_rows:
        raise DataValidationError(
            f"Too few rows: {len(df)} < {min_rows}. Add more data or lower min_rows."
        )

    target_series: pd.Series | None = None
    if target is not None:
        if target not in df.columns:
            raise DataValidationError(
                f"Target column '{target}' not found. Available columns: {list(df.columns)}"
            )
        target_series = df[target]
        if target_series.isna().all():
            raise DataValidationError(f"Target column '{target}' is empty (all values missing)")
        if task == "classification":
            n_classes = target_series.dropna().nunique()
            if n_classes < 2:
                raise DataValidationError(
                    f"Classification needs at least 2 classes in '{target}', found {n_classes}"
                )
        elif task == "regression":
            numeric_target = pd.to_numeric(target_series, errors="coerce")
            invalid = target_series.notna() & numeric_target.isna()
            if invalid.any():
                examples = target_series[invalid].astype(str).unique()[:3].tolist()
                raise DataValidationError(
                    f"Target '{target}' must be numeric for regression; "
                    f"{int(invalid.sum())} non-numeric values found, e.g. {examples}"
                )

    features = df.drop(columns=[target]) if target is not None else df
    if features.shape[1] == 0:
        raise DataValidationError("No feature columns found")

    warnings: list[str] = []
    for column in features.columns:
        series = features[column]
        if not _supported_feature_dtype(series):
            raise DataValidationError(
                f"Unsupported dtype for column '{column}': {series.dtype}. "
                "Convert it to numeric, string or category."
            )
        missing_fraction = float(series.isna().mean())
        if missing_fraction > max_missing_fraction:
            warnings.append(
                f"Column '{column}' has {missing_fraction:.1%} missing values "
                f"(threshold {max_missing_fraction:.0%}); imputation may be unreliable"
            )
        if series.nunique(dropna=True) <= 1:
            warnings.append(f"Column '{column}' is constant")

    n_missing_target = int(target_series.isna().sum()) if target_series is not None else 0
    if n_missing_target:
        warnings.append(f"{n_missing_target} rows have a missing target and will be dropped")

    numeric_columns = [str(column) for column in features.select_dtypes(include=np.number).columns]
    categorical_columns = [
        str(column) for column in features.columns if str(column) not in numeric_columns
    ]
    target_classes = None
    if target_series is not None and task == "classification":
        target_classes = sorted(str(value) for value in target_series.dropna().unique())

    return {
        "n_rows": len(df),
        "n_features": int(features.shape[1]),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "target": target,
        "task": task,
        "target_classes": target_classes,
        "n_missing_target": n_missing_target,
        "warnings": warnings,
    }
