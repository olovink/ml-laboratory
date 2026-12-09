from __future__ import annotations

import pandas as pd
import pytest

from ml_lab.schema import DataValidationError, validate_tabular


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            "color": ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b"],
            "target": [0, 0, 1, 1, 0, 0, 1, 1, 0, 1],
        }
    )


def test_validate_tabular_returns_schema_profile() -> None:
    profile = validate_tabular(_frame(), target="target", task="classification")
    assert profile["n_rows"] == 10
    assert profile["n_features"] == 2
    assert profile["numeric_columns"] == ["x"]
    assert profile["categorical_columns"] == ["color"]
    assert profile["target_classes"] == ["0", "1"]


def test_validate_tabular_missing_target() -> None:
    with pytest.raises(DataValidationError, match="not found"):
        validate_tabular(_frame(), target="nope")


def test_validate_tabular_single_class() -> None:
    frame = _frame()
    frame["target"] = 1
    with pytest.raises(DataValidationError, match="at least 2 classes"):
        validate_tabular(frame, target="target", task="classification")


def test_validate_tabular_regression_target_must_be_numeric() -> None:
    frame = _frame()
    frame["target"] = ["low", "high"] * 5
    with pytest.raises(DataValidationError, match="numeric"):
        validate_tabular(frame, target="target", task="regression")


def test_validate_tabular_duplicate_columns() -> None:
    frame = _frame()
    frame.columns = ["x", "color", "x"]
    with pytest.raises(DataValidationError, match="Duplicate column names"):
        validate_tabular(frame, target="x")


def test_validate_tabular_warns_on_constant_and_missing() -> None:
    frame = _frame()
    frame["constant"] = 1
    frame.loc[0:5, "x"] = None
    profile = validate_tabular(frame, target="target")
    joined = " ".join(profile["warnings"])
    assert "constant" in joined
    assert "missing values" in joined


def test_validate_tabular_rejects_empty_frame() -> None:
    with pytest.raises(DataValidationError, match="no rows"):
        validate_tabular(pd.DataFrame(), target="target")
