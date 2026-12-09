from __future__ import annotations

import pandas as pd

from ml_lab.datasets import load_iris
from ml_lab.eda import (
    correlation_matrix,
    profile_dataframe,
    profile_dataset,
    top_correlations,
)
from ml_lab.experiments.eda_experiment import run_eda_for_dataset


def test_profile_dataframe_counts_missing_duplicates_and_stats() -> None:
    df = pd.DataFrame(
        {"a": [1.0, 3.0, None, 2.0], "b": ["x", "x", "y", "x"], "c": [1, 1, 1, 1]}
    )
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    profile = profile_dataframe(df)
    assert profile["shape"] == {"n_rows": 5, "n_columns": 3}
    assert profile["missing"]["total_cells_missing"] == 1
    assert profile["duplicated_rows"] == 1
    assert "a" in profile["numeric_columns"]
    assert "b" in profile["categorical_columns"]
    numeric_a = next(row for row in profile["numeric_summary"] if row["column"] == "a")
    assert numeric_a["count"] == 4
    assert numeric_a["min"] == 1.0
    assert numeric_a["max"] == 3.0


def test_profile_dataset_iris_target_distribution() -> None:
    profile = profile_dataset(load_iris())
    assert profile["dataset_name"] == "iris"
    assert profile["task"] == "classification"
    assert len(profile["target_distribution"]) == 3  # type: ignore[arg-type]
    assert sum(row["count"] for row in profile["target_distribution"]) == 150  # type: ignore[index]


def test_correlation_and_top_pairs() -> None:
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8], "c": [4, 3, 2, 1]})
    corr = correlation_matrix(df)
    assert corr.loc["a", "b"] == 1.0
    top = top_correlations(df, limit=3)
    assert top[0]["abs_correlation"] == 1.0


def test_run_eda_for_dataset_writes_markdown_json_and_figures(tmp_path) -> None:
    output = run_eda_for_dataset(load_iris(), reports_dir=tmp_path)
    assert output.exists()
    text = output.read_text(encoding="utf-8")
    assert "EDA: iris" in text
    assert (tmp_path / "eda_iris_profile.json").exists()
    assert (tmp_path / "figures" / "eda_iris_distributions.png").exists()
    assert (tmp_path / "figures" / "eda_iris_correlation.png").exists()
    assert (tmp_path / "figures" / "eda_iris_target.png").exists()
