from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_lab.experiments.tabular import run_tabular_experiment
from ml_lab.schema import DataValidationError
from ml_lab.tracking import predict_with_model


def _write_toy_csv(path: Path) -> None:
    rng = np.random.default_rng(0)
    n_samples = 120
    first = rng.normal(size=n_samples)
    second = rng.normal(size=n_samples)
    noise = rng.normal(scale=0.1, size=n_samples)
    target = (first + second + noise > 0).astype(int)
    frame = pd.DataFrame(
        {
            "first": first,
            "second": second,
            "color": rng.choice(["red", "green", "blue"], size=n_samples),
            "score": first * 2 + rng.normal(size=n_samples),
            "target": target,
        }
    )
    frame.loc[::11, "first"] = np.nan
    frame.loc[::13, "color"] = None
    frame.to_csv(path, index=False)


def test_tabular_classification_end_to_end(tmp_path) -> None:
    csv_path = tmp_path / "toy.csv"
    _write_toy_csv(csv_path)
    summary = run_tabular_experiment(
        csv_path,
        target="target",
        task="classification",
        reports_dir=tmp_path / "reports",
        cv_folds=3,
        n_repeats=1,
        random_state=0,
    )
    assert summary["best_model_name"]
    assert all(row["status"] == "ok" for row in summary["results"])
    assert Path(summary["results_csv"]).exists()
    assert Path(summary["markdown"]).exists()
    assert summary["model_path"] is not None
    assert summary["schema"]["categorical_columns"] == ["color"]

    output_path = tmp_path / "predictions.csv"
    result = predict_with_model(summary["model_path"], csv_path, output_path=output_path)
    assert result["n_rows"] == 120
    assert output_path.exists()
    predictions = pd.read_csv(output_path)
    assert "label" in predictions.columns
    assert set(predictions["label"].astype(str)) <= {"0", "1"}


def test_tabular_validation_error_for_missing_target(tmp_path) -> None:
    csv_path = tmp_path / "toy.csv"
    _write_toy_csv(csv_path)
    with pytest.raises(DataValidationError, match="not found"):
        run_tabular_experiment(
            csv_path,
            target="nope",
            reports_dir=tmp_path / "reports",
            cv_folds=2,
            n_repeats=1,
        )


def test_tabular_regression_end_to_end(tmp_path) -> None:
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "x1": rng.normal(size=80),
            "x2": rng.normal(size=80),
            "group": rng.choice(["a", "b"], size=80),
        }
    )
    frame["y"] = 3.0 * frame["x1"] - 2.0 * frame["x2"] + rng.normal(scale=0.1, size=80)
    csv_path = tmp_path / "reg.csv"
    frame.to_csv(csv_path, index=False)
    summary = run_tabular_experiment(
        csv_path,
        target="y",
        task="regression",
        reports_dir=tmp_path / "reports",
        cv_folds=3,
        n_repeats=1,
        random_state=0,
    )
    assert summary["best_model_name"]
    assert all(row["status"] == "ok" for row in summary["results"])
    assert Path(summary["markdown"]).exists()
    assert summary["model_path"] is not None
