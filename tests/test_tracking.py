from __future__ import annotations

import pandas as pd
import pytest
from sklearn.datasets import load_iris

from ml_lab.linear_model import LogisticRegressionScratch
from ml_lab.pipeline import Pipeline
from ml_lab.preprocessing import StandardScaler
from ml_lab.tracking import (
    create_run_dir,
    list_runs,
    load_model,
    predict_with_model,
    save_model,
)


def test_run_directory_and_listing(tmp_path) -> None:
    context = create_run_dir(tmp_path, {"evaluation": {"cv_folds": 5}}, command="ml-lab all")
    assert context.directory.exists()
    assert (context.directory / "environment.json").exists()
    assert (tmp_path / "latest_run.txt").read_text(encoding="utf-8") == str(context.directory)
    runs = list_runs(tmp_path)
    assert len(runs) == 1
    assert runs[0]["run_id"] == context.run_id
    assert runs[0]["command"] == "ml-lab all"


def test_save_load_and_predict_roundtrip(tmp_path) -> None:
    iris = load_iris()
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegressionScratch(learning_rate=0.1, n_epochs=300)),
        ]
    )
    pipeline.fit(iris.data, iris.target)
    model_path = save_model(
        tmp_path / "model.joblib",
        pipeline,
        {
            "task": "classification",
            "feature_names": [f"f{i}" for i in range(4)],
            "target_names": ["setosa", "versicolor", "virginica"],
        },
    )
    artifact = load_model(model_path)
    assert artifact["kind"] == "ml_lab_model"
    frame = pd.DataFrame(iris.data, columns=[f"f{i}" for i in range(4)])
    result = predict_with_model(model_path, frame, output_path=tmp_path / "pred.csv")
    assert result["n_rows"] == 150
    assert (tmp_path / "pred.csv").exists()
    saved = pd.read_csv(tmp_path / "pred.csv")
    assert "label" in saved.columns
    assert set(saved["label"]) <= {"setosa", "versicolor", "virginica"}


def test_predict_reports_missing_columns(tmp_path) -> None:
    iris = load_iris()
    pipeline = Pipeline(
        [("scaler", StandardScaler()), ("model", LogisticRegressionScratch(n_epochs=50))]
    )
    pipeline.fit(iris.data, iris.target)
    model_path = save_model(
        tmp_path / "model.joblib",
        pipeline,
        {"task": "classification", "feature_names": ["a", "b", "c", "d"]},
    )
    with pytest.raises(ValueError, match="Missing feature columns"):
        predict_with_model(model_path, pd.DataFrame({"a": [1.0]}))


def test_load_model_rejects_foreign_artifact(tmp_path) -> None:
    import joblib

    path = tmp_path / "bad.joblib"
    joblib.dump({"kind": "something_else"}, path)
    with pytest.raises(ValueError, match="Unsupported model artifact"):
        load_model(path)
