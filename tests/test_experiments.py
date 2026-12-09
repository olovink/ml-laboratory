from __future__ import annotations

from pathlib import Path

from ml_lab.experiments.benchmark import run_benchmark_experiment
from ml_lab.experiments.classification import run_classification_experiment
from ml_lab.experiments.clustering import run_clustering_experiment
from ml_lab.experiments.regression import run_regression_experiment


def test_classification_experiment_end_to_end(tmp_path: Path) -> None:
    summary = run_classification_experiment(
        "iris", reports_dir=tmp_path, random_state=42, cv_folds=3
    )
    assert summary["best_model_name"]
    assert all(row["status"] == "ok" for row in summary["results"])
    assert all(not row["cv_error"] for row in summary["results"])
    assert (tmp_path / "classification_results.csv").exists()
    assert (tmp_path / "classification_best_model.json").exists()
    assert (tmp_path / "figures" / "classification_confusion_matrix.png").exists()
    assert (tmp_path / "figures" / "classification_cv_f1_macro.png").exists()


def test_regression_experiment_end_to_end(tmp_path: Path) -> None:
    summary = run_regression_experiment(
        "synthetic", reports_dir=tmp_path, random_state=42, cv_folds=3
    )
    assert summary["best_model_name"]
    assert all(row["status"] == "ok" for row in summary["results"])
    assert (tmp_path / "regression_results.csv").exists()
    assert (tmp_path / "figures" / "regression_cv_rmse.png").exists()


def test_clustering_experiment_end_to_end(tmp_path: Path) -> None:
    summary = run_clustering_experiment("synthetic", reports_dir=tmp_path, random_state=42)
    assert summary["best_model_name"]
    assert summary["k_sweep"]
    assert (tmp_path / "clustering_k_sweep.csv").exists()
    assert (tmp_path / "figures" / "clustering_k_sweep.png").exists()


def test_benchmark_experiment_end_to_end(tmp_path: Path) -> None:
    summary = run_benchmark_experiment(
        datasets=("iris", "wine"),
        reports_dir=tmp_path,
        random_state=42,
        cv_folds=3,
        n_repeats=1,
    )
    assert summary["top_model"]
    assert summary["ranking"]
    assert all("model" in row and "mean_rank" in row for row in summary["ranking"])
    assert summary["significance"] is not None
    assert (tmp_path / "benchmark_results.csv").exists()
    assert (tmp_path / "benchmark_ranking.csv").exists()
    assert (tmp_path / "benchmark.md").exists()
    assert (tmp_path / "figures" / "benchmark_f1_heatmap.png").exists()
