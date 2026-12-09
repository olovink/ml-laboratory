from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .experiments.benchmark import run_benchmark_experiment
from .experiments.classification import run_classification_experiment
from .experiments.clustering import run_clustering_experiment
from .experiments.eda_experiment import run_eda, run_eda_csv
from .experiments.regression import run_regression_experiment
from .reporting import render_full_report


def _print_path(label: str, path: Path) -> None:
    print(f"{label}: {path}")


def run_all(reports_dir: Path, random_state: int = 42) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("== EDA ==")
    eda_paths = [
        run_eda("iris", reports_dir=reports_dir),
        run_eda("diabetes", reports_dir=reports_dir),
        run_eda("synthetic", reports_dir=reports_dir),
    ]
    for path in eda_paths:
        print(f"EDA: {path}")

    print("== Classification ==")
    classification = run_classification_experiment(
        "iris", reports_dir=reports_dir, random_state=random_state
    )
    print(f"Best classification model: {classification['best_model_name']}")

    print("== Regression ==")
    regression = run_regression_experiment(
        "diabetes", reports_dir=reports_dir, random_state=random_state
    )
    print(f"Best regression model: {regression['best_model_name']}")

    print("== Clustering ==")
    clustering = run_clustering_experiment(
        "synthetic", reports_dir=reports_dir, random_state=random_state
    )
    print(f"Best clustering model: {clustering['best_model_name']}")

    print("== Benchmark ==")
    benchmark = run_benchmark_experiment(reports_dir=reports_dir, random_state=random_state)
    print(f"Benchmark top model: {benchmark['top_model']}")

    print("== Report ==")
    report_path = render_full_report(
        reports_dir=reports_dir,
        classification=classification,
        regression=regression,
        clustering=clustering,
        benchmark=benchmark,
        eda_paths=eda_paths,
    )
    _print_path("Report", report_path)
    return report_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ml-lab",
        description="Machine-learning laboratory: EDA, algorithms, training, model comparison",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Where to save reports and figures",
    )
    parser.add_argument(
        "--random-state", type=int, default=42, help="Random seed for reproducibility"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eda = subparsers.add_parser("eda", help="Explore the data")
    eda.add_argument(
        "--dataset",
        default="iris",
        help="iris, wine, breast_cancer, digits, diabetes, synthetic",
    )
    eda.add_argument("--csv", type=Path, default=None, help="CSV path instead of a bundled dataset")
    eda.add_argument("--target", default=None, help="Target column name for CSV")
    eda.add_argument(
        "--task",
        choices=["classification", "regression"],
        default="classification",
        help="Target type for CSV",
    )

    classification = subparsers.add_parser("classification", help="Compare classification models")
    classification.add_argument(
        "--dataset", default="iris", help="iris, wine, breast_cancer, digits, synthetic"
    )

    regression = subparsers.add_parser("regression", help="Compare regression models")
    regression.add_argument("--dataset", default="diabetes", choices=["diabetes", "synthetic"])

    clustering = subparsers.add_parser("clustering", help="Compare clustering models")
    clustering.add_argument("--dataset", default="synthetic", choices=["synthetic", "iris"])

    benchmark = subparsers.add_parser(
        "benchmark", help="Compare classification models across several datasets"
    )
    benchmark.add_argument(
        "--datasets",
        nargs="+",
        default=["iris", "wine", "breast_cancer"],
        help="Any of: iris, wine, breast_cancer, digits, synthetic",
    )
    benchmark.add_argument("--cv", type=int, default=5, help="Number of CV folds")

    subparsers.add_parser(
        "all",
        help="Run EDA + classification + regression + clustering + benchmark + report",
    )
    subparsers.add_parser("test", help="Run pytest")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    reports_dir: Path = args.reports_dir
    random_state: int = args.random_state

    if args.command == "eda":
        if args.csv is not None:
            output_path = run_eda_csv(
                args.csv,
                target_column=args.target,
                reports_dir=reports_dir,
                task=args.task,
            )
        else:
            output_path = run_eda(args.dataset, reports_dir=reports_dir)
        _print_path("EDA report", output_path)
        return 0

    if args.command == "classification":
        summary = run_classification_experiment(
            args.dataset, reports_dir=reports_dir, random_state=random_state
        )
        _print_path("Results", Path(summary["results_csv"]))
        print(f"Best model: {summary['best_model_name']}")
        return 0

    if args.command == "regression":
        summary = run_regression_experiment(
            args.dataset, reports_dir=reports_dir, random_state=random_state
        )
        _print_path("Results", Path(summary["results_csv"]))
        print(f"Best model: {summary['best_model_name']}")
        return 0

    if args.command == "clustering":
        summary = run_clustering_experiment(
            args.dataset, reports_dir=reports_dir, random_state=random_state
        )
        _print_path("Results", Path(summary["results_csv"]))
        print(f"Best model: {summary['best_model_name']}")
        return 0

    if args.command == "benchmark":
        summary = run_benchmark_experiment(
            tuple(args.datasets),
            reports_dir=reports_dir,
            random_state=random_state,
            cv_folds=args.cv,
        )
        _print_path("Results", Path(summary["results_csv"]))
        print(f"Top model: {summary['top_model']}")
        return 0

    if args.command == "all":
        run_all(reports_dir=reports_dir, random_state=random_state)
        return 0

    if args.command == "test":
        completed = subprocess.run([sys.executable, "-m", "pytest"], check=False)
        return int(completed.returncode)

    parser.error(f"Unknown command: {args.command}")
    return 2
