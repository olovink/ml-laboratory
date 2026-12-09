from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .config import LabConfig, config_to_dict, load_config
from .experiments.benchmark import run_benchmark_experiment
from .experiments.classification import run_classification_experiment
from .experiments.clustering import run_clustering_experiment
from .experiments.eda_experiment import run_eda, run_eda_csv
from .experiments.nested import run_nested_experiment
from .experiments.regression import run_regression_experiment
from .experiments.tabular import run_tabular_experiment
from .jsonutil import read_json
from .reporting import render_full_report
from .site import build_site
from .tracking import (
    RunContext,
    create_run_dir,
    environment_info,
    list_runs,
    predict_with_model,
)

TRACKED_COMMANDS = {
    "eda",
    "classification",
    "regression",
    "clustering",
    "benchmark",
    "tabular",
    "nested",
    "all",
}


def _print_path(label: str, path: Path) -> None:
    print(f"{label}: {path}")


def _run_environment(args: argparse.Namespace, config: LabConfig) -> tuple[Path, dict | None]:
    reports_dir = (
        Path(args.reports_dir) if args.reports_dir is not None else Path(config.run.reports_dir)
    )
    if args.command in TRACKED_COMMANDS and config.run.track_runs and not args.no_track:
        context: RunContext = create_run_dir(
            reports_dir,
            config_to_dict(config),
            command="ml-lab " + args.command,
        )
        print(f"Run directory: {context.directory}")
        return context.directory, context.environment
    return reports_dir, environment_info()


def run_all(
    config: LabConfig,
    reports_dir: Path,
    random_state: int,
    environment: dict | None = None,
) -> Path:
    evaluation = config.evaluation
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("== EDA ==")
    eda_paths = [
        run_eda(config.data.classification_dataset, reports_dir=reports_dir),
        run_eda(config.data.regression_dataset, reports_dir=reports_dir),
        run_eda(config.data.clustering_dataset, reports_dir=reports_dir),
    ]
    for path in eda_paths:
        print(f"EDA: {path}")

    print("== Classification ==")
    classification = run_classification_experiment(
        config.data.classification_dataset,
        reports_dir=reports_dir,
        random_state=random_state,
        cv_folds=evaluation.cv_folds,
        n_repeats=evaluation.n_repeats,
        confidence=evaluation.confidence,
        save_best_model=config.run.save_models,
    )
    print(f"Best classification model: {classification['best_model_name']}")

    print("== Regression ==")
    regression = run_regression_experiment(
        config.data.regression_dataset,
        reports_dir=reports_dir,
        random_state=random_state,
        cv_folds=evaluation.cv_folds,
        n_repeats=evaluation.n_repeats,
        confidence=evaluation.confidence,
        save_best_model=config.run.save_models,
    )
    print(f"Best regression model: {regression['best_model_name']}")

    print("== Clustering ==")
    clustering = run_clustering_experiment(
        config.data.clustering_dataset,
        reports_dir=reports_dir,
        random_state=random_state,
        save_best_model=config.run.save_models,
    )
    print(f"Best clustering model: {clustering['best_model_name']}")

    print("== Benchmark ==")
    benchmark = run_benchmark_experiment(
        tuple(config.benchmark.datasets),
        reports_dir=reports_dir,
        random_state=random_state,
        cv_folds=evaluation.cv_folds,
        n_repeats=config.benchmark.n_repeats,
        confidence=evaluation.confidence,
    )
    print(f"Benchmark top model: {benchmark['top_model']}")

    print("== Report ==")
    report_path = render_full_report(
        reports_dir=reports_dir,
        classification=classification,
        regression=regression,
        clustering=clustering,
        benchmark=benchmark,
        eda_paths=eda_paths,
        environment=environment,
    )
    _print_path("Report", report_path)
    return report_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ml-lab",
        description="Machine-learning laboratory: EDA, algorithms, training, model comparison",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="TOML config file (see configs/default.toml)",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Where to save reports and figures (overrides config)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
        help="Random seed (overrides config)",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Write directly to the reports directory instead of a timestamped run directory",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eda = subparsers.add_parser("eda", help="Explore the data")
    eda.add_argument(
        "--dataset",
        default=None,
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
        "--dataset", default=None, help="iris, wine, breast_cancer, digits, synthetic"
    )

    regression = subparsers.add_parser("regression", help="Compare regression models")
    regression.add_argument("--dataset", default=None, choices=["diabetes", "synthetic"])

    clustering = subparsers.add_parser("clustering", help="Compare clustering models")
    clustering.add_argument("--dataset", default=None, choices=["synthetic", "iris"])

    benchmark = subparsers.add_parser(
        "benchmark", help="Compare classification models across several datasets"
    )
    benchmark.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Any of: iris, wine, breast_cancer, digits, synthetic",
    )
    benchmark.add_argument("--cv", type=int, default=None, help="Number of CV folds")
    benchmark.add_argument("--repeats", type=int, default=None, help="Number of repeated CV runs")

    tabular = subparsers.add_parser("tabular", help="Train and compare models on a CSV file")
    tabular.add_argument("--csv", type=Path, required=True, help="CSV file")
    tabular.add_argument("--target", required=True, help="Target column name")
    tabular.add_argument(
        "--task",
        choices=["classification", "regression"],
        default="classification",
    )
    tabular.add_argument(
        "--imputation",
        choices=["median", "mean", "iterative"],
        default="median",
        help="Numeric missing-value strategy",
    )
    tabular.add_argument("--cv", type=int, default=None, help="Number of CV folds")
    tabular.add_argument("--repeats", type=int, default=None, help="Number of repeated CV runs")

    predict = subparsers.add_parser("predict", help="Predict with a saved model artifact")
    predict.add_argument("--model", type=Path, required=True, help=".joblib artifact")
    predict.add_argument("--data", type=Path, required=True, help="CSV with features")
    predict.add_argument("--output", type=Path, default=None, help="Optional predictions CSV")

    nested = subparsers.add_parser("nested", help="Nested cross-validation with inner grid search")
    nested.add_argument("--dataset", default=None, help="Dataset name")
    nested.add_argument(
        "--task", choices=["classification", "regression"], default="classification"
    )
    nested.add_argument("--outer-cv", type=int, default=None, help="Outer folds")
    nested.add_argument("--inner-cv", type=int, default=None, help="Inner folds")

    subparsers.add_parser("site", help="Render Markdown reports to a static HTML site")
    subparsers.add_parser("runs", help="List tracked experiment runs")
    subparsers.add_parser(
        "all",
        help="Run EDA + classification + regression + clustering + benchmark + report",
    )
    subparsers.add_parser("test", help="Run pytest")
    return parser


def _handle_runs(reports_dir: Path) -> int:
    runs = list_runs(reports_dir)
    if not runs:
        print(f"No runs found in {reports_dir}")
        return 0
    print(f"{'run_id':<30} {'git':<9} {'best models'}")
    for run in runs:
        best: list[str] = []
        directory = Path(run["path"])
        for filename, label in [
            ("classification_results.json", "clf"),
            ("regression_results.json", "reg"),
            ("clustering_results.json", "cluster"),
        ]:
            summary_path = directory / filename
            if not summary_path.exists():
                continue
            try:
                data = read_json(summary_path)
                best_name = data.get("best_model_name") or (data.get("best_model") or {}).get(
                    "model"
                )
                if best_name:
                    best.append(f"{label}={best_name}")
            except Exception:
                continue
        dirty = "*" if run.get("dirty") else ""
        print(f"{run['run_id']!s:<30} {run.get('git') or '-'!s:<8}{dirty} {'; '.join(best) or '-'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)
    random_state = args.random_state if args.random_state is not None else config.run.random_seed
    evaluation = config.evaluation

    if args.command in {"test", "runs", "predict", "site"}:
        reports_dir = (
            Path(args.reports_dir) if args.reports_dir is not None else Path(config.run.reports_dir)
        )
        if args.command == "test":
            completed = subprocess.run([sys.executable, "-m", "pytest"], check=False)
            return int(completed.returncode)
        if args.command == "runs":
            return _handle_runs(reports_dir)
        if args.command == "site":
            _print_path("Site", build_site(reports_dir))
            return 0
        result = predict_with_model(args.model, args.data, args.output)
        print(f"Predictions: {result['n_rows']} rows")
        if result["output_path"]:
            _print_path("Saved", Path(result["output_path"]))
        return 0

    reports_dir, environment = _run_environment(args, config)

    if args.command == "eda":
        if args.csv is not None:
            output_path = run_eda_csv(
                args.csv,
                target_column=args.target,
                reports_dir=reports_dir,
                task=args.task,
            )
        else:
            dataset_name = args.dataset or config.data.classification_dataset
            output_path = run_eda(dataset_name, reports_dir=reports_dir)
        _print_path("EDA report", output_path)
        return 0

    if args.command == "classification":
        summary = run_classification_experiment(
            args.dataset or config.data.classification_dataset,
            reports_dir=reports_dir,
            random_state=random_state,
            cv_folds=evaluation.cv_folds,
            n_repeats=evaluation.n_repeats,
            confidence=evaluation.confidence,
            save_best_model=config.run.save_models,
        )
        _print_path("Results", Path(summary["results_csv"]))
        print(f"Best model: {summary['best_model_name']}")
        return 0

    if args.command == "regression":
        summary = run_regression_experiment(
            args.dataset or config.data.regression_dataset,
            reports_dir=reports_dir,
            random_state=random_state,
            cv_folds=evaluation.cv_folds,
            n_repeats=evaluation.n_repeats,
            confidence=evaluation.confidence,
            save_best_model=config.run.save_models,
        )
        _print_path("Results", Path(summary["results_csv"]))
        print(f"Best model: {summary['best_model_name']}")
        return 0

    if args.command == "clustering":
        summary = run_clustering_experiment(
            args.dataset or config.data.clustering_dataset,
            reports_dir=reports_dir,
            random_state=random_state,
            save_best_model=config.run.save_models,
        )
        _print_path("Results", Path(summary["results_csv"]))
        print(f"Best model: {summary['best_model_name']}")
        return 0

    if args.command == "benchmark":
        summary = run_benchmark_experiment(
            tuple(args.datasets or config.benchmark.datasets),
            reports_dir=reports_dir,
            random_state=random_state,
            cv_folds=args.cv or evaluation.cv_folds,
            n_repeats=args.repeats or config.benchmark.n_repeats,
            confidence=evaluation.confidence,
        )
        _print_path("Results", Path(summary["results_csv"]))
        print(f"Top model: {summary['top_model']}")
        return 0

    if args.command == "tabular":
        summary = run_tabular_experiment(
            args.csv,
            target=args.target,
            task=args.task,
            reports_dir=reports_dir,
            random_state=random_state,
            cv_folds=args.cv or evaluation.cv_folds,
            n_repeats=args.repeats or evaluation.n_repeats,
            confidence=evaluation.confidence,
            imputation=args.imputation,
            save_best_model=config.run.save_models,
        )
        _print_path("Results", Path(summary["results_csv"]))
        _print_path("Markdown", Path(summary["markdown"]))
        print(f"Best model: {summary['best_model_name']}")
        return 0

    if args.command == "nested":
        summary = run_nested_experiment(
            dataset_name=args.dataset
            or (
                config.data.classification_dataset
                if args.task == "classification"
                else config.data.regression_dataset
            ),
            task=args.task,
            reports_dir=reports_dir,
            random_state=random_state,
            outer_cv=args.outer_cv or evaluation.cv_folds,
            inner_cv=args.inner_cv or max(2, evaluation.cv_folds - 2),
            confidence=evaluation.confidence,
        )
        _print_path("Results", Path(summary["results_csv"]))
        _print_path("Markdown", Path(summary["markdown"]))
        return 0

    if args.command == "all":
        run_all(
            config,
            reports_dir=reports_dir,
            random_state=random_state,
            environment=environment,
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2
