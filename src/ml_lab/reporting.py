from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if math.isnan(value):
            return "-"
        if value in {float("inf"), float("-inf")}:
            return str(value)
        return f"{value:.{digits}g}"
    return str(value)


def _rel(path: str | Path, reports_dir: Path) -> str:
    path_obj = Path(path)
    try:
        return path_obj.relative_to(reports_dir).as_posix()
    except ValueError:
        pass
    parts = path_obj.as_posix().split("/")
    # Stored paths may be relative to repository root, e.g. reports/figures/x.png.
    if parts and parts[0] == reports_dir.name:
        return Path(*parts[1:]).as_posix()
    if "figures" in parts:
        return "figures/" + parts[parts.index("figures") + 1]
    return path_obj.as_posix()


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _cv_cell(row: dict[str, Any], mean_key: str, ci_key: str) -> str:
    mean = row.get(mean_key)
    if mean is None or not isinstance(mean, int | float) or not math.isfinite(float(mean)):
        return "-"
    ci = row.get(ci_key)
    if ci is None or not isinstance(ci, int | float) or not math.isfinite(float(ci)):
        return _fmt(mean)
    return f"{_fmt(mean)} ± {_fmt(ci)}"


def _cv_or_holdout(row: dict[str, Any], cv_key: str, holdout_key: str, default: float) -> float:
    value = row.get(cv_key)
    if isinstance(value, int | float) and math.isfinite(float(value)):
        return float(value)
    holdout = row.get(holdout_key)
    return float(holdout) if holdout is not None else default


def render_classification_section(summary: dict[str, Any], reports_dir: Path) -> str:
    results = list(summary.get("results", []))
    ok_results = [r for r in results if r.get("status") == "ok"]
    ok_results.sort(
        key=lambda r: _cv_or_holdout(r, "cv_f1_macro_mean", "f1_macro", -1.0),
        reverse=True,
    )
    failed = [r for r in results if r.get("status") != "ok"]
    rows = [
        [
            r["model"],
            _fmt(r.get("accuracy")),
            _fmt(r.get("f1_macro")),
            _fmt(r.get("roc_auc_holdout")),
            _fmt(r.get("brier_score")),
            _cv_cell(r, "cv_f1_macro_mean", "cv_f1_macro_ci"),
            _fmt(r.get("fit_time_seconds"), 3),
            _fmt(r.get("predict_time_seconds"), 3),
        ]
        for r in ok_results
    ]
    failed_rows = [[r["model"], r.get("error", "unknown error")] for r in failed]
    best = summary.get("best_model", {})
    lines = [
        "## 1. Classification",
        "",
        (
            f"Dataset: **{summary.get('dataset', '-')}**. "
            f"Samples: **{summary.get('n_samples', '-')}**, "
            f"features: **{summary.get('n_features', '-')}**, "
            f"classes: **{summary.get('n_classes', '-')}**."
        ),
        "",
        (
            f"Classes: {', '.join(summary.get('target_names', []))}."
            if summary.get("target_names")
            else ""
        ),
        "",
        "Train/test split: 75% / 25%, `random_state=42`, `stratify=y`. "
        f"In addition, repeated {summary.get('cv_folds', 5)}-fold stratified cross-validation "
        f"({summary.get('n_repeats', 3)} repeats) is run on the training set; "
        f"the table shows the mean and the half-width of the {int(float(summary.get('confidence', 0.95)) * 100)}% confidence interval. "
        "Features are scaled with `StandardScaler` fitted on the training set only "
        "(and inside each CV fold).",
        "",
        _markdown_table(
            [
                "Model",
                "Accuracy",
                "F1 macro",
                "ROC AUC",
                "Brier",
                "CV F1 macro",
                "Fit, s",
                "Predict, s",
            ],
            rows,
        ),
        "",
        (
            f"**Best model by {summary.get('selection_metric', 'CV F1 macro')}:** "
            f"`{summary.get('best_model_name', '-')}`. "
            f"Holdout accuracy={_fmt(best.get('accuracy'))}, "
            f"F1 macro={_fmt(best.get('f1_macro'))}, "
            f"ROC AUC={_fmt(best.get('roc_auc_holdout'))}, "
            f"CV F1 macro={_fmt(best.get('cv_f1_macro_mean'))} ± {_fmt(best.get('cv_f1_macro_ci'))}."
        ),
        "",
    ]
    if failed_rows:
        lines.extend(
            [
                "### Failed models",
                "",
                _markdown_table(["Model", "Error"], failed_rows),
                "",
            ]
        )
    figures = summary.get("figures", {})
    for key, title in [
        ("f1_macro", "Holdout F1 macro"),
        ("cv_f1_macro", "CV F1 macro"),
        ("accuracy", "Holdout accuracy"),
        ("confusion_matrix", "Confusion matrix"),
        ("roc_curves", "ROC curves"),
        ("calibration", "Calibration"),
    ]:
        if key in figures:
            lines.extend([f"![{title}]({_rel(figures[key], reports_dir)})", ""])
    return "\n".join(lines)


def render_regression_section(summary: dict[str, Any], reports_dir: Path) -> str:
    results = list(summary.get("results", []))
    ok_results = [r for r in results if r.get("status") == "ok"]
    ok_results.sort(key=lambda r: _cv_or_holdout(r, "cv_rmse_mean", "rmse", float("inf")))
    failed = [r for r in results if r.get("status") != "ok"]
    rows = [
        [
            r["model"],
            _fmt(r.get("mae")),
            _fmt(r.get("rmse")),
            _fmt(r.get("r2")),
            _cv_cell(r, "cv_rmse_mean", "cv_rmse_ci"),
            _fmt(r.get("fit_time_seconds"), 3),
        ]
        for r in ok_results
    ]
    failed_rows = [[r["model"], r.get("error", "unknown error")] for r in failed]
    best = summary.get("best_model", {})
    lines = [
        "## 2. Regression",
        "",
        (
            f"Dataset: **{summary.get('dataset', '-')}**. "
            f"Samples: **{summary.get('n_samples', '-')}**, "
            f"features: **{summary.get('n_features', '-')}**."
        ),
        "",
        "Train/test split: 75% / 25%, `random_state=42`. "
        f"Repeated {summary.get('cv_folds', 5)}-fold cross-validation "
        f"({summary.get('n_repeats', 3)} repeats) is run on the training set; "
        f"the table shows the mean and the half-width of the {int(float(summary.get('confidence', 0.95)) * 100)}% confidence interval. "
        "Features are scaled with `StandardScaler` fitted on the training set only "
        "(and inside each CV fold). The target is not scaled.",
        "",
        _markdown_table(["Model", "MAE", "RMSE", "R²", "CV RMSE", "Fit, s"], rows),
        "",
        (
            f"**Best model by {summary.get('selection_metric', 'CV RMSE')}:** "
            f"`{summary.get('best_model_name', '-')}`. "
            f"Holdout RMSE={_fmt(best.get('rmse'))}, R²={_fmt(best.get('r2'))}, "
            f"MAE={_fmt(best.get('mae'))}, "
            f"CV RMSE={_fmt(best.get('cv_rmse_mean'))} ± {_fmt(best.get('cv_rmse_ci'))}."
        ),
        "",
    ]
    if failed_rows:
        lines.extend(
            [
                "### Failed models",
                "",
                _markdown_table(["Model", "Error"], failed_rows),
                "",
            ]
        )
    figures = summary.get("figures", {})
    for key, title in [
        ("rmse", "Holdout RMSE"),
        ("cv_rmse", "CV RMSE"),
        ("r2", "R²"),
        ("predictions", "Truth vs prediction"),
        ("residuals", "Residuals"),
    ]:
        if key in figures:
            lines.extend([f"![{title}]({_rel(figures[key], reports_dir)})", ""])
    return "\n".join(lines)


def render_clustering_section(summary: dict[str, Any], reports_dir: Path) -> str:
    results = list(summary.get("results", []))
    ok_results = [r for r in results if r.get("status") == "ok"]
    ok_results.sort(key=lambda r: float(r.get("silhouette") or -1), reverse=True)
    failed = [r for r in results if r.get("status") != "ok"]
    rows = [
        [
            r["model"],
            _fmt(r.get("inertia")),
            _fmt(r.get("silhouette")),
            _fmt(r.get("adjusted_rand")),
            _fmt(r.get("fit_time_seconds"), 3),
        ]
        for r in ok_results
    ]
    failed_rows = [[r["model"], r.get("error", "unknown error")] for r in failed]
    best = summary.get("best_model", {})
    lines = [
        "## 3. Clustering",
        "",
        (
            f"Dataset: **{summary.get('dataset', '-')}**. "
            f"Samples: **{summary.get('n_samples', '-')}**, "
            f"features: **{summary.get('n_features', '-')}**, "
            f"k={summary.get('n_clusters', '-')}."
        ),
        "",
        "Data is scaled with `StandardScaler`. The comparison includes KMeans "
        "implemented from scratch (k-means++, several restarts) and "
        "`sklearn.cluster.KMeans`.",
        "",
        (
            f"A k-sweep over k=2..{max(row['k'] for row in summary.get('k_sweep', [{'k': summary.get('n_clusters', 2)}]))} "
            f"suggests k={summary.get('recommended_k', '-')} by silhouette "
            f"(the main comparison uses k={summary.get('n_clusters', '-')})."
        ),
        "",
        _markdown_table(["Model", "Inertia", "Silhouette", "Adjusted Rand", "Fit, s"], rows),
        "",
        (
            f"**Best model by silhouette:** `{summary.get('best_model_name', '-')}`. "
            f"Silhouette={_fmt(best.get('silhouette'))}, inertia={_fmt(best.get('inertia'))}."
        ),
        "",
    ]
    if failed_rows:
        lines.extend(
            [
                "### Failed models",
                "",
                _markdown_table(["Model", "Error"], failed_rows),
                "",
            ]
        )
    figures = summary.get("figures", {})
    for key, title in [
        ("silhouette", "Silhouette"),
        ("inertia", "Inertia"),
        ("k_sweep", "k sweep"),
        ("clusters", "Clusters"),
    ]:
        if key in figures:
            lines.extend([f"![{title}]({_rel(figures[key], reports_dir)})", ""])
    return "\n".join(lines)


def render_benchmark_section(summary: dict[str, Any], reports_dir: Path) -> str:
    ranking = list(summary.get("ranking", []))
    rows = [
        [
            str(position + 1),
            str(row.get("model")),
            f"{float(row.get('mean_rank', float('nan'))):.2f}",
            f"{float(row.get('mean_f1_macro', float('nan'))):.4f}",
        ]
        for position, row in enumerate(ranking)
    ]
    significance = summary.get("significance") or {}
    friedman = significance.get("friedman") or {}
    lines = [
        "## 4. Multi-dataset benchmark",
        "",
        f"Datasets: {', '.join(summary.get('datasets', []))}. "
        f"Repeated {summary.get('cv_folds', 5)}-fold stratified CV "
        f"({summary.get('n_repeats', 3)} repeats) with scaling inside each fold. "
        "Models are ranked per dataset and then averaged (lower mean rank is better).",
        "",
    ]
    if friedman:
        nemenyi = significance.get("nemenyi") or {}
        lines.extend(
            [
                f"Friedman test: chi-square={_fmt(friedman.get('statistic'))}, "
                f"p={_fmt(friedman.get('p_value'))} "
                f"({friedman.get('n_datasets', '-')} datasets, "
                f"{friedman.get('n_models', '-')} models).",
                "",
                "Pairwise two-sided Wilcoxon with Holm correction: `*` in the "
                "significance heatmap marks adjusted p < 0.05. "
                + (
                    f"Nemenyi critical difference = {_fmt(nemenyi.get('critical_difference'))}."
                    if nemenyi
                    else ""
                ),
                "",
            ]
        )
    lines.extend(
        [
            _markdown_table(["#", "Model", "Mean rank", "Mean F1 macro"], rows),
            "",
        ]
    )
    figures = summary.get("figures", {})
    if "heatmap" in figures:
        lines.extend([f"![Benchmark heatmap]({_rel(figures['heatmap'], reports_dir)})", ""])
    if "significance" in figures:
        lines.extend(
            [
                f"![Significance heatmap]({_rel(figures['significance'], reports_dir)})",
                "",
            ]
        )
    if "critical_difference" in figures:
        lines.extend(
            [
                f"![Critical difference]({_rel(figures['critical_difference'], reports_dir)})",
                "",
            ]
        )
    return "\n".join(lines)


def render_eda_section(eda_paths: list[Path], reports_dir: Path) -> str:
    lines = ["## 0. Exploratory data analysis (EDA)", ""]
    if not eda_paths:
        lines.append("No EDA reports were created.")
        return "\n".join(lines)
    for path in eda_paths:
        rel = _rel(path, reports_dir)
        lines.append(f"- [{path.name}]({rel})")
    lines.extend(
        [
            "",
            "Type profiles, missing values, distributions, target summaries, "
            "correlations and basic statistics are saved in the individual EDA reports.",
            "",
        ]
    )
    return "\n".join(lines)


def render_environment_section(environment: dict[str, Any] | None) -> str:
    if not environment:
        return ""
    git = environment.get("git") or {}
    packages = environment.get("packages") or {}
    dirty = " (dirty)" if git.get("dirty") else ""
    lines = [
        "## Run environment",
        "",
        f"- Timestamp: {environment.get('timestamp', '-')}",
        f"- Python: {environment.get('python', '-')}",
        f"- Platform: {environment.get('platform', '-')}",
        f"- Git: {git.get('short_commit') or 'n/a'} ({git.get('branch') or 'n/a'}){dirty}",
    ]
    lines.extend(
        f"- {name}: {version if version is not None else 'not installed'}"
        for name, version in packages.items()
    )
    return "\n".join(lines)


def render_full_report(
    reports_dir: Path,
    classification: dict[str, Any],
    regression: dict[str, Any],
    clustering: dict[str, Any],
    benchmark: dict[str, Any] | None = None,
    eda_paths: list[Path] | None = None,
    environment: dict[str, Any] | None = None,
) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    eda_paths = eda_paths or []
    best_classification = classification.get("best_model_name", "-")
    best_regression = regression.get("best_model_name", "-")
    best_clustering = clustering.get("best_model_name", "-")
    content = [
        "# ML Laboratory: experiment report",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Goal",
        "",
        "Build a reproducible machine-learning laboratory: study the data, "
        "implement algorithms, train models and compare the results.",
        "",
        "## Key findings",
        "",
        f"- Best classification model on {classification.get('dataset', '-')} by CV F1 macro: `{best_classification}`.",
        f"- Best regression model on {regression.get('dataset', '-')} by CV RMSE: `{best_regression}`.",
        f"- Best clustering model on {clustering.get('dataset', '-')} by silhouette: `{best_clustering}`.",
        (
            f"- Best model in the multi-dataset benchmark: `{benchmark.get('top_model')}`."
            if benchmark and benchmark.get("top_model")
            else ""
        ),
        "- Scratch models are implemented with NumPy; scikit-learn baselines are included as independent checks.",
        "- Models are compared on identical train/test splits and identical feature scaling.",
        "- Individual model failures are not hidden: they are listed in tables and JSON reports.",
        "",
        render_environment_section(environment),
        "",
        render_eda_section(eda_paths, reports_dir),
        "",
        render_classification_section(classification, reports_dir),
        "",
        render_regression_section(regression, reports_dir),
        "",
        render_clustering_section(clustering, reports_dir),
        "",
        render_benchmark_section(benchmark, reports_dir) if benchmark else "",
        "",
        "## How to reproduce",
        "",
        "```bash",
        "python -m pip install -e .[dev]",
        "ml-lab all",
        "# or without installing the package:",
        "PYTHONPATH=src python -m ml_lab all",
        "```",
        "",
        "Individual commands: `ml-lab eda`, `ml-lab classification`, "
        "`ml-lab regression`, `ml-lab clustering`, `ml-lab test`.",
        "",
    ]
    output_path = reports_dir / "report.md"
    output_path.write_text("\n".join(content), encoding="utf-8")
    return output_path
