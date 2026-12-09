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


def render_classification_section(summary: dict[str, Any], reports_dir: Path) -> str:
    results = list(summary.get("results", []))
    ok_results = [r for r in results if r.get("status") == "ok"]
    ok_results.sort(key=lambda r: float(r.get("f1_macro") or -1), reverse=True)
    failed = [r for r in results if r.get("status") != "ok"]
    rows = [
        [
            r["model"],
            _fmt(r.get("accuracy")),
            _fmt(r.get("precision_macro")),
            _fmt(r.get("recall_macro")),
            _fmt(r.get("f1_macro")),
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
        "Features are scaled with `StandardScaler` fitted on the training set only.",
        "",
        _markdown_table(
            [
                "Model",
                "Accuracy",
                "Precision macro",
                "Recall macro",
                "F1 macro",
                "Fit, s",
                "Predict, s",
            ],
            rows,
        ),
        "",
        (
            f"**Best model by F1 macro:** `{summary.get('best_model_name', '-')}`. "
            f"Accuracy={_fmt(best.get('accuracy'))}, F1 macro={_fmt(best.get('f1_macro'))}."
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
    if "f1_macro" in figures:
        lines.extend(
            ["![F1 macro]({})".format(_rel(figures["f1_macro"], reports_dir)), ""]
        )
    if "accuracy" in figures:
        lines.extend(
            ["![Accuracy]({})".format(_rel(figures["accuracy"], reports_dir)), ""]
        )
    if "confusion_matrix" in figures:
        lines.extend(
            [
                "![Confusion matrix]({})".format(
                    _rel(figures["confusion_matrix"], reports_dir)
                ),
                "",
            ]
        )
    return "\n".join(lines)


def render_regression_section(summary: dict[str, Any], reports_dir: Path) -> str:
    results = list(summary.get("results", []))
    ok_results = [r for r in results if r.get("status") == "ok"]
    ok_results.sort(key=lambda r: float(r.get("rmse") or float("inf")))
    failed = [r for r in results if r.get("status") != "ok"]
    rows = [
        [
            r["model"],
            _fmt(r.get("mae")),
            _fmt(r.get("mse")),
            _fmt(r.get("rmse")),
            _fmt(r.get("r2")),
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
        "Features are scaled with `StandardScaler` fitted on the training set only. "
        "The target is not scaled.",
        "",
        _markdown_table(["Model", "MAE", "MSE", "RMSE", "R²", "Fit, s"], rows),
        "",
        (
            f"**Best model by RMSE:** `{summary.get('best_model_name', '-')}`. "
            f"RMSE={_fmt(best.get('rmse'))}, R²={_fmt(best.get('r2'))}, MAE={_fmt(best.get('mae'))}."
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
        ("rmse", "RMSE"),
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
        _markdown_table(
            ["Model", "Inertia", "Silhouette", "Adjusted Rand", "Fit, s"], rows
        ),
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
        ("clusters", "Clusters"),
    ]:
        if key in figures:
            lines.extend([f"![{title}]({_rel(figures[key], reports_dir)})", ""])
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


def render_full_report(
    reports_dir: Path,
    classification: dict[str, Any],
    regression: dict[str, Any],
    clustering: dict[str, Any],
    eda_paths: list[Path] | None = None,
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
        f"- Best classification model on Iris by F1 macro: `{best_classification}`.",
        f"- Best regression model on Diabetes by RMSE: `{best_regression}`.",
        f"- Best clustering model on synthetic blobs by silhouette: `{best_clustering}`.",
        "- Scratch models are implemented with NumPy; scikit-learn baselines are included as independent checks.",
        "- Models are compared on identical train/test splits and identical feature scaling.",
        "- Individual model failures are not hidden: they are listed in tables and JSON reports.",
        "",
        render_eda_section(eda_paths, reports_dir),
        "",
        render_classification_section(classification, reports_dir),
        "",
        render_regression_section(regression, reports_dir),
        "",
        render_clustering_section(clustering, reports_dir),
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
