from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .datasets import Dataset


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value_float = float(value)
        return value_float if np.isfinite(value_float) else None
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Return a JSON-serializable profile of a pandas DataFrame."""
    n_rows, n_columns = df.shape
    missing_counts = df.isna().sum()
    missing_percent = (
        (missing_counts / n_rows * 100.0) if n_rows else missing_counts * 0.0
    )
    duplicated_rows = int(df.duplicated().sum())
    dtypes = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
    numeric_columns = [str(col) for col in df.select_dtypes(include=np.number).columns]
    categorical_columns = [
        str(col) for col in df.columns if str(col) not in numeric_columns
    ]

    numeric_summary: list[dict[str, Any]] = []
    for col in df.select_dtypes(include=np.number).columns:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            stats = {
                "count": 0,
                "mean": None,
                "std": None,
                "min": None,
                "q1": None,
                "median": None,
                "q3": None,
                "max": None,
            }
        else:
            stats = {
                "count": int(series.count()),
                "mean": _jsonable(series.mean()),
                "std": _jsonable(series.std()),
                "min": _jsonable(series.min()),
                "q1": _jsonable(series.quantile(0.25)),
                "median": _jsonable(series.median()),
                "q3": _jsonable(series.quantile(0.75)),
                "max": _jsonable(series.max()),
            }
        numeric_summary.append({"column": str(col), **stats})

    categorical_summary: list[dict[str, Any]] = []
    for col in df.columns:
        if str(col) in numeric_columns:
            continue
        value_counts = df[col].astype("string").value_counts(dropna=False).head(10)
        categorical_summary.append(
            {
                "column": str(col),
                "n_unique": int(df[col].nunique(dropna=True)),
                "top_values": [
                    {"value": str(idx), "count": int(count)}
                    for idx, count in value_counts.items()
                ],
            }
        )

    return {
        "shape": {"n_rows": int(n_rows), "n_columns": int(n_columns)},
        "columns": [str(col) for col in df.columns],
        "dtypes": dtypes,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "missing": {
            "total_cells_missing": int(missing_counts.sum()),
            "columns_with_missing": int((missing_counts > 0).sum()),
            "per_column_count": {
                str(col): int(missing_counts[col]) for col in df.columns
            },
            "per_column_percent": {
                str(col): float(missing_percent[col]) for col in df.columns
            },
        },
        "duplicated_rows": duplicated_rows,
        "n_unique_per_column": {
            str(col): int(df[col].nunique(dropna=True)) for col in df.columns
        },
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
    }


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes(include=np.number)
    if numeric.shape[1] == 0:
        return pd.DataFrame()
    return numeric.corr(numeric_only=True)


def profile_dataset(dataset: Dataset, target_column: str = "target") -> dict[str, Any]:
    frame = dataset.to_frame(target_column=target_column)
    profile = profile_dataframe(frame)
    profile["dataset_name"] = dataset.name
    profile["task"] = dataset.task
    profile["description"] = dataset.description
    profile["target_column"] = target_column if dataset.y is not None else None
    profile["feature_names"] = dataset.feature_names
    if dataset.y is not None:
        if dataset.task == "classification":
            target = pd.Series(dataset.y)
            counts = target.value_counts().sort_index()
            names = dataset.target_names
            target_distribution = []
            for label, count in counts.items():
                label_int = int(label)
                target_distribution.append(
                    {
                        "label": names[label_int]
                        if names and label_int < len(names)
                        else str(label),
                        "id": label_int,
                        "count": int(count),
                        "percent": float(count / len(target) * 100.0),
                    }
                )
            profile["target_distribution"] = target_distribution
        else:
            target_numeric = pd.to_numeric(
                pd.Series(dataset.y), errors="coerce"
            ).dropna()
            profile["target_distribution"] = {
                "count": int(target_numeric.count()),
                "mean": float(target_numeric.mean()) if len(target_numeric) else None,
                "std": float(target_numeric.std()) if len(target_numeric) else None,
                "min": float(target_numeric.min()) if len(target_numeric) else None,
                "max": float(target_numeric.max()) if len(target_numeric) else None,
            }
    return profile


def plot_distributions(
    df: pd.DataFrame, output_path: Path, max_columns: int = 12
) -> Path:
    numeric = df.select_dtypes(include=np.number)
    columns = list(numeric.columns[:max_columns])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not columns:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No numeric features", ha="center", va="center")
        ax.axis("off")
        fig.savefig(output_path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        return output_path
    n_cols = min(3, len(columns))
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows))
    axes_arr = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes_arr, columns, strict=False):
        values = pd.to_numeric(numeric[col], errors="coerce").dropna().to_numpy()
        ax.hist(
            values,
            bins=min(30, max(5, int(np.sqrt(len(values))))),
            color="#4C78A8",
            edgecolor="white",
        )
        ax.set_title(str(col))
    for ax in axes_arr[len(columns) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_correlation(df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    corr = correlation_matrix(df)
    fig, ax = plt.subplots(
        figsize=(
            max(8, 0.45 * len(corr.columns) + 4),
            max(6, 0.45 * len(corr.columns) + 3),
        )
    )
    if corr.empty:
        ax.text(0.5, 0.5, "No numeric features", ha="center", va="center")
        ax.axis("off")
    else:
        matrix = corr.to_numpy(dtype=float)
        image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(
            range(len(corr.columns)),
            labels=[str(c) for c in corr.columns],
            rotation=90,
            fontsize=8,
        )
        ax.set_yticks(
            range(len(corr.columns)), labels=[str(c) for c in corr.columns], fontsize=8
        )
        fig.colorbar(image, ax=ax, shrink=0.8)
        ax.set_title("Feature correlation")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_target(
    dataset: Dataset, output_path: Path, target_column: str = "target"
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if dataset.y is None:
        ax.text(0.5, 0.5, "No target", ha="center", va="center")
        ax.axis("off")
    elif dataset.task == "classification":
        target = pd.Series(dataset.y)
        counts = target.value_counts().sort_index()
        labels = [
            dataset.target_names[int(i)]
            if dataset.target_names and int(i) < len(dataset.target_names)
            else str(i)
            for i in counts.index
        ]
        ax.bar(labels, counts.to_numpy(), color="#59A14F")
        ax.set_title("Class distribution")
        ax.set_xlabel("Class")
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=30)
    else:
        values = (
            pd.to_numeric(pd.Series(dataset.y), errors="coerce").dropna().to_numpy()
        )
        ax.hist(values, bins=30, color="#F28E2B", edgecolor="white")
        ax.set_title("Target distribution")
        ax.set_xlabel(target_column)
        ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def top_correlations(df: pd.DataFrame, limit: int = 10) -> list[dict[str, Any]]:
    corr = correlation_matrix(df)
    if corr.empty:
        return []
    pairs: list[dict[str, Any]] = []
    columns = list(corr.columns)
    for i, col_a in enumerate(columns):
        for col_b in columns[i + 1 :]:
            value = corr.loc[col_a, col_b]
            if pd.notna(value):
                pairs.append(
                    {
                        "feature_a": str(col_a),
                        "feature_b": str(col_b),
                        "correlation": float(value),
                        "abs_correlation": float(abs(value)),
                    }
                )
    pairs.sort(key=lambda item: item["abs_correlation"], reverse=True)
    return pairs[:limit]


def render_eda_markdown(
    profile: dict[str, Any],
    figure_paths: dict[str, Path],
    output_dir: Path,
    correlations: list[dict[str, Any]] | None = None,
) -> str:
    shape = profile["shape"]
    name = profile.get("dataset_name") or "dataset"
    lines = [
        f"# EDA: {name}",
        "",
        f"**Task:** {profile.get('task', '-')}",
        "",
        profile.get("description", ""),
        "",
        "## Shape and types",
        "",
        f"- Rows: **{shape['n_rows']}**",
        f"- Columns: **{shape['n_columns']}**",
        f"- Features: **{len(profile.get('feature_names', []))}**",
        f"- Total missing cells: **{profile['missing']['total_cells_missing']}**",
        f"- Duplicated rows: **{profile['duplicated_rows']}**",
        "",
        "### Data types",
        "",
    ]
    for col, dtype in profile["dtypes"].items():
        lines.append(f"- `{col}`: `{dtype}`")
    lines.extend(
        [
            "",
            "## Numeric features",
            "",
            "| Feature | mean | std | min | q1 | median | q3 | max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in profile["numeric_summary"]:
        if row["column"] == profile.get("target_column"):
            continue

        def fmt(value: Any) -> str:
            return "-" if value is None else f"{value:.4g}"

        lines.append(
            f"| `{row['column']}` | {fmt(row['mean'])} | {fmt(row['std'])} | {fmt(row['min'])} | {fmt(row['q1'])} | {fmt(row['median'])} | {fmt(row['q3'])} | {fmt(row['max'])} |"
        )
    lines.extend(["", "## Target", ""])
    target_distribution = profile.get("target_distribution")
    if isinstance(target_distribution, list):
        lines.extend(["| Class | id | Count | % |", "|---|---:|---:|---:|"])
        for row in target_distribution:
            lines.append(
                f"| {row['label']} | {row['id']} | {row['count']} | {row['percent']:.2f} |"
            )
    elif isinstance(target_distribution, dict):
        for key, value in target_distribution.items():
            lines.append(f"- {key}: {value}")
    else:
        lines.append("No target specified.")
    if correlations:
        lines.extend(
            ["", "## Strongest correlations", "", "| A | B | r |", "|---|---|---:|"]
        )
        for row in correlations:
            lines.append(
                f"| `{row['feature_a']}` | `{row['feature_b']}` | {row['correlation']:.4f} |"
            )
    lines.extend(["", "## Figures", ""])
    for title, path in figure_paths.items():
        try:
            relative = path.relative_to(output_dir)
        except ValueError:
            relative = path
        lines.append(f"### {title}")
        lines.append("")
        lines.append(f"![{title}]({relative.as_posix()})")
        lines.append("")
    return "\n".join(lines)
