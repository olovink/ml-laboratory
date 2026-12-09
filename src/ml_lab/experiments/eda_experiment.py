from __future__ import annotations

import json
from pathlib import Path

from ..datasets import Dataset, load_classification_dataset, load_diabetes
from ..eda import (
    plot_correlation,
    plot_distributions,
    plot_target,
    profile_dataframe,
    profile_dataset,
    render_eda_markdown,
    top_correlations,
)


def run_eda_for_dataset(dataset: Dataset, reports_dir: Path = Path("reports")) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    name = dataset.name or "dataset"
    frame = dataset.to_frame(target_column="target")
    profile = profile_dataset(dataset, target_column="target")
    correlations = top_correlations(frame.select_dtypes(include="number"), limit=10)

    figure_paths = {
        "Feature distributions": plot_distributions(
            frame, figures_dir / f"eda_{name}_distributions.png"
        ),
        "Correlation": plot_correlation(
            frame, figures_dir / f"eda_{name}_correlation.png"
        ),
        "Target": plot_target(
            dataset, figures_dir / f"eda_{name}_target.png", target_column="target"
        ),
    }
    markdown = render_eda_markdown(
        profile, figure_paths, output_dir=reports_dir, correlations=correlations
    )
    output_path = reports_dir / f"eda_{name}.md"
    output_path.write_text(markdown, encoding="utf-8")

    profile_path = reports_dir / f"eda_{name}_profile.json"
    profile_path.write_text(
        json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output_path


def run_eda(dataset_name: str = "iris", reports_dir: Path = Path("reports")) -> Path:
    normalized = dataset_name.strip().lower().replace("-", "_")
    if normalized in {"diabetes", "regression"}:
        dataset = load_diabetes()
    elif normalized == "synthetic":
        dataset = load_classification_dataset("synthetic")
    else:
        dataset = load_classification_dataset(normalized)
    return run_eda_for_dataset(dataset, reports_dir=reports_dir)


def run_eda_csv(
    csv_path: Path,
    target_column: str | None,
    reports_dir: Path = Path("reports"),
    task: str = "classification",
) -> Path:
    import numpy as np
    import pandas as pd

    frame = pd.read_csv(csv_path)
    if target_column is not None and target_column in frame.columns:
        y_raw = frame[target_column]
        X_frame = frame.drop(columns=[target_column])
        if task == "regression":
            y = pd.to_numeric(y_raw, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            dataset_task = "regression"
            target_names = None
            y_value: np.ndarray = y
        else:
            categories = sorted(y_raw.astype(str).unique().tolist())
            mapping = {value: i for i, value in enumerate(categories)}
            y = y_raw.astype(str).map(mapping).to_numpy(dtype=int)
            dataset_task = "classification"
            target_names = categories
            y_value = y
    else:
        X_frame = frame
        y_value = np.zeros(len(frame), dtype=int)
        dataset_task = "classification"
        target_names = None
        # No target: profile raw CSV directly.
        reports_dir.mkdir(parents=True, exist_ok=True)
        output_path = reports_dir / f"eda_{csv_path.stem}.md"
        profile = profile_dataframe(frame)
        profile["dataset_name"] = csv_path.stem
        profile["task"] = "unsupervised"
        figures_dir = reports_dir / "figures"
        figure_paths = {
            "Feature distributions": plot_distributions(
                frame, figures_dir / f"eda_{csv_path.stem}_distributions.png"
            ),
            "Correlation": plot_correlation(
                frame, figures_dir / f"eda_{csv_path.stem}_correlation.png"
            ),
        }
        markdown = render_eda_markdown(
            profile,
            figure_paths,
            output_dir=reports_dir,
            correlations=top_correlations(frame.select_dtypes(include="number")),
        )
        output_path.write_text(markdown, encoding="utf-8")
        return output_path

    numeric = X_frame.select_dtypes(include="number").fillna(0.0)
    dataset = Dataset(
        X=numeric.to_numpy(dtype=float),
        y=y_value,
        feature_names=list(numeric.columns),
        target_names=target_names,
        description=f"CSV: {csv_path}",
        task=dataset_task,  # type: ignore[arg-type]
        name=csv_path.stem,
    )
    return run_eda_for_dataset(dataset, reports_dir=reports_dir)
