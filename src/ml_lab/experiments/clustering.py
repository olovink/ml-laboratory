from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from ..clustering import KMeansScratch
from ..datasets import load_iris, make_clustering_dataset
from ..jsonutil import write_json
from ..metrics import clustering_metrics
from ..pipeline import Pipeline
from ..plotting import plot_clustering, plot_k_sweep, plot_metric_comparison
from ..preprocessing import StandardScaler
from ..tracking import save_model

MAX_K = 9


def run_clustering_experiment(
    dataset_name: str = "synthetic",
    reports_dir: Path = Path("reports"),
    random_state: int = 42,
    save_best_model: bool = True,
) -> dict[str, Any]:
    normalized = dataset_name.strip().lower().replace("-", "_")
    if normalized == "iris":
        dataset = load_iris()
        dataset.task = "clustering"
        n_clusters = len(dataset.target_names or []) or 3
        true_labels = np.asarray(dataset.y, dtype=int)
    elif normalized in {"synthetic", "blobs"}:
        dataset = make_clustering_dataset(random_state=random_state)
        n_clusters = 4
        true_labels = np.asarray(dataset.y, dtype=int)
    else:
        raise ValueError(f"Unknown clustering dataset: {dataset_name}. Available: synthetic, iris")

    X = np.asarray(dataset.X, dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Model selection sweep: inertia (elbow) and silhouette across k.
    k_values = list(range(2, min(MAX_K, len(X_scaled) - 1) + 1))
    sweep_rows: list[dict[str, Any]] = []
    for k in k_values:
        sweep_model = KMeansScratch(n_clusters=k, n_init=5, random_state=random_state)
        sweep_labels = sweep_model.fit_predict(X_scaled)
        sweep_metrics = clustering_metrics(X_scaled, sweep_labels, true_labels=true_labels)
        sweep_rows.append(
            {
                "k": k,
                "inertia": float(sweep_model.inertia_ or float("nan")),
                "silhouette": float(sweep_metrics["silhouette"]),
                "adjusted_rand": float(sweep_metrics.get("adjusted_rand", float("nan"))),
            }
        )
    valid_sweep = [row for row in sweep_rows if np.isfinite(float(row["silhouette"]))]
    recommended_k = (
        int(max(valid_sweep, key=lambda row: float(row["silhouette"]))["k"])
        if valid_sweep
        else n_clusters
    )

    models: list[tuple[str, Any]] = [
        (
            "KMeans scratch k-means++",
            KMeansScratch(n_clusters=n_clusters, n_init=10, random_state=random_state),
        ),
        (
            "sklearn KMeans",
            KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state),
        ),
    ]

    results: list[dict[str, Any]] = []
    labels_by_model: dict[str, np.ndarray] = {}
    for name, model in models:
        row: dict[str, Any] = {
            "dataset": dataset.name,
            "model": name,
            "n_samples": len(X),
            "n_features": X.shape[1],
            "n_clusters": n_clusters,
            "status": "ok",
            "error": "",
            "inertia": float("nan"),
            "silhouette": float("nan"),
            "adjusted_rand": float("nan"),
            "fit_time_seconds": float("nan"),
            "predict_time_seconds": float("nan"),
        }
        try:
            start = time.perf_counter()
            labels = np.asarray(model.fit_predict(X_scaled), dtype=int)
            fit_time = time.perf_counter() - start
            start = time.perf_counter()
            predicted_again = np.asarray(model.predict(X_scaled), dtype=int)
            predict_time = time.perf_counter() - start
            if not np.array_equal(labels, predicted_again):
                # KMeans is deterministic after fit; preserve fit_predict labels.
                labels = predicted_again
            metrics = clustering_metrics(X_scaled, labels, true_labels=true_labels)
            inertia = float(getattr(model, "inertia_", float("nan")))
            row.update(metrics)
            row["inertia"] = inertia
            row["fit_time_seconds"] = float(fit_time)
            row["predict_time_seconds"] = float(predict_time)
            labels_by_model[name] = labels
        except Exception as exc:
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {exc}"
        results.append(row)

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_csv = reports_dir / "clustering_results.csv"
    pd.DataFrame(results).to_csv(results_csv, index=False)
    sweep_csv = reports_dir / "clustering_k_sweep.csv"
    pd.DataFrame(sweep_rows).to_csv(sweep_csv, index=False)

    ok_results = [
        row
        for row in results
        if row["status"] == "ok" and np.isfinite(float(row.get("silhouette", float("nan"))))
    ]
    if ok_results:
        best = max(ok_results, key=lambda row: float(row["silhouette"]))
    else:
        ok_results = [row for row in results if row["status"] == "ok"]
        if not ok_results:
            write_json(reports_dir / "clustering_results.json", {"results": results})
            raise RuntimeError(
                "No clustering model completed successfully. See clustering_results.csv"
            )
        best = ok_results[0]
    best_name = str(best["model"])
    best_labels = labels_by_model.get(best_name, np.zeros(len(X), dtype=int))

    figure_paths = {
        "silhouette": plot_metric_comparison(
            results,
            "silhouette",
            figures_dir / "clustering_silhouette.png",
            title="Clustering: silhouette",
            higher_is_better=True,
        ),
        "inertia": plot_metric_comparison(
            results,
            "inertia",
            figures_dir / "clustering_inertia.png",
            title="Clustering: inertia",
            higher_is_better=False,
        ),
        "clusters": plot_clustering(
            X_scaled,
            best_labels,
            figures_dir / "clustering_clusters_best.png",
            title=f"Clusters: {best_name}",
            true_labels=true_labels,
        ),
        "k_sweep": plot_k_sweep(
            k_values,
            [row["inertia"] for row in sweep_rows],
            [row["silhouette"] for row in sweep_rows],
            figures_dir / "clustering_k_sweep.png",
            chosen_k=n_clusters,
        ),
    }
    write_json(reports_dir / "clustering_best_model.json", best)

    model_path = None
    models_by_name = dict(models)
    if save_best_model and best_name in models_by_name:
        final_pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", copy.deepcopy(models_by_name[best_name])),
            ]
        )
        final_pipeline.fit(X)
        model_path = save_model(
            reports_dir / "models" / "clustering_best.joblib",
            final_pipeline,
            {
                "task": "clustering",
                "dataset": dataset.name,
                "model_name": best_name,
                "feature_names": [f"feature_{i}" for i in range(X.shape[1])],
                "target_names": None,
                "metrics": {
                    key: best.get(key) for key in ("silhouette", "inertia", "adjusted_rand")
                },
            },
        )

    summary = {
        "dataset": dataset.name,
        "n_samples": len(X),
        "n_features": int(X.shape[1]),
        "n_clusters": int(n_clusters),
        "random_state": random_state,
        "recommended_k": recommended_k,
        "k_sweep": sweep_rows,
        "results": results,
        "best_model": best,
        "best_model_name": best_name,
        "figures": {key: str(path) for key, path in figure_paths.items()},
        "results_csv": str(results_csv),
        "k_sweep_csv": str(sweep_csv),
        "model_path": str(model_path) if model_path is not None else None,
    }
    write_json(reports_dir / "clustering_results.json", summary)
    return summary
