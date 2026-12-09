from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .jsonutil import read_json, write_json

MODEL_FORMAT = "ml_lab_model"
MODEL_FORMAT_VERSION = 1
TRACKED_PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "joblib",
]


def git_info(directory: Path | None = None) -> dict[str, Any]:
    cwd = str(directory) if directory is not None else None

    def _run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

    commit = _run("rev-parse", "HEAD")
    if commit.returncode != 0:
        return {"commit": None, "short_commit": None, "branch": None, "dirty": None}
    commit_hash = commit.stdout.strip()
    branch = _run("rev-parse", "--abbrev-ref", "HEAD")
    status = _run("status", "--porcelain")
    return {
        "commit": commit_hash,
        "short_commit": commit_hash[:7],
        "branch": branch.stdout.strip() if branch.returncode == 0 else None,
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def environment_info(directory: Path | None = None) -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "python_full": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "git": git_info(directory),
    }


@dataclass(slots=True)
class RunContext:
    run_id: str
    directory: Path
    environment: dict[str, Any]


def create_run_dir(reports_dir: Path, config: dict[str, Any], command: str) -> RunContext:
    """Create ``reports/runs/<timestamp>_<git-hash>/`` and record the environment."""
    environment = environment_info()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    short = environment["git"].get("short_commit") or "nogit"
    run_id = f"{stamp}_{short}"
    directory = reports_dir / "runs" / run_id
    counter = 1
    while directory.exists():
        run_id = f"{stamp}_{short}_{counter}"
        directory = reports_dir / "runs" / run_id
        counter += 1
    directory.mkdir(parents=True, exist_ok=True)
    payload = {**environment, "run_id": run_id, "command": command, "config": config}
    write_json(directory / "environment.json", payload)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "latest_run.txt").write_text(str(directory), encoding="utf-8")
    return RunContext(run_id=run_id, directory=directory, environment=payload)


def list_runs(reports_dir: Path) -> list[dict[str, Any]]:
    runs_dir = reports_dir / "runs"
    if not runs_dir.exists():
        return []
    rows: list[dict[str, Any]] = []
    for environment_path in sorted(runs_dir.glob("*/environment.json"), reverse=True):
        data = read_json(environment_path)
        git = data.get("git") or {}
        rows.append(
            {
                "run_id": data.get("run_id", environment_path.parent.name),
                "path": str(environment_path.parent),
                "timestamp": data.get("timestamp"),
                "git": git.get("short_commit"),
                "dirty": git.get("dirty"),
                "command": data.get("command"),
            }
        )
    return rows


def save_model(path: Path, pipeline: Any, metadata: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "kind": MODEL_FORMAT,
        "format_version": MODEL_FORMAT_VERSION,
        "pipeline": pipeline,
        "metadata": metadata,
    }
    joblib.dump(artifact, path)
    return path


def load_model(path: Path | str) -> dict[str, Any]:
    artifact = joblib.load(Path(path))
    if not isinstance(artifact, dict) or artifact.get("kind") != MODEL_FORMAT:
        raise ValueError(f"Unsupported model artifact: {path}")
    if "pipeline" not in artifact:
        raise ValueError(f"Model artifact has no pipeline: {path}")
    return artifact


def predict_with_model(
    model_path: Path | str,
    data: pd.DataFrame | Path | str,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load a saved model and predict on a CSV file or DataFrame."""
    artifact = load_model(model_path)
    pipeline = artifact["pipeline"]
    metadata = artifact.get("metadata", {})
    frame = pd.read_csv(data) if isinstance(data, (Path, str)) else data.copy()
    feature_names = metadata.get("feature_names")
    if feature_names:
        missing = [name for name in feature_names if name not in frame.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}. Expected: {feature_names}")
        X = frame[list(feature_names)]
    else:
        target_column = metadata.get("target_column")
        X = (
            frame.drop(columns=[target_column])
            if target_column and target_column in frame.columns
            else frame
        )
    predictions = np.asarray(pipeline.predict(X))
    result = pd.DataFrame({"prediction": predictions})
    target_names = metadata.get("target_names")
    if metadata.get("task") == "classification" and target_names:
        result["label"] = [
            target_names[int(value)] if 0 <= int(value) < len(target_names) else str(value)
            for value in predictions
        ]
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False)
    return {
        "n_rows": len(result),
        "predictions": predictions.tolist(),
        "output_path": str(output_path) if output_path is not None else None,
    }
