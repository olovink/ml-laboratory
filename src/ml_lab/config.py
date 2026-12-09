from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class DataConfig:
    classification_dataset: str = "iris"
    regression_dataset: str = "diabetes"
    clustering_dataset: str = "synthetic"


@dataclass(slots=True)
class EvaluationConfig:
    cv_folds: int = 5
    n_repeats: int = 3
    test_size: float = 0.25
    confidence: float = 0.95


@dataclass(slots=True)
class BenchmarkConfig:
    datasets: list[str] = field(
        default_factory=lambda: [
            "iris",
            "wine",
            "breast_cancer",
            "moons",
            "circles",
            "synthetic",
        ]
    )
    n_repeats: int = 3


@dataclass(slots=True)
class RunConfig:
    reports_dir: str = "reports"
    random_seed: int = 42
    track_runs: bool = True
    save_models: bool = True


@dataclass(slots=True)
class LabConfig:
    data: DataConfig = field(default_factory=DataConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    run: RunConfig = field(default_factory=RunConfig)
    source_path: str | None = None

    def validate(self) -> None:
        if self.evaluation.cv_folds < 2:
            raise ValueError("evaluation.cv_folds must be >= 2")
        if self.evaluation.n_repeats < 1:
            raise ValueError("evaluation.n_repeats must be >= 1")
        if not 0.0 < self.evaluation.test_size < 1.0:
            raise ValueError("evaluation.test_size must be between 0 and 1")
        if not 0.0 < self.evaluation.confidence < 1.0:
            raise ValueError("evaluation.confidence must be between 0 and 1")
        if not self.benchmark.datasets:
            raise ValueError("benchmark.datasets must not be empty")
        if self.benchmark.n_repeats < 1:
            raise ValueError("benchmark.n_repeats must be >= 1")


def _apply_section(section_obj: Any, values: dict[str, Any], section_name: str) -> None:
    for key, value in values.items():
        if not hasattr(section_obj, key):
            raise ValueError(f"Unknown config key: {section_name}.{key}")
        setattr(section_obj, key, value)


def load_config(path: Path | str | None = None) -> LabConfig:
    """Load a TOML config; without a path return the defaults."""
    config = LabConfig()
    if path is None:
        config.validate()
        return config
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Config file not found: {path_obj}")
    with path_obj.open("rb") as handle:
        raw = tomllib.load(handle)
    for section_name, values in raw.items():
        if section_name not in {"data", "evaluation", "benchmark", "run"}:
            raise ValueError(f"Unknown config section: {section_name}")
        if not isinstance(values, dict):
            raise ValueError(f"Config section '{section_name}' must be a table")
        _apply_section(getattr(config, section_name), values, section_name)
    config.source_path = str(path_obj)
    config.validate()
    return config


def config_to_dict(config: LabConfig) -> dict[str, Any]:
    return asdict(config)
