from __future__ import annotations

import pytest

from ml_lab.config import LabConfig, config_to_dict, load_config


def test_defaults_without_path() -> None:
    config = load_config()
    assert config.evaluation.cv_folds == 5
    assert config.evaluation.n_repeats == 3
    assert config.run.track_runs is True
    assert config.source_path is None


def test_load_toml_overrides_and_keeps_defaults(tmp_path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        "[evaluation]\ncv_folds = 3\n\n[run]\nrandom_seed = 7\n",
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.evaluation.cv_folds == 3
    assert config.run.random_seed == 7
    assert config.evaluation.n_repeats == 3
    assert config.source_path == str(path)


def test_unknown_key_is_rejected(tmp_path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text("[evaluation]\nunknown = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config key"):
        load_config(path)


def test_unknown_section_is_rejected(tmp_path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text("[nope]\nx = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config section"):
        load_config(path)


def test_invalid_value_is_rejected(tmp_path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text("[evaluation]\ncv_folds = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cv_folds"):
        load_config(path)


def test_missing_config_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("does-not-exist.toml")


def test_config_to_dict_contains_all_sections() -> None:
    data = config_to_dict(LabConfig())
    assert set(data) >= {"data", "evaluation", "benchmark", "run"}
    assert data["run"]["reports_dir"] == "reports"
