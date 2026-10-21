"""Configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from odorclf.config import Config, ConfigError, config_from_dict, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["lp_enose.toml", "generic.toml"])
def test_shipped_configs_load(name: str) -> None:
    config = load_config(PROJECT_ROOT / "configs" / name)
    assert isinstance(config, Config)


def test_defaults_match_lp_enose_firmware() -> None:
    cfg = load_config(PROJECT_ROOT / "configs/lp_enose.toml")
    assert cfg.export_format[0] == "lp_enose"
    assert (cfg.lp_enose.knn_max_examples, cfg.lp_enose.knn_k) == (16, 3)
    assert (cfg.lp_enose.rf_max_trees, cfg.lp_enose.rf_max_nodes) == (5, 32)
    assert cfg.scoring == "f1_macro"
    assert cfg.to_dict()["lp_enose"]["positive_class"] == "toilet"


def test_overrides_merge_nested_sections() -> None:
    cfg = load_config(PROJECT_ROOT / "configs/lp_enose.toml", {"random_seed": 1, "lp_enose": {"knn_k": 5}})
    assert cfg.random_seed == 1 and cfg.lp_enose.knn_k == 5 and cfg.lp_enose.rf_max_trees == 5


def test_output_directory_resolution(tmp_path: Path) -> None:
    cfg = Config()
    assert cfg.output_directories.resolve("models", tmp_path) == tmp_path / "models"
    cfg.output_directories.models = str(tmp_path / "abs")
    assert cfg.output_directories.resolve("models") == tmp_path / "abs"


@pytest.mark.parametrize(
    "data",
    [
        {"unknown_key": 1},
        {"lp_enose": {"bogus": 1}},
        {"target_column": ""},
        {"feature_columns": []},
        {"feature_columns": ["a", "a"]},
        {"feature_columns": ["label"]},
        {"test_size": 1.2},
        {"validation_size": -0.1},
        {"test_size": 0.5, "validation_size": 0.45},
        {"cross_validation_folds": 1},
        {"missing_value_strategy": "interpolate"},
        {"outlier_method": "dbscan"},
        {"outlier_threshold": 0},
        {"model_selection_metric": "mcc"},
        {"search_iterations": 0},
        {"export_format": ["tflite"]},
        {"export_format": []},
        {"lp_enose": {"positive_class": "fresh"}},
        {"lp_enose": {"knn_k": 17}},
        {"lp_enose": {"knn_max_examples": 300, "knn_k": 3}},
        {"lp_enose": {"rf_max_trees": 0}},
        {"lp_enose": {"rf_max_nodes": 200}},
        {"lp_enose": {"range_lower_quantile": 0.9, "range_upper_quantile": 0.1}},
        {"lp_enose": {"range_margin": -1}},
    ],
)
def test_invalid_configs_rejected(data: dict) -> None:  # type: ignore[type-arg]
    with pytest.raises(ConfigError):
        config_from_dict(data)


def test_file_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("this is = = not toml")
    with pytest.raises(ConfigError, match="Invalid TOML"):
        load_config(bad)
