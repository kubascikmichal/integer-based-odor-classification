"""Centralised, file-driven configuration.

Configuration lives in TOML files under ``configs/`` and is parsed into typed
dataclasses. Every pipeline stage receives a :class:`Config` instance, so a run
is fully described by its config file plus the dataset.
"""

from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from odorclf.utils import to_jsonable

#: Metrics accepted by ``model_selection_metric`` mapped to scikit-learn scorer names.
SELECTION_METRICS: dict[str, str] = {
    "f1_macro": "f1_macro",
    "f1_weighted": "f1_weighted",
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "roc_auc": "roc_auc_ovr",
}

MISSING_VALUE_STRATEGIES = ("median", "mean", "most_frequent", "zero", "drop")
EXPORT_FORMATS = ("lp_enose", "joblib", "pickle", "onnx")
OUTLIER_METHODS = ("iqr", "zscore")


class ConfigError(ValueError):
    """Raised when a configuration file or override is invalid."""


@dataclass
class OutputDirectories:
    """Where each stage reads and writes artifacts (relative to the working dir)."""

    data_raw: str = "data/raw"
    data_processed: str = "data/processed"
    models: str = "models"
    exports: str = "exports"
    reports: str = "reports"

    def resolve(self, name: str, base: str | Path | None = None) -> Path:
        """Return directory ``name`` as an absolute path anchored at ``base``."""
        path = Path(getattr(self, name))
        if not path.is_absolute():
            path = Path(base or Path.cwd()) / path
        return path


@dataclass
class LPEnoseConfig:
    """Settings that control compatibility with the LP-enose firmware.

    The defaults reproduce the constants hard-coded in LP-enose
    ``main/lp_core/model_params.h`` and ``bme690_shared_config.h``.
    """

    negative_class: str = "fresh"
    positive_class: str = "toilet"
    knn_max_examples: int = 16
    knn_k: int = 3
    rf_max_trees: int = 5
    rf_max_nodes: int = 32
    range_lower_quantile: float = 0.0
    range_upper_quantile: float = 1.0
    range_margin: float = 0.05
    firmware_source_dir: str = "third_party/lp_enose"
    verify_with_compiler: bool = True
    strict: bool = True


@dataclass
class Config:
    """Top-level configuration for loading, training, evaluation and export."""

    target_column: str = "label"
    feature_columns: list[str] | None = None
    random_seed: int = 42
    test_size: float = 0.2
    validation_size: float = 0.2
    cross_validation_folds: int = 5
    scaling_enabled: bool = True
    missing_value_strategy: str = "median"
    drop_duplicates: bool = True
    outlier_method: str = "iqr"
    outlier_threshold: float = 1.5
    model_selection_metric: str = "f1_macro"
    ranking_precision: int = 4
    models: list[str] | None = None
    search_iterations: int = 12
    n_jobs: int = -1
    export_format: list[str] = field(default_factory=lambda: ["lp_enose", "joblib", "pickle", "onnx"])
    learning_curve: bool = True
    output_directories: OutputDirectories = field(default_factory=OutputDirectories)
    lp_enose: LPEnoseConfig = field(default_factory=LPEnoseConfig)

    def validate(self) -> Config:
        """Check value ranges and enumerations; return ``self`` for chaining.

        Raises:
            ConfigError: If any setting is out of range or unknown.
        """
        if not self.target_column:
            raise ConfigError("target_column must be a non-empty string")
        if self.feature_columns is not None:
            if not self.feature_columns:
                raise ConfigError("feature_columns must be null or a non-empty list")
            if len(set(self.feature_columns)) != len(self.feature_columns):
                raise ConfigError("feature_columns contains duplicates")
            if self.target_column in self.feature_columns:
                raise ConfigError("target_column must not be listed in feature_columns")
        if not 0.0 < self.test_size < 1.0:
            raise ConfigError("test_size must be in (0, 1)")
        if not 0.0 <= self.validation_size < 1.0:
            raise ConfigError("validation_size must be in [0, 1)")
        if self.test_size + self.validation_size >= 0.9:
            raise ConfigError("test_size + validation_size must leave at least 10% for training")
        if self.cross_validation_folds < 2:
            raise ConfigError("cross_validation_folds must be >= 2")
        if self.missing_value_strategy not in MISSING_VALUE_STRATEGIES:
            raise ConfigError(f"missing_value_strategy must be one of {MISSING_VALUE_STRATEGIES}")
        if self.outlier_method not in OUTLIER_METHODS:
            raise ConfigError(f"outlier_method must be one of {OUTLIER_METHODS}")
        if self.outlier_threshold <= 0:
            raise ConfigError("outlier_threshold must be positive")
        if self.model_selection_metric not in SELECTION_METRICS:
            raise ConfigError(f"model_selection_metric must be one of {tuple(SELECTION_METRICS)}")
        if self.search_iterations < 1:
            raise ConfigError("search_iterations must be >= 1")
        unknown = set(self.export_format) - set(EXPORT_FORMATS)
        if unknown or not self.export_format:
            raise ConfigError(f"export_format entries must be a non-empty subset of {EXPORT_FORMATS}")
        lp = self.lp_enose
        if lp.negative_class == lp.positive_class:
            raise ConfigError("lp_enose.negative_class and positive_class must differ")
        if not 1 <= lp.knn_k <= lp.knn_max_examples:
            raise ConfigError("lp_enose.knn_k must be between 1 and knn_max_examples")
        if not 1 <= lp.knn_max_examples <= 255:
            raise ConfigError("lp_enose.knn_max_examples must be in [1, 255]")
        if not 1 <= lp.rf_max_trees <= 255:
            raise ConfigError("lp_enose.rf_max_trees must be in [1, 255] (uint8 tree index)")
        if not 3 <= lp.rf_max_nodes <= 127:
            raise ConfigError("lp_enose.rf_max_nodes must be in [3, 127] (int8 child index)")
        if not 0.0 <= lp.range_lower_quantile < lp.range_upper_quantile <= 1.0:
            raise ConfigError("lp_enose range quantiles must satisfy 0 <= lower < upper <= 1")
        if lp.range_margin < 0:
            raise ConfigError("lp_enose.range_margin must be >= 0")
        return self

    @property
    def scoring(self) -> str:
        """scikit-learn scorer name for :attr:`model_selection_metric`."""
        return SELECTION_METRICS[self.model_selection_metric]

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as plain JSON-serialisable data."""
        return to_jsonable(dataclasses.asdict(self))


def _build(cls: type, data: dict[str, Any], prefix: str = "") -> Any:
    """Instantiate dataclass ``cls`` from ``data``, rejecting unknown keys."""
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ConfigError(f"Unknown configuration key(s): {sorted(prefix + k for k in unknown)}")
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        if name == "output_directories":
            kwargs[name] = _build(OutputDirectories, value, f"{prefix}{name}.")
        elif name == "lp_enose":
            kwargs[name] = _build(LPEnoseConfig, value, f"{prefix}{name}.")
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def config_from_dict(data: dict[str, Any]) -> Config:
    """Build and validate a :class:`Config` from a nested dictionary."""
    return _build(Config, data).validate()


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Load a TOML configuration file and apply optional overrides.

    Args:
        path: TOML file. ``None`` uses the built-in defaults.
        overrides: Nested dictionary merged on top of the file contents.

    Returns:
        A validated :class:`Config`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ConfigError: If the content is invalid.
    """
    data: dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Configuration file not found: {p}")
        with p.open("rb") as fh:
            try:
                data = tomllib.load(fh)
            except tomllib.TOMLDecodeError as exc:
                raise ConfigError(f"Invalid TOML in {p}: {exc}") from exc
    if overrides:
        data = _deep_merge(data, overrides)
    return config_from_dict(data)
