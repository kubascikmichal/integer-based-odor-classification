"""Catalogue of trainable models, their search spaces and deployment properties.

Two families are registered:

* **Host models** - the general-purpose classifiers (logistic regression, tree
  ensembles, boosting, MLP). They run in Python / ONNX only.
* **LP-enose firmware models** (``lp_*``) - integer classifiers that compile
  into LP-enose ``model_params.h`` and predict bit-exactly like the device.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from odorclf.config import Config
from odorclf.firmware_models import (
    IntegerCentroidClassifier,
    IntegerKNNClassifier,
    TinyRandomForestClassifier,
)
from odorclf.utils import get_logger

logger = get_logger(__name__)

EstimatorFactory = Callable[[Config], BaseEstimator]


@dataclass(frozen=True)
class ModelSpec:
    """Static description of one registered model.

    Attributes:
        name: Registry key, also used for directory names.
        display_name: Human-readable name for reports.
        factory: Builds an unfitted estimator from the configuration.
        param_distributions: Search space for the ``clf`` step (keys without prefix).
        scale_sensitive: Insert a ``StandardScaler`` when scaling is enabled.
        binary_only: Only trainable on two-class problems.
        firmware_backend: LP-enose backend name (``centroid``/``knn``/``rf``) or ``None``.
        requires: Optional third-party module that must be importable.
        onnx_supported: Whether skl2onnx can convert the pipeline.
    """

    name: str
    display_name: str
    factory: EstimatorFactory
    param_distributions: dict[str, list[Any]] = field(default_factory=dict)
    scale_sensitive: bool = False
    binary_only: bool = False
    firmware_backend: str | None = None
    requires: str | None = None
    onnx_supported: bool = True

    @property
    def available(self) -> bool:
        """True when the optional dependency (if any) is installed."""
        return self.requires is None or importlib.util.find_spec(self.requires) is not None

    def search_space(self) -> dict[str, list[Any]]:
        """Search space with the ``clf__`` pipeline prefix."""
        return {f"clf__{k}": v for k, v in self.param_distributions.items()}

    def search_space_size(self) -> int:
        """Number of distinct grid points in the search space."""
        size = 1
        for values in self.param_distributions.values():
            size *= len(values)
        return size


def _xgboost(cfg: Config) -> BaseEstimator:
    from xgboost import XGBClassifier

    return XGBClassifier(n_estimators=200, random_state=cfg.random_seed, n_jobs=1, tree_method="hist", verbosity=0)


def _lightgbm(cfg: Config) -> BaseEstimator:
    from lightgbm import LGBMClassifier

    return LGBMClassifier(n_estimators=200, random_state=cfg.random_seed, n_jobs=1, verbose=-1)


def _range_kwargs(cfg: Config) -> dict[str, float]:
    lp = cfg.lp_enose
    return {
        "range_lower_quantile": lp.range_lower_quantile,
        "range_upper_quantile": lp.range_upper_quantile,
        "range_margin": lp.range_margin,
    }


_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="logistic_regression",
        display_name="Logistic Regression",
        factory=lambda cfg: LogisticRegression(max_iter=5000, random_state=cfg.random_seed),
        param_distributions={"C": [0.01, 0.1, 1.0, 10.0, 100.0], "class_weight": [None, "balanced"]},
        scale_sensitive=True,
    ),
    ModelSpec(
        name="random_forest",
        display_name="Random Forest",
        factory=lambda cfg: RandomForestClassifier(random_state=cfg.random_seed, n_jobs=1),
        param_distributions={
            "n_estimators": [100, 200, 400],
            "max_depth": [None, 6, 12],
            "min_samples_leaf": [1, 2, 5],
            "max_features": ["sqrt", None],
        },
    ),
    ModelSpec(
        name="extra_trees",
        display_name="Extra Trees",
        factory=lambda cfg: ExtraTreesClassifier(random_state=cfg.random_seed, n_jobs=1),
        param_distributions={
            "n_estimators": [100, 200, 400],
            "max_depth": [None, 6, 12],
            "min_samples_leaf": [1, 2, 5],
            "max_features": ["sqrt", None],
        },
    ),
    ModelSpec(
        name="gradient_boosting",
        display_name="Gradient Boosting",
        factory=lambda cfg: GradientBoostingClassifier(random_state=cfg.random_seed),
        param_distributions={
            "n_estimators": [100, 200],
            "learning_rate": [0.03, 0.1, 0.3],
            "max_depth": [2, 3, 4],
            "subsample": [0.8, 1.0],
        },
    ),
    ModelSpec(
        name="xgboost",
        display_name="XGBoost",
        factory=_xgboost,
        param_distributions={
            "n_estimators": [100, 200, 400],
            "learning_rate": [0.03, 0.1, 0.3],
            "max_depth": [3, 4, 6],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
        },
        requires="xgboost",
        onnx_supported=False,
    ),
    ModelSpec(
        name="lightgbm",
        display_name="LightGBM",
        factory=_lightgbm,
        param_distributions={
            "n_estimators": [100, 200, 400],
            "learning_rate": [0.03, 0.1, 0.3],
            "num_leaves": [7, 15, 31],
            "min_child_samples": [5, 10, 20],
        },
        requires="lightgbm",
        onnx_supported=False,
    ),
    ModelSpec(
        name="hist_gradient_boosting",
        display_name="HistGradientBoosting",
        factory=lambda cfg: HistGradientBoostingClassifier(random_state=cfg.random_seed),
        param_distributions={
            "learning_rate": [0.03, 0.1, 0.3],
            "max_leaf_nodes": [15, 31, 63],
            "l2_regularization": [0.0, 0.1, 1.0],
            "max_iter": [100, 200],
        },
    ),
    ModelSpec(
        name="mlp",
        display_name="MLP Classifier",
        factory=lambda cfg: MLPClassifier(max_iter=2000, early_stopping=True, random_state=cfg.random_seed),
        param_distributions={
            "hidden_layer_sizes": [(32,), (64,), (32, 16), (64, 32)],
            "alpha": [1e-5, 1e-4, 1e-3, 1e-2],
            "learning_rate_init": [1e-3, 3e-3, 1e-2],
        },
        scale_sensitive=True,
    ),
    ModelSpec(
        name="lp_centroid",
        display_name="LP-enose Centroid",
        factory=lambda cfg: IntegerCentroidClassifier(**_range_kwargs(cfg)),
        binary_only=True,
        firmware_backend="centroid",
        onnx_supported=False,
    ),
    ModelSpec(
        name="lp_knn",
        display_name="LP-enose KNN",
        factory=lambda cfg: IntegerKNNClassifier(
            n_neighbors=cfg.lp_enose.knn_k,
            max_examples=cfg.lp_enose.knn_max_examples,
            random_state=cfg.random_seed,
            **_range_kwargs(cfg),
        ),
        param_distributions={"prototype_strategy": ["kmeans", "medoids", "random"]},
        binary_only=True,
        firmware_backend="knn",
        onnx_supported=False,
    ),
    ModelSpec(
        name="lp_rf",
        display_name="LP-enose Random Forest",
        factory=lambda cfg: TinyRandomForestClassifier(
            n_estimators=cfg.lp_enose.rf_max_trees if cfg.lp_enose.rf_max_trees % 2 else cfg.lp_enose.rf_max_trees - 1,
            max_leaf_nodes=(cfg.lp_enose.rf_max_nodes + 1) // 2,
            max_trees=cfg.lp_enose.rf_max_trees,
            max_nodes=cfg.lp_enose.rf_max_nodes,
            random_state=cfg.random_seed,
        ),
        param_distributions={
            "max_depth": [None, 3, 4, 5],
            "min_samples_leaf": [1, 3, 10],
            "max_features": ["sqrt", None],
            "class_weight": [None, "balanced"],
        },
        binary_only=True,
        firmware_backend="rf",
        onnx_supported=False,
    ),
)

REGISTRY: dict[str, ModelSpec] = {spec.name: spec for spec in _SPECS}
FIRMWARE_MODELS: dict[str, str] = {s.firmware_backend: s.name for s in _SPECS if s.firmware_backend}


def get_spec(name: str) -> ModelSpec:
    """Look up a model by registry name.

    Raises:
        KeyError: With the list of known names.
    """
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"Unknown model {name!r}; known models: {sorted(REGISTRY)}") from None


def resolve_models(names: list[str] | None, n_classes: int) -> list[ModelSpec]:
    """Select the models to train.

    ``names=None`` selects every registered model. Models whose optional
    dependency is missing, or binary-only models on multiclass data, are
    skipped with a log message.
    """
    specs = [get_spec(n) for n in names] if names else list(_SPECS)
    selected: list[ModelSpec] = []
    for spec in specs:
        if not spec.available:
            logger.warning("Skipping %s: optional dependency %r is not installed", spec.name, spec.requires)
        elif spec.binary_only and n_classes != 2:
            logger.info("Skipping %s: binary-only model, dataset has %d classes", spec.name, n_classes)
        else:
            selected.append(spec)
    if not selected:
        raise ValueError("No trainable models selected")
    return selected


def build_pipeline(spec: ModelSpec, config: Config) -> Pipeline:
    """Return ``Pipeline([scaler, clf])`` for ``spec``.

    The scaler is a ``StandardScaler`` only for scale-sensitive models with
    ``scaling_enabled``; otherwise it is ``"passthrough"`` so tree and firmware
    models see the raw integer features.
    """
    use_scaler = config.scaling_enabled and spec.scale_sensitive
    return Pipeline([("scaler", StandardScaler() if use_scaler else "passthrough"), ("clf", spec.factory(config))])
