"""scikit-learn estimators whose predictions are exactly what LP-enose computes on-device.

Each estimator here is trained in Python but *predicts* through the bit-exact
firmware emulation in :mod:`odorclf.lp_enose`, so cross-validation, leaderboard
and test metrics describe the model as it will run on the ESP32-C6 LP core -
not a floating-point approximation of it.

* :class:`IntegerCentroidClassifier` -> ``BME690_CLASSIFIER_CENTROID``
* :class:`IntegerKNNClassifier` -> ``BME690_CLASSIFIER_KNN``
* :class:`TinyRandomForestClassifier` -> ``BME690_CLASSIFIER_RF``

All three are binary (label index 0 = negative/"fresh", 1 = positive/"toilet")
and accept only integer features that fit in ``int32``. They work with any
number of features; deployment to LP-enose additionally requires the six
firmware features (checked at export time).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted

from odorclf.lp_enose import (
    INT32_MAX,
    INT32_MIN,
    CentroidParams,
    KNNParams,
    RFParams,
    centroid_classify,
    knn_classify,
    normalize_features,
    rf_classify,
)

#: Largest magnitude for which float32 (used inside scikit-learn trees)
#: represents every integer exactly, keeping tree thresholds exact.
_FLOAT32_EXACT_LIMIT = 2**24


def fit_feature_ranges(
    x: np.ndarray, lower_quantile: float = 0.0, upper_quantile: float = 1.0, margin: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the per-feature ``[min, max]`` used by ``bme690_normalize()``.

    Bounds are taken at the given quantiles of the training data and widened by
    ``margin`` x span on both sides so moderate sensor drift is not clamped.

    Returns:
        ``(mins, maxs)`` as int64 arrays within the int32 range.
    """
    arr = np.asarray(x, dtype=np.float64)
    lo = np.floor(np.quantile(arr, lower_quantile, axis=0))
    hi = np.ceil(np.quantile(arr, upper_quantile, axis=0))
    pad = np.ceil((hi - lo) * margin)
    lo = np.clip(lo - pad, INT32_MIN + 1, INT32_MAX)
    hi = np.clip(hi + pad, INT32_MIN + 1, INT32_MAX)
    return lo.astype(np.int64), hi.astype(np.int64)


def _validate_integer_matrix(x: Any, n_features: int | None = None) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D feature matrix, got shape {arr.shape}")
    if n_features is not None and arr.shape[1] != n_features:
        raise ValueError(f"expected {n_features} features, got {arr.shape[1]}")
    as_float = arr.astype(np.float64)
    if not np.all(np.isfinite(as_float)):
        raise ValueError("firmware models require finite (imputed) integer features")
    as_int = np.rint(as_float).astype(np.int64)
    if not np.array_equal(as_int, as_float):
        raise ValueError("firmware models require integer-valued features")
    if as_int.size and (as_int.min() <= INT32_MIN or as_int.max() > INT32_MAX):
        raise ValueError("features must fit in int32_t for the LP core")
    return as_int


class _FirmwareBinaryClassifier(ClassifierMixin, BaseEstimator):
    """Shared validation and label handling for the firmware estimators."""

    firmware_backend: str = ""

    def _fit_labels(self, y: Any) -> np.ndarray:
        y_arr = np.asarray(y)
        classes = np.unique(y_arr)
        if len(classes) != 2:
            raise ValueError(
                f"{type(self).__name__} is binary (LP-enose: 0=fresh, 1=toilet); got {len(classes)} classes"
            )
        self.classes_ = classes
        return np.searchsorted(classes, y_arr).astype(np.int64)

    def _prepare_fit(self, x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
        xi = _validate_integer_matrix(x)
        yi = self._fit_labels(y)
        if len(xi) != len(yi):
            raise ValueError("X and y have different lengths")
        self.n_features_in_ = xi.shape[1]
        return xi, yi

    def _prepare_predict(self, x: Any) -> np.ndarray:
        check_is_fitted(self, "classes_")
        return _validate_integer_matrix(x, self.n_features_in_)

    def _decide(self, x: Any) -> tuple[np.ndarray, np.ndarray]:  # pragma: no cover - abstract
        raise NotImplementedError

    def predict(self, X: Any) -> np.ndarray:  # noqa: N803 - scikit-learn API
        """Predict class labels exactly as the firmware ``classify()`` would."""
        labels, _ = self._decide(self._prepare_predict(X))
        return self.classes_[labels]

    def predict_proba(self, X: Any) -> np.ndarray:  # noqa: N803 - scikit-learn API
        """Return ``[p_negative, p_positive]``; argmax always equals :meth:`predict`.

        The firmware itself only outputs a label. The score is derived from the
        same integer computation (vote fraction or relative distance) and is
        nudged so that ties resolve toward the negative class like the firmware.
        """
        labels, score = self._decide(self._prepare_predict(X))
        p_pos = np.where(labels == 1, np.maximum(score, 0.5 + 1e-9), np.minimum(score, 0.5))
        p_pos = np.clip(p_pos, 0.0, 1.0)
        return np.column_stack([1.0 - p_pos, p_pos])

    def firmware_params(self) -> Any:  # pragma: no cover - abstract
        """Return the backend-specific parameter container for ``model_params.h``."""
        raise NotImplementedError


class _RangeNormalizedClassifier(_FirmwareBinaryClassifier):
    """Base for the backends that compare features in normalised 0..1000 space."""

    def _fit_ranges(self, xi: np.ndarray) -> np.ndarray:
        if self.feature_min is not None and self.feature_max is not None:
            mins = np.asarray(self.feature_min, dtype=np.int64)
            maxs = np.asarray(self.feature_max, dtype=np.int64)
            if mins.shape != (xi.shape[1],) or maxs.shape != (xi.shape[1],):
                raise ValueError("feature_min/feature_max must have one entry per feature")
        else:
            mins, maxs = fit_feature_ranges(xi, self.range_lower_quantile, self.range_upper_quantile, self.range_margin)
        self.feature_min_ = mins
        self.feature_max_ = maxs
        return normalize_features(xi, mins, maxs)


class IntegerCentroidClassifier(_RangeNormalizedClassifier):
    """Nearest-centroid classifier matching ``BME690_CLASSIFIER_CENTROID``.

    Centroids are the rounded per-class means in the firmware's normalised
    0..1000 space; prediction uses squared Euclidean distance with ties going to
    the negative class.

    Args:
        range_lower_quantile: Training quantile used as each feature's ``min``.
        range_upper_quantile: Training quantile used as each feature's ``max``.
        range_margin: Fraction of the span added on each side of the range.
        feature_min: Fixed ranges to use instead of fitting them (all three
            firmware backends share one ``bme690_feature_range`` table).
        feature_max: See ``feature_min``.
    """

    firmware_backend = "centroid"

    def __init__(
        self,
        range_lower_quantile: float = 0.0,
        range_upper_quantile: float = 1.0,
        range_margin: float = 0.05,
        feature_min: list[int] | None = None,
        feature_max: list[int] | None = None,
    ) -> None:
        self.range_lower_quantile = range_lower_quantile
        self.range_upper_quantile = range_upper_quantile
        self.range_margin = range_margin
        self.feature_min = feature_min
        self.feature_max = feature_max

    def fit(self, X: Any, y: Any) -> IntegerCentroidClassifier:  # noqa: N803 - scikit-learn API
        """Fit ranges and class centroids."""
        xi, yi = self._prepare_fit(X, y)
        normalized = self._fit_ranges(xi)
        self.centroids_ = np.vstack(
            [np.rint(normalized[yi == label].mean(axis=0)).astype(np.int64) for label in (0, 1)]
        )
        return self

    def _decide(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        params = self.firmware_params()
        labels, dists = centroid_classify(normalize_features(x, self.feature_min_, self.feature_max_), params)
        total = dists.sum(axis=1)
        score = np.where(total > 0, dists[:, 0] / np.where(total > 0, total, 1), 0.5)
        return labels, score

    def firmware_params(self) -> CentroidParams:
        """Centroid tables for ``model_params.h``."""
        check_is_fitted(self, "centroids_")
        return CentroidParams(
            centroid_fresh=[int(v) for v in self.centroids_[0]],
            centroid_toilet=[int(v) for v in self.centroids_[1]],
        )


class IntegerKNNClassifier(_RangeNormalizedClassifier):
    """k-NN over a tiny prototype set, matching ``BME690_CLASSIFIER_KNN``.

    The LP core stores at most ``max_examples`` normalised examples, so the
    training set is condensed into class-balanced prototypes:

    * ``"kmeans"`` - k-means centres per class (rounded to integers),
    * ``"medoids"`` - the training point closest to each k-means centre,
    * ``"random"`` - a stratified random sample.

    Args:
        n_neighbors: ``BME690_KNN_K``.
        max_examples: ``BME690_KNN_MAX_EXAMPLES``.
        prototype_strategy: ``"kmeans"``, ``"medoids"`` or ``"random"``.
        random_state: Seed for prototype selection.
        range_lower_quantile: See :class:`IntegerCentroidClassifier`.
        range_upper_quantile: See :class:`IntegerCentroidClassifier`.
        range_margin: See :class:`IntegerCentroidClassifier`.
        feature_min: See :class:`IntegerCentroidClassifier`.
        feature_max: See :class:`IntegerCentroidClassifier`.
    """

    firmware_backend = "knn"

    def __init__(
        self,
        n_neighbors: int = 3,
        max_examples: int = 16,
        prototype_strategy: str = "kmeans",
        random_state: int | None = None,
        range_lower_quantile: float = 0.0,
        range_upper_quantile: float = 1.0,
        range_margin: float = 0.05,
        feature_min: list[int] | None = None,
        feature_max: list[int] | None = None,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.max_examples = max_examples
        self.prototype_strategy = prototype_strategy
        self.random_state = random_state
        self.range_lower_quantile = range_lower_quantile
        self.range_upper_quantile = range_upper_quantile
        self.range_margin = range_margin
        self.feature_min = feature_min
        self.feature_max = feature_max

    def _class_prototypes(self, points: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
        unique = np.unique(points, axis=0)
        if len(unique) <= count:
            return unique
        if self.prototype_strategy == "random":
            return points[rng.choice(len(points), size=count, replace=False)]
        seed = int(rng.integers(0, 2**31 - 1))
        km = KMeans(n_clusters=count, n_init=10, random_state=seed).fit(points.astype(np.float64))
        if self.prototype_strategy == "kmeans":
            return np.rint(km.cluster_centers_).astype(np.int64)
        dist = ((points[:, None, :] - km.cluster_centers_[None, :, :]) ** 2).sum(axis=2)
        return points[np.argmin(dist, axis=0)]

    def fit(self, X: Any, y: Any) -> IntegerKNNClassifier:  # noqa: N803 - scikit-learn API
        """Fit ranges and select the stored prototypes."""
        if self.prototype_strategy not in ("kmeans", "medoids", "random"):
            raise ValueError("prototype_strategy must be 'kmeans', 'medoids' or 'random'")
        if not 1 <= self.n_neighbors <= self.max_examples:
            raise ValueError("n_neighbors must be in [1, max_examples]")
        if self.max_examples < 2:
            raise ValueError("max_examples must be >= 2 to hold both classes")
        xi, yi = self._prepare_fit(X, y)
        normalized = self._fit_ranges(xi)
        rng = np.random.default_rng(self.random_state)
        counts = [int((yi == c).sum()) for c in (0, 1)]
        budget = [self.max_examples // 2, self.max_examples - self.max_examples // 2]
        # Give unused budget of a tiny class to the other class.
        for c in (0, 1):
            spare = budget[c] - min(budget[c], counts[c])
            budget[c] -= spare
            budget[1 - c] += spare
        examples, labels = [], []
        for c in (0, 1):
            protos = self._class_prototypes(normalized[yi == c], min(budget[c], counts[c]), rng)
            examples.append(protos)
            labels.append(np.full(len(protos), c, dtype=np.int64))
        # Interleave classes so tie-breaking by storage order is not biased to one class.
        stacked = sorted(
            ((i, c, row) for c, block in enumerate(examples) for i, row in enumerate(block)),
            key=lambda item: (item[0], item[1]),
        )
        self.examples_ = np.array([row for _, _, row in stacked], dtype=np.int64)
        self.example_labels_ = np.array([c for _, c, _ in stacked], dtype=np.int64)
        return self

    def _decide(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return knn_classify(normalize_features(x, self.feature_min_, self.feature_max_), self.firmware_params())

    def firmware_params(self) -> KNNParams:
        """Prototype table for ``model_params.h``."""
        check_is_fitted(self, "examples_")
        return KNNParams(
            examples=[[int(v) for v in row] for row in self.examples_],
            labels=[int(v) for v in self.example_labels_],
            k=int(self.n_neighbors),
            max_examples=int(self.max_examples),
        )


class TinyRandomForestClassifier(_FirmwareBinaryClassifier):
    """Random forest small enough for ``BME690_CLASSIFIER_RF``.

    Trains a scikit-learn :class:`~sklearn.ensemble.RandomForestClassifier`
    limited to ``max_trees`` trees and ``max_leaf_nodes`` leaves (so each tree
    has at most ``2 * max_leaf_nodes - 1 <= max_nodes`` nodes), then converts it
    to the firmware's integer node tables. Because features are integers,
    ``x <= t`` is equivalent to ``x <= floor(t)``, so thresholds are exact.
    Prediction is a hard majority vote with ties going to the negative class,
    exactly like the firmware (scikit-learn would average probabilities).

    Args:
        n_estimators: Number of trees (``BME690_RF_NUM_TREES``).
        max_leaf_nodes: Leaves per tree.
        max_depth: Optional depth limit.
        min_samples_leaf: Minimum samples per leaf.
        max_features: Features considered per split.
        bootstrap: Whether trees see bootstrap samples.
        class_weight: Passed to scikit-learn.
        max_trees: ``BME690_RF_MAX_TREES``.
        max_nodes: ``BME690_RF_MAX_NODES``.
        random_state: Seed.
    """

    firmware_backend = "rf"

    def __init__(
        self,
        n_estimators: int = 5,
        max_leaf_nodes: int = 16,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features: str | int | float | None = "sqrt",
        bootstrap: bool = True,
        class_weight: str | None = None,
        max_trees: int = 5,
        max_nodes: int = 32,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_leaf_nodes = max_leaf_nodes
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.class_weight = class_weight
        self.max_trees = max_trees
        self.max_nodes = max_nodes
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> TinyRandomForestClassifier:  # noqa: N803 - scikit-learn API
        """Train the forest and convert it into firmware node tables."""
        if not 1 <= self.n_estimators <= self.max_trees:
            raise ValueError(f"n_estimators must be in [1, {self.max_trees}] (BME690_RF_MAX_TREES)")
        if self.max_leaf_nodes < 2 or 2 * self.max_leaf_nodes - 1 > self.max_nodes:
            raise ValueError(
                f"max_leaf_nodes must be in [2, {(self.max_nodes + 1) // 2}] for max_nodes={self.max_nodes}"
            )
        xi, yi = self._prepare_fit(X, y)
        if xi.size and np.abs(xi).max() >= _FLOAT32_EXACT_LIMIT:
            raise ValueError("feature magnitudes >= 2**24 cannot be split exactly by float32 trees")
        self.forest_ = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_leaf_nodes=self.max_leaf_nodes,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            class_weight=self.class_weight,
            random_state=self.random_state,
            n_jobs=1,
        ).fit(xi.astype(np.float32), yi)
        self.trees_ = [self._convert_tree(est) for est in self.forest_.estimators_]
        self.feature_importances_ = self.forest_.feature_importances_
        return self

    def _convert_tree(self, estimator: Any) -> list[tuple[int, int, int, int]]:
        tree = estimator.tree_
        forest_classes = self.forest_.classes_
        nodes: list[tuple[int, int, int, int]] = []
        for i in range(tree.node_count):
            left, right = int(tree.children_left[i]), int(tree.children_right[i])
            if left == -1:
                label = int(forest_classes[int(np.argmax(tree.value[i][0]))])
                nodes.append((-1, 0, label, 0))
            else:
                threshold = int(np.floor(tree.threshold[i]))
                nodes.append((int(tree.feature[i]), threshold, left, right))
        if len(nodes) > self.max_nodes:  # pragma: no cover - guaranteed by max_leaf_nodes
            raise ValueError(f"tree has {len(nodes)} nodes > max_nodes={self.max_nodes}")
        return nodes

    def _decide(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return rf_classify(x, self.firmware_params())

    def firmware_params(self) -> RFParams:
        """Node tables for ``model_params.h``."""
        check_is_fitted(self, "trees_")
        return RFParams(
            roots=[0] * len(self.trees_),
            nodes=[list(tree) for tree in self.trees_],
            max_trees=int(self.max_trees),
            max_nodes=int(self.max_nodes),
        )


FIRMWARE_ESTIMATORS: dict[str, type[_FirmwareBinaryClassifier]] = {
    "centroid": IntegerCentroidClassifier,
    "knn": IntegerKNNClassifier,
    "rf": TinyRandomForestClassifier,
}


def is_firmware_estimator(estimator: Any) -> bool:
    """True when ``estimator`` (or a pipeline's final step) is a firmware model."""
    final = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    return isinstance(final, _FirmwareBinaryClassifier)
