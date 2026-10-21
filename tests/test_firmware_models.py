"""Firmware estimators: scikit-learn compatibility and agreement with naive C-style loops."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from odorclf.firmware_models import (
    IntegerCentroidClassifier,
    IntegerKNNClassifier,
    TinyRandomForestClassifier,
    fit_feature_ranges,
    is_firmware_estimator,
)
from odorclf.lp_enose import FEATURE_NAMES


def c_normalize(i: int, raw: int, mins: np.ndarray, maxs: np.ndarray) -> int:
    lo, hi = int(mins[i]), int(maxs[i])
    raw = min(max(raw, lo), hi)
    return 0 if hi == lo else int((raw - lo) * 1000 / (hi - lo))  # operands >= 0


def c_centroid(features: list[int], clf: IntegerCentroidClassifier) -> int:
    d_fresh = d_toilet = 0
    for i, v in enumerate(features):
        n = c_normalize(i, v, clf.feature_min_, clf.feature_max_)
        d_fresh += (n - int(clf.centroids_[0][i])) ** 2
        d_toilet += (n - int(clf.centroids_[1][i])) ** 2
    return 1 if d_toilet < d_fresh else 0


def c_knn(features: list[int], clf: IntegerKNNClassifier) -> int:
    """Line-by-line port of the firmware insertion sort."""
    k = clf.n_neighbors
    best_dist: list[int] = [0] * k
    best_label: list[int] = [0] * k
    best_n = 0
    for e, example in enumerate(clf.examples_):
        dist = sum((c_normalize(i, v, clf.feature_min_, clf.feature_max_) - int(example[i])) ** 2
                   for i, v in enumerate(features))  # fmt: skip
        if best_n < k or dist < best_dist[k - 1]:
            if best_n < k:
                pos = best_n
                best_n += 1
            else:
                pos = k - 1
            while pos > 0 and best_dist[pos - 1] > dist:
                best_dist[pos] = best_dist[pos - 1]
                best_label[pos] = best_label[pos - 1]
                pos -= 1
            best_dist[pos] = dist
            best_label[pos] = int(clf.example_labels_[e])
    votes = sum(best_label[:best_n])
    return 1 if votes * 2 > best_n else 0


def c_rf(features: list[int], clf: TinyRandomForestClassifier) -> int:
    votes = 0
    for tree in clf.trees_:
        node = 0
        while tree[node][0] >= 0:
            feat, thr, left, right = tree[node]
            node = left if features[feat] <= thr else right
        votes += tree[node][2]
    return 1 if votes * 2 > len(clf.trees_) else 0


@pytest.fixture(scope="module")
def xy(lp_dataset: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = lp_dataset[list(FEATURE_NAMES)].to_numpy(dtype=np.int64)
    y = (lp_dataset["label"] == "toilet").to_numpy(dtype=np.int64)
    return x, y


def test_centroid_matches_c_loop(xy: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = xy
    clf = IntegerCentroidClassifier().fit(x, y)
    expected = [c_centroid(list(row), clf) for row in x[:400]]
    assert clf.predict(x[:400]).tolist() == expected
    assert (clf.predict(x) == y).mean() > 0.75


@pytest.mark.parametrize("strategy", ["kmeans", "medoids", "random"])
def test_knn_matches_c_loop(xy: tuple[np.ndarray, np.ndarray], strategy: str) -> None:
    x, y = xy
    clf = IntegerKNNClassifier(prototype_strategy=strategy, random_state=0).fit(x, y)
    assert len(clf.examples_) == 16
    assert sorted(np.bincount(clf.example_labels_).tolist()) == [8, 8]
    expected = [c_knn(list(row), clf) for row in x[:300]]
    assert clf.predict(x[:300]).tolist() == expected


def test_rf_matches_c_loop_and_sklearn_trees(xy: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = xy
    clf = TinyRandomForestClassifier(random_state=0).fit(x, y)
    assert len(clf.trees_) == 5
    assert all(len(tree) <= 32 for tree in clf.trees_)
    assert clf.predict(x[:400]).tolist() == [c_rf(list(row), clf) for row in x[:400]]
    # each integer tree must agree with the float scikit-learn tree it came from
    for tree, est in zip(clf.trees_, clf.forest_.estimators_, strict=True):
        ours = []
        for row in x[:400]:
            node = 0
            while tree[node][0] >= 0:
                node = tree[node][2] if row[tree[node][0]] <= tree[node][1] else tree[node][3]
            ours.append(tree[node][2])
        assert ours == est.predict(x[:400].astype(np.float32)).astype(int).tolist()
    assert clf.feature_importances_.shape == (6,)


def test_predict_proba_is_consistent_with_predict(xy: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = xy
    for clf in (
        IntegerCentroidClassifier(),
        IntegerKNNClassifier(random_state=0),
        TinyRandomForestClassifier(random_state=0),
    ):
        clf.fit(x, y)
        proba = clf.predict_proba(x)
        assert proba.shape == (len(x), 2)
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert (proba.argmax(axis=1) == clf.predict(x)).all()


def test_string_labels_and_sklearn_clone(xy: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = xy
    labels = np.where(y == 1, "toilet", "fresh")
    clf = IntegerCentroidClassifier().fit(x, labels)
    assert set(clf.predict(x[:10])) <= {"fresh", "toilet"}
    scores = cross_val_score(clone(TinyRandomForestClassifier(random_state=1)), x, y, cv=3, scoring="f1_macro")
    assert scores.mean() > 0.7
    assert is_firmware_estimator(clf)
    assert not is_firmware_estimator(object())


def test_fixed_feature_ranges(xy: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = xy
    mins, maxs = [0] * 6, [300, 300, 300, 3500, 8000, 105000]
    clf = IntegerKNNClassifier(feature_min=mins, feature_max=maxs, random_state=0).fit(x, y)
    assert clf.feature_min_.tolist() == mins
    with pytest.raises(ValueError, match="one entry per feature"):
        IntegerCentroidClassifier(feature_min=[0], feature_max=[1]).fit(x, y)


def test_fit_feature_ranges_margin_and_quantiles() -> None:
    x = np.arange(101).reshape(-1, 1)
    lo, hi = fit_feature_ranges(x, 0.0, 1.0, 0.1)
    assert (lo[0], hi[0]) == (-10, 110)
    lo, hi = fit_feature_ranges(x, 0.05, 0.95, 0.0)
    assert (lo[0], hi[0]) == (5, 95)


def test_input_validation(xy: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = xy
    with pytest.raises(ValueError, match="binary"):
        IntegerCentroidClassifier().fit(x[:3], [0, 1, 2])
    with pytest.raises(ValueError, match="integer-valued"):
        IntegerCentroidClassifier().fit(x + 0.5, y)
    with pytest.raises(ValueError, match="finite"):
        IntegerCentroidClassifier().fit(np.where(x == x[0, 0], np.nan, x), y)
    with pytest.raises(ValueError, match="int32"):
        IntegerCentroidClassifier().fit(x * 10**6, y)
    with pytest.raises(ValueError, match="2-D"):
        IntegerCentroidClassifier().fit(x[0], y[:1])
    with pytest.raises(ValueError, match="different lengths"):
        IntegerCentroidClassifier().fit(x, y[:-1])
    clf = IntegerCentroidClassifier().fit(x, y)
    with pytest.raises(ValueError, match="expected 6 features"):
        clf.predict(x[:, :5])


def test_knn_and_rf_constraints(xy: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = xy
    with pytest.raises(ValueError, match="prototype_strategy"):
        IntegerKNNClassifier(prototype_strategy="bogus").fit(x, y)
    with pytest.raises(ValueError, match="n_neighbors"):
        IntegerKNNClassifier(n_neighbors=20).fit(x, y)
    with pytest.raises(ValueError, match="max_examples"):
        IntegerKNNClassifier(n_neighbors=1, max_examples=1).fit(x, y)
    with pytest.raises(ValueError, match="n_estimators"):
        TinyRandomForestClassifier(n_estimators=6).fit(x, y)
    with pytest.raises(ValueError, match="max_leaf_nodes"):
        TinyRandomForestClassifier(max_leaf_nodes=17).fit(x, y)
    with pytest.raises(ValueError, match="2\\*\\*24"):
        TinyRandomForestClassifier().fit(np.full_like(x, 2**25), y)


def test_knn_small_class_budget() -> None:
    x = np.array([[0, 0], [1, 1], [2, 2], [100, 100], [101, 101], [102, 102], [103, 103], [104, 104],
                  [105, 105], [106, 106], [107, 107], [108, 108], [109, 109], [110, 110]])  # fmt: skip
    y = np.array([0, 0, 0] + [1] * 11)
    clf = IntegerKNNClassifier(n_neighbors=1, max_examples=8, random_state=0).fit(x, y)
    counts = np.bincount(clf.example_labels_)
    assert counts.tolist() == [3, 5]  # the 1 unused slot of the small class goes to the other class
    assert clf.predict([[1, 1], [105, 105]]).tolist() == [0, 1]
