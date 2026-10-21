"""Missing values, feature validation, quality analysis and persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from odorclf.preprocessing import (
    FeatureValidationError,
    OrderedLabelEncoder,
    Preprocessor,
    data_quality_report,
    duplicate_report,
    feature_range_report,
    missing_value_report,
    outlier_report,
    quality_report_markdown,
)

FEATURES = ["s1", "s2", "s3"]


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "s1": [10, 12, np.nan, 14, 10, 1000],
            "s2": [5, 5, 6, np.nan, 5, 6],
            "s3": [1, 2, 3, 4, 1, 2],
            "odor": ["a", "b", "a", "b", "a", None],
        }
    )


@pytest.mark.parametrize(
    ("strategy", "expected_s1"),
    [("median", 13), ("mean", 259), ("most_frequent", 10), ("zero", 0)],
)
def test_missing_value_strategies(strategy: str, expected_s1: int) -> None:
    df = frame().dropna(subset=["odor"])
    pre = Preprocessor(FEATURES, "odor", missing_value_strategy=strategy).fit(df.assign(s1=[10, 12, np.nan, 14, 1000]))
    x = pre.transform_features(pd.DataFrame({"s1": [np.nan], "s2": [5], "s3": [1]}))
    assert x.dtype == np.int64
    assert x[0, 0] == expected_s1


def test_drop_strategy_removes_rows_and_rejects_missing_input() -> None:
    pre = Preprocessor(FEATURES, "odor", missing_value_strategy="drop")
    clean, summary = pre.clean_training_frame(frame())
    assert summary.dropped_missing_target == 1
    assert summary.dropped_missing_features == 2
    assert not clean[FEATURES].isna().any().any()
    pre.fit(clean)
    with pytest.raises(FeatureValidationError, match="Missing feature values"):
        pre.transform_features([[1, np.nan, 3]])


def test_duplicates_removed_before_split() -> None:
    pre = Preprocessor(FEATURES, "odor", drop_duplicates=True)
    clean, summary = pre.clean_training_frame(frame())
    assert summary.dropped_duplicates == 1  # rows 0 and 4 are identical
    assert summary.output_rows == len(clean) == 4
    keep = Preprocessor(FEATURES, "odor", drop_duplicates=False)
    assert keep.clean_training_frame(frame())[1].dropped_duplicates == 0


def test_clean_rejects_fully_empty_result() -> None:
    df = frame().assign(odor=None)
    with pytest.raises(FeatureValidationError, match="No rows"):
        Preprocessor(FEATURES, "odor").clean_training_frame(df)


def test_feature_validation_errors() -> None:
    pre = Preprocessor(FEATURES, "odor").fit(frame().dropna(subset=["odor"]))
    with pytest.raises(FeatureValidationError, match="Missing feature columns"):
        pre.transform_features(pd.DataFrame({"s1": [1], "s2": [2]}))
    with pytest.raises(FeatureValidationError, match="Expected 3 features"):
        pre.transform_features([[1, 2]])
    with pytest.raises(FeatureValidationError, match="integers"):
        pre.transform_features([[1.5, 2, 3]])
    with pytest.raises(FeatureValidationError, match="Non-numeric"):
        pre.transform_features([["x", 2, 3]])
    with pytest.raises(FeatureValidationError, match="Non-numeric"):
        pre.transform_features(pd.DataFrame({"s1": ["x"], "s2": [2], "s3": [3]}))
    with pytest.raises(FeatureValidationError, match="Infinite"):
        pre.transform_features([[np.inf, 2, 3]])


def test_transform_orders_columns_and_ignores_extras() -> None:
    pre = Preprocessor(FEATURES, "odor").fit(frame().dropna(subset=["odor"]))
    df = pd.DataFrame({"extra": [9], "s3": [3], "s1": [1], "s2": [2]})
    assert pre.transform_features(df).tolist() == [[1, 2, 3]]
    assert pre.transform_features([1, 2, 3]).tolist() == [[1, 2, 3]]


def test_fit_rejects_non_integer_features() -> None:
    df = frame().dropna(subset=["odor"]).assign(s3=[0.5, 1, 2, 3, 4])
    with pytest.raises(FeatureValidationError, match="integer-valued"):
        Preprocessor(FEATURES, "odor").fit(df)


def test_fit_rejects_all_missing_feature() -> None:
    df = frame().dropna(subset=["odor"]).assign(s3=np.nan)
    with pytest.raises(FeatureValidationError, match="no observed values"):
        Preprocessor(FEATURES, "odor").fit(df)


def test_unfitted_preprocessor_raises() -> None:
    with pytest.raises(RuntimeError):
        Preprocessor(FEATURES, "odor").transform_features([[1, 2, 3]])


def test_infers_features_when_not_given() -> None:
    pre = Preprocessor(None, "odor")
    pre.fit(frame().dropna(subset=["odor"]))
    assert pre.feature_columns == FEATURES


def test_label_encoder_order_and_roundtrip() -> None:
    enc = OrderedLabelEncoder().fit(["toilet", "fresh", "toilet"], class_order=["fresh", "toilet"])
    assert enc.mapping() == {"fresh": 0, "toilet": 1}
    assert enc.transform(["toilet", "fresh"]).tolist() == [1, 0]
    assert enc.inverse_transform([0, 1]).tolist() == ["fresh", "toilet"]
    assert OrderedLabelEncoder().fit(["b", "a"]).mapping() == {"a": 0, "b": 1}
    with pytest.raises(ValueError, match="Unknown labels"):
        enc.transform(["smoke"])
    with pytest.raises(ValueError, match="out of range"):
        enc.inverse_transform([2])
    with pytest.raises(ValueError, match="does not match"):
        OrderedLabelEncoder().fit(["a", "b"], class_order=["a", "c"])


def test_out_of_range_detection() -> None:
    pre = Preprocessor(FEATURES, "odor").fit(frame().dropna(subset=["odor"]))
    flags = pre.out_of_range(np.array([[10, 5, 2], [99999, 5, -50]]))
    assert flags == [[], ["s1", "s3"]]


def test_save_load_and_metadata(tmp_path: Path) -> None:
    pre = Preprocessor(FEATURES, "odor", class_order=["b", "a"]).fit(frame().dropna(subset=["odor"]))
    loaded = Preprocessor.load(pre.save(tmp_path / "pre.joblib"))
    assert loaded.classes == ["b", "a"]
    meta = loaded.to_metadata()
    assert meta["feature_order"] == {"s1": 0, "s2": 1, "s3": 2}
    assert meta["class_mapping"] == {"b": 0, "a": 1}
    assert set(meta["fill_values"]) == set(FEATURES)
    assert loaded.decode_labels(loaded.encode_labels(["a", "b"])).tolist() == ["a", "b"]
    bogus = tmp_path / "bogus.joblib"
    import joblib

    joblib.dump({"not": "a preprocessor"}, bogus)
    with pytest.raises(TypeError):
        Preprocessor.load(bogus)


def test_analysis_reports() -> None:
    df = frame()
    assert missing_value_report(df).loc["s1", "missing"] == 1
    dups = duplicate_report(df.assign(odor=["a", "b", "a", "b", "z", "c"]), FEATURES, "odor")
    assert dups == {"exact_duplicates": 0, "conflicting_feature_groups": 1}
    iqr = outlier_report(df, FEATURES, "iqr", 1.5)
    assert iqr.loc["s1", "outliers"] == 1
    z = outlier_report(df, FEATURES, "zscore", 1.5)
    assert z.loc["s1", "outliers"] == 1
    with pytest.raises(ValueError):
        outlier_report(df, FEATURES, "bogus")
    ranges = feature_range_report(df, FEATURES)
    assert ranges.loc["s1", "max"] == 1000 and ranges.loc["s1", "span"] == 990


def test_quality_report_markdown(generic_df: pd.DataFrame) -> None:
    features = [c for c in generic_df.columns if c.startswith("sensor_")]
    report = data_quality_report(generic_df, features, "odor")
    assert report["rows"] == len(generic_df)
    assert report["duplicates"]["exact_duplicates"] > 0
    assert report["rows_with_missing_features"] > 0
    assert report["non_integer_features"] == []
    md = quality_report_markdown(report)
    assert md.startswith("# Data quality report")
    assert "sensor_4" in md
