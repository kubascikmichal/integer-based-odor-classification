"""Dataset loading (CSV/Parquet), schema handling and splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from odorclf.dataset import (
    DatasetError,
    class_distribution,
    infer_feature_columns,
    load_dataset,
    save_dataset,
    split_dataset,
    validate_schema,
)

EXAMPLE = pd.DataFrame(
    {
        "sensor_1": [125, 128, 300, 310, 120, 305],
        "sensor_2": [155, 162, 450, 440, 150, 455],
        "sensor_3": [91, 90, 220, 230, 95, 225],
        "sensor_4": [205, 198, 610, 600, 200, 615],
        "odor": ["Coffee", "Coffee", "Alcohol", "Alcohol", "Coffee", "Alcohol"],
    }
)


@pytest.mark.parametrize("suffix", [".csv", ".parquet", ".pq"])
def test_roundtrip_formats(tmp_path: Path, suffix: str) -> None:
    path = save_dataset(EXAMPLE, tmp_path / f"data{suffix}")
    loaded = load_dataset(path)
    pd.testing.assert_frame_equal(loaded.reset_index(drop=True), EXAMPLE, check_dtype=False)


def test_csv_with_missing_values(tmp_path: Path, generic_df: pd.DataFrame) -> None:
    path = save_dataset(generic_df, tmp_path / "generic.csv")
    loaded = load_dataset(path)
    assert loaded.shape == generic_df.shape
    assert loaded.isna().sum().sum() == generic_df.isna().sum().sum()


def test_parquet_preserves_nullable_integers(tmp_path: Path, generic_df: pd.DataFrame) -> None:
    loaded = load_dataset(save_dataset(generic_df, tmp_path / "generic.parquet"))
    assert str(loaded["sensor_1"].dtype) == "Int64"


def test_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset("does/not/exist.csv")


def test_unsupported_format(tmp_path: Path) -> None:
    path = tmp_path / "data.xlsx"
    path.write_text("x")
    with pytest.raises(DatasetError, match="Unsupported"):
        load_dataset(path)
    with pytest.raises(DatasetError):
        save_dataset(EXAMPLE, tmp_path / "out.json")


def test_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(DatasetError):
        load_dataset(path)
    header_only = tmp_path / "header.csv"
    header_only.write_text("a,b\n")
    with pytest.raises(DatasetError, match="no rows"):
        load_dataset(header_only)


def test_infer_feature_columns_variable_sensor_count() -> None:
    df = EXAMPLE.assign(sensor_5=1, session="s", seq=range(len(EXAMPLE)), flag=True)
    assert infer_feature_columns(df, "odor") == ["sensor_1", "sensor_2", "sensor_3", "sensor_4", "sensor_5"]
    with pytest.raises(DatasetError, match="Target column"):
        infer_feature_columns(df, "nope")
    with pytest.raises(DatasetError, match="No numeric"):
        infer_feature_columns(pd.DataFrame({"odor": ["a"], "name": ["x"]}), "odor")


def test_validate_schema_reports_all_problems() -> None:
    df = EXAMPLE.assign(sensor_2=["a"] * len(EXAMPLE))
    with pytest.raises(DatasetError) as exc:
        validate_schema(df, ["sensor_1", "sensor_2", "sensor_9"], "label")
    message = str(exc.value)
    assert "missing target" in message and "sensor_9" in message and "not numeric" in message


def test_split_is_stratified_and_disjoint(lp_dataset: pd.DataFrame) -> None:
    splits = split_dataset(lp_dataset, "label", test_size=0.2, validation_size=0.2, random_seed=1)
    sizes = splits.sizes
    assert sum(sizes.values()) == len(lp_dataset)
    assert sizes["test"] == pytest.approx(0.2 * len(lp_dataset), abs=2)
    assert sizes["validation"] == pytest.approx(0.2 * len(lp_dataset), abs=2)
    overall = lp_dataset["label"].value_counts(normalize=True)
    for frame in (splits.train, splits.validation, splits.test):
        share = frame["label"].value_counts(normalize=True)
        assert np.allclose(share.sort_index(), overall.sort_index(), atol=0.02)


def test_split_is_reproducible(lp_dataset: pd.DataFrame) -> None:
    a = split_dataset(lp_dataset, "label", random_seed=3)
    b = split_dataset(lp_dataset, "label", random_seed=3)
    pd.testing.assert_frame_equal(a.test, b.test)


def test_split_without_validation() -> None:
    splits = split_dataset(EXAMPLE, "odor", test_size=0.34, validation_size=0.0)
    assert splits.validation.empty
    assert len(splits.train) + len(splits.test) == len(EXAMPLE)


def test_split_rejects_rare_classes() -> None:
    df = pd.concat([EXAMPLE, pd.DataFrame([{**EXAMPLE.iloc[0].to_dict(), "odor": "Rare"}])])
    with pytest.raises(DatasetError, match="Rare"):
        split_dataset(df, "odor")


def test_class_distribution() -> None:
    dist = class_distribution(EXAMPLE["odor"])
    assert dist.loc["Coffee", "count"] == 3
    assert dist["share"].sum() == pytest.approx(1.0)
