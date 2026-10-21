"""Dataset loading, schema inference and stratified splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from odorclf.utils import ensure_dir, get_logger

logger = get_logger(__name__)

SUPPORTED_SUFFIXES = {".csv": "csv", ".parquet": "parquet", ".pq": "parquet"}


class DatasetError(ValueError):
    """Raised when a dataset cannot be loaded or does not match the expected schema."""


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a CSV or Parquet dataset.

    Args:
        path: File with a ``.csv``, ``.parquet`` or ``.pq`` suffix.

    Returns:
        The loaded DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        DatasetError: If the format is unsupported or the file is empty.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Dataset not found: {p}")
    kind = SUPPORTED_SUFFIXES.get(p.suffix.lower())
    if kind is None:
        raise DatasetError(f"Unsupported dataset format {p.suffix!r}; use one of {sorted(SUPPORTED_SUFFIXES)}")
    try:
        df = pd.read_csv(p) if kind == "csv" else pd.read_parquet(p)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise DatasetError(f"Could not parse {p}: {exc}") from exc
    if df.empty:
        raise DatasetError(f"Dataset {p} contains no rows")
    logger.info("Loaded %d rows x %d columns from %s", len(df), df.shape[1], p)
    return df


def save_dataset(df: pd.DataFrame, path: str | Path) -> Path:
    """Write ``df`` as CSV or Parquet depending on the suffix of ``path``."""
    p = Path(path)
    kind = SUPPORTED_SUFFIXES.get(p.suffix.lower())
    if kind is None:
        raise DatasetError(f"Unsupported dataset format {p.suffix!r}")
    ensure_dir(p.parent)
    if kind == "csv":
        df.to_csv(p, index=False)
    else:
        df.to_parquet(p, index=False)
    return p


def infer_feature_columns(df: pd.DataFrame, target_column: str) -> list[str]:
    """Return all numeric columns except the target, in file order.

    Non-numeric columns (e.g. a ``session`` id) are skipped with a log message,
    and so is ``seq`` - the LP-enose sample counter, which is not a feature.
    """
    if target_column not in df.columns:
        raise DatasetError(f"Target column {target_column!r} not found; columns are {list(df.columns)}")
    features: list[str] = []
    for col in df.columns:
        if col == target_column:
            continue
        if col == "seq" or not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            logger.info("Ignoring non-feature column %r", col)
            continue
        features.append(col)
    if not features:
        raise DatasetError("No numeric feature columns found")
    return features


def validate_schema(df: pd.DataFrame, feature_columns: list[str], target_column: str) -> None:
    """Check that the target and all feature columns exist and features are numeric.

    Raises:
        DatasetError: Describing every problem found.
    """
    problems: list[str] = []
    if target_column not in df.columns:
        problems.append(f"missing target column {target_column!r}")
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        problems.append(f"missing feature columns {missing}")
    for col in feature_columns:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"feature column {col!r} is not numeric (dtype {df[col].dtype})")
    if problems:
        raise DatasetError("Invalid dataset schema: " + "; ".join(problems))


@dataclass
class DatasetSplits:
    """Stratified train/validation/test partitions of a cleaned dataset."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    @property
    def sizes(self) -> dict[str, int]:
        """Row count of each partition."""
        return {"train": len(self.train), "validation": len(self.validation), "test": len(self.test)}


def split_dataset(
    df: pd.DataFrame,
    target_column: str,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    random_seed: int = 42,
) -> DatasetSplits:
    """Split into stratified train/validation/test sets.

    ``test_size`` and ``validation_size`` are fractions of the whole dataset.
    ``validation_size=0`` yields an empty validation frame (model selection
    then falls back to cross-validation scores).

    Raises:
        DatasetError: If a class has too few rows to stratify.
    """
    counts = df[target_column].value_counts()
    needed = 2 if validation_size == 0 else 3
    rare = counts[counts < needed]
    if not rare.empty:
        raise DatasetError(
            f"Classes {list(rare.index)} have fewer than {needed} rows; cannot stratify train/validation/test"
        )
    train_val, test = train_test_split(df, test_size=test_size, stratify=df[target_column], random_state=random_seed)
    if validation_size > 0:
        relative = validation_size / (1.0 - test_size)
        train, val = train_test_split(
            train_val, test_size=relative, stratify=train_val[target_column], random_state=random_seed
        )
    else:
        train, val = train_val, train_val.iloc[0:0]
    splits = DatasetSplits(
        train=train.reset_index(drop=True),
        validation=val.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )
    logger.info("Split sizes: %s", splits.sizes)
    return splits


def class_distribution(y: pd.Series | np.ndarray) -> pd.DataFrame:
    """Return count and share per class, sorted by class name."""
    series = pd.Series(np.asarray(y)).astype(str)
    counts = series.value_counts().sort_index()
    return pd.DataFrame({"count": counts, "share": counts / counts.sum()}).rename_axis("class")
