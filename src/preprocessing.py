"""Data quality analysis and the persisted, reusable preprocessing transform.

Two responsibilities live here:

* **Analysis** - missing values, duplicates, outliers, statistics, feature
  ranges and a combined data-quality report (:func:`data_quality_report`).
* **Transformation** - :class:`Preprocessor`, fitted on the training split and
  shipped with every export, which validates the feature schema, enforces the
  integer domain, imputes missing values and encodes labels in a fixed order.

Feature scaling is deliberately *not* part of :class:`Preprocessor`: it is the
first step of each model pipeline (see :mod:`odorclf.model_registry`) so that it
is fitted inside every cross-validation fold, and it is skipped entirely for
the LP-enose firmware models, which use the firmware's own integer
normalisation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from odorclf.utils import get_logger, is_integer_valued, to_jsonable

logger = get_logger(__name__)


class FeatureValidationError(ValueError):
    """Raised when input features do not match the fitted schema."""


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count and share of missing values per column."""
    counts = df.isna().sum()
    return pd.DataFrame({"missing": counts, "share": counts / max(len(df), 1)}).rename_axis("column")


def duplicate_report(df: pd.DataFrame, feature_columns: Sequence[str], target_column: str) -> dict[str, int]:
    """Count exact duplicate rows and conflicting duplicates.

    A *conflicting* duplicate has identical features but a different label;
    such rows cap the achievable accuracy and usually indicate labelling noise.
    """
    cols = [*feature_columns, target_column]
    exact = int(df.duplicated(subset=cols).sum())
    feature_dups = df[df.duplicated(subset=list(feature_columns), keep=False)]
    conflicting = 0
    if not feature_dups.empty:
        label_counts = feature_dups.groupby(list(feature_columns), dropna=False)[target_column].nunique()
        conflicting = int((label_counts > 1).sum())
    return {"exact_duplicates": exact, "conflicting_feature_groups": conflicting}


def outlier_report(
    df: pd.DataFrame, feature_columns: Sequence[str], method: str = "iqr", threshold: float = 1.5
) -> pd.DataFrame:
    """Count outliers per feature with the IQR rule or a z-score threshold.

    Args:
        df: Input frame.
        feature_columns: Columns to analyse.
        method: ``"iqr"`` (outside ``[Q1 - t*IQR, Q3 + t*IQR]``) or ``"zscore"``
            (``|z| > t``).
        threshold: ``t`` above.

    Returns:
        DataFrame indexed by feature with lower/upper bounds, count and share.
    """
    rows = []
    for col in feature_columns:
        values = df[col].dropna().astype(np.float64)
        if values.empty:
            rows.append({"feature": col, "lower": np.nan, "upper": np.nan, "outliers": 0, "share": 0.0})
            continue
        if method == "iqr":
            q1, q3 = values.quantile([0.25, 0.75])
            iqr = q3 - q1
            lower, upper = q1 - threshold * iqr, q3 + threshold * iqr
        elif method == "zscore":
            mean, std = values.mean(), values.std(ddof=0)
            lower, upper = mean - threshold * std, mean + threshold * std
        else:
            raise ValueError("method must be 'iqr' or 'zscore'")
        n_out = int(((values < lower) | (values > upper)).sum())
        rows.append({"feature": col, "lower": lower, "upper": upper, "outliers": n_out, "share": n_out / len(values)})
    return pd.DataFrame(rows).set_index("feature")


def dataset_statistics(df: pd.DataFrame, feature_columns: Sequence[str]) -> pd.DataFrame:
    """Descriptive statistics per feature, including skewness and distinct counts."""
    stats = df[list(feature_columns)].astype(np.float64).describe().T
    stats["skew"] = df[list(feature_columns)].astype(np.float64).skew()
    stats["n_unique"] = df[list(feature_columns)].nunique()
    return stats


def feature_range_report(df: pd.DataFrame, feature_columns: Sequence[str]) -> pd.DataFrame:
    """Observed min, max, 1st/99th percentiles and span per feature."""
    values = df[list(feature_columns)].astype(np.float64)
    report = pd.DataFrame(
        {
            "min": values.min(),
            "p01": values.quantile(0.01),
            "p99": values.quantile(0.99),
            "max": values.max(),
        }
    )
    report["span"] = report["max"] - report["min"]
    return report.rename_axis("feature")


def data_quality_report(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    target_column: str,
    outlier_method: str = "iqr",
    outlier_threshold: float = 1.5,
) -> dict[str, Any]:
    """Combine every analysis into a JSON-serialisable quality report."""
    non_integer = [c for c in feature_columns if not is_integer_valued(df[c].to_numpy(dtype=np.float64))]
    classes = df[target_column].astype(str).value_counts().sort_index()
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "feature_columns": list(feature_columns),
        "target_column": target_column,
        "missing_values": missing_value_report(df).to_dict(orient="index"),
        "rows_with_missing_features": int(df[list(feature_columns)].isna().any(axis=1).sum()),
        "rows_with_missing_target": int(df[target_column].isna().sum()),
        "duplicates": duplicate_report(df, feature_columns, target_column),
        "outliers": outlier_report(df, feature_columns, outlier_method, outlier_threshold).to_dict(orient="index"),
        "statistics": dataset_statistics(df, feature_columns).to_dict(orient="index"),
        "feature_ranges": feature_range_report(df, feature_columns).to_dict(orient="index"),
        "non_integer_features": non_integer,
        "class_counts": classes.to_dict(),
        "imbalance_ratio": float(classes.max() / classes.min()) if len(classes) > 1 else 1.0,
    }


def quality_report_markdown(report: dict[str, Any]) -> str:
    """Render :func:`data_quality_report` output as Markdown."""
    lines = [
        "# Data quality report",
        "",
        f"- Rows: **{report['rows']}**, columns: **{report['columns']}**",
        f"- Target column: `{report['target_column']}`",
        f"- Features ({len(report['feature_columns'])}): " + ", ".join(f"`{c}`" for c in report["feature_columns"]),
        f"- Rows with missing features: **{report['rows_with_missing_features']}**; "
        f"rows with missing target: **{report['rows_with_missing_target']}**",
        f"- Exact duplicate rows: **{report['duplicates']['exact_duplicates']}**; "
        f"conflicting feature groups: **{report['duplicates']['conflicting_feature_groups']}**",
        f"- Non-integer features: {report['non_integer_features'] or 'none'}",
        f"- Class imbalance ratio (max/min): **{report['imbalance_ratio']:.2f}**",
        "",
        "## Class counts",
        "",
        "| class | count |",
        "|---|---:|",
        *[f"| {k} | {v} |" for k, v in report["class_counts"].items()],
        "",
        "## Features",
        "",
        "| feature | missing | min | p01 | p99 | max | mean | std | outliers |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for col in report["feature_columns"]:
        r, s = report["feature_ranges"][col], report["statistics"][col]
        lines.append(
            f"| {col} | {report['missing_values'][col]['missing']} | {r['min']:.0f} | {r['p01']:.1f} | "
            f"{r['p99']:.1f} | {r['max']:.0f} | {s['mean']:.1f} | {s['std']:.1f} | "
            f"{report['outliers'][col]['outliers']} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Label encoding with an explicit class order
# ---------------------------------------------------------------------------


class OrderedLabelEncoder:
    """Label encoder with a caller-defined class order.

    scikit-learn's ``LabelEncoder`` always sorts classes. LP-enose needs
    "fresh" -> 0 and "toilet" -> 1 regardless of spelling, so the order is
    explicit here.
    """

    def __init__(self, classes: Sequence[str] | None = None) -> None:
        self.classes_: np.ndarray = np.array([] if classes is None else [str(c) for c in classes], dtype=object)

    def fit(self, y: Sequence[Any], class_order: Sequence[str] | None = None) -> OrderedLabelEncoder:
        """Learn classes; ``class_order`` fixes the index of each class."""
        observed = sorted({str(v) for v in y})
        if class_order is not None:
            order = [str(c) for c in class_order]
            if sorted(order) != observed:
                raise ValueError(f"class_order {order} does not match observed classes {observed}")
            observed = order
        self.classes_ = np.array(observed, dtype=object)
        return self

    def transform(self, y: Sequence[Any]) -> np.ndarray:
        """Map labels to integer indices."""
        lookup = {c: i for i, c in enumerate(self.classes_)}
        values = [str(v) for v in y]
        unknown = sorted(set(values) - set(lookup))
        if unknown:
            raise ValueError(f"Unknown labels {unknown}; known classes are {list(self.classes_)}")
        return np.array([lookup[v] for v in values], dtype=np.int64)

    def inverse_transform(self, indices: Sequence[int] | np.ndarray) -> np.ndarray:
        """Map integer indices back to class names."""
        idx = np.asarray(indices, dtype=np.int64)
        if idx.size and (idx.min() < 0 or idx.max() >= len(self.classes_)):
            raise ValueError("label index out of range")
        return self.classes_[idx]

    def mapping(self) -> dict[str, int]:
        """``{class_name: index}``."""
        return {str(c): i for i, c in enumerate(self.classes_)}


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------


@dataclass
class CleaningSummary:
    """What :meth:`Preprocessor.clean_training_frame` removed."""

    input_rows: int
    dropped_missing_target: int = 0
    dropped_missing_features: int = 0
    dropped_duplicates: int = 0
    output_rows: int = 0
    notes: list[str] = field(default_factory=list)


class Preprocessor:
    """Fitted, serialisable feature/label transform shared by training and inference.

    Args:
        feature_columns: Feature names in model order (``None`` = infer).
        target_column: Name of the label column.
        missing_value_strategy: ``median``, ``mean``, ``most_frequent``, ``zero`` or
            ``drop`` (rows with missing features are removed at training time and
            rejected at inference time).
        drop_duplicates: Remove exact duplicate rows before splitting.
        class_order: Optional explicit label order (index = encoded value).
    """

    def __init__(
        self,
        feature_columns: Sequence[str] | None,
        target_column: str,
        missing_value_strategy: str = "median",
        drop_duplicates: bool = True,
        class_order: Sequence[str] | None = None,
    ) -> None:
        self.feature_columns = list(feature_columns) if feature_columns is not None else None
        self.target_column = target_column
        self.missing_value_strategy = missing_value_strategy
        self.drop_duplicates = drop_duplicates
        self.class_order = list(class_order) if class_order is not None else None
        self.label_encoder = OrderedLabelEncoder()
        self.fill_values_: dict[str, int] = {}
        self.feature_ranges_: dict[str, dict[str, float]] = {}
        self.class_counts_: dict[str, int] = {}
        self.fitted_ = False

    # -- training-time ------------------------------------------------------

    def resolve_features(self, df: pd.DataFrame) -> list[str]:
        """Fix the feature list (inferring it if needed) and validate the schema."""
        from odorclf.dataset import infer_feature_columns, validate_schema

        if self.feature_columns is None:
            self.feature_columns = infer_feature_columns(df, self.target_column)
        validate_schema(df, self.feature_columns, self.target_column)
        return self.feature_columns

    def clean_training_frame(self, df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningSummary]:
        """Drop unusable rows before splitting.

        Removes rows without a label, rows with missing features when the
        strategy is ``drop``, and exact duplicates (so identical rows cannot
        straddle the train/test boundary).
        """
        features = self.resolve_features(df)
        summary = CleaningSummary(input_rows=len(df))
        out = df.copy()
        mask = out[self.target_column].isna()
        summary.dropped_missing_target = int(mask.sum())
        out = out[~mask]
        if self.missing_value_strategy == "drop":
            mask = out[features].isna().any(axis=1)
            summary.dropped_missing_features = int(mask.sum())
            out = out[~mask]
        if self.drop_duplicates:
            before = len(out)
            out = out.drop_duplicates(subset=[*features, self.target_column])
            summary.dropped_duplicates = before - len(out)
        summary.output_rows = len(out)
        if summary.output_rows == 0:
            raise FeatureValidationError("No rows left after cleaning")
        logger.info(
            "Cleaning: %d -> %d rows (missing target %d, missing features %d, duplicates %d)",
            summary.input_rows, summary.output_rows, summary.dropped_missing_target,
            summary.dropped_missing_features, summary.dropped_duplicates,
        )  # fmt: skip
        return out.reset_index(drop=True), summary

    def fit(self, df: pd.DataFrame) -> Preprocessor:
        """Fit imputation values, feature ranges and the label encoder on training data."""
        features = self.resolve_features(df)
        values = df[features].astype(np.float64)
        non_integer = [c for c in features if not is_integer_valued(values[c].to_numpy())]
        if non_integer:
            raise FeatureValidationError(f"Features must be integer-valued; non-integer columns: {non_integer}")
        for col in features:
            column = values[col].dropna()
            if column.empty:
                raise FeatureValidationError(f"Feature {col!r} has no observed values")
            strategy = self.missing_value_strategy
            if strategy == "median":
                fill = column.median()
            elif strategy == "mean":
                fill = column.mean()
            elif strategy == "most_frequent":
                fill = column.mode().iloc[0]
            else:  # "zero" or "drop" (drop never imputes; 0 is unused)
                fill = 0.0
            self.fill_values_[col] = int(np.rint(fill))
            self.feature_ranges_[col] = {
                "min": float(column.min()),
                "max": float(column.max()),
                "p01": float(column.quantile(0.01)),
                "p99": float(column.quantile(0.99)),
            }
        y = df[self.target_column].astype(str)
        self.label_encoder.fit(y, self.class_order)
        self.class_counts_ = {str(k): int(v) for k, v in y.value_counts().sort_index().items()}
        self.fitted_ = True
        return self

    # -- training and inference --------------------------------------------

    def _require_fitted(self) -> None:
        if not self.fitted_:
            raise RuntimeError("Preprocessor is not fitted")

    def transform_features(self, data: pd.DataFrame | np.ndarray | Sequence[Sequence[Any]]) -> np.ndarray:
        """Validate, order and impute features; return an ``int64`` matrix.

        Accepts a DataFrame (columns matched by name, extra columns ignored) or
        an array-like whose columns are already in :attr:`feature_columns` order.

        Raises:
            FeatureValidationError: On missing columns, wrong width, non-numeric or
                non-integer values, or missing values with strategy ``drop``.
        """
        self._require_fitted()
        assert self.feature_columns is not None
        if isinstance(data, pd.DataFrame):
            missing = [c for c in self.feature_columns if c not in data.columns]
            if missing:
                raise FeatureValidationError(f"Missing feature columns: {missing}")
            frame = data[self.feature_columns]
            try:
                values = frame.apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
            except (ValueError, TypeError) as exc:
                raise FeatureValidationError(f"Non-numeric feature values: {exc}") from exc
        else:
            try:
                values = np.array(data, dtype=np.float64)
            except (ValueError, TypeError) as exc:
                raise FeatureValidationError(f"Non-numeric feature values: {exc}") from exc
            if values.ndim == 1:
                values = values.reshape(1, -1)
            if values.ndim != 2 or values.shape[1] != len(self.feature_columns):
                raise FeatureValidationError(
                    f"Expected {len(self.feature_columns)} features {self.feature_columns}, got shape {values.shape}"
                )
        if np.isinf(values).any():
            raise FeatureValidationError("Infinite feature values are not allowed")
        if not is_integer_valued(values):
            raise FeatureValidationError("Feature values must be integers")
        missing_mask = np.isnan(values)
        if missing_mask.any():
            if self.missing_value_strategy == "drop":
                raise FeatureValidationError("Missing feature values are not allowed (missing_value_strategy='drop')")
            fills = np.array([self.fill_values_[c] for c in self.feature_columns], dtype=np.float64)
            values = np.where(missing_mask, fills[None, :], values)
        return values.astype(np.int64)

    def out_of_range(self, x: np.ndarray, tolerance: float = 0.0) -> list[list[str]]:
        """For each row, the features outside the training ``[min, max]`` (+/- tolerance x span)."""
        self._require_fitted()
        assert self.feature_columns is not None
        lo = np.array([self.feature_ranges_[c]["min"] for c in self.feature_columns])
        hi = np.array([self.feature_ranges_[c]["max"] for c in self.feature_columns])
        pad = (hi - lo) * tolerance
        flags = (x < lo - pad) | (x > hi + pad)
        return [[self.feature_columns[j] for j in np.flatnonzero(row)] for row in np.atleast_2d(flags)]

    def encode_labels(self, y: Sequence[Any]) -> np.ndarray:
        """Encode class names into indices."""
        self._require_fitted()
        return self.label_encoder.transform(y)

    def decode_labels(self, indices: Sequence[int] | np.ndarray) -> np.ndarray:
        """Decode indices into class names."""
        self._require_fitted()
        return self.label_encoder.inverse_transform(indices)

    @property
    def classes(self) -> list[str]:
        """Class names in index order."""
        return [str(c) for c in self.label_encoder.classes_]

    # -- persistence --------------------------------------------------------

    def to_metadata(self) -> dict[str, Any]:
        """Everything needed to reproduce the transform, as JSON-ready data."""
        self._require_fitted()
        return to_jsonable(
            {
                "feature_names": self.feature_columns,
                "feature_order": {name: i for i, name in enumerate(self.feature_columns or [])},
                "target_column": self.target_column,
                "missing_value_strategy": self.missing_value_strategy,
                "fill_values": self.fill_values_,
                "feature_ranges": self.feature_ranges_,
                "classes": self.classes,
                "class_mapping": self.label_encoder.mapping(),
                "class_counts": self.class_counts_,
                "dtype": "int64",
            }
        )

    def save(self, path: str | Path) -> Path:
        """Persist with joblib."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p)
        return p

    @staticmethod
    def load(path: str | Path) -> Preprocessor:
        """Load a preprocessor saved with :meth:`save`."""
        obj = joblib.load(path)
        if not isinstance(obj, Preprocessor):
            raise TypeError(f"{path} does not contain a Preprocessor")
        return obj
