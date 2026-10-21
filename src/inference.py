"""Inference API over an exported deployment bundle.

Module-level functions operate on a default model loaded with
:func:`load_model`; :class:`OdorClassifier` offers the same API per instance.

>>> from odorclf.inference import load_model, predict
>>> load_model("exports/run-20260101-120000")          # doctest: +SKIP
>>> predict([96, 88, 91, 2310, 5120, 100850])          # doctest: +SKIP
{'class': 'fresh', 'confidence': 0.97, 'probabilities': {'fresh': 0.97, 'toilet': 0.03}}

Two engines are available:

* ``"python"`` (default) - the exported host model (``model/model.joblib``),
* ``"firmware"`` - the bit-exact LP-enose emulator over
  ``lp_enose/model_params.json``; it returns exactly what the device's
  ``classify()`` returns for the chosen ``BME690_CLASSIFIER_*`` backend.

Bundles are integrity-checked against ``manifest.json`` before any pickle is
loaded, because unpickling executes code. Only load bundles you trust.
"""

from __future__ import annotations

import argparse
import json
import math
import numbers
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from odorclf.lp_enose import FirmwareEmulator, FirmwareModelParams
from odorclf.preprocessing import FeatureValidationError, Preprocessor
from odorclf.utils import get_logger, load_json

logger = get_logger(__name__)

ENGINES = ("python", "firmware")
_DEFAULT_EXPORTS_DIR = Path("exports")


class BundleIntegrityError(RuntimeError):
    """Raised when bundle files do not match ``manifest.json``."""


def resolve_bundle(path: str | Path | None = None, exports_dir: str | Path = _DEFAULT_EXPORTS_DIR) -> Path:
    """Return a bundle directory; ``None``/``"latest"`` follows ``exports/latest.json``."""
    if path is not None and str(path) != "latest":
        bundle = Path(path)
    else:
        pointer = Path(exports_dir) / "latest.json"
        if not pointer.is_file():
            raise FileNotFoundError(f"No exported bundle found ({pointer} missing); run `odorclf export` first")
        bundle = Path(exports_dir) / load_json(pointer)["bundle"]
    if not (bundle / "metadata.json").is_file():
        raise FileNotFoundError(f"{bundle} is not an export bundle (metadata.json missing)")
    return bundle


class OdorClassifier:
    """Predict odor classes from integer sensor values using an export bundle.

    Args:
        bundle_dir: Bundle directory (see :mod:`odorclf.export`).
        engine: ``"python"`` or ``"firmware"``.
        firmware_backend: ``"centroid"``, ``"knn"`` or ``"rf"`` for the firmware
            engine (default: the bundle's recommended backend).
        verify_integrity: Check SHA-256 hashes before loading.
    """

    def __init__(
        self,
        bundle_dir: str | Path,
        engine: str = "python",
        firmware_backend: str | None = None,
        verify_integrity: bool = True,
    ) -> None:
        if engine not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}")
        self.bundle_dir = Path(bundle_dir)
        self.engine = engine
        if verify_integrity:
            from odorclf.export import verify_bundle

            problems = verify_bundle(self.bundle_dir)
            if problems:
                raise BundleIntegrityError(f"Bundle {self.bundle_dir} failed integrity check: {problems}")
        self.metadata: dict[str, Any] = load_json(self.bundle_dir / "metadata.json")
        self.preprocessor: Preprocessor = Preprocessor.load(self.bundle_dir / "model" / "preprocessor.joblib")
        self.classes: list[str] = self.preprocessor.classes
        self.feature_names: list[str] = list(self.preprocessor.feature_columns or [])
        self._model: Any = None
        self._emulator: FirmwareEmulator | None = None
        self.firmware_backend: str | None = None
        if engine == "python":
            path = self.bundle_dir / "model" / "model.joblib"
            if not path.is_file():
                raise FileNotFoundError(f"{path} missing; export with the 'joblib' format")
            self._model = joblib.load(path)
        else:
            params_path = self.bundle_dir / "lp_enose" / "model_params.json"
            if not params_path.is_file():
                raise FileNotFoundError(f"{params_path} missing; export with the 'lp_enose' format")
            params = FirmwareModelParams.from_dict(load_json(params_path))
            backend = firmware_backend or (self.metadata.get("lp_enose") or {}).get("recommended_backend")
            if backend not in params.available_backends():
                raise ValueError(f"Firmware backend {backend!r} not trained; available: {params.available_backends()}")
            self._emulator = FirmwareEmulator(params)
            self.firmware_backend = backend

    # -- input handling ----------------------------------------------------

    def _coerce_row(self, row: Any) -> list[float]:
        if isinstance(row, Mapping):
            missing = [n for n in self.feature_names if n not in row]
            if missing:
                raise FeatureValidationError(f"Missing features: {missing}")
            row = [row[n] for n in self.feature_names]
        elif isinstance(row, np.ndarray):
            row = row.tolist()
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise FeatureValidationError("sensor values must be a sequence or a mapping of feature name -> value")
        if len(row) != len(self.feature_names):
            raise FeatureValidationError(
                f"Expected {len(self.feature_names)} sensor values {self.feature_names}, got {len(row)}"
            )
        values: list[float] = []
        for name, value in zip(self.feature_names, row, strict=True):
            if value is None:
                values.append(math.nan)
                continue
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise FeatureValidationError(f"{name}: expected an integer, got {value!r}")
            fvalue = float(value)
            if math.isfinite(fvalue) and fvalue != round(fvalue):
                raise FeatureValidationError(f"{name}: expected an integer, got {value!r}")
            values.append(fvalue)
        return values

    def _prepare(self, matrix: Any) -> np.ndarray:
        rows = [self._coerce_row(r) for r in matrix]
        if not rows:
            raise FeatureValidationError("No samples given")
        if self.engine == "firmware" and any(math.isnan(v) for r in rows for v in r):
            raise FeatureValidationError("The firmware engine does not accept missing values")
        x = self.preprocessor.transform_features(np.array(rows, dtype=np.float64))
        for i, names in enumerate(self.preprocessor.out_of_range(x, tolerance=0.1)):
            if names:
                logger.warning("Sample %d has features outside the training range: %s", i, names)
        return x

    def _probabilities(self, x: np.ndarray) -> np.ndarray:
        if self._emulator is not None:
            assert self.firmware_backend is not None
            labels, score = self._emulator.classify_with_score(x, self.firmware_backend)
            p_pos = np.where(labels == 1, np.maximum(score, 0.5 + 1e-9), np.minimum(score, 0.5))
            return np.column_stack([1.0 - p_pos, p_pos])
        return np.asarray(self._model.predict_proba(x), dtype=np.float64)

    def _labels(self, x: np.ndarray) -> np.ndarray:
        if self._emulator is not None:
            assert self.firmware_backend is not None
            return self._emulator.classify(x, self.firmware_backend)
        return np.asarray(self._model.predict(x), dtype=np.int64)

    def _result(self, label: int, proba: np.ndarray) -> dict[str, Any]:
        return {
            "class": self.classes[int(label)],
            "confidence": float(proba[int(label)]),
            "probabilities": {c: float(p) for c, p in zip(self.classes, proba, strict=True)},
        }

    # -- public API --------------------------------------------------------

    def predict(self, sensor_values: Any) -> dict[str, Any]:
        """Classify one sample.

        Args:
            sensor_values: Integers in feature order, or a mapping of feature
                name to integer. ``None`` marks a missing value (imputed by the
                python engine).

        Returns:
            ``{"class": str, "confidence": float, "probabilities": {class: float}}``.
        """
        return self.predict_batch([sensor_values])[0]

    def predict_proba(self, sensor_values: Any) -> dict[str, float]:
        """Class probabilities for one sample."""
        return self.predict(sensor_values)["probabilities"]

    def predict_batch(self, sensor_matrix: Any) -> list[dict[str, Any]]:
        """Classify many samples (rows of a matrix, list of mappings, or a DataFrame)."""
        if hasattr(sensor_matrix, "to_dict") and hasattr(sensor_matrix, "columns"):
            sensor_matrix = sensor_matrix.to_dict(orient="records")
        elif isinstance(sensor_matrix, np.ndarray):
            sensor_matrix = sensor_matrix.tolist()
        x = self._prepare(sensor_matrix)
        labels = self._labels(x)
        proba = self._probabilities(x)
        return [self._result(lbl, p) for lbl, p in zip(labels, proba, strict=True)]

    def get_model_info(self) -> dict[str, Any]:
        """Describe the loaded model, its features, classes and provenance."""
        meta = self.metadata
        return {
            "bundle": str(self.bundle_dir),
            "engine": self.engine,
            "model": meta["model"]["name"] if self.engine == "python" else f"lp_{self.firmware_backend}",
            "display_name": meta["model"]["display_name"],
            "firmware_backend": self.firmware_backend,
            "classes": self.classes,
            "feature_names": self.feature_names,
            "n_features": len(self.feature_names),
            "metrics": meta["model"]["metrics"],
            "run_id": meta["run_id"],
            "created_at": meta["created_at"],
            "lp_enose": meta.get("lp_enose"),
            "version": meta["version"]["odorclf"],
        }


_DEFAULT: OdorClassifier | None = None


def load_model(
    path: str | Path | None = None,
    engine: str = "python",
    firmware_backend: str | None = None,
    verify_integrity: bool = True,
) -> OdorClassifier:
    """Load a bundle (default: ``exports/latest.json``) and make it the module default."""
    global _DEFAULT
    _DEFAULT = OdorClassifier(resolve_bundle(path), engine, firmware_backend, verify_integrity)
    return _DEFAULT


def _default() -> OdorClassifier:
    if _DEFAULT is None:
        return load_model()
    return _DEFAULT


def predict(sensor_values: Any) -> dict[str, Any]:
    """Classify one sample with the default model (see :meth:`OdorClassifier.predict`)."""
    return _default().predict(sensor_values)


def predict_proba(sensor_values: Any) -> dict[str, float]:
    """Class probabilities for one sample with the default model."""
    return _default().predict_proba(sensor_values)


def predict_batch(sensor_matrix: Any) -> list[dict[str, Any]]:
    """Classify many samples with the default model."""
    return _default().predict_batch(sensor_matrix)


def get_model_info() -> dict[str, Any]:
    """Information about the default model."""
    return _default().get_model_info()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``odorclf predict``."""
    parser = argparse.ArgumentParser(description="Classify sensor readings with an exported bundle.")
    parser.add_argument("values", nargs="*", type=int, help="one sample's integer sensor values")
    parser.add_argument("--bundle", default=None, help="bundle directory (default: exports/latest.json)")
    parser.add_argument("--input", default=None, help="CSV/Parquet file to classify in batch")
    parser.add_argument("--engine", choices=ENGINES, default="python")
    parser.add_argument("--backend", choices=("centroid", "knn", "rf"), default=None)
    parser.add_argument("--info", action="store_true", help="print model information")
    args = parser.parse_args(argv)
    model = load_model(args.bundle, args.engine, args.backend)
    if args.info:
        print(json.dumps(model.get_model_info(), indent=2))
    if args.input:
        from odorclf.dataset import load_dataset

        for result in model.predict_batch(load_dataset(args.input)):
            print(json.dumps(result))
    elif args.values:
        print(json.dumps(model.predict(args.values), indent=2))
    elif not args.info:
        parser.error("give sensor values, --input or --info")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
