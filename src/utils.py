"""Shared helpers: logging, seeding, JSON I/O, hashing and timing."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import platform
import random
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

LOGGER_NAME = "odorclf"
_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger in the ``odorclf`` namespace.

    Args:
        name: Optional child name, usually ``__name__`` of the calling module.

    Returns:
        A configured :class:`logging.Logger`.
    """
    if not name or name == LOGGER_NAME:
        return logging.getLogger(LOGGER_NAME)
    if name.startswith(f"{LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


def configure_logging(level: int | str = logging.INFO) -> None:
    """Attach a single stream handler to the package logger.

    Calling this repeatedly is safe; the handler is only added once.

    Args:
        level: Logging level name or number.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    if not any(getattr(h, "_odorclf", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        handler._odorclf = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    logger.propagate = False


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and hash randomisation for reproducible runs.

    Args:
        seed: Non-negative integer seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def utc_timestamp() -> str:
    """Return the current UTC time in ISO-8601 format (seconds precision)."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def make_run_id(prefix: str = "run") -> str:
    """Return a sortable, filesystem-safe run identifier."""
    return f"{prefix}-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and parents) if needed and return it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy, pandas, Path and dataclass values to JSON types."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        value = float(obj)
        return None if not np.isfinite(value) else value
    if isinstance(obj, float):
        return None if not np.isfinite(obj) else obj
    if isinstance(obj, Path):
        return obj.as_posix()
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return to_jsonable(obj.to_dict())
    return obj


def save_json(data: Any, path: str | Path) -> Path:
    """Write ``data`` as pretty-printed JSON, creating parent directories."""
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(json.dumps(to_jsonable(data), indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return p


def load_json(path: str | Path) -> Any:
    """Read a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_info() -> dict[str, str]:
    """Return versions of the interpreter and key libraries for provenance."""
    import pandas as pd
    import sklearn

    from odorclf import __version__

    info = {
        "odorclf": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }
    for module in ("xgboost", "lightgbm", "onnx", "skl2onnx", "onnxruntime"):
        try:
            mod = __import__(module)
            info[module] = getattr(mod, "__version__", "unknown")
        except ImportError:
            continue
    return info


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    """Context manager measuring wall time; the yielded dict gets ``seconds``."""
    result: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start


def is_integer_valued(values: np.ndarray) -> bool:
    """Return True when every finite entry of ``values`` is a whole number.

    NaN entries are ignored so the check can run before imputation.
    """
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return bool(np.all(finite == np.round(finite)))
