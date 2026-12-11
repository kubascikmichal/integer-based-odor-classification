"""LP-enose firmware contract: specification, data ingestion, emulation and code generation.

LP-enose (https://github.com/kubascikmichal/LP-enose) is ESP32-C6 firmware whose
LP core classifies BME690 readings on-device. It does **not** load model files
at runtime. Instead the classifier is compiled in from
``main/lp_core/model_params.h``, which holds integer tables for one of three
backends selected in ``main/lp_core/bme690_shared_config.h``:

* ``BME690_CLASSIFIER_CENTROID`` - nearest of two class centroids,
* ``BME690_CLASSIFIER_KNN`` - k-nearest neighbours over <= 16 stored examples,
* ``BME690_CLASSIFIER_RF`` - majority vote of <= 5 small decision trees.

This module mirrors that contract exactly:

* :data:`FEATURE_NAMES` - the 6-element feature vector order and units,
* :func:`parse_log_file` / :func:`compute_firmware_features` - turn the
  LOGGING-mode serial output into training rows using the same integer feature
  engineering the LP core performs in PRODUCTION mode,
* :class:`FirmwareEmulator` - a bit-exact NumPy re-implementation of the
  firmware ``classify()`` functions,
* :func:`render_model_params_header` - generates a drop-in ``model_params.h``,
* :func:`verify_header_with_compiler` - compiles the generated header together
  with the *unmodified* classifier code extracted from LP-enose's
  ``main/lp_core/main.c`` and checks the C results against the emulator.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from odorclf.utils import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Firmware specification (LP-enose commit 4a7ad71)
# ---------------------------------------------------------------------------

LP_ENOSE_REPOSITORY = "https://github.com/kubascikmichal/LP-enose"
LP_ENOSE_REFERENCE_COMMIT = "4a7ad716b5b87797b2d7fd27697292d1bf391696"
LP_ENOSE_IDF_VERSION = "v6.0.1"

#: Path of the generated header inside an LP-enose checkout.
HEADER_RELATIVE_PATH = "main/lp_core/model_params.h"
#: Firmware sources used for compiler verification, relative to an LP-enose checkout.
LP_CORE_MAIN_RELATIVE_PATH = "main/lp_core/main.c"
SHARED_CONFIG_RELATIVE_PATH = "main/lp_core/bme690_shared_config.h"

NUM_HEATER_STEPS = 3  # BME690_NUM_HEATER_STEPS
NUM_FEATURES = NUM_HEATER_STEPS + 3  # BME690_NUM_FEATURES
HEATER_TARGETS_C = (200, 300, 400)  # bme690_heater_target_c
BASELINE_EMA_DIVISOR = 8  # BME690_BASELINE_EMA_DIVISOR
DEBOUNCE_CYCLES = 3  # BME690_DEBOUNCE_CYCLES (activation threshold)
RELEASE_CYCLES = 3  # BME690_RELEASE_CYCLES (release threshold)
GAS_RATIO_MAX = 10_000  # BME690_GAS_RATIO_MAX (saturation of the gas features)
SCAN_PERIOD_S = 5.75  # BME690_SCAN_COOLDOWN_US + 3 x 250 ms scan
NORMALIZED_SCALE = 1000  # bme690_normalize() output range 0..1000

#: Feature vector order used by the firmware: gas_resistance[0..2] relative to
#: the rolling fresh-air baseline, then temperature, humidity and pressure.
FEATURE_NAMES: tuple[str, ...] = (
    "gas_ratio_0",
    "gas_ratio_1",
    "gas_ratio_2",
    "temperature_c_x100",
    "humidity_rh_x100",
    "pressure_pa",
)
FEATURE_UNITS: dict[str, str] = {
    "gas_ratio_0": f"percent of fresh-air baseline x100 (heater {HEATER_TARGETS_C[0]} C)",
    "gas_ratio_1": f"percent of fresh-air baseline x100 (heater {HEATER_TARGETS_C[1]} C)",
    "gas_ratio_2": f"percent of fresh-air baseline x100 (heater {HEATER_TARGETS_C[2]} C)",
    "temperature_c_x100": "degrees Celsius x100",
    "humidity_rh_x100": "percent relative humidity x100",
    "pressure_pa": "pascal",
}

NEGATIVE_LABEL = 0  # "fresh air"
POSITIVE_LABEL = 1  # "toilet"
FIRMWARE_LABEL_NAMES = {NEGATIVE_LABEL: "fresh", POSITIVE_LABEL: "toilet"}

BACKENDS = ("centroid", "knn", "rf")
BACKEND_MACROS = {
    "centroid": "BME690_CLASSIFIER_CENTROID",
    "knn": "BME690_CLASSIFIER_KNN",
    "rf": "BME690_CLASSIFIER_RF",
}

INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1
INT8_MAX = 127
UINT8_MAX = 255

# Sizes of the firmware structs on the RV32 LP core (for the flash budget report).
_SIZEOF_RANGE = 8  # bme690_feature_range_t: 2 x int32
_SIZEOF_KNN_EXAMPLE = 4 * NUM_FEATURES + 4  # int32[6] + uint8 padded to 4
_SIZEOF_RF_NODE = 12  # int8, pad3, int32, int8, int8, pad2


class LPEnoseCompatibilityError(ValueError):
    """Raised when a dataset or model cannot be deployed to LP-enose."""


# ---------------------------------------------------------------------------
# C integer semantics
# ---------------------------------------------------------------------------


def c_div(numerator: int, denominator: int) -> int:
    """Integer division with C semantics (truncation toward zero).

    Python's ``//`` floors, which differs from C for negative operands; the
    firmware's baseline EMA update relies on truncation.
    """
    if denominator == 0:
        raise ZeroDivisionError("division by zero")
    quotient = abs(numerator) // abs(denominator)
    return quotient if (numerator >= 0) == (denominator > 0) else -quotient


def c_div_array(numerator: np.ndarray, denominator: np.ndarray | int) -> np.ndarray:
    """Vectorised :func:`c_div` over int64 arrays."""
    num = np.asarray(numerator, dtype=np.int64)
    den = np.asarray(denominator, dtype=np.int64)
    quotient = np.abs(num) // np.abs(den)
    return np.where((num >= 0) == (den > 0), quotient, -quotient)


def normalize_features(features: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    """Bit-exact port of the firmware ``bme690_normalize()``.

    Each raw feature is clamped into ``[min, max]`` and rescaled to
    ``0..1000`` using truncating 64-bit integer arithmetic.

    Args:
        features: ``(n_samples, n_features)`` integer matrix of raw features.
        mins: Per-feature lower bounds (int32).
        maxs: Per-feature upper bounds (int32).

    Returns:
        ``(n_samples, n_features)`` int64 matrix in ``0..1000``.
    """
    x = np.asarray(features, dtype=np.int64)
    lo = np.asarray(mins, dtype=np.int64)
    hi = np.asarray(maxs, dtype=np.int64)
    clamped = np.minimum(np.maximum(x, lo), hi)
    span = hi - lo
    safe_span = np.where(span <= 0, 1, span)  # degenerate range (hi <= lo) -> 0, as in the firmware
    scaled = ((clamped - lo) * NORMALIZED_SCALE) // safe_span  # operands are >= 0: floor == trunc
    return np.where(span <= 0, 0, scaled)


# ---------------------------------------------------------------------------
# Data ingestion: LOGGING-mode serial output -> firmware feature vectors
# ---------------------------------------------------------------------------

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_LINE_RE = re.compile(
    r"seq=(?P<seq>\d+)\s+label=(?P<label>\w+)\s+"
    r"T=(?P<t>-?\d+(?:\.\d+)?)C\s+H=(?P<h>-?\d+(?:\.\d+)?)%\s+P=(?P<p>-?\d+(?:\.\d+)?)hPa"
    r"(?P<gas>(?:\s+gas\d+=\d+ohm\(target=\d+C range=\d+ valid=\d+ stab=\d+\))+)"
)
_GAS_RE = re.compile(
    r"gas(?P<idx>\d+)=(?P<ohm>\d+)ohm\(target=(?P<target>\d+)C range=(?P<range>\d+) "
    r"valid=(?P<valid>\d+) stab=(?P<stab>\d+)\)"
)
_BOOT_MARKER = "Hello ESP32-C6 from lp_enose"

#: Columns of the raw (per-cycle) frame produced by :func:`parse_log_file`.
RAW_COLUMNS: tuple[str, ...] = (
    "session",
    "seq",
    "label",
    "temperature_c_x100",
    "humidity_rh_x100",
    "pressure_pa",
    *(f"gas{i}_ohm" for i in range(NUM_HEATER_STEPS)),
    *(f"gas{i}_range" for i in range(NUM_HEATER_STEPS)),
    *(f"gas{i}_valid" for i in range(NUM_HEATER_STEPS)),
    *(f"gas{i}_stab" for i in range(NUM_HEATER_STEPS)),
)


def parse_log_line(line: str) -> dict[str, Any] | None:
    """Parse one LOGGING-mode line printed by LP-enose ``main/main.c``.

    The expected format (one line per measurement cycle) is::

        seq=12 label=fresh T=23.45C H=45.67% P=1013.25hPa gas0=81200ohm(target=200C range=6 valid=1 stab=1) ...

    ANSI colour codes and any prefix added by ``idf.py monitor`` are ignored.
    The printed decimals are converted back to the firmware's integer units
    (``T``/``H`` x100, ``P`` in pascal), which is lossless because the firmware
    prints exactly two decimals of an integer divided by 100.

    Returns:
        A dict with the :data:`RAW_COLUMNS` (minus ``session``) or ``None`` when
        the line is not a measurement line.
    """
    clean = _ANSI_RE.sub("", line)
    match = _LINE_RE.search(clean)
    if match is None:
        return None
    row: dict[str, Any] = {
        "seq": int(match["seq"]),
        "label": match["label"],
        "temperature_c_x100": round(float(match["t"]) * 100),
        "humidity_rh_x100": round(float(match["h"]) * 100),
        "pressure_pa": round(float(match["p"]) * 100),
    }
    steps = {int(g["idx"]): g for g in _GAS_RE.finditer(match["gas"])}
    if sorted(steps) != list(range(NUM_HEATER_STEPS)):
        logger.warning("Skipping line with unexpected heater steps %s: %s", sorted(steps), clean.strip())
        return None
    for i in range(NUM_HEATER_STEPS):
        g = steps[i]
        row[f"gas{i}_ohm"] = int(g["ohm"])
        row[f"gas{i}_range"] = int(g["range"])
        row[f"gas{i}_valid"] = int(g["valid"])
        row[f"gas{i}_stab"] = int(g["stab"])
    return row


def parse_log_lines(lines: Iterable[str], session_prefix: str = "session") -> pd.DataFrame:
    """Parse LOGGING-mode lines into a raw per-cycle frame.

    A new session starts at every firmware boot banner or whenever ``seq``
    does not increase, because the LP core's rolling baseline restarts then.

    Args:
        lines: Text lines from ``idf.py monitor``.
        session_prefix: Prefix used to build session identifiers.

    Returns:
        DataFrame with :data:`RAW_COLUMNS`.
    """
    rows: list[dict[str, Any]] = []
    session = 0
    last_seq: int | None = None
    pending_boot = False
    for line in lines:
        if _BOOT_MARKER in line:
            pending_boot = True
            continue
        row = parse_log_line(line)
        if row is None:
            continue
        if last_seq is not None and (pending_boot or row["seq"] <= last_seq):
            session += 1
        pending_boot = False
        last_seq = row["seq"]
        row["session"] = f"{session_prefix}-{session:03d}"
        rows.append(row)
    return pd.DataFrame(rows, columns=list(RAW_COLUMNS))


def parse_log_file(path: str | Path) -> pd.DataFrame:
    """Parse one captured ``idf.py monitor`` log file (see :func:`parse_log_lines`)."""
    p = Path(path)
    with p.open(encoding="utf-8", errors="replace") as fh:
        return parse_log_lines(fh, session_prefix=p.stem)


def cycle_is_valid(row: Any) -> bool:
    """Firmware validity rule: every heater step valid, stable and non-zero."""
    return all(
        int(row[f"gas{i}_valid"]) == 1 and int(row[f"gas{i}_stab"]) == 1 and int(row[f"gas{i}_ohm"]) > 0
        for i in range(NUM_HEATER_STEPS)
    )


def gas_ratio(gas: int, baseline: int) -> int:
    """``gas * 100 / baseline`` as on the LP core: 64-bit, truncating, saturated."""
    return min(c_div(gas * 100, baseline), GAS_RATIO_MAX)


def compute_firmware_features(
    raw: pd.DataFrame,
    negative_class: str = "fresh",
    baseline_update: str = "label",
    keep_invalid: bool = False,
) -> pd.DataFrame:
    """Reproduce the LP core's PRODUCTION-mode feature vector for every cycle.

    Mirrors ``lp_cycle()`` in ``main/lp_core/main.c``:

    * a cycle is *valid* only if every heater step reports ``valid=1``,
      ``stab=1`` and a non-zero resistance; invalid cycles are skipped - they
      neither bootstrap nor update the baseline and are not classified,
    * the first valid reading of a session bootstraps each heater step's
      baseline,
    * ``feature[i] = min(gas[i] * 100 / baseline[i], GAS_RATIO_MAX)`` with
      truncating 64-bit integer division (the baseline is never zero),
    * cycles judged "fresh" update the baseline with
      ``baseline += (gas - baseline) / BME690_BASELINE_EMA_DIVISOR``.

    On the device the EMA update is gated by the *predicted* label and by the
    event state (see :mod:`odorclf.closed_loop`, which reproduces that). For
    training data the update is gated by the recorded switch label
    (``baseline_update="label"``); ``"all"`` updates on every valid cycle and
    ``"none"`` freezes the bootstrap baseline.

    Args:
        raw: Frame from :func:`parse_log_lines`, rows in acquisition order.
        negative_class: Label string meaning "fresh air".
        baseline_update: ``"label"``, ``"all"`` or ``"none"``.
        keep_invalid: Keep invalid cycles in the output (feature columns set to
            the previous valid values or 100, plus a ``valid`` column). Default
            ``False`` drops them, as the firmware never classifies them.

    Returns:
        DataFrame with ``session``, ``seq``, the :data:`FEATURE_NAMES` columns
        and ``label`` (and ``valid`` when ``keep_invalid``).
    """
    if baseline_update not in ("label", "all", "none"):
        raise ValueError("baseline_update must be 'label', 'all' or 'none'")
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"raw frame is missing columns: {missing}")

    gas_cols = [f"gas{i}_ohm" for i in range(NUM_HEATER_STEPS)]
    out_rows: list[list[int]] = []
    valid_flags: list[bool] = []
    for _, session_frame in raw.groupby("session", sort=False):
        baseline = [0] * NUM_HEATER_STEPS
        initialized = False
        last = [100] * NUM_HEATER_STEPS
        gas_matrix = session_frame[gas_cols].to_numpy(dtype=np.int64)
        labels = session_frame["label"].astype(str).to_numpy()
        records = session_frame.to_dict("records")
        for row_idx in range(len(session_frame)):
            valid = cycle_is_valid(records[row_idx])
            valid_flags.append(valid)
            if not valid:
                out_rows.append(list(last))
                continue
            gas = [int(v) for v in gas_matrix[row_idx]]
            if not initialized:
                baseline = list(gas)
                initialized = True
            ratios = [gas_ratio(gas[i], baseline[i]) for i in range(NUM_HEATER_STEPS)]
            out_rows.append(ratios)
            last = ratios
            is_fresh = labels[row_idx] == negative_class
            if baseline_update == "all" or (baseline_update == "label" and is_fresh):
                for i in range(NUM_HEATER_STEPS):
                    baseline[i] += c_div(gas[i] - baseline[i], BASELINE_EMA_DIVISOR)

    features = pd.DataFrame(out_rows, columns=list(FEATURE_NAMES[:NUM_HEATER_STEPS]), index=raw.index)
    result = pd.DataFrame(
        {
            "session": raw["session"].astype(str),
            "seq": raw["seq"].astype(np.int64),
            **{c: features[c].astype(np.int64) for c in features.columns},
            "temperature_c_x100": raw["temperature_c_x100"].astype(np.int64),
            "humidity_rh_x100": raw["humidity_rh_x100"].astype(np.int64),
            "pressure_pa": raw["pressure_pa"].astype(np.int64),
            "label": raw["label"].astype(str),
        }
    )
    if keep_invalid:
        result["valid"] = valid_flags
        return result.reset_index(drop=True)
    return result[np.asarray(valid_flags, dtype=bool)].reset_index(drop=True)


def logs_to_dataset(
    paths: Sequence[str | Path],
    negative_class: str = "fresh",
    baseline_update: str = "label",
) -> pd.DataFrame:
    """Parse several log files and return a single firmware-feature dataset."""
    frames = []
    for path in paths:
        raw = parse_log_file(path)
        if raw.empty:
            logger.warning("No measurement lines found in %s", path)
            continue
        frames.append(compute_firmware_features(raw, negative_class, baseline_update))
        logger.info("Parsed %d cycles from %s", len(raw), path)
    if not frames:
        raise ValueError("No measurement lines found in any of the given log files")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Compatibility checks
# ---------------------------------------------------------------------------


def compatibility_problems(
    feature_names: Sequence[str],
    class_names: Sequence[str],
    negative_class: str = "fresh",
    positive_class: str = "toilet",
) -> list[str]:
    """List every reason a dataset/model cannot be compiled into LP-enose.

    Returns:
        Human-readable problems; an empty list means compatible.
    """
    problems: list[str] = []
    if tuple(feature_names) != FEATURE_NAMES:
        problems.append(
            f"feature order must be exactly {list(FEATURE_NAMES)} (BME690_NUM_FEATURES={NUM_FEATURES}); "
            f"got {list(feature_names)}"
        )
    if len(class_names) != 2:
        problems.append(f"LP-enose classify() is binary (0=fresh, 1=toilet); got {len(class_names)} classes")
    elif list(class_names) != [negative_class, positive_class]:
        problems.append(
            f"class order must be [{negative_class!r}, {positive_class!r}] so they map to firmware labels 0/1; "
            f"got {list(class_names)}"
        )
    return problems


def check_compatibility(
    feature_names: Sequence[str],
    class_names: Sequence[str],
    negative_class: str = "fresh",
    positive_class: str = "toilet",
) -> None:
    """Raise :class:`LPEnoseCompatibilityError` if :func:`compatibility_problems` finds any."""
    problems = compatibility_problems(feature_names, class_names, negative_class, positive_class)
    if problems:
        raise LPEnoseCompatibilityError("Not deployable to LP-enose:\n  - " + "\n  - ".join(problems))


# ---------------------------------------------------------------------------
# Firmware parameter containers and bit-exact emulation
# ---------------------------------------------------------------------------


@dataclass
class CentroidParams:
    """Parameters of ``BME690_CLASSIFIER_CENTROID`` (normalised 0..1000 space)."""

    centroid_fresh: list[int]
    centroid_toilet: list[int]


@dataclass
class KNNParams:
    """Parameters of ``BME690_CLASSIFIER_KNN``."""

    examples: list[list[int]]
    labels: list[int]
    k: int = 3
    max_examples: int = 16


@dataclass
class RFParams:
    """Parameters of ``BME690_CLASSIFIER_RF``.

    ``nodes[t]`` is a list of ``(feature_idx, threshold, left, right)`` tuples;
    a leaf has ``feature_idx == -1`` and stores the predicted label in ``left``.
    """

    roots: list[int]
    nodes: list[list[tuple[int, int, int, int]]]
    max_trees: int = 5
    max_nodes: int = 32


@dataclass
class FirmwareModelParams:
    """Everything that goes into ``model_params.h``."""

    feature_min: list[int]
    feature_max: list[int]
    centroid: CentroidParams | None = None
    knn: KNNParams | None = None
    rf: RFParams | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to JSON-compatible data (see :meth:`from_dict`)."""
        return {
            "feature_names": list(FEATURE_NAMES),
            "feature_min": [int(v) for v in self.feature_min],
            "feature_max": [int(v) for v in self.feature_max],
            "centroid": None
            if self.centroid is None
            else {"centroid_fresh": self.centroid.centroid_fresh, "centroid_toilet": self.centroid.centroid_toilet},
            "knn": None
            if self.knn is None
            else {
                "examples": self.knn.examples,
                "labels": self.knn.labels,
                "k": self.knn.k,
                "max_examples": self.knn.max_examples,
            },
            "rf": None
            if self.rf is None
            else {
                "roots": self.rf.roots,
                "nodes": [[list(n) for n in tree] for tree in self.rf.nodes],
                "max_trees": self.rf.max_trees,
                "max_nodes": self.rf.max_nodes,
            },
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FirmwareModelParams:
        """Inverse of :meth:`to_dict`."""
        c, k, r = data.get("centroid"), data.get("knn"), data.get("rf")
        return cls(
            feature_min=[int(v) for v in data["feature_min"]],
            feature_max=[int(v) for v in data["feature_max"]],
            centroid=None if c is None else CentroidParams(c["centroid_fresh"], c["centroid_toilet"]),
            knn=None if k is None else KNNParams(k["examples"], k["labels"], k["k"], k["max_examples"]),
            rf=None
            if r is None
            else RFParams(
                r["roots"],
                [[tuple(int(x) for x in n) for n in tree] for tree in r["nodes"]],  # type: ignore[misc]
                r["max_trees"],
                r["max_nodes"],
            ),
            metadata=data.get("metadata", {}),
        )

    def available_backends(self) -> list[str]:
        """Backends that carry trained (non-placeholder) parameters."""
        return [b for b in BACKENDS if getattr(self, b) is not None]

    def flash_bytes(self) -> dict[str, int]:
        """Approximate ``.rodata`` size of each backend's tables on the LP core."""
        ranges = _SIZEOF_RANGE * NUM_FEATURES
        sizes = {"centroid": ranges + 2 * 4 * NUM_FEATURES}
        if self.knn is not None:
            sizes["knn"] = ranges + _SIZEOF_KNN_EXAMPLE * self.knn.max_examples
        if self.rf is not None:
            n_trees = max(len(self.rf.nodes), 1)
            sizes["rf"] = ranges + n_trees + _SIZEOF_RF_NODE * n_trees * self.rf.max_nodes
        return sizes


def centroid_classify(normalized: np.ndarray, params: CentroidParams) -> tuple[np.ndarray, np.ndarray]:
    """Emulate the CENTROID ``classify()``.

    Returns:
        ``(labels, (d_fresh, d_toilet))`` - squared distances as int64 so callers
        can derive a probability.
    """
    n = np.asarray(normalized, dtype=np.int64)
    d_fresh = ((n - np.asarray(params.centroid_fresh, dtype=np.int64)) ** 2).sum(axis=1)
    d_toilet = ((n - np.asarray(params.centroid_toilet, dtype=np.int64)) ** 2).sum(axis=1)
    labels = (d_toilet < d_fresh).astype(np.int64)  # ties -> fresh, like the firmware
    return labels, np.stack([d_fresh, d_toilet], axis=1)


def knn_classify(normalized: np.ndarray, params: KNNParams) -> tuple[np.ndarray, np.ndarray]:
    """Emulate the KNN ``classify()`` including its insertion-sort tie-breaking.

    The firmware keeps the ``K`` best examples with a stable insertion sort and
    only replaces the worst kept example on a *strictly* smaller distance, so on
    ties the example stored first wins - identical to taking the first ``K``
    indices of a stable argsort.

    Returns:
        ``(labels, toilet_vote_fraction)``.
    """
    n = np.asarray(normalized, dtype=np.int64)
    num_examples = len(params.examples)
    if num_examples == 0:
        zeros = np.zeros(len(n), dtype=np.int64)
        return zeros, zeros.astype(np.float64)
    examples = np.asarray(params.examples, dtype=np.int64)
    labels = np.asarray(params.labels, dtype=np.int64)
    dist = ((n[:, None, :] - examples[None, :, :]) ** 2).sum(axis=2)
    best_n = min(params.k, num_examples)
    order = np.argsort(dist, axis=1, kind="stable")[:, :best_n]
    votes = labels[order].sum(axis=1)
    predicted = (votes * 2 > best_n).astype(np.int64)
    return predicted, votes / best_n


def rf_tree_predict(features: np.ndarray, nodes: Sequence[tuple[int, int, int, int]], root: int) -> np.ndarray:
    """Emulate ``rf_walk_tree()`` for one tree over many samples."""
    x = np.asarray(features, dtype=np.int64)
    table = np.asarray(nodes, dtype=np.int64)
    feat, thr, left, right = table[:, 0], table[:, 1], table[:, 2], table[:, 3]
    node = np.full(len(x), root, dtype=np.int64)
    rows = np.arange(len(x))
    for _ in range(len(table) + 1):
        active = feat[node] >= 0
        if not active.any():
            break
        f = np.where(active, feat[node], 0)
        go_left = x[rows, f] <= thr[node]
        node = np.where(active, np.where(go_left, left[node], right[node]), node)
    else:  # pragma: no cover - only reachable with a cyclic (corrupt) tree
        raise ValueError("decision tree did not terminate; node table is corrupt")
    return left[node]


def rf_classify(features: np.ndarray, params: RFParams) -> tuple[np.ndarray, np.ndarray]:
    """Emulate the RF ``classify()`` (raw, non-normalised features; majority vote, ties -> fresh).

    Returns:
        ``(labels, toilet_vote_fraction)``.
    """
    x = np.asarray(features, dtype=np.int64)
    n_trees = len(params.nodes)
    if n_trees == 0:
        zeros = np.zeros(len(x), dtype=np.int64)
        return zeros, zeros.astype(np.float64)
    votes = np.zeros(len(x), dtype=np.int64)
    for tree, root in zip(params.nodes, params.roots, strict=True):
        votes += rf_tree_predict(x, tree, root)
    return (votes * 2 > n_trees).astype(np.int64), votes / n_trees


class FirmwareEmulator:
    """Run any backend of a :class:`FirmwareModelParams` exactly as the LP core would."""

    def __init__(self, params: FirmwareModelParams) -> None:
        self.params = params
        self._mins = np.asarray(params.feature_min, dtype=np.int64)
        self._maxs = np.asarray(params.feature_max, dtype=np.int64)

    def _check(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != NUM_FEATURES:
            raise ValueError(f"expected (n, {NUM_FEATURES}) features, got shape {x.shape}")
        if not np.all(np.isfinite(x.astype(np.float64))):
            raise ValueError("firmware features must be finite integers")
        xi = x.astype(np.int64)
        if not np.array_equal(xi, x) or xi.min(initial=0) < INT32_MIN or xi.max(initial=0) > INT32_MAX:
            raise ValueError("firmware features must be integers in the int32 range")
        return xi

    def normalize(self, features: np.ndarray) -> np.ndarray:
        """Return ``bme690_normalize()`` applied to every feature."""
        return normalize_features(self._check(features), self._mins, self._maxs)

    def classify(self, features: np.ndarray, backend: str) -> np.ndarray:
        """Firmware label (0=fresh, 1=toilet) for each row of ``features``."""
        return self.classify_with_score(features, backend)[0]

    def classify_with_score(self, features: np.ndarray, backend: str) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(labels, p_toilet)`` where ``p_toilet`` is a score in [0, 1].

        For the centroid backend the score is ``d_fresh / (d_fresh + d_toilet)``;
        for KNN and RF it is the fraction of toilet votes. ``label == 1`` iff
        the firmware would report "toilet".
        """
        x = self._check(features)
        if backend == "centroid":
            if self.params.centroid is None:
                return np.zeros(len(x), dtype=np.int64), np.full(len(x), 0.5)
            labels, dists = centroid_classify(normalize_features(x, self._mins, self._maxs), self.params.centroid)
            total = dists.sum(axis=1)
            score = np.where(total > 0, dists[:, 0] / np.where(total > 0, total, 1), 0.5)
            return labels, score
        if backend == "knn":
            if self.params.knn is None:
                return knn_classify(normalize_features(x, self._mins, self._maxs), KNNParams([], []))
            return knn_classify(normalize_features(x, self._mins, self._maxs), self.params.knn)
        if backend == "rf":
            if self.params.rf is None:
                return rf_classify(x, RFParams([], []))
            return rf_classify(x, self.params.rf)
        raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")


# ---------------------------------------------------------------------------
# Header generation
# ---------------------------------------------------------------------------


def _c_int_list(values: Iterable[int]) -> str:
    return ", ".join(str(int(v)) for v in values)


def _check_int32(name: str, values: Iterable[int]) -> None:
    for v in values:
        if not INT32_MIN < int(v) <= INT32_MAX:
            raise LPEnoseCompatibilityError(f"{name} value {v} does not fit in int32_t")


def _validate_params(params: FirmwareModelParams) -> None:
    if len(params.feature_min) != NUM_FEATURES or len(params.feature_max) != NUM_FEATURES:
        raise LPEnoseCompatibilityError(f"feature ranges must have {NUM_FEATURES} entries")
    _check_int32("feature range", [*params.feature_min, *params.feature_max])
    for lo, hi in zip(params.feature_min, params.feature_max, strict=True):
        if lo > hi:
            raise LPEnoseCompatibilityError(f"feature range min {lo} > max {hi}")
        if (hi - lo) * NORMALIZED_SCALE > 2**62:
            raise LPEnoseCompatibilityError("feature range too wide for int64 normalisation")
    if params.centroid is not None:
        for vec in (params.centroid.centroid_fresh, params.centroid.centroid_toilet):
            if len(vec) != NUM_FEATURES:
                raise LPEnoseCompatibilityError(f"centroids must have {NUM_FEATURES} entries")
            _check_int32("centroid", vec)
    if params.knn is not None:
        knn = params.knn
        if len(knn.examples) > knn.max_examples:
            raise LPEnoseCompatibilityError(f"{len(knn.examples)} KNN examples exceed max {knn.max_examples}")
        if len(knn.examples) != len(knn.labels):
            raise LPEnoseCompatibilityError("KNN examples and labels differ in length")
        if any(len(e) != NUM_FEATURES for e in knn.examples):
            raise LPEnoseCompatibilityError(f"KNN examples must have {NUM_FEATURES} features")
        if any(lbl not in (NEGATIVE_LABEL, POSITIVE_LABEL) for lbl in knn.labels):
            raise LPEnoseCompatibilityError("KNN labels must be 0 or 1")
        if not 1 <= knn.k <= max(knn.max_examples, 1):
            raise LPEnoseCompatibilityError("KNN k must be in [1, max_examples]")
        for e in knn.examples:
            _check_int32("KNN example", e)
    if params.rf is not None:
        rf = params.rf
        if len(rf.nodes) > rf.max_trees:
            raise LPEnoseCompatibilityError(f"{len(rf.nodes)} trees exceed max {rf.max_trees}")
        if len(rf.roots) != len(rf.nodes):
            raise LPEnoseCompatibilityError("RF roots and trees differ in length")
        if rf.max_nodes > INT8_MAX:
            raise LPEnoseCompatibilityError("RF max_nodes must fit an int8 child index")
        for t, tree in enumerate(rf.nodes):
            if len(tree) > rf.max_nodes:
                raise LPEnoseCompatibilityError(f"tree {t} has {len(tree)} nodes > max {rf.max_nodes}")
            if not 0 <= rf.roots[t] < len(tree):
                raise LPEnoseCompatibilityError(f"tree {t} root index out of range")
            for feat, thr, left, right in tree:
                _check_int32("RF threshold", [thr])
                if feat == -1:
                    if left not in (NEGATIVE_LABEL, POSITIVE_LABEL):
                        raise LPEnoseCompatibilityError("RF leaf labels must be 0 or 1")
                elif not 0 <= feat < NUM_FEATURES:
                    raise LPEnoseCompatibilityError(f"RF feature index {feat} out of range")
                elif not (0 <= left < len(tree) and 0 <= right < len(tree)):
                    raise LPEnoseCompatibilityError(f"RF child index out of range in tree {t}")


def _header_banner(params: FirmwareModelParams) -> str:
    meta = params.metadata
    lines = [
        "GENERATED by odorclf - DO NOT EDIT BY HAND.",
        "",
        "Drop-in replacement for LP-enose main/lp_core/model_params.h",
        f"(firmware reference: {LP_ENOSE_REPOSITORY} @ {LP_ENOSE_REFERENCE_COMMIT[:7]}).",
        "Select the backend with exactly one BME690_CLASSIFIER_* define in",
        "main/lp_core/bme690_shared_config.h and build with BME690_MODE_PRODUCTION.",
        "",
    ]
    for key in ("generator", "run_id", "generated_at", "dataset", "dataset_sha256", "training_rows"):
        if key in meta:
            lines.append(f"{key}: {meta[key]}")
    lines.append("feature order: " + ", ".join(FEATURE_NAMES))
    lines.append(
        f"labels: {NEGATIVE_LABEL} = {meta.get('negative_class', 'fresh')}, "
        f"{POSITIVE_LABEL} = {meta.get('positive_class', 'toilet')}"
    )
    scores = meta.get("backend_scores", {})
    for backend in BACKENDS:
        if getattr(params, backend) is None:
            lines.append(f"{BACKEND_MACROS[backend]}: PLACEHOLDER (not trained) - classify() returns fresh")
        elif backend in scores:
            lines.append(f"{BACKEND_MACROS[backend]}: {scores[backend]}")
    if "recommended_backend" in meta:
        lines.append(f"recommended backend: {BACKEND_MACROS[meta['recommended_backend']]}")
    body = "\n".join(f" * {line}".rstrip() for line in lines)
    rule = "=" * 68
    return f"/* {rule}\n{body}\n * {rule} */"


def render_model_params_header(params: FirmwareModelParams) -> str:
    """Render a complete, drop-in ``model_params.h`` for LP-enose.

    All three backend branches are emitted with the exact type and symbol names
    the firmware's ``classify()`` implementations reference, so whichever
    ``BME690_CLASSIFIER_*`` is selected compiles without code changes. A
    backend without trained parameters gets the same safe placeholder the
    upstream file ships (it always classifies as fresh air).

    Raises:
        LPEnoseCompatibilityError: If any parameter violates firmware limits.
    """
    _validate_params(params)
    out: list[str] = [
        "#pragma once",
        "",
        "#include <stdint.h>",
        '#include "bme690_shared_config.h"',
        "",
        _header_banner(params),
        "",
        "// Compile-time guard: this file was generated for a fixed feature layout.",
        f"#if BME690_NUM_FEATURES != {NUM_FEATURES} || BME690_NUM_HEATER_STEPS != {NUM_HEATER_STEPS}",
        '#error "model_params.h was generated for 3 heater steps / 6 features - regenerate it with odorclf"',
        "#endif",
        "",
        "// Per-feature min/max used to normalize a raw feature value into a common",
        "// 0..1000 integer range before CENTROID/KNN distance comparisons. RF doesn't",
        "// use this - its thresholds are trained directly on raw feature values.",
        "typedef struct {",
        "    int32_t min;",
        "    int32_t max;",
        "} bme690_feature_range_t;",
        "",
        "static const bme690_feature_range_t bme690_feature_range[BME690_NUM_FEATURES] = {",
    ]
    for name, lo, hi in zip(FEATURE_NAMES, params.feature_min, params.feature_max, strict=True):
        out.append(f"    {{{int(lo)}, {int(hi)}}}, // {name}: {FEATURE_UNITS[name]}")
    out += ["};", "", "#if defined(BME690_CLASSIFIER_CENTROID)", ""]

    if params.centroid is not None:
        out += [
            "// One centroid per class, in the same normalized 0..1000 space classify()",
            "// computes at runtime.",
            "static const int32_t bme690_centroid_fresh[BME690_NUM_FEATURES]  = {"
            + _c_int_list(params.centroid.centroid_fresh)
            + "};",
            "static const int32_t bme690_centroid_toilet[BME690_NUM_FEATURES] = {"
            + _c_int_list(params.centroid.centroid_toilet)
            + "};",
        ]
    else:
        out += [
            "// PLACEHOLDER - not trained; equidistant centroids make classify() return fresh.",
            "static const int32_t bme690_centroid_fresh[BME690_NUM_FEATURES]  = {0, 0, 0, 0, 0, 0};",
            "static const int32_t bme690_centroid_toilet[BME690_NUM_FEATURES] = {0, 0, 0, 0, 0, 0};",
        ]

    knn = params.knn or KNNParams([], [])
    out += [
        "",
        "#elif defined(BME690_CLASSIFIER_KNN)",
        "",
        f"#define BME690_KNN_MAX_EXAMPLES {knn.max_examples}",
        f"#define BME690_KNN_K {knn.k}",
        "",
        "typedef struct {",
        "    int32_t features[BME690_NUM_FEATURES]; // normalized 0..1000",
        "    uint8_t label;                         // 0 = fresh, 1 = toilet",
        "} bme690_knn_example_t;",
        "",
    ]
    if params.knn is None:
        out.append("// PLACEHOLDER - empty training set.")
    out += [
        f"#define BME690_KNN_NUM_EXAMPLES {len(knn.examples)}",
        "#if BME690_KNN_NUM_EXAMPLES > BME690_KNN_MAX_EXAMPLES",
        '#error "BME690_KNN_NUM_EXAMPLES exceeds BME690_KNN_MAX_EXAMPLES"',
        "#endif",
        "static const bme690_knn_example_t bme690_knn_examples[BME690_KNN_MAX_EXAMPLES] = {",
    ]
    if knn.examples:
        for example, label in zip(knn.examples, knn.labels, strict=True):
            out.append(f"    {{{{{_c_int_list(example)}}}, {int(label)}}}, // {FIRMWARE_LABEL_NAMES[int(label)]}")
    else:
        out.append("    {{0}, 0},")
    out += ["};", "", "#elif defined(BME690_CLASSIFIER_RF)", ""]

    rf = params.rf or RFParams([], [])
    out += [
        f"#define BME690_RF_MAX_TREES {rf.max_trees}",
        f"#define BME690_RF_MAX_NODES {rf.max_nodes}",
        "",
        "typedef struct {",
        "    int8_t  feature_idx; // index into the RAW (non-normalized) feature vector; -1 = leaf",
        "    int32_t threshold;   // raw units, same scale as that feature",
        "    int8_t  left;         // child node index; at a leaf, the predicted label instead",
        "    int8_t  right;        // child node index; unused at a leaf",
        "} bme690_rf_node_t;",
        "",
    ]
    if params.rf is None or not rf.nodes:
        out += [
            "// PLACEHOLDER - zero trees.",
            "#define BME690_RF_NUM_TREES 0",
            "static const uint8_t bme690_rf_tree_root[1] = {0};",
            "static const bme690_rf_node_t bme690_rf_nodes[1][1] = {{{-1, 0, 0, 0}}};",
        ]
    else:
        out += [
            f"#define BME690_RF_NUM_TREES {len(rf.nodes)}",
            "#if BME690_RF_NUM_TREES > BME690_RF_MAX_TREES",
            '#error "BME690_RF_NUM_TREES exceeds BME690_RF_MAX_TREES"',
            "#endif",
            "static const uint8_t bme690_rf_tree_root[BME690_RF_NUM_TREES] = {" + _c_int_list(rf.roots) + "};",
            "static const bme690_rf_node_t bme690_rf_nodes[BME690_RF_NUM_TREES][BME690_RF_MAX_NODES] = {",
        ]
        for t, tree in enumerate(rf.nodes):
            out.append(f"    {{ // tree {t}: {len(tree)} nodes")
            for idx, (feat, thr, left, right) in enumerate(tree):
                if feat == -1:
                    comment = f"leaf -> {FIRMWARE_LABEL_NAMES[int(left)]}"
                else:
                    comment = f"{FEATURE_NAMES[feat]} <= {thr} ? {left} : {right}"
                out.append(f"        {{{feat}, {thr}, {left}, {right}}}, // [{idx}] {comment}")
            out.append("    },")
        out.append("};")
    out += [
        "",
        "#else",
        '#error "Define exactly one of BME690_CLASSIFIER_CENTROID / _KNN / _RF"',
        "#endif",
        "",
    ]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Compiler verification against the real firmware classify() code
# ---------------------------------------------------------------------------

_CLASSIFY_START = "static int32_t bme690_normalize"
_CLASSIFY_END = "#endif // BME690_MODE_PRODUCTION"


@dataclass
class ParityReport:
    """Result of compiling and running the generated header on the host."""

    backend: str
    status: str  # "verified", "mismatch" or "skipped"
    samples: int = 0
    mismatches: int = 0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible representation."""
        return {
            "backend": self.backend,
            "status": self.status,
            "samples": self.samples,
            "mismatches": self.mismatches,
            "detail": self.detail,
        }


def find_firmware_source(source_dir: str | Path | None = None) -> Path | None:
    """Locate an LP-enose checkout (or the vendored snapshot).

    Search order: ``$LP_ENOSE_DIR``, ``source_dir`` (relative to the working
    directory, then to this project's root).
    """
    candidates: list[Path] = []
    env = os.environ.get("LP_ENOSE_DIR")
    if env:
        candidates.append(Path(env))
    if source_dir is not None:
        p = Path(source_dir)
        candidates.append(p)
        if not p.is_absolute():
            candidates.append(Path(__file__).resolve().parents[1] / p)
    for candidate in candidates:
        if (candidate / LP_CORE_MAIN_RELATIVE_PATH).is_file() and (candidate / SHARED_CONFIG_RELATIVE_PATH).is_file():
            return candidate
    return None


def extract_classifier_source(lp_core_main_c: str) -> str:
    """Return the firmware's normalize + classify code, verbatim, from LP-core ``main.c``."""
    start = lp_core_main_c.find(_CLASSIFY_START)
    end = lp_core_main_c.find(_CLASSIFY_END)
    if start < 0 or end < 0 or end <= start:
        raise LPEnoseCompatibilityError(
            "Could not locate bme690_normalize()/classify() in LP-enose main/lp_core/main.c; "
            "the firmware layout changed - review the compatibility layer"
        )
    return lp_core_main_c[start:end]


def _sanitize_shared_config(text: str) -> str:
    """Drop the hard-coded mode/backend defines so the test harness can select them."""
    pattern = re.compile(r"^\s*#define\s+BME690_(MODE_(LOGGING|PRODUCTION)|CLASSIFIER_\w+)\s*$", re.MULTILINE)
    return pattern.sub("", text)


_HARNESS = r"""
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include "bme690_shared_config.h"
#include "model_params.h"

%(classifier)s

int main(void)
{
    int32_t f[BME690_NUM_FEATURES];
    for (;;) {
        for (int i = 0; i < BME690_NUM_FEATURES; i++) {
            long v;
            if (scanf("%%ld", &v) != 1) return 0;
            f[i] = (int32_t)v;
        }
        printf("%%u\n", (unsigned)classify(f));
    }
}
"""


def verify_header_with_compiler(
    header_text: str,
    features: np.ndarray,
    expected: dict[str, np.ndarray],
    firmware_dir: str | Path | None = None,
    compiler: str | None = None,
) -> list[ParityReport]:
    """Compile the header with LP-enose's own ``classify()`` and compare predictions.

    For each backend in ``expected`` the firmware classifier code is extracted
    verbatim from ``main/lp_core/main.c``, compiled on the host together with
    ``header_text`` and fed ``features``; its labels must equal ``expected``.

    Args:
        header_text: Output of :func:`render_model_params_header`.
        features: ``(n, 6)`` integer feature matrix.
        expected: Backend name -> expected firmware labels.
        firmware_dir: LP-enose checkout; see :func:`find_firmware_source`.
        compiler: C compiler executable (default: ``$CC``, ``cc`` or ``gcc``).

    Returns:
        One :class:`ParityReport` per backend; status ``"skipped"`` when no
        compiler or firmware source is available.
    """
    cc = compiler or os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    source = find_firmware_source(firmware_dir)
    if cc is None or source is None:
        reason = "no C compiler found" if cc is None else "LP-enose firmware source not found"
        return [ParityReport(b, "skipped", detail=reason) for b in expected]

    classifier = extract_classifier_source((source / LP_CORE_MAIN_RELATIVE_PATH).read_text(encoding="utf-8"))
    shared = _sanitize_shared_config((source / SHARED_CONFIG_RELATIVE_PATH).read_text(encoding="utf-8"))
    x = np.asarray(features, dtype=np.int64)
    stdin = "\n".join(" ".join(str(int(v)) for v in row) for row in x) + "\n"

    reports: list[ParityReport] = []
    with tempfile.TemporaryDirectory(prefix="odorclf-fw-") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "bme690_shared_config.h").write_text(shared, encoding="utf-8")
        (tmp_path / "model_params.h").write_text(header_text, encoding="utf-8")
        (tmp_path / "harness.c").write_text(_HARNESS % {"classifier": classifier}, encoding="utf-8")
        for backend, labels in expected.items():
            exe = tmp_path / f"harness_{backend}"
            cmd = [
                cc, "-std=c11", "-O2", "-Wall", "-Wno-unused-function", "-Wno-unused-const-variable",
                "-DBME690_MODE_PRODUCTION", f"-D{BACKEND_MACROS[backend]}",
                "-I", str(tmp_path), str(tmp_path / "harness.c"), "-o", str(exe),
            ]  # fmt: skip
            build = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if build.returncode != 0:
                reports.append(ParityReport(backend, "mismatch", detail=f"compile failed: {build.stderr.strip()}"))
                continue
            run = subprocess.run([str(exe)], input=stdin, capture_output=True, text=True, check=False, timeout=120)
            got = np.array([int(v) for v in run.stdout.split()], dtype=np.int64)
            want = np.asarray(labels, dtype=np.int64)
            if got.shape != want.shape:
                reports.append(ParityReport(backend, "mismatch", len(want), len(want), "output length differs"))
                continue
            mismatches = int((got != want).sum())
            status = "verified" if mismatches == 0 else "mismatch"
            warn = build.stderr.strip()
            reports.append(ParityReport(backend, status, len(want), mismatches, warn[:500] if warn else ""))
    return reports
