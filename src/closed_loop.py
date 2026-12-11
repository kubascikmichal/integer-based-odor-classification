"""Closed-loop (autonomous) evaluation of LP-enose firmware classifiers.

Training features are computed with the clean-air baseline gated by the
*recorded* label (:func:`odorclf.lp_enose.compute_firmware_features`). On the
device there is no label: the LP core gates the baseline by its *own*
prediction and by the event state, and wakes the HP core through activation /
release hysteresis. This module replays raw LOGGING-mode cycles through an
exact Python port of ``lp_cycle()`` in ``main/lp_core/main.c`` and scores the
result at scan level and at event level.

Event-level definitions (reference = the recorded label switch):

* a *reference event* is a maximal run of consecutive cycles labelled with the
  positive class; its *onset* is the first cycle of the run;
* a wake-up inside ``[onset - lead, end + grace]`` detects that event (``lead``
  tolerates a label switch flipped up to ``lead`` scans late); the first such
  wake-up is a true detection, further ones are *duplicate wake-ups*;
* a wake-up outside every event window is a *false alarm*; false alarms are
  normalised by the clean-air time (cycles labelled negative x scan period);
* *latency* is split into (a) onset -> first positive decision (sensor
  response, scan phase and classifier) and (b) first positive decision ->
  wake-up (event confirmation, ``(DEBOUNCE_CYCLES - 1)`` scan periods when the
  positives are consecutive).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from odorclf.lp_enose import (
    BASELINE_EMA_DIVISOR,
    DEBOUNCE_CYCLES,
    NUM_HEATER_STEPS,
    RELEASE_CYCLES,
    SCAN_PERIOD_S,
    c_div,
    cycle_is_valid,
    gas_ratio,
)

PredictFn = Callable[[np.ndarray], int]


def simulate_session(
    raw_session: pd.DataFrame,
    predict: PredictFn,
    positive_class: str = "toilet",
    debounce: int = DEBOUNCE_CYCLES,
    release: int = RELEASE_CYCLES,
    ema_divisor: int = BASELINE_EMA_DIVISOR,
    baseline_gate: str = "prediction",
) -> pd.DataFrame:
    """Replay one session through the firmware's ``lp_cycle()`` logic.

    Args:
        raw_session: Rows of one session from :func:`odorclf.lp_enose.parse_log_lines`,
            in acquisition order.
        predict: Maps one ``(6,)`` int64 feature vector to 0 (fresh) or 1 (toilet).
        positive_class: Label string of the odor class (reference only).
        debounce: Activation threshold (consecutive positives).
        release: Release threshold (consecutive negatives).
        ema_divisor: Baseline EMA divisor.
        baseline_gate: ``"prediction"`` reproduces the device (baseline updated
            on negative predictions outside an active event); ``"label"`` gates
            it by the recorded label, as during training (open loop).

    Returns:
        One row per cycle: ``seq``, ``truth`` (0/1), ``valid``, ``pred``
        (-1 for skipped invalid cycles), ``event_active`` and ``wake``.
    """
    if baseline_gate not in ("prediction", "label"):
        raise ValueError("baseline_gate must be 'prediction' or 'label'")
    gas_cols = [f"gas{i}_ohm" for i in range(NUM_HEATER_STEPS)]
    baseline: list[int] = []
    pos = neg = 0
    active = False
    rows = []
    for rec in raw_session.to_dict("records"):
        truth = int(str(rec["label"]) == positive_class)
        valid = cycle_is_valid(rec)
        wake = False
        pred = -1
        if valid:
            gas = [int(rec[c]) for c in gas_cols]
            if not baseline:
                baseline = list(gas)
            feats = np.array(
                [gas_ratio(gas[i], baseline[i]) for i in range(NUM_HEATER_STEPS)]
                + [int(rec["temperature_c_x100"]), int(rec["humidity_rh_x100"]), int(rec["pressure_pa"])],
                dtype=np.int64,
            )
            pred = int(predict(feats))
            if pred == 1:
                neg = 0
                pos = min(pos + 1, 0xFF)
                if not active and pos >= debounce:
                    active = True
                    wake = True
            else:
                pos = 0
                neg = min(neg + 1, 0xFF)
                if active and neg >= release:
                    active = False
            update = (pred == 0 and not active) if baseline_gate == "prediction" else truth == 0
            if update:
                for i in range(NUM_HEATER_STEPS):
                    baseline[i] += c_div(gas[i] - baseline[i], ema_divisor)
        rows.append({"seq": int(rec["seq"]), "truth": truth, "valid": valid, "pred": pred,
                     "event_active": active, "wake": wake})  # fmt: skip
    return pd.DataFrame(rows)


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Start/end indices (inclusive) of runs of True."""
    out, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(flags) - 1))
    return out


@dataclass
class ClosedLoopMetrics:
    """Event- and scan-level results of a closed-loop replay."""

    events: int
    detected: int
    missed: int
    wakeups: int
    false_alarms: int
    duplicate_wakeups: int
    clean_air_hours: float
    sensitivity: float  # detected / events (event-level recall)
    precision: float  # true detections / all wake-ups
    false_alarms_per_hour: float
    onset_to_first_positive_s_median: float
    first_positive_to_wake_s_median: float
    onset_to_wake_s_median: float
    onset_to_wake_s_p90: float
    scan_sensitivity: float
    scan_specificity: float
    scan_precision: float
    invalid_cycles: int

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _safe(n: float, d: float) -> float:
    return float(n) / float(d) if d else float("nan")


def event_metrics(
    sims: list[pd.DataFrame],
    period_s: float = SCAN_PERIOD_S,
    grace_cycles: int = DEBOUNCE_CYCLES,
    lead_cycles: int = 2,
) -> ClosedLoopMetrics:
    """Score simulated sessions (outputs of :func:`simulate_session`)."""
    events = detected = wakeups = false_alarms = duplicates = clean_cycles = invalid = 0
    lat_a: list[float] = []
    lat_b: list[float] = []
    lat_total: list[float] = []
    tp = fp = tn = fn = 0
    for sim in sims:
        truth = sim["truth"].to_numpy().astype(bool)
        wake = sim["wake"].to_numpy().astype(bool)
        pred = sim["pred"].to_numpy()
        clean_cycles += int((~truth).sum())
        invalid += int((pred < 0).sum())
        valid = pred >= 0
        tp += int(((pred == 1) & truth & valid).sum())
        fn += int(((pred == 0) & truth & valid).sum())
        fp += int(((pred == 1) & ~truth & valid).sum())
        tn += int(((pred == 0) & ~truth & valid).sum())
        wake_idx = np.flatnonzero(wake)
        wakeups += len(wake_idx)
        claimed = np.zeros(len(wake_idx), dtype=bool)
        for onset, end in _runs(truth):
            events += 1
            start = max(0, onset - lead_cycles)
            in_win = (wake_idx >= start) & (wake_idx <= end + grace_cycles) & ~claimed
            hits = wake_idx[in_win]
            claimed |= in_win
            if len(hits) == 0:
                continue
            detected += 1
            duplicates += len(hits) - 1
            first_wake = int(hits[0])
            positives = np.flatnonzero((pred[start:first_wake + 1] == 1)) + start
            first_pos = int(positives[0]) if len(positives) else first_wake
            lat_a.append((first_pos - onset) * period_s)
            lat_b.append((first_wake - first_pos) * period_s)
            lat_total.append((first_wake - onset) * period_s)
        false_alarms += int((~claimed).sum())
    hours = clean_cycles * period_s / 3600.0
    med = (lambda v: float(np.median(v)) if v else float("nan"))
    return ClosedLoopMetrics(
        events=events,
        detected=detected,
        missed=events - detected,
        wakeups=wakeups,
        false_alarms=false_alarms,
        duplicate_wakeups=duplicates,
        clean_air_hours=hours,
        sensitivity=_safe(detected, events),
        precision=_safe(detected, wakeups),
        false_alarms_per_hour=_safe(false_alarms, hours),
        onset_to_first_positive_s_median=med(lat_a),
        first_positive_to_wake_s_median=med(lat_b),
        onset_to_wake_s_median=med(lat_total),
        onset_to_wake_s_p90=float(np.percentile(lat_total, 90)) if lat_total else float("nan"),
        scan_sensitivity=_safe(tp, tp + fn),
        scan_specificity=_safe(tn, tn + fp),
        scan_precision=_safe(tp, tp + fp),
        invalid_cycles=invalid,
    )
