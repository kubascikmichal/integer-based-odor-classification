"""Synthetic data for demos, notebooks and tests.

No real labelled LP-enose recordings ship with this repository, so the
notebooks and tests run on simulated data that follows the firmware's actual
I/O contract:

* :func:`generate_lp_enose_logs` writes LOGGING-mode serial logs in the exact
  ``printf`` format of LP-enose ``main/main.c`` (``seq=.. label=.. T=..C ...``);
  they are turned into a dataset by the same parser used for real captures.
* :func:`generate_generic_dataset` writes a multiclass integer dataset
  (``sensor_1..N,odor``) with injected missing values and duplicates.

The physics is deliberately simple - per-session baselines, slow drift,
humidity cross-sensitivity, VOC events that lower metal-oxide resistance by a
heater-step-dependent amount, invalid gas conversions and late label-switch
flips - but it exercises every code path the real data does.

Replace these files with real recordings before trusting any metric.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from odorclf.lp_enose import HEATER_TARGETS_C, NUM_HEATER_STEPS
from odorclf.utils import ensure_dir

_BASE_RESISTANCE = (82_000.0, 31_000.0, 12_500.0)  # ohms per heater step in clean air
_VOC_SENSITIVITY = (0.55, 1.25, 0.85)  # relative resistance drop per unit event intensity
# Confounders (labelled "fresh"): a cleaning-spray-like VOC with a different
# heater-step profile, and shower-like humidity bursts without VOC.
_SPRAY_SENSITIVITY = (1.35, 0.45, 0.20)


def _format_log_line(
    seq: int,
    label: str,
    temp_x100: int,
    hum_x100: int,
    press_pa: int,
    gas: Sequence[int],
    gas_range: Sequence[int],
    valid: Sequence[int],
    stab: Sequence[int],
) -> str:
    """Reproduce ``printf`` output of LP-enose LOGGING mode for one cycle."""
    parts = [
        f"seq={seq} label={label} ",
        f"T={temp_x100 / 100.0:.2f}C H={hum_x100 / 100.0:.2f}% P={press_pa / 100.0:.2f}hPa",
    ]
    for i in range(NUM_HEATER_STEPS):
        parts.append(
            f" gas{i}={gas[i]}ohm(target={HEATER_TARGETS_C[i]}C range={gas_range[i]} valid={valid[i]} stab={stab[i]})"
        )
    return "".join(parts)


def _gas_range(resistance: float) -> int:
    """Rough BME690 auto-range index for a resistance (cosmetic, logged only)."""
    return int(np.clip(round(np.log2(max(resistance, 1.0) / 1_000.0)) + 4, 0, 15))


def simulate_session(
    rng: np.random.Generator,
    cycles: int,
    event_rate: float = 0.012,
    invalid_rate: float = 0.004,
    label_lag: int = 2,
    confounder_rate: float = 0.0,
) -> list[str]:
    """Simulate one power-on session and return its log lines (with boot banner).

    ``confounder_rate`` (per cycle, default 0) adds non-target events that stay
    labelled "fresh": spray-like VOC bursts and shower-like humidity bursts.
    With the default of 0 the random stream is identical to earlier versions.
    """
    base = np.array(_BASE_RESISTANCE) * rng.uniform(0.75, 1.3, size=NUM_HEATER_STEPS)
    temp = rng.uniform(2050, 2550)
    hum = rng.uniform(3600, 5600)
    press = rng.uniform(99_500, 102_800)
    drift = np.zeros(NUM_HEATER_STEPS)
    intensity = 0.0
    event_left = 0
    event_peak = 0.0
    switch_on = False
    pending_switch: list[tuple[int, bool]] = []
    lines = ["I (312) main_task: Calling app_main()", "Hello ESP32-C6 from lp_enose (LOGGING mode)",
             "LP core loaded with firmware and running successfully", "LP I2C initialized successfully"]  # fmt: skip
    event_hum = 0.0
    conf_left = 0
    conf_kind = ""
    conf_peak = 0.0
    conf_int = 0.0
    for seq in range(cycles):
        if confounder_rate > 0:
            if conf_left == 0 and event_left == 0 and rng.random() < confounder_rate:
                conf_left = int(rng.integers(12, 60))
                conf_kind = "spray" if rng.random() < 0.5 else "shower"
                conf_peak = rng.uniform(0.2, 1.0)
            if conf_left > 0:
                conf_int = 0.7 * conf_int + 0.3 * conf_peak
                conf_left -= 1
            else:
                conf_int *= 0.7
        if event_left == 0 and rng.random() < event_rate:
            event_left = int(rng.integers(18, 70))
            event_peak = rng.uniform(0.06, 1.1)
            event_hum = rng.uniform(150, 900)
            pending_switch.append((seq + int(rng.integers(0, label_lag + 1)), True))
        if event_left > 0:
            intensity = 0.75 * intensity + 0.25 * event_peak
            event_left -= 1
            if event_left == 0:
                pending_switch.append((seq + int(rng.integers(0, label_lag + 1)), False))
        else:
            intensity *= 0.7
        for when, state in list(pending_switch):
            if when <= seq:
                switch_on = state
                pending_switch.remove((when, state))

        temp = float(np.clip(temp + rng.normal(0, 4) + (2.0 if event_left else -0.5), 1900, 2900))
        hum = float(np.clip(hum + rng.normal(0, 12) + (0.02 * event_hum if event_left else -3), 2500, 8000))
        if confounder_rate > 0 and conf_kind == "shower" and conf_left > 0:
            hum = float(np.clip(hum + 120.0 * conf_peak, 2500, 9500))
        press = float(np.clip(press + rng.normal(0, 6), 98_000, 104_000))
        drift += rng.normal(0, 0.0015, size=NUM_HEATER_STEPS)
        humidity_factor = 1.0 - 0.0035 * (hum - 4500) / 100
        resistance = base * np.exp(drift) * humidity_factor / (1.0 + np.array(_VOC_SENSITIVITY) * intensity)
        if confounder_rate > 0 and conf_kind == "spray":
            resistance = resistance / (1.0 + np.array(_SPRAY_SENSITIVITY) * conf_int)
        resistance *= rng.lognormal(0.0, 0.025, size=NUM_HEATER_STEPS)

        gas = [int(round(r / 100.0)) * 100 for r in resistance]
        ranges = [_gas_range(r) for r in resistance]
        valid = [1] * NUM_HEATER_STEPS
        stab = [1] * NUM_HEATER_STEPS
        for i in range(NUM_HEATER_STEPS):
            if rng.random() < invalid_rate:
                stab[i] = 0
                gas[i] = 0  # firmware reports 0 ohm when gas_valid/heat_stab fail
        lines.append(
            _format_log_line(
                seq, "toilet" if switch_on else "fresh", round(temp), round(hum), round(press), gas, ranges, valid, stab
            )
        )
    return lines


def generate_lp_enose_logs(
    out_dir: str | Path,
    n_sessions: int = 6,
    cycles_per_session: int = 600,
    seed: int = 7,
) -> list[Path]:
    """Write ``n_sessions`` LOGGING-mode capture files into ``out_dir``.

    Returns:
        Paths of the written ``session_XX.log`` files.
    """
    rng = np.random.default_rng(seed)
    out = ensure_dir(out_dir)
    paths = []
    for s in range(n_sessions):
        path = out / f"session_{s:02d}.log"
        path.write_text("\n".join(simulate_session(rng, cycles_per_session)) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def generate_generic_dataset(
    n_samples: int = 1200,
    n_sensors: int = 4,
    classes: Sequence[str] = ("Coffee", "Alcohol", "Citrus", "Fresh"),
    missing_rate: float = 0.01,
    duplicate_rate: float = 0.01,
    seed: int = 11,
) -> pd.DataFrame:
    """Multiclass integer dataset in the ``sensor_1..N,odor`` layout.

    Each class has its own mean sensor response and correlated noise; a small
    share of values is blanked and some rows are duplicated to exercise the
    preprocessing stage.
    """
    rng = np.random.default_rng(seed)
    per_class = np.full(len(classes), n_samples // len(classes))
    per_class[: n_samples % len(classes)] += 1
    frames = []
    for cls, count in zip(classes, per_class, strict=True):
        mean = rng.uniform(80, 700, size=n_sensors)
        scale = rng.uniform(45, 120, size=n_sensors)
        mixing = rng.normal(0, 0.35, size=(n_sensors, n_sensors)) + np.eye(n_sensors)
        values = mean + (rng.normal(size=(count, n_sensors)) @ mixing) * scale
        frame = pd.DataFrame(np.rint(np.clip(values, 0, None)).astype(np.int64),
                             columns=[f"sensor_{i + 1}" for i in range(n_sensors)])  # fmt: skip
        frame["odor"] = cls
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_dup = int(len(df) * duplicate_rate)
    if n_dup:
        df = pd.concat([df, df.sample(n_dup, random_state=seed)], ignore_index=True)
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    df[sensor_cols] = df[sensor_cols].astype("Int64")
    mask = rng.random((len(df), len(sensor_cols))) < missing_rate
    for j, col in enumerate(sensor_cols):
        df.loc[mask[:, j], col] = pd.NA
    return df


def build_demo_data(root: str | Path = ".", seed: int = 7) -> dict[str, Path]:
    """Create every demo dataset used by the notebooks and README.

    Writes ``data/raw/lp_enose_logs/*.log``, ``data/processed/lp_enose_dataset.csv``
    and ``data/raw/generic_odor_dataset.{csv,parquet}`` under ``root``.
    """
    from odorclf.lp_enose import logs_to_dataset

    base = Path(root)
    logs = generate_lp_enose_logs(base / "data/raw/lp_enose_logs", seed=seed)
    lp_dataset = logs_to_dataset(logs)
    lp_path = ensure_dir(base / "data/processed") / "lp_enose_dataset.csv"
    lp_dataset.to_csv(lp_path, index=False)
    generic = generate_generic_dataset(seed=seed + 4)
    generic_csv = ensure_dir(base / "data/raw") / "generic_odor_dataset.csv"
    generic.to_csv(generic_csv, index=False)
    generic_parquet = generic_csv.with_suffix(".parquet")
    generic.to_parquet(generic_parquet, index=False)
    return {
        "lp_enose_logs": logs[0].parent,
        "lp_enose_dataset": lp_path,
        "generic_csv": generic_csv,
        "generic_parquet": generic_parquet,
    }
