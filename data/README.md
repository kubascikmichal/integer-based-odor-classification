# Data

Everything under `raw/` and `processed/` is git-ignored. Regenerate it, or drop your own captures in.

| path | content | produced by |
|---|---|---|
| `raw/lp_enose_logs/*.log` | LP-enose LOGGING-mode captures (`idf.py monitor` output) | you, or `odorclf demo-data` (synthetic) |
| `processed/lp_enose_dataset.csv` | one row per cycle: `session, seq`, the 6 firmware features, `label` | `odorclf parse-logs` |
| `raw/generic_odor_dataset.{csv,parquet}` | multiclass `sensor_1..4, odor` example with missing values and duplicates | `odorclf demo-data` (synthetic) |
| `processed/binary/`, `processed/multiclass/` | preprocessor, metadata and train/validation/test CSVs | `notebooks/{binary,multiclass}/01_data_processing.ipynb` |

## Capturing real LP-enose data

1. In `main/lp_core/bme690_shared_config.h`, enable `BME690_MODE_LOGGING`. Wire the label switch between
   `BME690_LABEL_BUTTON_GPIO` (GPIO10) and GND: closed means `toilet`, open means `fresh`.
2. Start each session in fresh air. The firmware bootstraps its baseline from the first reading.
3. Record with `idf.py monitor | tee data/raw/lp_enose_logs/<place>_<date>.log`. Each boot banner starts a new
   session.
4. Run `odorclf parse-logs data/raw/lp_enose_logs/*.log -o data/processed/lp_enose_dataset.csv`.

Keep the heater schedule and cycle timing identical between data capture and deployment. Both are defined in
`bme690_shared_config.h` and `lp_core/main.c`, and changing them shifts the gas-resistance distribution.

## Synthetic data

`odorclf demo-data` simulates sessions with per-session baselines, drift, humidity cross-sensitivity, VOC events
of varying strength, invalid gas conversions and late label-switch flips. It exists so the notebooks and tests
run out of the box. Metrics measured on it say nothing about real-world performance.
