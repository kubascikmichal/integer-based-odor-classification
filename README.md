# Integer-based odor classification for LP-enose

Train, compare and deploy electronic-nose odor classifiers that run **bit-exactly** on the
[LP-enose](https://github.com/kubascikmichal/LP-enose) firmware: an ESP32-C6 whose low-power (LP) RISC-V core
classifies Bosch BME690 readings with integer arithmetic and wakes the main core only when it smells something.

The default deliverable is a drop-in `main/lp_core/model_params.h` for LP-enose. Host-side artifacts (joblib,
pickle, ONNX, JSON metadata) and a Python inference API are produced alongside it.

---

## Contents

1. [Introduction](#1-introduction)
2. [Features](#2-features)
3. [Repository layout](#3-repository-layout)
4. [Installation](#4-installation)
5. [Dataset format](#5-dataset-format)
6. [Training workflow](#6-training-workflow)
7. [Evaluation workflow](#7-evaluation-workflow)
8. [Export workflow](#8-export-workflow)
9. [LP-enose compatibility](#9-lp-enose-compatibility)
10. [Inference examples](#10-inference-examples)
11. [Deployment guide](#11-deployment-guide)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Introduction

LP-enose cycles the BME690 hot plate through three temperatures (200/300/400 °C) every ~5.75 s and turns each
reading into six `int32` features. In production mode, a classifier compiled into the LP core labels every
cycle as *fresh air* (0) or *toilet* (1), and wakes the HP core after three consecutive "toilet" cycles.

This project covers the whole path from captured serial logs to that compiled classifier:

```mermaid
flowchart LR
    A[LP-enose LOGGING mode<br/>idf.py monitor] -->|session.log| B[odorclf parse-logs<br/>firmware feature emulation]
    B --> C[(dataset.csv)]
    C --> D[odorclf train<br/>11 models, CV, search]
    D --> E[odorclf evaluate<br/>leaderboard + reports]
    E --> F[odorclf export]
    F --> G[model_params.h<br/>verified with gcc]
    F --> H[joblib / pickle / ONNX<br/>+ metadata]
    G --> I[LP-enose build<br/>ESP32-C6 LP core]
    H --> J[odorclf.inference]
```

It also works as a general integer-sensor classifier: any number of sensors, binary or multiclass labels, CSV or
Parquet input. LP-enose export needs the firmware's six-feature, two-class layout. Every other output works for
any dataset.

The repository is organised as two worked examples:

| example | dataset | config | notebooks | deliverable |
|---|---|---|---|---|
| **Binary** | fresh air vs toilet, 6 LP-enose features | `configs/lp_enose.toml` | `notebooks/binary/` | `model_params.h` for LP-enose, plus host artifacts |
| **Multiclass** | Coffee / Alcohol / Citrus / Fresh, 4 sensors | `configs/generic.toml` | `notebooks/multiclass/` | joblib, pickle and ONNX (the firmware is binary only) |

## 2. Features

- **Firmware-exact models.** `lp_centroid`, `lp_knn` and `lp_rf` predict through a NumPy port of the firmware's
  `classify()`, including integer normalisation, insertion-sort tie-breaking and majority voting. Cross-validation
  and test scores are therefore the scores the device will achieve.
- **Two-layer export verification.** The exported tables are re-checked against the trained models. Then the
  header is compiled with the unmodified `classify()` code extracted from LP-enose's `main/lp_core/main.c`, and the
  C output is compared with Python on every validation and test sample.
- **Log ingestion.** Parses LOGGING-mode `printf` output and reproduces the LP core's baseline-relative gas
  features, including the rolling EMA baseline and C truncating division.
- **Eleven model families.** Logistic Regression, Random Forest, Extra Trees, Gradient Boosting, XGBoost and
  LightGBM (both optional), HistGradientBoosting, MLP, plus the three LP-enose backends.
- **Reproducible training.** Seeded stratified K-fold, grid or randomized search, a fixed train/validation/test
  split, and a persisted preprocessor.
- **Reports.** Data quality, leaderboard, confusion matrix, feature importance, learning curve, class and
  prediction distributions, calibration (ECE and Brier) and per-class metrics.
- **Inference API.** `load_model`, `predict`, `predict_proba`, `predict_batch` and `get_model_info`, with two
  engines: the host model, or the firmware emulator ("what will the device say?").
- **Integrity checks.** Every bundle carries a SHA-256 manifest, which is verified before anything is unpickled.

## 3. Repository layout

```
.
├── configs/
│   ├── lp_enose.toml           # default: binary fresh/toilet, LP-enose export
│   └── generic.toml            # any integer sensors, multiclass, host-only export
├── data/
│   ├── raw/                    # captured logs, raw datasets (git-ignored)
│   ├── processed/              # parsed datasets, preprocessing artifacts (git-ignored)
│   └── README.md
├── notebooks/
│   ├── binary/                 # fresh/toilet example, deployable to LP-enose
│   │   ├── 01_data_processing.ipynb        # CSV -> quality report, exploration, cleaning, split, preprocessor
│   │   └── 02_train_evaluate_export.ipynb  # training, reports, LP-enose header export, inference
│   └── multiclass/             # 4-class odor example, host-only
│       ├── 01_data_processing.ipynb        # missing values, duplicates, imputation, label encoding
│       └── 02_train_evaluate_export.ipynb  # training, per-class reports, joblib/ONNX export, inference
├── src/                        # importable as the `odorclf` package
│   ├── config.py               # TOML -> typed, validated Config
│   ├── dataset.py              # CSV/Parquet loading, schema inference, stratified split
│   ├── preprocessing.py        # quality analysis + persisted Preprocessor + OrderedLabelEncoder
│   ├── lp_enose.py             # firmware contract: spec, log parser, emulator, header generator, gcc parity
│   ├── firmware_models.py      # scikit-learn estimators for the three LP-enose backends
│   ├── model_registry.py       # model catalogue, search spaces, pipelines
│   ├── train.py                # training runs (CLI: odorclf train)
│   ├── evaluate.py             # metrics, plots, leaderboard (CLI: odorclf evaluate)
│   ├── export.py               # deployment bundles (CLI: odorclf export)
│   ├── inference.py            # inference API (CLI: odorclf predict)
│   ├── synthetic.py            # synthetic logs/datasets for demos and tests
│   ├── utils.py                # logging, seeding, JSON, hashing
│   └── cli.py                  # `odorclf` command dispatcher
├── models/                     # training runs: models/<run_id>/... (git-ignored)
├── exports/                    # deployment bundles: exports/<run_id>/... (git-ignored)
├── reports/                    # reports of the latest evaluation (git-ignored)
├── scripts/build_notebooks.py  # regenerates and executes the notebooks
├── tests/                      # pytest suite (≥80% coverage gate)
├── third_party/lp_enose/       # firmware sources used for compiler parity checks
├── pyproject.toml
└── requirements.txt
```

## 4. Installation

Requires Python 3.11 or newer. A C compiler (`cc`/`gcc`) is optional but recommended, because export uses it to
verify firmware parity.

```bash
git clone <this repository> integer-based-odor-classification
cd integer-based-odor-classification
python -m venv .venv && source .venv/bin/activate

pip install -e ".[dev]"            # everything: boosting, onnxruntime, notebooks, tests
# or minimal:  pip install -e .
# or pinned-from-file:  pip install -r requirements.txt && pip install -e .
```

Check the installation:

```bash
odorclf --version
pytest                              # 158 tests, coverage gate 80%
```

## 5. Dataset format

### LP-enose datasets (default)

Use `odorclf parse-logs` to produce these from LOGGING-mode captures. One row is one measurement cycle:

| column | type | meaning |
|---|---|---|
| `session` | str | capture/boot session (the firmware baseline restarts at each boot) |
| `seq` | int | firmware sample counter (not a feature) |
| `gas_ratio_0` | int | gas resistance at 200 °C as percent of the fresh-air baseline ×100 (100 = baseline) |
| `gas_ratio_1` | int | same at 300 °C |
| `gas_ratio_2` | int | same at 400 °C |
| `temperature_c_x100` | int | °C ×100 |
| `humidity_rh_x100` | int | %RH ×100 |
| `pressure_pa` | int | Pa |
| `label` | str | `fresh` or `toilet` |

The feature order is fixed: it is the firmware's `features[]` vector.

### Generic datasets

Any CSV or Parquet file with integer sensor columns and one label column:

```csv
sensor_1,sensor_2,sensor_3,sensor_4,odor
125,155,91,205,Coffee
128,162,90,198,Coffee
300,450,220,610,Alcohol
```

- Set `target_column` in the config. If `feature_columns` is omitted, every numeric column except the target is
  used, in file order.
- Values must be whole numbers. Floats such as `125.0` are accepted, but `125.5` is rejected.
- Missing values are imputed with `median` / `mean` / `most_frequent` / `zero`, or the rows are dropped
  (`missing_value_strategy = "drop"`).
- Binary and multiclass labels are both supported. The LP-enose backends are skipped automatically for
  multiclass data.

### Demo data

The repository ships no real recordings. Generate synthetic ones that follow the firmware's exact log format with:

```bash
odorclf demo-data
# data/raw/lp_enose_logs/session_00..05.log
# data/processed/lp_enose_dataset.csv
# data/raw/generic_odor_dataset.{csv,parquet}
```

## 6. Training workflow

```bash
# 1. Capture labelled data with LP-enose in BME690_MODE_LOGGING
idf.py monitor | tee data/raw/lp_enose_logs/bathroom_2026-10-21.log

# 2. Convert captures into the firmware feature dataset
odorclf parse-logs data/raw/lp_enose_logs/*.log -o data/processed/lp_enose_dataset.csv

# 3. Train, compare and report
odorclf train --config configs/lp_enose.toml --data data/processed/lp_enose_dataset.csv

# optional: a subset of models / an explicit run id
odorclf train --config configs/lp_enose.toml --data data/processed/lp_enose_dataset.csv \
              --models lp_rf lp_centroid hist_gradient_boosting --run-id bathroom-v1
```

Training performs these steps:

1. Writes a data quality report to `reports/data_quality.{md,json}`.
2. Drops unlabelled rows and exact duplicates, so identical rows cannot straddle the train/test split.
3. Makes a stratified, seeded train/validation/test split.
4. Fits the `Preprocessor` on the training split only. It fixes the feature order, enforces integers, learns the
   imputation values and fixes the label order (`fresh → 0`, `toilet → 1`).
5. For each model, runs a stratified K-fold search (an exhaustive grid when it fits in `search_iterations`,
   otherwise a seeded randomized search). `StandardScaler` is fitted inside each fold, and only for LR and MLP.
6. Writes `models/<run_id>/` with the fitted pipelines, `training_metadata.json`,
   `cross_validation_results.json`, `hyperparameter_results.csv`, the split data and `run.json`.
7. Runs the evaluation (section 7).

All settings live in the config file:

| key | default (`lp_enose.toml`) | purpose |
|---|---|---|
| `target_column` | `"label"` | label column |
| `feature_columns` | firmware order | features, in model order |
| `random_seed` | 42 | all randomness |
| `test_size` / `validation_size` | 0.2 / 0.2 | fractions of the whole dataset |
| `cross_validation_folds` | 5 | reduced automatically for tiny classes |
| `scaling_enabled` | true | StandardScaler for scale-sensitive models |
| `missing_value_strategy` | `"median"` | `median`, `mean`, `most_frequent`, `zero`, `drop` |
| `model_selection_metric` | `"f1_macro"` | also `accuracy`, `balanced_accuracy`, `roc_auc`, … |
| `search_iterations` | 12 | randomized-search budget per model |
| `export_format` | `["lp_enose", "joblib", "pickle", "onnx"]` | first entry = default deliverable |
| `output_directories.*` | `data/…`, `models`, `exports`, `reports` | artifact locations |
| `lp_enose.*` | firmware limits | class names, KNN/RF limits, range fitting, parity check |

## 7. Evaluation workflow

`odorclf train` evaluates automatically. To re-run evaluation on an existing run:

```bash
odorclf evaluate --config configs/lp_enose.toml --run models/<run_id>   # or omit --run for the latest
```

Ranking (in `reports/model_leaderboard.csv` and `reports/model_comparison.md`) uses the validation split, so the
test split never influences model selection. Keys are applied in this order:

1. the selection metric (macro F1), rounded to `ranking_precision` decimals
2. accuracy
3. model size (smaller first)
4. inference speed (faster first)

The top row is the selected model. The best firmware model becomes the recommended LP-enose backend.

| file in `reports/` | content |
|---|---|
| `model_leaderboard.csv`, `model_comparison.md` | every model: CV, validation and test metrics, size, latency, firmware table bytes |
| `confusion_matrix.png`, `classification_report.txt` | selected model, test split |
| `feature_importance.png/.csv` | impurity, abs coefficient, or permutation importance |
| `learning_curve.png` | train vs CV score by training size |
| `class_distribution.png` | class counts per split |
| `prediction_distribution.png` | predicted vs actual counts, confidence of correct and wrong predictions |
| `calibration.png`, `best_model_metrics.json` | reliability diagram, ECE, Brier score, ROC-AUC, per-class metrics |
| `models/<model>/metrics.json`, `confusion_matrix.png` | the same metrics for every model |
| `data_quality.md/.json`, `feature_ranges.csv` | dataset analysis |

The table below comes from the synthetic demo data (3,600 cycles), so it only shows the shape of the output. It
says nothing about real-world performance:

| model | test F1 | test acc. | size | LP-enose |
|---|---:|---:|---:|---|
| HistGradientBoosting | 0.970 | 0.972 | 297 KB | – |
| LP-enose Random Forest | 0.959 | 0.963 | ~2 KB of tables | `BME690_CLASSIFIER_RF` |
| LP-enose Centroid | 0.925 | 0.933 | 96 B of tables | `BME690_CLASSIFIER_CENTROID` |
| LP-enose KNN | 0.889 | 0.901 | 496 B of tables | `BME690_CLASSIFIER_KNN` |

## 8. Export workflow

```bash
odorclf export --config configs/lp_enose.toml                       # latest run, best model, all formats
odorclf export --run models/<run_id> --model lp_rf --formats lp_enose joblib
odorclf export --lp-enose-dir ~/src/LP-enose                        # also copies model_params.h into a checkout
```

Bundle layout (`exports/<run_id>/`):

```
lp_enose/                         # mirrors the LP-enose repository
  main/lp_core/model_params.h     # ← the deployable artifact (all three backends)
  model_params.json               # same integer tables as JSON (firmware emulator input)
model/
  model.joblib  model.pkl  model.onnx*   # selected host model (*when convertible)
  preprocessor.joblib  label_encoder.joblib  scaler.joblib*
metadata.json        # model, metrics, classes, preprocessing, dataset hash, LP-enose info, parity results
config.json          # full training configuration
class_mapping.json   # {"fresh": 0, "toilet": 1}
feature_spec.json    # names, order, dtype, units, imputation values, training ranges
version.json         # bundle schema, package and library versions
manifest.json        # SHA-256 + size of every file
DEPLOY.md            # copy/build instructions for this bundle
```

Export verification:

1. The tables written to the header are run through the emulator and must reproduce every trained firmware
   model's predictions on the validation and test splits.
2. When `lp_enose.verify_with_compiler = true` and a C compiler is available, `model_params.h` is compiled with
   `bme690_normalize()` and `classify()` cut verbatim from LP-enose's `main/lp_core/main.c`, for each backend.
   The C labels must equal the Python labels. Results are recorded in `metadata.json → lp_enose.parity`.
3. ONNX models are checked against scikit-learn with onnxruntime when it is installed.

If the run is not LP-enose compatible (wrong features, or not binary fresh/toilet), export fails when
`lp_enose.strict = true`. With `strict = false` it skips the header and records why.

## 9. LP-enose compatibility

This section summarises the analysis of LP-enose at commit
[`4a7ad71`](https://github.com/kubascikmichal/LP-enose/tree/4a7ad716b5b87797b2d7fd27697292d1bf391696)
(ESP-IDF v6.0.1). Every design decision in this repository follows from it.

### 9.1 How models are stored

There are no model files on the device. The classifier's parameters are C `static const` arrays in
`main/lp_core/model_params.h`. That header is included by `main/lp_core/main.c` (the LP-core program) only when
`BME690_MODE_PRODUCTION` is defined, and it is linked into the LP-core binary by
`ulp_embed_binary(lp_core_main …)` in `main/CMakeLists.txt`.

### 9.2 Expected directory layout

```
LP-enose/
├── CMakeLists.txt
├── sdkconfig
└── main/
    ├── CMakeLists.txt                 # registers main.c, embeds lp_core/main.c as the ULP app
    ├── main.c                         # HP core: LOGGING print loop / PRODUCTION wake handler
    └── lp_core/
        ├── main.c                     # LP core: BME690 driver, features, classify(), debounce
        ├── bme690_shared_config.h     # build mode, classifier backend, heater steps, debounce
        └── model_params.h             # ← generated by this project
```

### 9.3 Expected metadata

The firmware reads no metadata at runtime. Its "metadata" is compile-time:

| symbol | where | value |
|---|---|---|
| `BME690_NUM_HEATER_STEPS` | `bme690_shared_config.h` | 3 (heater 200/300/400 °C) |
| `BME690_NUM_FEATURES` | `bme690_shared_config.h` | 6 = 3 gas ratios + T + H + P |
| `BME690_CLASSIFIER_*` | `bme690_shared_config.h` | exactly one of `CENTROID` / `KNN` / `RF` |
| `BME690_MODE_*` | `bme690_shared_config.h` | `LOGGING` (data capture) or `PRODUCTION` |
| `BME690_KNN_MAX_EXAMPLES`, `BME690_KNN_K`, `BME690_KNN_NUM_EXAMPLES` | `model_params.h` | 16, 3, n |
| `BME690_RF_MAX_TREES`, `BME690_RF_MAX_NODES`, `BME690_RF_NUM_TREES` | `model_params.h` | 5, 32, n |

The generated header adds a compile-time `#error` guard if `BME690_NUM_FEATURES` or `BME690_NUM_HEATER_STEPS`
ever change. It also records provenance in a comment banner: run id, dataset SHA-256, per-backend scores and the
recommended backend. The machine-readable metadata (classes, features, versions, parity) lives in the bundle's
JSON files.

### 9.4 Serialisation format

Integer C initialisers, with exactly these types and names:

```c
typedef struct { int32_t min; int32_t max; } bme690_feature_range_t;
static const bme690_feature_range_t bme690_feature_range[BME690_NUM_FEATURES];   // all backends

// CENTROID: normalised 0..1000 space
static const int32_t bme690_centroid_fresh[BME690_NUM_FEATURES];
static const int32_t bme690_centroid_toilet[BME690_NUM_FEATURES];

// KNN: normalised examples, label 0/1
typedef struct { int32_t features[BME690_NUM_FEATURES]; uint8_t label; } bme690_knn_example_t;
static const bme690_knn_example_t bme690_knn_examples[BME690_KNN_MAX_EXAMPLES];

// RF: raw-unit thresholds; leaf = feature_idx -1, label stored in `left`
typedef struct { int8_t feature_idx; int32_t threshold; int8_t left; int8_t right; } bme690_rf_node_t;
static const uint8_t bme690_rf_tree_root[BME690_RF_NUM_TREES];
static const bme690_rf_node_t bme690_rf_nodes[BME690_RF_NUM_TREES][BME690_RF_MAX_NODES];
```

### 9.5 Model loading process

The model is "loaded" by the build: `idf.py build` compiles `lp_core/main.c` together with `model_params.h` into
the ULP binary. On cold boot, the HP core runs `ulp_lp_core_load_binary()` and `ulp_lp_core_run()`. Changing the
model means regenerating the header and reflashing.

### 9.6 Runtime inference process

Every ~5.75 s (a 5 s delay plus 3 × 250 ms heater steps), the LP core runs this loop:

1. Measures T, H and P, plus gas resistance for each heater step. A gas reading is set to 0 Ω if `gas_valid` or
   `heat_stab` is false.
2. Builds the feature vector:
   - `features[i] = gas[i] * 100 / baseline[i]`, using truncating int64 division (100 if the baseline is 0)
   - then `temperature` (°C×100), `humidity` (%RH×100) and `pressure` (Pa)
3. Calls `classify(features)`:
   - **CENTROID / KNN**: `bme690_normalize()` clamps to `[min,max]` and rescales to `(raw-min)*1000/(max-min)`.
     CENTROID then uses squared Euclidean distance to the two centroids, with ties going to fresh. KNN keeps the
     K best examples with an insertion sort (earlier examples win ties) and takes a strict majority vote.
   - **RF**: walks each tree with `x[f] <= threshold ? left : right` on raw features. A strict majority of trees
     gives "toilet"; ties go to fresh.
4. On a "fresh" result it updates `baseline += (gas - baseline) / 8` (C truncation), resets the debounce counter
   and re-arms. On "toilet" it increments the debounce counter. After `BME690_DEBOUNCE_CYCLES` (3) consecutive
   toilet cycles it wakes the HP core once.

### 9.7 Compatibility constraints and how they are met

| constraint | implementation |
|---|---|
| Exactly 6 `int32` features, fixed order and units | `lp_enose.FEATURE_NAMES`. Export refuses any other layout |
| Training features must equal on-device features | `compute_firmware_features()` replays the baseline EMA with C division semantics |
| Binary, `0 = fresh`, `1 = toilet` | `OrderedLabelEncoder` pins the order. Export checks the class names |
| Integer-only arithmetic, no float on the LP core | Firmware estimators use only integer tables. RF thresholds are `floor(t)`, which is exact for integer inputs |
| KNN ≤ 16 examples, K = 3 | Class-balanced k-means, medoid or random prototypes, capped by `knn_max_examples` |
| RF ≤ 5 trees × ≤ 32 nodes, `int8` indices | `n_estimators ≤ rf_max_trees`, `max_leaf_nodes ≤ (rf_max_nodes+1)/2` |
| One `bme690_feature_range` for CENTROID and KNN | Both are fitted on the same training split with the same range settings. Export asserts equality |
| Firmware tie-breaking | Emulated exactly: ties go to fresh, and the earliest KNN example wins |
| All three backends must compile whichever is selected | Every branch is emitted. An untrained backend gets the upstream-style placeholder (always fresh) |
| No changes to LP-enose code | Only `model_params.h` is replaced. The backend is chosen through LP-enose's existing `BME690_CLASSIFIER_*` switch |

Known limitation: on the device the baseline only updates on cycles the *model* predicts as fresh, whereas
training data uses the recorded label. A model that is accurate on fresh air sees the same baseline, but a model
that often misses fresh air will drift. Use `--baseline-update` in `parse-logs` to study the sensitivity.

### 9.8 Updating for a newer LP-enose

The compiler check reads `third_party/lp_enose/` (a snapshot of the commit above) or the checkout named in
`$LP_ENOSE_DIR`:

```bash
LP_ENOSE_DIR=~/src/LP-enose odorclf export --run latest
LP_ENOSE_DIR=~/src/LP-enose pytest tests/test_lp_enose.py
```

If upstream changes `classify()`, the parity check fails loudly instead of shipping a mismatched model.

## 10. Inference examples

```python
from odorclf.inference import load_model, predict, predict_proba, predict_batch, get_model_info

load_model()                                   # exports/latest.json, or load_model("exports/<run_id>")
predict([101, 99, 100, 2312, 5140, 101250])
# {'class': 'fresh', 'confidence': 0.9999, 'probabilities': {'fresh': 0.9999, 'toilet': 0.0001}}

predict({"gas_ratio_0": 64, "gas_ratio_1": 47, "gas_ratio_2": 58,
         "temperature_c_x100": 2390, "humidity_rh_x100": 5710, "pressure_pa": 101240})
predict_proba([64, 47, 58, 2390, 5710, 101240])          # {'fresh': ..., 'toilet': ...}
predict_batch([[101, 99, 100, 2312, 5140, 101250], [64, 47, 58, 2390, 5710, 101240]])
get_model_info()["feature_names"]
```

Predict exactly what the device will output with the firmware engine:

```python
from odorclf.inference import OdorClassifier

device = OdorClassifier("exports/<run_id>", engine="firmware", firmware_backend="rf")
device.predict([64, 47, 58, 2390, 5710, 101240])["class"]   # identical to the LP core's classify()
```

Inputs are validated. The input width must match, values must be integers (`bool` and fractional values are
rejected), and `None` marks a missing value. The python engine imputes missing values, while the firmware engine
rejects them. Values outside the training range are logged as warnings.

From the command line:

```bash
odorclf predict 101 99 100 2312 5140 101250
odorclf predict --engine firmware --backend rf --input data/processed/lp_enose_dataset.csv
odorclf predict --info
```

ONNX (host models only):

```python
import numpy as np, onnxruntime as ort
sess = ort.InferenceSession("exports/<run_id>/model/model.onnx")
labels, proba = sess.run(None, {"sensor_values": np.array([[101, 99, 100, 2312, 5140, 101250]], np.float32)})
```

> Pickle and joblib files execute code when loaded. `OdorClassifier` verifies `manifest.json` hashes first, but
> only load bundles from sources you trust.

## 11. Deployment guide

### LP-enose (ESP32-C6)

```bash
# 1. Export and install the header into the firmware checkout
odorclf export --config configs/lp_enose.toml --lp-enose-dir ~/src/LP-enose

# 2. Select production mode and the recommended backend (see DEPLOY.md / header banner)
#    ~/src/LP-enose/main/lp_core/bme690_shared_config.h:
#      // #define BME690_MODE_LOGGING
#      #define BME690_MODE_PRODUCTION
#      #define BME690_CLASSIFIER_RF          // exactly one backend

# 3. Build and flash with ESP-IDF v6.0.1
cd ~/src/LP-enose && idf.py set-target esp32c6 && idf.py build flash monitor
```

Check the monitor output. On a detection, the HP core prints `Toilet smell detected` together with the feature
vector the LP core classified. Feed those vectors to the firmware engine to reproduce the decision offline.

Before you deploy:

- [ ] Training logs were captured with the same `bme690_shared_config.h` heater schedule and timing.
- [ ] `metadata.json → lp_enose.parity` reports `verified` for the backend you enable.
- [ ] The test-set metrics of that backend (`reports/model_comparison.md`) meet your requirements.
- [ ] The header banner's `dataset_sha256` matches the dataset you intended to train on.

### Host / server

Copy the whole bundle directory. It is self-contained. Install `odorclf` (or just its dependencies plus `src/`)
and call `load_model("<bundle>")`. For runtimes without Python, use `model/model.onnx` together with
`feature_spec.json` (input order, dtype and imputation values) and `class_mapping.json`.

### Notebooks

```bash
jupyter lab notebooks/                       # binary/ or multiclass/: 01 processes the CSV, 02 trains/evaluates/exports
python scripts/build_notebooks.py            # or regenerate and execute all four headless
```

The notebooks write their runs, reports and bundles to per-example folders: `models/{binary,multiclass}/`,
`reports/{binary,multiclass}/` and `exports/{binary,multiclass}/`.

## 12. Troubleshooting

| symptom | cause and fix |
|---|---|
| `Not deployable to LP-enose: feature order must be exactly …` | The dataset is not in the firmware layout. Produce it with `odorclf parse-logs`, or set `export_format` without `lp_enose` (or `lp_enose.strict = false`) for generic data. |
| `LP-enose classify() is binary …` | Multiclass data cannot run on LP-enose. Use `configs/generic.toml`. |
| `class order must be ['fresh', 'toilet'] …` | Labels are spelled differently. Set `lp_enose.negative_class` / `positive_class` to match your label switch names. |
| `Features must be integer-valued` | The dataset has fractional values. The firmware works in integers, so scale them (e.g. ×100) before training. |
| `Classes [...] have fewer than 3 rows` | A class is too rare to split. Collect more data or merge classes. |
| Firmware parity `skipped: no C compiler found` | Install `gcc` (or set `$CC`). The emulator check still ran. |
| Firmware parity `mismatch` / `Could not locate bme690_normalize()` | LP-enose's `classify()` changed. Point `$LP_ENOSE_DIR` at the new checkout and review `src/lp_enose.py` against the new firmware. |
| `ONNX conversion failed for HistGradientBoostingClassifier` | A known skl2onnx/onnx version incompatibility. Joblib/pickle are still exported. Export another model with `--model random_forest`, or pin compatible `skl2onnx`/`onnx` versions. |
| `Skipping xgboost: optional dependency …` | Run `pip install -e ".[boosting]"`. |
| `BundleIntegrityError` | Bundle files were modified after export. Re-export, or pass `verify_integrity=False` only if you trust the change. |
| Device fires too often or never | Check the session baseline: the LP core assumes the first reading after boot is fresh air. Boot it in clean air, or collect training data that includes post-boot transients. |
| Learning curve missing | It is skipped when a class is too small for the CV folds (see the log), or disabled with `learning_curve = false`. |

## Closed-loop evaluation

Training features gate the clean-air baseline by the recorded label; on the
device the LP core gates it by its own prediction and wakes the HP core through
activation/release hysteresis. `odorclf.closed_loop` replays raw captures
through an exact port of the firmware's `lp_cycle()` and reports event-level
sensitivity, precision, false alarms per hour of clean air, duplicate wake-ups
and latency:

```bash
python scripts/closed_loop_eval.py --logs data/raw/lp_enose_logs   # real captures, split by session
python scripts/closed_loop_eval.py --repeats 5                     # synthetic sessions with confounders
```

## License

MIT (see `LICENSE`).
