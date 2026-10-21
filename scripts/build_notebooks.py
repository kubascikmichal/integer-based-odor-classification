"""Generate and execute the binary and multiclass example notebooks in ``notebooks/``.

Usage::

    python scripts/build_notebooks.py            # write + execute all notebooks
    python scripts/build_notebooks.py --no-exec  # write only

Notebooks are generated from this script so they stay consistent with the
package API; execution embeds the outputs that readers see on GitHub.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"

SETUP = """\
import os
from pathlib import Path

# Run from the repository root so relative paths in configs resolve the same way as the CLI.
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").is_file())
os.chdir(ROOT)

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import Image, Markdown, display

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 140, "display.max_columns", 30)
print("project root:", ROOT)"""


def ensure_data(dataset: str) -> str:
    """Code cell that generates the demo data if needed and defines ``DATASET``."""
    return f"""\
from odorclf.synthetic import build_demo_data

DATASET = ROOT / "{dataset}"
if not DATASET.exists():
    for name, path in build_demo_data(ROOT).items():
        print(f"generated {{name}}: {{path}}")
print("dataset:", DATASET.relative_to(ROOT))"""


def md(text: str) -> nbformat.NotebookNode:
    return new_markdown_cell(text.strip("\n"))


def code(text: str) -> nbformat.NotebookNode:
    return new_code_cell(text.strip("\n"))


# ---------------------------------------------------------------------------
# 01 - data processing
# ---------------------------------------------------------------------------


def nb_data_processing() -> list[nbformat.NotebookNode]:
    return [
        md("""
# Binary example - 01 Data processing

Loads the CSV dataset, checks its quality, explores it and prepares it for training.

```mermaid
flowchart LR
    CSV[(dataset.csv)] --> Q[quality report] --> E[exploration]
    E --> C[clean: missing labels, duplicates] --> S[stratified split<br/>train / validation / test]
    S -->|train only| P[fit Preprocessor] --> J[(preprocessor.joblib<br/>+ metadata)]
```

The CSV holds one row per LP-enose measurement cycle (produced from firmware logs by `odorclf parse-logs`):

| feature | meaning | unit |
|---|---|---|
| `gas_ratio_0..2` | gas resistance at 200/300/400 C relative to the rolling fresh-air baseline | percent x100 (100 = baseline) |
| `temperature_c_x100` | temperature | C x100 |
| `humidity_rh_x100` | relative humidity | %RH x100 |
| `pressure_pa` | pressure | Pa |

> **Synthetic data.** No real recordings ship with the repository; `odorclf demo-data` generates a stand-in.
> Point `DATASET` at your own CSV and re-run - every number below is recomputed.
"""),
        code(SETUP),
        code(ensure_data("data/processed/lp_enose_dataset.csv")),
        md("## Load and inspect"),
        code("""\
from odorclf.config import load_config
from odorclf.dataset import load_dataset

config = load_config(ROOT / "configs/lp_enose.toml", {"output_directories": {"reports": "reports/binary"}})
FEATURES, TARGET = config.feature_columns, config.target_column
df = load_dataset(DATASET)
print(f"{len(df)} rows, {df['session'].nunique()} sessions, features: {FEATURES}")
df.head()"""),
        md(
            "## Data quality report\n"
            "Missing values, duplicates, outliers and feature ranges. "
            "Training writes the same report to `reports/binary/data_quality.md`."
        ),
        code("""\
from odorclf.preprocessing import data_quality_report, quality_report_markdown

quality = data_quality_report(df, FEATURES, TARGET)
display(Markdown(quality_report_markdown(quality)))"""),
        md(
            "## Class distribution and a session over time\n"
            "Toilet events lower the gas resistance, so the baseline-relative ratios drop below 100."
        ),
        code("""\
counts = df[TARGET].value_counts()
session = df[df["session"] == df["session"].iloc[0]]
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1, 3]})
counts.plot.bar(ax=axes[0], color=["#4C72B0", "#DD8452"], rot=0, title="Cycles per class")
for i in range(3):
    axes[1].plot(session["seq"], session[f"gas_ratio_{i}"], lw=1, label=f"gas_ratio_{i}")
axes[1].fill_between(session["seq"], 0, 130, where=session[TARGET] == "toilet", color="#DD8452", alpha=0.2,
                     label="toilet")
axes[1].set(title=f"Session {session['session'].iloc[0]}", xlabel="cycle", ylabel="percent of baseline")
axes[1].legend(loc="lower left", ncol=4)
plt.tight_layout()"""),
        md("## Feature distributions and correlation"),
        code("""\
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, feature in zip(axes.ravel(), FEATURES):
    sns.histplot(data=df, x=feature, hue=TARGET, bins=40, element="step", stat="density", common_norm=False, ax=ax)
plt.tight_layout()"""),
        code("""\
corr = df[FEATURES].assign(is_toilet=(df[TARGET] == "toilet").astype(int)).corr()
fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, square=True, ax=ax)
plt.tight_layout()"""),
        md(
            "## Clean, split and fit the preprocessor\n"
            "Duplicates are removed *before* splitting so identical rows cannot leak between train and test. "
            "The preprocessor is fitted on the training split only and fixes `fresh -> 0`, `toilet -> 1` "
            "(the firmware's label convention)."
        ),
        code("""\
from odorclf.dataset import split_dataset
from odorclf.preprocessing import Preprocessor

pre = Preprocessor(FEATURES, TARGET, config.missing_value_strategy, config.drop_duplicates,
                   class_order=[config.lp_enose.negative_class, config.lp_enose.positive_class])
clean, cleaning = pre.clean_training_frame(df)
splits = split_dataset(clean, TARGET, config.test_size, config.validation_size, config.random_seed)
pre.fit(splits.train)
print(cleaning)
print("class mapping:", pre.label_encoder.mapping(), "| imputation values:", pre.fill_values_)
pd.DataFrame({name: frame[TARGET].value_counts() for name, frame in
              [("train", splits.train), ("validation", splits.validation), ("test", splits.test)]}).T"""),
        md(
            "## Input validation\n"
            "Inference rejects wrong widths and non-integers; missing values receive the training median."
        ),
        code("""\
from odorclf.preprocessing import FeatureValidationError

print(pre.transform_features([[100, 98, 101, 2300, None, 101000]]))
for bad in ([1, 2, 3], [100.5, 98, 101, 2300, 5000, 101000]):
    try:
        pre.transform_features([bad])
    except FeatureValidationError as exc:
        print("rejected:", exc)"""),
        md("## Save processed data"),
        code("""\
from odorclf.utils import save_json

out = ROOT / "data/processed/binary"
pre.save(out / "preprocessor.joblib")
save_json(pre.to_metadata(), out / "preprocessing_metadata.json")
for name, frame in (("train", splits.train), ("validation", splits.validation), ("test", splits.test)):
    frame.to_csv(out / f"{name}.csv", index=False)
sorted(p.name for p in out.iterdir())"""),
        md("## Summary"),
        code("""\
target_corr = corr["is_toilet"].drop("is_toilet").abs().sort_values(ascending=False)
balance = ", ".join(f"{k} {v:.1%}" for k, v in (counts / counts.sum()).items())
top = ", ".join(f"`{f}` ({v:.2f})" for f, v in target_corr.head(3).items())
display(Markdown(
    f"- **{len(df)}** rows -> **{len(clean)}** after cleaning; split {splits.sizes}.\\n"
    f"- Class balance: {balance}.\\n"
    f"- Most informative features: {top}.\\n"
    f"- Preprocessor and splits saved to `{out.relative_to(ROOT)}`. Notebook 02 repeats these steps inside "
    "`train_models()`, so it can also be run on its own."
))"""),
    ]


# ---------------------------------------------------------------------------
# 02 - train, evaluate, export
# ---------------------------------------------------------------------------


def nb_train_evaluate_export() -> list[nbformat.NotebookNode]:
    return [
        md("""
# Binary example - 02 Train, evaluate and export

```mermaid
flowchart LR
    D[(dataset.csv)] --> T[train_models<br/>stratified CV + search]
    T --> E[evaluate_run<br/>leaderboard + reports]
    E --> X[export_run]
    X --> H[model_params.h<br/>for LP-enose]
    X --> PY[joblib / pickle / ONNX]
```

This is the **binary** example (fresh air vs toilet). Besides the host models (logistic regression, tree ensembles, boosting, MLP), three **LP-enose firmware models**
are trained: centroid, KNN (<= 16 examples, K = 3) and a tiny random forest (<= 5 trees x 32 nodes). Their
`predict()` *is* the firmware's integer algorithm, so their scores are what the device will achieve.
"""),
        code(SETUP),
        code(ensure_data("data/processed/lp_enose_dataset.csv")),
        md(
            "## Train and evaluate\n"
            "About 20 s on a laptop. Models go to `models/binary/`, reports to `reports/binary/`. "
            "Ranking uses the validation split: F1, then accuracy, then model size, then speed."
        ),
        code("""\
from odorclf.config import load_config
from odorclf.train import train_models
from odorclf.utils import configure_logging

configure_logging("WARNING")
config = load_config(ROOT / "configs/lp_enose.toml", {"output_directories": {"reports": "reports/binary"}})
REPORTS = config.output_directories.resolve("reports")
result = train_models(config, DATASET, run_id="binary")
board = result.leaderboard
board[["rank", "model", "cv_score_mean", "val_f1_macro", "test_f1_macro", "test_accuracy", "test_roc_auc",
       "model_size_bytes", "firmware_backend"]].round(4)"""),
        code("""\
cv = pd.DataFrame({name: m.cv_fold_scores for name, m in result.models.items()})
order = cv.mean().sort_values().index
fig, ax = plt.subplots(figsize=(10, 4.5))
sns.boxplot(data=cv[order], orient="h", ax=ax, color="#9ab")
ax.set(xlabel=f"{config.model_selection_metric} per CV fold", title=f"{len(cv)}-fold stratified cross-validation")
plt.tight_layout()"""),
        md("## Best model on the test set"),
        code("""\
print((REPORTS / "classification_report.txt").read_text())
for name in ("confusion_matrix", "feature_importance", "learning_curve", "calibration"):
    display(Image(REPORTS / f"{name}.png", width=480))"""),
        md("## LP-enose firmware models on the test set"),
        code("""\
import json

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, name in zip(axes, ["lp_centroid", "lp_knn", "lp_rf"]):
    m = json.loads((REPORTS / "models" / name / "metrics.json").read_text())["test"]
    sns.heatmap(np.array(m["confusion_matrix"]), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=result.preprocessor.classes, yticklabels=result.preprocessor.classes)
    ax.set(title=f"{name}: F1 {m['f1_macro']:.3f}", xlabel="predicted", ylabel="actual")
plt.tight_layout()"""),
        md("""
## Export

`export_run()` writes `exports/binary/` with the LP-enose header (all three backends) and host artifacts, then
verifies the header twice: the exported tables must reproduce the trained models, and the header compiled with
LP-enose's own `classify()` (via the host C compiler) must agree with Python on every validation/test sample.
"""),
        code("""\
from odorclf.export import export_run, verify_bundle

bundle = export_run(result.run_dir, config)
for p in sorted(bundle.bundle_dir.rglob("*")):
    if p.is_file():
        print(f"  {p.relative_to(bundle.bundle_dir).as_posix():42s} {p.stat().st_size:>9,d} B")
print("skipped:", bundle.skipped or "-", "| integrity problems:", verify_bundle(bundle.bundle_dir) or "none")
pd.DataFrame([p.to_dict() for p in bundle.parity])"""),
        code("""\
header = (bundle.bundle_dir / "lp_enose/main/lp_core/model_params.h").read_text().splitlines()
print("\\n".join(header[:50]))
print(f"... ({len(header)} lines)")"""),
        md(
            "## Inference\n"
            "The `python` engine runs the selected host model; the `firmware` engine runs the exported tables "
            "exactly like the LP core."
        ),
        code("""\
from odorclf.inference import OdorClassifier, load_model, predict

load_model(bundle.bundle_dir)
print(json.dumps(predict([101, 99, 100, 2312, 5140, 101250]), indent=1))
print(json.dumps(predict([64, 47, 58, 2390, 5710, 101240]), indent=1))

test = pd.read_parquet(result.run_dir / "splits/test.parquet")
truth = test[config.target_column].to_numpy()
engines = {"host: " + bundle.model_name: OdorClassifier(bundle.bundle_dir)}
for backend in ("centroid", "knn", "rf"):
    engines[f"device: {backend}"] = OdorClassifier(bundle.bundle_dir, "firmware", backend)
pd.Series({name: np.mean(np.array([r["class"] for r in clf.predict_batch(test)]) == truth)
           for name, clf in engines.items()}, name="test accuracy").round(4).to_frame()"""),
        md(
            "## Deploy to LP-enose\n```bash\n"
            "odorclf export --run models/binary --lp-enose-dir ~/src/LP-enose   # copies model_params.h\n"
            "# bme690_shared_config.h: enable BME690_MODE_PRODUCTION and the recommended BME690_CLASSIFIER_*\n"
            "cd ~/src/LP-enose && idf.py build flash monitor\n```"
        ),
        md("## Summary"),
        code("""\
best = board.iloc[0]
fw = board[board["firmware_backend"].notna()].iloc[0]
header_path = (bundle.bundle_dir / "lp_enose/main/lp_core/model_params.h").relative_to(ROOT)
parity = ", ".join(f"{p.backend} {p.status}" for p in bundle.parity)
display(Markdown(
    f"- Selected host model: **{best['display_name']}** - test F1 {best['test_f1_macro']:.4f}.\\n"
    f"- Recommended LP-enose backend: **`{fw['firmware_backend']}`** - test F1 {fw['test_f1_macro']:.4f} "
    f"in ~{int(fw['firmware_flash_bytes'])} bytes of tables.\\n"
    f"- Firmware parity: {parity}.\\n"
    f"- Deployable header: `{header_path}`."
))"""),
    ]


# ---------------------------------------------------------------------------
# multiclass/01 - data processing
# ---------------------------------------------------------------------------


def nb_multiclass_processing() -> list[nbformat.NotebookNode]:
    return [
        md("""
# Multiclass example - 01 Data processing

Loads a multiclass CSV of integer sensor readings, checks its quality, explores it and prepares it for training.

```mermaid
flowchart LR
    CSV[(generic_odor_dataset.csv)] --> Q[quality report] --> E[exploration]
    E --> C[clean: missing labels, duplicates] --> S[stratified split<br/>train / validation / test]
    S -->|train only| P[fit Preprocessor<br/>imputation, label encoding] --> J[(preprocessor.joblib<br/>+ metadata)]
```

Dataset layout - any number of integer sensor columns plus one label column:

```
sensor_1,sensor_2,sensor_3,sensor_4,odor
125,155,91,205,Coffee
300,450,220,610,Alcohol
```

Configuration: `configs/generic.toml` (`target_column = "odor"`, feature columns inferred). The demo data contains
deliberate missing values and duplicate rows so every preprocessing step has something to do.

> **Synthetic data.** Point `DATASET` at your own CSV/Parquet file and re-run.
"""),
        code(SETUP),
        code(ensure_data("data/raw/generic_odor_dataset.csv")),
        md("## Load and inspect"),
        code("""\
from odorclf.config import load_config
from odorclf.dataset import infer_feature_columns, load_dataset

config = load_config(ROOT / "configs/generic.toml", {"output_directories": {"reports": "reports/multiclass"}})
TARGET = config.target_column
df = load_dataset(DATASET)
FEATURES = infer_feature_columns(df, TARGET)
print(f"{len(df)} rows, features: {FEATURES}, classes: {sorted(df[TARGET].unique())}")
df.head()"""),
        md("## Data quality report"),
        code("""\
from odorclf.preprocessing import data_quality_report, quality_report_markdown

quality = data_quality_report(df, FEATURES, TARGET)
display(Markdown(quality_report_markdown(quality)))"""),
        md("## Class distribution and missing values"),
        code("""\
counts = df[TARGET].value_counts().sort_index()
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
counts.plot.bar(ax=axes[0], rot=0, color=sns.color_palette("deep", len(counts)), title="Rows per class")
df[FEATURES].isna().sum().plot.bar(ax=axes[1], rot=0, color="#C44E52", title="Missing values per sensor")
plt.tight_layout()"""),
        md("## Sensor responses per class\nEach odor produces a characteristic pattern across the sensors."),
        code("""\
grid = sns.pairplot(df.dropna(), vars=FEATURES, hue=TARGET, corner=True, plot_kws={"s": 12, "alpha": 0.6},
                    height=2.0)
grid.figure.suptitle("Pairwise sensor responses", y=1.01)
plt.show()"""),
        code("""\
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
df.groupby(TARGET)[FEATURES].median().T.plot.bar(ax=axes[0], rot=0, title="Median response per class")
sns.heatmap(df[FEATURES].corr(), annot=True, fmt=".2f", cmap="vlag", center=0, square=True, ax=axes[1])
axes[1].set_title("Sensor correlation")
plt.tight_layout()"""),
        md(
            "## Clean, split and fit the preprocessor\n"
            "Exact duplicates are removed *before* splitting. The preprocessor is fitted on the training split: it "
            "learns the median of each sensor for imputation and encodes class names alphabetically."
        ),
        code("""\
from odorclf.dataset import split_dataset
from odorclf.preprocessing import Preprocessor

pre = Preprocessor(FEATURES, TARGET, config.missing_value_strategy, config.drop_duplicates)
clean, cleaning = pre.clean_training_frame(df)
splits = split_dataset(clean, TARGET, config.test_size, config.validation_size, config.random_seed)
pre.fit(splits.train)
print(cleaning)
print("class mapping:", pre.label_encoder.mapping())
print("imputation values:", pre.fill_values_)
pd.DataFrame({name: frame[TARGET].value_counts() for name, frame in
              [("train", splits.train), ("validation", splits.validation), ("test", splits.test)]}).T"""),
        md("## Imputation and validation"),
        code("""\
from odorclf.preprocessing import FeatureValidationError

print("with a missing sensor:", pre.transform_features([[300, None, 220, 610]]))
for bad in ([300, 450, 220], [300.5, 450, 220, 610]):
    try:
        pre.transform_features([bad])
    except FeatureValidationError as exc:
        print("rejected:", exc)"""),
        md("## Save processed data"),
        code("""\
from odorclf.utils import save_json

out = ROOT / "data/processed/multiclass"
pre.save(out / "preprocessor.joblib")
save_json(pre.to_metadata(), out / "preprocessing_metadata.json")
for name, frame in (("train", splits.train), ("validation", splits.validation), ("test", splits.test)):
    frame.to_csv(out / f"{name}.csv", index=False)
sorted(p.name for p in out.iterdir())"""),
        md("## Summary"),
        code("""\
display(Markdown(
    f"- **{len(df)}** rows -> **{len(clean)}** after removing {cleaning.dropped_duplicates} duplicates; "
    f"split {splits.sizes}.\\n"
    f"- **{len(pre.classes)}** classes: {', '.join(pre.classes)}; "
    f"{quality['rows_with_missing_features']} rows with missing sensors are imputed with training medians.\\n"
    f"- Preprocessor and splits saved to `{out.relative_to(ROOT)}`. Notebook 02 repeats these steps inside "
    "`train_models()`, so it can also be run on its own."
))"""),
    ]


# ---------------------------------------------------------------------------
# multiclass/02 - train, evaluate, export
# ---------------------------------------------------------------------------


def nb_multiclass_train() -> list[nbformat.NotebookNode]:
    return [
        md("""
# Multiclass example - 02 Train, evaluate and export

```mermaid
flowchart LR
    D[(generic_odor_dataset.csv)] --> T[train_models<br/>stratified CV + search]
    T --> E[evaluate_run<br/>leaderboard + reports]
    E --> X[export_run]
    X --> PY[joblib / pickle / ONNX<br/>+ metadata]
```

All host models are trained (logistic regression, tree ensembles, boosting, MLP). The LP-enose firmware models
are skipped automatically: the LP-enose `classify()` is binary, so a multiclass model can only be deployed on
the host (Python or ONNX). See `notebooks/binary/` for the on-device workflow.
"""),
        code(SETUP),
        code(ensure_data("data/raw/generic_odor_dataset.csv")),
        md(
            "## Train and evaluate\n"
            "Models go to `models/multiclass/`, reports to `reports/multiclass/`. "
            "Ranking uses the validation split: macro F1, then accuracy, then model size, then speed."
        ),
        code("""\
from odorclf.config import load_config
from odorclf.train import train_models
from odorclf.utils import configure_logging

configure_logging("WARNING")
config = load_config(ROOT / "configs/generic.toml", {"output_directories": {"reports": "reports/multiclass"}})
REPORTS = config.output_directories.resolve("reports")
result = train_models(config, DATASET, run_id="multiclass")
board = result.leaderboard
board[["rank", "model", "cv_score_mean", "val_f1_macro", "test_f1_macro", "test_accuracy", "test_roc_auc",
       "model_size_bytes", "batch_us_per_sample"]].round(4)"""),
        code("""\
cv = pd.DataFrame({name: m.cv_fold_scores for name, m in result.models.items()})
order = cv.mean().sort_values().index
fig, ax = plt.subplots(figsize=(10, 4))
sns.boxplot(data=cv[order], orient="h", ax=ax, color="#9ab")
ax.set(xlabel=f"{config.model_selection_metric} per CV fold", title=f"{len(cv)}-fold stratified cross-validation")
plt.tight_layout()"""),
        md("## Best model on the test set"),
        code("""\
import json

print((REPORTS / "classification_report.txt").read_text())
metrics = json.loads((REPORTS / "best_model_metrics.json").read_text())
pd.DataFrame(metrics["test"]["per_class"]).T.round(3)"""),
        code("""\
for name in ("confusion_matrix", "feature_importance", "learning_curve", "prediction_distribution", "calibration"):
    display(Image(REPORTS / f"{name}.png", width=520))"""),
        md("""
## Export

The multiclass bundle contains the host artifacts only. `lp_enose` is not in `configs/generic.toml`'s
`export_format`, because the firmware cannot run a multiclass model.
"""),
        code("""\
from odorclf.export import export_run, verify_bundle

bundle = export_run(result.run_dir, config)
for p in sorted(bundle.bundle_dir.rglob("*")):
    if p.is_file():
        print(f"  {p.relative_to(bundle.bundle_dir).as_posix():32s} {p.stat().st_size:>9,d} B")
print("skipped:", bundle.skipped or "-", "| integrity problems:", verify_bundle(bundle.bundle_dir) or "none")"""),
        md("## Inference"),
        code("""\
from odorclf.inference import OdorClassifier, load_model, predict, predict_batch

load_model(bundle.bundle_dir)
print(json.dumps(predict([300, 450, 220, 610]), indent=1))
print("with a missing sensor:", predict([300, None, 220, 610])["class"])

test = pd.read_parquet(result.run_dir / "splits/test.parquet")
predicted = [r["class"] for r in predict_batch(test)]
print(f"test accuracy via the inference API: {np.mean(np.array(predicted) == test[config.target_column]):.4f}")"""),
        md(
            "## ONNX\n"
            "For runtimes without Python. Not every estimator converts (see the export's `skipped` entry), so this "
            "cell falls back to an ONNX-capable model when the selected one cannot be converted."
        ),
        code("""\
import onnxruntime as ort

onnx_bundle = bundle
if "model.onnx" not in bundle.files:
    onnx_bundle = export_run(result.run_dir, config, model_name="random_forest", formats=["onnx", "joblib"],
                             output_dir=ROOT / "exports/multiclass-onnx")
session = ort.InferenceSession(str(onnx_bundle.files["model.onnx"]), providers=["CPUExecutionProvider"])
x = OdorClassifier(onnx_bundle.bundle_dir).preprocessor.transform_features(test).astype(np.float32)
labels, proba = session.run(None, {"sensor_values": x})
classes = np.array(result.preprocessor.classes)
print("ONNX model:", onnx_bundle.model_name, "| inputs:", [i.name for i in session.get_inputs()])
print(f"ONNX test accuracy: {np.mean(classes[labels] == test[config.target_column]):.4f}")"""),
        md("## Summary"),
        code("""\
best = board.iloc[0]
display(Markdown(
    f"- **{len(result.models)}** models trained on **{len(result.preprocessor.classes)}** classes; "
    f"firmware models skipped (binary only).\\n"
    f"- Selected model: **{best['display_name']}** - test macro F1 {best['test_f1_macro']:.4f}, "
    f"accuracy {best['test_accuracy']:.4f}.\\n"
    f"- Bundle: `{bundle.bundle_dir.relative_to(ROOT)}` ({', '.join(sorted(bundle.files))})."
))"""),
    ]


BUILDERS = {
    "binary/01_data_processing.ipynb": nb_data_processing,
    "binary/02_train_evaluate_export.ipynb": nb_train_evaluate_export,
    "multiclass/01_data_processing.ipynb": nb_multiclass_processing,
    "multiclass/02_train_evaluate_export.ipynb": nb_multiclass_train,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-exec", action="store_true", help="write notebooks without executing them")
    parser.add_argument(
        "--only", nargs="*", default=None, help="subset of notebooks, e.g. binary/01_data_processing.ipynb"
    )
    args = parser.parse_args()
    NOTEBOOKS.mkdir(exist_ok=True)
    for name, builder in BUILDERS.items():
        if args.only and name not in args.only:
            continue
        target = NOTEBOOKS / name
        target.parent.mkdir(parents=True, exist_ok=True)
        nb = new_notebook(cells=builder())
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.metadata["language_info"] = {"name": "python"}
        if not args.no_exec:
            from nbclient import NotebookClient

            print(f"executing {name} ...", flush=True)
            NotebookClient(nb, timeout=900, kernel_name="python3",
                           resources={"metadata": {"path": str(target.parent)}}).execute()  # fmt: skip
        nbformat.write(nb, target)
        print(f"wrote {target}")


if __name__ == "__main__":
    main()
