"""Generate and execute the tutorial notebooks in ``notebooks/``.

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
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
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

ENSURE_DATA = """\
from odorclf.synthetic import build_demo_data

DATASET = ROOT / "data/processed/lp_enose_dataset.csv"
if not DATASET.exists():
    for name, path in build_demo_data(ROOT).items():
        print(f"generated {name}: {path}")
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
# 01 - Data processing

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
        code(ENSURE_DATA),
        md("## Load and inspect"),
        code("""\
from odorclf.config import load_config
from odorclf.dataset import load_dataset

config = load_config(ROOT / "configs/lp_enose.toml")
FEATURES, TARGET = config.feature_columns, config.target_column
df = load_dataset(DATASET)
print(f"{len(df)} rows, {df['session'].nunique()} sessions, features: {FEATURES}")
df.head()"""),
        md(
            "## Data quality report\n"
            "Missing values, duplicates, outliers and feature ranges. "
            "Training writes the same report to `reports/data_quality.md`."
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

out = ROOT / "data/processed/preprocessing"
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
# 02 - Train, evaluate and export

```mermaid
flowchart LR
    D[(dataset.csv)] --> T[train_models<br/>stratified CV + search]
    T --> E[evaluate_run<br/>leaderboard + reports]
    E --> X[export_run]
    X --> H[model_params.h<br/>for LP-enose]
    X --> PY[joblib / pickle / ONNX]
```

Besides the host models (logistic regression, tree ensembles, boosting, MLP), three **LP-enose firmware models**
are trained: centroid, KNN (<= 16 examples, K = 3) and a tiny random forest (<= 5 trees x 32 nodes). Their
`predict()` *is* the firmware's integer algorithm, so their scores are what the device will achieve.
"""),
        code(SETUP),
        code(ENSURE_DATA),
        md(
            "## Train and evaluate\n"
            "About 20 s on a laptop. Models go to `models/notebook/`, reports to `reports/`. "
            "Ranking uses the validation split: F1, then accuracy, then model size, then speed."
        ),
        code("""\
from odorclf.config import load_config
from odorclf.train import train_models
from odorclf.utils import configure_logging

configure_logging("WARNING")
config = load_config(ROOT / "configs/lp_enose.toml")
result = train_models(config, DATASET, run_id="notebook")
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
print((ROOT / "reports/classification_report.txt").read_text())
for name in ("confusion_matrix", "feature_importance", "learning_curve", "calibration"):
    display(Image(ROOT / f"reports/{name}.png", width=480))"""),
        md("## LP-enose firmware models on the test set"),
        code("""\
import json

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, name in zip(axes, ["lp_centroid", "lp_knn", "lp_rf"]):
    m = json.loads((ROOT / "reports/models" / name / "metrics.json").read_text())["test"]
    sns.heatmap(np.array(m["confusion_matrix"]), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=result.preprocessor.classes, yticklabels=result.preprocessor.classes)
    ax.set(title=f"{name}: F1 {m['f1_macro']:.3f}", xlabel="predicted", ylabel="actual")
plt.tight_layout()"""),
        md("""
## Export

`export_run()` writes `exports/notebook/` with the LP-enose header (all three backends) and host artifacts, then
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
            "odorclf export --run models/notebook --lp-enose-dir ~/src/LP-enose   # copies model_params.h\n"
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


BUILDERS = {
    "01_data_processing.ipynb": nb_data_processing,
    "02_train_evaluate_export.ipynb": nb_train_evaluate_export,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-exec", action="store_true", help="write notebooks without executing them")
    parser.add_argument("--only", nargs="*", default=None, help="subset of notebook file names")
    args = parser.parse_args()
    NOTEBOOKS.mkdir(exist_ok=True)
    for name, builder in BUILDERS.items():
        if args.only and name not in args.only:
            continue
        nb = new_notebook(cells=builder())
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.metadata["language_info"] = {"name": "python"}
        if not args.no_exec:
            from nbclient import NotebookClient

            print(f"executing {name} ...", flush=True)
            NotebookClient(nb, timeout=900, kernel_name="python3",
                           resources={"metadata": {"path": str(NOTEBOOKS)}}).execute()  # fmt: skip
        nbformat.write(nb, NOTEBOOKS / name)
        print(f"wrote {NOTEBOOKS / name}")


if __name__ == "__main__":
    main()
