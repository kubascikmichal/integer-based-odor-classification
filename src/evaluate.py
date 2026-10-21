"""Model evaluation, leaderboard construction and report generation.

``python -m odorclf.evaluate --run models/<run_id>`` (or ``odorclf evaluate``)
re-evaluates every model of a training run on the validation and test splits,
ranks them, selects the best one and writes plots and Markdown/CSV reports into
``reports/``. Training calls :func:`evaluate_run` automatically.
"""

from __future__ import annotations

import argparse
import pickle
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, learning_curve

from odorclf.config import Config, load_config
from odorclf.model_registry import REGISTRY
from odorclf.utils import configure_logging, ensure_dir, get_logger, load_json, save_json, utc_timestamp

logger = get_logger(__name__)

sns.set_theme(style="whitegrid", context="notebook")

#: Metric columns copied into the leaderboard for each split.
LEADERBOARD_METRICS = ("f1_macro", "accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "roc_auc")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None, class_names: Sequence[str]
) -> dict[str, Any]:
    """Compute classification metrics on encoded labels.

    Args:
        y_true: True class indices.
        y_pred: Predicted class indices.
        y_proba: ``(n, n_classes)`` probabilities or ``None``.
        class_names: Class names in index order.

    Returns:
        Scalar metrics plus ``classification_report``, ``confusion_matrix``,
        ``per_class`` and ``prediction_distribution`` entries.
    """
    labels = list(range(len(class_names)))
    metrics: dict[str, Any] = {
        "n_samples": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "roc_auc": None,
        "log_loss": None,
    }
    if y_proba is not None and len(np.unique(y_true)) == len(class_names):
        try:
            if len(class_names) == 2:
                metrics["roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
            else:
                metrics["roc_auc"] = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro", labels=labels)
            metrics["log_loss"] = log_loss(y_true, np.clip(y_proba, 1e-15, 1.0), labels=labels)
        except ValueError as exc:
            logger.debug("ROC-AUC unavailable: %s", exc)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    metrics["per_class"] = {
        name: {"precision": p, "recall": r, "f1": f, "support": int(s)}
        for name, p, r, f, s in zip(class_names, precision, recall, f1, support, strict=True)
    }
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    metrics["classification_report"] = classification_report(
        y_true, y_pred, labels=labels, target_names=list(class_names), zero_division=0, output_dict=True
    )
    pred_counts = np.bincount(np.asarray(y_pred, dtype=np.int64), minlength=len(class_names))
    true_counts = np.bincount(np.asarray(y_true, dtype=np.int64), minlength=len(class_names))
    metrics["prediction_distribution"] = {
        name: {"predicted": int(p), "actual": int(t)}
        for name, p, t in zip(class_names, pred_counts, true_counts, strict=True)
    }
    return metrics


def calibration_analysis(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Reliability of predicted probabilities.

    Uses top-label confidence (works for any number of classes): samples are
    binned by ``max(p)`` and the mean confidence of each bin is compared with
    its accuracy. Also reports the expected calibration error (ECE), the
    multiclass Brier score and, for binary problems, the positive-class Brier
    score.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    confidence = y_proba.max(axis=1)
    correct = (y_proba.argmax(axis=1) == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (confidence > lo) & (confidence <= hi) if lo > 0 else (confidence >= lo) & (confidence <= hi)
        if not mask.any():
            continue
        acc, conf, count = correct[mask].mean(), confidence[mask].mean(), int(mask.sum())
        ece += abs(acc - conf) * count / len(y_true)
        bins.append({"lower": lo, "upper": hi, "count": count, "accuracy": acc, "confidence": conf})
    one_hot = np.eye(y_proba.shape[1])[y_true]
    result: dict[str, Any] = {
        "expected_calibration_error": ece,
        "brier_multiclass": float(np.mean(np.sum((y_proba - one_hot) ** 2, axis=1))),
        "mean_confidence": float(confidence.mean()),
        "bins": bins,
    }
    if y_proba.shape[1] == 2:
        result["brier_positive_class"] = brier_score_loss(y_true, y_proba[:, 1])
    return result


def model_size_bytes(model: Any) -> int:
    """Size of the pickled model in bytes."""
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))


def measure_inference_speed(model: Any, x: np.ndarray, repeats: int = 5) -> dict[str, float]:
    """Median batch latency per sample and single-sample latency in microseconds."""
    batch_times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict(x)
        batch_times.append(time.perf_counter() - start)
    single = x[:1]
    single_times = []
    for _ in range(max(repeats * 4, 10)):
        start = time.perf_counter()
        model.predict(single)
        single_times.append(time.perf_counter() - start)
    return {
        "batch_us_per_sample": float(np.median(batch_times) / max(len(x), 1) * 1e6),
        "single_sample_us": float(np.median(single_times) * 1e6),
    }


def feature_importance(
    model: Any,
    x: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    random_state: int = 42,
    scoring: str = "f1_macro",
) -> pd.DataFrame:
    """Feature importance from the model, falling back to permutation importance.

    Tree ensembles use impurity importance, linear models the mean absolute
    coefficient (on scaled inputs); everything else uses permutation importance
    on ``(x, y)``.
    """
    clf = model.steps[-1][1] if hasattr(model, "steps") else model
    std = np.zeros(len(feature_names))
    if hasattr(clf, "feature_importances_"):
        values, method = np.asarray(clf.feature_importances_, dtype=np.float64), "impurity"
    elif hasattr(clf, "coef_"):
        values, method = np.abs(np.atleast_2d(clf.coef_)).mean(axis=0), "abs_coefficient"
    else:
        result = permutation_importance(model, x, y, n_repeats=10, random_state=random_state, scoring=scoring)
        values, std, method = result.importances_mean, result.importances_std, "permutation"
    df = pd.DataFrame({"feature": list(feature_names), "importance": values, "std": std, "method": method})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _figure(nrows: int = 1, ncols: int = 1, figsize: tuple[float, float] = (7.0, 4.5)) -> tuple[Figure, Any]:
    """Create a figure without pyplot, so the caller's matplotlib backend is never changed."""
    fig = Figure(figsize=figsize)
    return fig, fig.subplots(nrows, ncols)


def _save(fig: Figure, path: Path) -> Path:
    ensure_dir(path.parent)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    return path


def plot_confusion_matrix(cm: Sequence[Sequence[int]], class_names: Sequence[str], path: Path, title: str = "") -> Path:
    """Heatmap of counts annotated with row-normalised recall."""
    counts = np.asarray(cm)
    shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    annot = np.array(
        [[f"{c}\n{s:.1%}" for c, s in zip(rc, rs, strict=True)] for rc, rs in zip(counts, shares, strict=True)]
    )
    size = max(4.0, 1.2 * len(class_names) + 2)
    fig, ax = _figure(figsize=(size, size * 0.85))
    sns.heatmap(shares, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, cbar_kws={"label": "row share"},
                xticklabels=class_names, yticklabels=class_names, ax=ax)  # fmt: skip
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title or "Confusion matrix")
    return _save(fig, path)


def plot_feature_importance(importance: pd.DataFrame, path: Path, title: str = "") -> Path:
    """Horizontal bar chart of feature importance."""
    df = importance.sort_values("importance")
    fig, ax = _figure(figsize=(7, max(3.0, 0.45 * len(df) + 1)))
    ax.barh(df["feature"], df["importance"], xerr=df["std"] if df["std"].any() else None, color="#4C72B0")
    ax.set_xlabel(f"importance ({df['method'].iloc[0]})")
    ax.set_title(title or "Feature importance")
    return _save(fig, path)


def plot_learning_curve(
    model: Any, x: np.ndarray, y: np.ndarray, path: Path, cv: int, scoring: str, random_state: int, title: str = ""
) -> Path | None:
    """Train/validation score versus training-set size."""
    try:
        sizes, train_scores, val_scores = learning_curve(
            clone(model), x, y, cv=StratifiedKFold(cv, shuffle=True, random_state=random_state),
            train_sizes=np.linspace(0.15, 1.0, 6), scoring=scoring, n_jobs=1, shuffle=True,
            random_state=random_state,
        )  # fmt: skip
    except ValueError as exc:
        logger.warning("Learning curve skipped: %s", exc)
        return None
    fig, ax = _figure(figsize=(7, 4.5))
    for scores, label, color in ((train_scores, "training", "#4C72B0"), (val_scores, "cross-validation", "#DD8452")):
        mean, std = scores.mean(axis=1), scores.std(axis=1)
        ax.plot(sizes, mean, "o-", label=label, color=color)
        ax.fill_between(sizes, mean - std, mean + std, alpha=0.2, color=color)
    ax.set_xlabel("training samples")
    ax.set_ylabel(scoring)
    ax.set_title(title or "Learning curve")
    ax.legend(loc="lower right")
    return _save(fig, path)


def plot_class_distribution(splits: dict[str, Sequence[str]], class_names: Sequence[str], path: Path) -> Path:
    """Grouped bar chart of class counts per split."""
    rows = [
        {"split": split, "class": cls, "count": int(np.sum(np.asarray(labels) == cls))}
        for split, labels in splits.items()
        for cls in class_names
    ]
    fig, ax = _figure(figsize=(max(6.0, 1.3 * len(class_names) + 3), 4.5))
    sns.barplot(data=pd.DataFrame(rows), x="class", y="count", hue="split", ax=ax)
    ax.set_title("Class distribution per split")
    return _save(fig, path)


def plot_prediction_distribution(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None, class_names: Sequence[str], path: Path
) -> Path:
    """Predicted vs actual class counts, and confidence of correct vs wrong predictions."""
    n_plots = 2 if y_proba is not None else 1
    fig, axes = _figure(1, n_plots, figsize=(6 * n_plots, 4.5))
    axes = np.atleast_1d(axes)
    k = len(class_names)
    idx = np.arange(k)
    axes[0].bar(idx - 0.2, np.bincount(y_true, minlength=k), width=0.4, label="actual", color="#4C72B0")
    axes[0].bar(idx + 0.2, np.bincount(y_pred, minlength=k), width=0.4, label="predicted", color="#DD8452")
    axes[0].set_xticks(idx, class_names)
    axes[0].set_ylabel("count")
    axes[0].set_title("Prediction distribution")
    axes[0].legend()
    if y_proba is not None:
        confidence = y_proba.max(axis=1)
        correct = y_pred == y_true
        bins = np.linspace(0, 1, 21)
        axes[1].hist(confidence[correct], bins=bins, alpha=0.7, label="correct", color="#55A868")
        axes[1].hist(confidence[~correct], bins=bins, alpha=0.7, label="wrong", color="#C44E52")
        axes[1].set_xlabel("confidence (max probability)")
        axes[1].set_ylabel("count")
        axes[1].set_title("Prediction confidence")
        axes[1].legend()
    return _save(fig, path)


def plot_calibration(calibration: dict[str, Any], path: Path, title: str = "") -> Path:
    """Reliability diagram from :func:`calibration_analysis`."""
    bins = calibration["bins"]
    fig, ax = _figure(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
    ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "o-", color="#4C72B0", label="model")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("mean confidence")
    ax.set_ylabel("accuracy")
    ax.set_title(title or f"Calibration (ECE = {calibration['expected_calibration_error']:.3f})")
    ax.legend(loc="upper left")
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Run evaluation
# ---------------------------------------------------------------------------


@dataclass
class RunData:
    """Everything loaded from a training run directory."""

    run_dir: Path
    run_info: dict[str, Any]
    preprocessor: Any
    models: dict[str, Any]
    splits: dict[str, pd.DataFrame]

    def xy(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        """Encoded features/labels of a split."""
        frame = self.splits[split]
        target = self.preprocessor.target_column
        return self.preprocessor.transform_features(frame), self.preprocessor.encode_labels(frame[target])


def load_run(run_dir: str | Path) -> RunData:
    """Load the preprocessor, split data and every trained model of a run."""
    import joblib

    from odorclf.preprocessing import Preprocessor

    path = Path(run_dir)
    if not (path / "run.json").is_file():
        raise FileNotFoundError(f"{path} is not a training run directory (run.json missing)")
    info = load_json(path / "run.json")
    preprocessor = Preprocessor.load(path / "preprocessor.joblib")
    splits = {name: pd.read_parquet(path / "splits" / f"{name}.parquet") for name in ("train", "validation", "test")}
    models = {name: joblib.load(path / name / "model.joblib") for name in info["models"]}
    return RunData(path, info, preprocessor, models, splits)


def resolve_run_dir(run: str | Path | None, models_dir: str | Path) -> Path:
    """Return ``run`` or, when ``None``/``"latest"``, the most recent run under ``models_dir``."""
    if run is not None and str(run) != "latest":
        return Path(run)
    pointer = Path(models_dir) / "latest.json"
    if not pointer.is_file():
        raise FileNotFoundError(f"No training run found ({pointer} missing); run `odorclf train` first")
    return Path(models_dir) / load_json(pointer)["run_id"]


def build_leaderboard(rows: list[dict[str, Any]], selection_metric: str, precision: int = 4) -> pd.DataFrame:
    """Rank models: selection metric, then accuracy (both on the selection split), then size, then speed.

    Scores are rounded to ``precision`` decimals before ranking so that
    near-identical scores are separated by model size and inference speed.
    """
    df = pd.DataFrame(rows)
    prefix = "val" if df["val_f1_macro"].notna().all() else "cv"
    primary = f"val_{selection_metric}" if prefix == "val" else "cv_score_mean"
    secondary = "val_accuracy" if prefix == "val" else "cv_score_mean"
    df["_k1"] = -df[primary].astype(float).round(precision).fillna(-np.inf)
    df["_k2"] = -df[secondary].astype(float).round(precision).fillna(-np.inf)
    df = df.sort_values(["_k1", "_k2", "model_size_bytes", "batch_us_per_sample"], kind="mergesort")
    df = df.drop(columns=["_k1", "_k2"]).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    df.attrs["ranking_column"] = primary
    return df


def leaderboard_markdown(board: pd.DataFrame, run_info: dict[str, Any], selection_metric: str) -> str:
    """Render ``reports/model_comparison.md``."""
    best = board.iloc[0]
    fw = board[board["firmware_backend"].notna()]
    dataset = run_info["dataset"]
    ranking = board.attrs.get("ranking_column", selection_metric)
    lines = [
        "# Model comparison",
        "",
        f"- Run: `{run_info['run_id']}` (generated {utc_timestamp()})",
        f"- Dataset: `{dataset['path']}` ({dataset['rows_after_cleaning']} rows after cleaning)",
        f"- Classes: {', '.join(run_info['classes'])}",
        f"- Ranking: **{ranking}** > accuracy > model size > inference speed",
        f"- Selected model: **{best['display_name']}** (`{best['model']}`)",
        "",
        "## Leaderboard",
        "",
        "| rank | model | CV | val F1 | val acc | test F1 | test acc | test ROC-AUC "
        "| size (KB) | us/sample | LP-enose |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    def fmt(v: Any, digits: int = 4) -> str:
        return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}f}"

    for _, r in board.iterrows():
        backend = (
            f"`{r['firmware_backend']}` ({int(r['firmware_flash_bytes'])} B)"
            if pd.notna(r["firmware_backend"])
            else "-"
        )
        lines.append(
            f"| {r['rank']} | {r['display_name']} | {fmt(r['cv_score_mean'])} +/- {fmt(r['cv_score_std'], 3)} | "
            f"{fmt(r['val_f1_macro'])} | {fmt(r['val_accuracy'])} | {fmt(r['test_f1_macro'])} | "
            f"{fmt(r['test_accuracy'])} | {fmt(r['test_roc_auc'])} | {r['model_size_bytes'] / 1024:.1f} | "
            f"{r['batch_us_per_sample']:.2f} | {backend} |"
        )
    lines += ["", "## LP-enose firmware candidates", ""]
    if fw.empty:
        lines.append(
            "No firmware model was trained (LP-enose requires a binary fresh/toilet problem). "
            "Only host-side exports are available for this run."
        )
    else:
        top = fw.iloc[0]
        lines += [
            "These models predict bit-exactly like the LP core. All of them are compiled into the exported",
            "`model_params.h`; choose one with the matching `BME690_CLASSIFIER_*` define.",
            "",
            *[
                f"- `{r['firmware_backend']}`: val F1 {fmt(r['val_f1_macro'])}, test F1 {fmt(r['test_f1_macro'])}, "
                f"~{int(r['firmware_flash_bytes'])} bytes of tables"
                for _, r in fw.iterrows()
            ],
            "",
            f"Recommended backend: **{top['firmware_backend']}** (`{top['model']}`).",
        ]
    return "\n".join(lines) + "\n"


def _model_row(name: str, model: Any, data: RunData, class_names: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    from odorclf.lp_enose import FirmwareModelParams

    spec = REGISTRY.get(name)
    training_meta = load_json(data.run_dir / name / "training_metadata.json")
    row: dict[str, Any] = {
        "model": name,
        "display_name": spec.display_name if spec else name,
        "firmware_backend": spec.firmware_backend if spec else None,
        "cv_score_mean": training_meta["cv_score_mean"],
        "cv_score_std": training_meta["cv_score_std"],
        "fit_seconds": training_meta["search_seconds"],
    }
    detail: dict[str, Any] = {"training": training_meta}
    for split, prefix in (("validation", "val"), ("test", "test")):
        if data.splits[split].empty:
            for m in LEADERBOARD_METRICS:
                row[f"{prefix}_{m}"] = np.nan
            continue
        x, y = data.xy(split)
        proba = model.predict_proba(x)
        pred = model.predict(x)
        metrics = compute_metrics(y, pred, proba, class_names)
        metrics["calibration"] = calibration_analysis(y, proba)
        detail[split] = metrics
        for m in LEADERBOARD_METRICS:
            row[f"{prefix}_{m}"] = metrics[m] if metrics[m] is not None else np.nan
    x_eval, _ = data.xy("test")
    row["model_size_bytes"] = model_size_bytes(model)
    row.update(measure_inference_speed(model, x_eval))
    row["firmware_flash_bytes"] = np.nan
    if spec and spec.firmware_backend:
        clf = model.steps[-1][1]
        ranges = (
            getattr(clf, "feature_min_", [0] * x_eval.shape[1]),
            getattr(clf, "feature_max_", [0] * x_eval.shape[1]),
        )
        params = FirmwareModelParams(list(ranges[0]), list(ranges[1]), **{spec.firmware_backend: clf.firmware_params()})
        row["firmware_flash_bytes"] = params.flash_bytes()[spec.firmware_backend]
    row["onnx_supported"] = bool(spec.onnx_supported) if spec else False
    return row, detail


def write_model_report(
    name: str, model: Any, data: RunData, config: Config, reports_dir: Path, full: bool = True
) -> dict[str, Path]:
    """Plots and metric files for one model, evaluated on the test split."""
    class_names = data.preprocessor.classes
    feature_names = data.preprocessor.feature_columns
    x_test, y_test = data.xy("test")
    proba = model.predict_proba(x_test)
    pred = model.predict(x_test)
    metrics = compute_metrics(y_test, pred, proba, class_names)
    calibration = calibration_analysis(y_test, proba)
    paths: dict[str, Path] = {}
    title = REGISTRY[name].display_name if name in REGISTRY else name
    paths["confusion_matrix"] = plot_confusion_matrix(
        metrics["confusion_matrix"], class_names, reports_dir / "confusion_matrix.png", f"{title} - test set"
    )
    if full:
        importance = feature_importance(model, x_test, y_test, feature_names, config.random_seed, config.scoring)
        importance.to_csv(reports_dir / "feature_importance.csv", index=False)
        paths["feature_importance"] = plot_feature_importance(
            importance, reports_dir / "feature_importance.png", f"{title} - feature importance"
        )
        paths["prediction_distribution"] = plot_prediction_distribution(
            y_test, pred, proba, class_names, reports_dir / "prediction_distribution.png"
        )
        paths["calibration"] = plot_calibration(calibration, reports_dir / "calibration.png", f"{title} - calibration")
        if config.learning_curve:
            x_train, y_train = data.xy("train")
            folds = min(config.cross_validation_folds, int(np.bincount(y_train).min()))
            curve = plot_learning_curve(
                model, x_train, y_train, reports_dir / "learning_curve.png", max(folds, 2), config.scoring,
                config.random_seed, f"{title} - learning curve",
            )  # fmt: skip
            if curve is not None:
                paths["learning_curve"] = curve
        report_text = classification_report(
            y_test, pred, labels=list(range(len(class_names))), target_names=class_names, zero_division=0
        )
        (reports_dir / "classification_report.txt").write_text(f"{title} - test set\n\n{report_text}", encoding="utf-8")
        save_json({"model": name, "test": metrics, "calibration": calibration}, reports_dir / "best_model_metrics.json")
    return paths


def evaluate_run(run_dir: str | Path, config: Config, reports_dir: str | Path | None = None) -> pd.DataFrame:
    """Evaluate all models of a run, write the leaderboard and best-model reports.

    Returns:
        The ranked leaderboard (also saved as ``model_leaderboard.csv``).
    """
    data = load_run(run_dir)
    out = ensure_dir(reports_dir or config.output_directories.resolve("reports"))
    class_names = data.preprocessor.classes
    rows, details = [], {}
    for name, model in data.models.items():
        logger.info("Evaluating %s", name)
        row, detail = _model_row(name, model, data, class_names)
        rows.append(row)
        details[name] = detail
        save_json(detail, out / "models" / name / "metrics.json")
        if "test" in detail:
            plot_confusion_matrix(
                detail["test"]["confusion_matrix"], class_names, out / "models" / name / "confusion_matrix.png",
                f"{row['display_name']} - test set",
            )  # fmt: skip
    board = build_leaderboard(rows, config.model_selection_metric, config.ranking_precision)
    board.to_csv(out / "model_leaderboard.csv", index=False)
    best = str(board.iloc[0]["model"])
    fw = board[board["firmware_backend"].notna()]
    data.run_info["best_model"] = best
    data.run_info["recommended_firmware_backend"] = None if fw.empty else str(fw.iloc[0]["firmware_backend"])
    data.run_info["leaderboard"] = board.to_dict(orient="records")
    data.run_info["evaluated_at"] = utc_timestamp()
    save_json(data.run_info, data.run_dir / "run.json")
    (out / "model_comparison.md").write_text(
        leaderboard_markdown(board, data.run_info, config.model_selection_metric), encoding="utf-8"
    )
    plot_class_distribution(
        {s: data.splits[s][data.preprocessor.target_column].astype(str).to_numpy() for s in data.splits},
        class_names, out / "class_distribution.png",
    )  # fmt: skip
    write_model_report(best, data.models[best], data, config, out)
    logger.info("Best model: %s; reports written to %s", best, out)
    return board


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``odorclf evaluate``."""
    parser = argparse.ArgumentParser(description="Evaluate a training run and write reports.")
    parser.add_argument("--config", default=None, help="TOML configuration file")
    parser.add_argument("--run", default=None, help="run directory (default: latest run)")
    parser.add_argument(
        "--reports-dir", default=None, help="output directory (default: config output_directories.reports)"
    )
    args = parser.parse_args(argv)
    configure_logging()
    config = load_config(args.config)
    run_dir = resolve_run_dir(args.run, config.output_directories.resolve("models"))
    board = evaluate_run(run_dir, config, args.reports_dir)
    print(board[["rank", "model", "val_f1_macro", "test_f1_macro", "test_accuracy"]].to_string(index=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
