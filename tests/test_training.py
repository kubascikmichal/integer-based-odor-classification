"""Training, model registry, metrics and evaluation reports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from odorclf.config import Config
from odorclf.evaluate import (
    build_leaderboard,
    calibration_analysis,
    compute_metrics,
    evaluate_run,
    feature_importance,
    load_run,
    resolve_run_dir,
)
from odorclf.evaluate import (
    main as evaluate_main,
)
from odorclf.model_registry import REGISTRY, build_pipeline, get_spec, resolve_models
from odorclf.train import main as train_main
from odorclf.train import train_models

from .conftest import FAST_MODELS, make_config


def test_run_directory_layout(trained_run) -> None:  # type: ignore[no-untyped-def]
    _, result = trained_run
    run = result.run_dir
    assert (run / "run.json").is_file() and (run / "preprocessor.joblib").is_file()
    for split in ("train", "validation", "test"):
        assert (run / "splits" / f"{split}.parquet").is_file()
    for name in FAST_MODELS:
        for artifact in ("model.joblib", "training_metadata.json", "cross_validation_results.json",
                         "hyperparameter_results.csv"):  # fmt: skip
            assert (run / name / artifact).is_file(), (name, artifact)
    info = json.loads((run / "run.json").read_text())
    assert info["classes"] == ["fresh", "toilet"]
    assert info["lp_enose_compatible"] is True
    assert info["best_model"] in FAST_MODELS
    assert info["recommended_firmware_backend"] in ("centroid", "knn", "rf")
    assert (run.parent / "latest.json").is_file()


def test_cross_validation_results(trained_run) -> None:  # type: ignore[no-untyped-def]
    _, result = trained_run
    cv = json.loads((result.run_dir / "lp_rf" / "cross_validation_results.json").read_text())
    assert cv["folds"] == 3 and len(cv["fold_scores"]) == 3
    assert cv["mean"] == pytest.approx(np.mean(cv["fold_scores"]))
    hp = pd.read_csv(result.run_dir / "random_forest" / "hyperparameter_results.csv")
    assert len(hp) == 2 and hp["rank_test_score"].min() == 1
    for model in result.models.values():
        assert 0.5 < model.cv_score_mean <= 1.0


def test_leaderboard_and_reports(trained_run) -> None:  # type: ignore[no-untyped-def]
    config, result = trained_run
    board = result.leaderboard
    assert board is not None and board["rank"].tolist() == list(range(1, len(FAST_MODELS) + 1))
    assert result.best_model == board.iloc[0]["model"]
    assert set(board["model"]) == set(FAST_MODELS)
    reports = config.output_directories.resolve("reports")
    for name in ("model_leaderboard.csv", "model_comparison.md", "data_quality.md", "data_quality.json",
                 "feature_ranges.csv", "confusion_matrix.png", "feature_importance.png", "class_distribution.png",
                 "prediction_distribution.png", "calibration.png", "classification_report.txt",
                 "best_model_metrics.json"):  # fmt: skip
        assert (reports / name).is_file(), name
    for name in FAST_MODELS:
        assert (reports / "models" / name / "metrics.json").is_file()
    md = (reports / "model_comparison.md").read_text()
    assert "Recommended backend" in md and "| rank |" in md
    lp_rows = board[board["firmware_backend"].notna()]
    assert set(lp_rows["firmware_backend"]) == {"centroid", "knn", "rf"}
    assert (lp_rows["firmware_flash_bytes"] > 0).all()


def test_metrics_generation() -> None:
    y = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([0, 1, 1, 1, 2, 0])
    proba = np.eye(3)[pred] * 0.8 + 0.2 / 3
    m = compute_metrics(y, pred, proba, ["a", "b", "c"])
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["confusion_matrix"][0] == [1, 1, 0]
    assert m["per_class"]["b"]["recall"] == 1.0
    assert m["prediction_distribution"]["a"] == {"predicted": 2, "actual": 2}
    assert 0 <= m["roc_auc"] <= 1 and m["log_loss"] > 0
    binary = compute_metrics(
        np.array([0, 1, 1]), np.array([0, 1, 0]), np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]]), ["n", "p"]
    )
    assert binary["roc_auc"] == 1.0
    no_auc = compute_metrics(np.array([0, 0]), np.array([0, 1]), np.array([[0.9, 0.1], [0.4, 0.6]]), ["n", "p"])
    assert no_auc["roc_auc"] is None


def test_calibration_analysis() -> None:
    y = np.array([0, 1, 1, 0])
    proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.3, 0.7]])
    cal = calibration_analysis(y, proba, n_bins=5)
    assert 0 <= cal["expected_calibration_error"] <= 1
    assert sum(b["count"] for b in cal["bins"]) == 4
    assert "brier_positive_class" in cal


def test_build_leaderboard_tie_breaking() -> None:
    base = {"display_name": "x", "firmware_backend": None, "cv_score_mean": 0.9, "cv_score_std": 0.0}
    rows = [
        {
            **base,
            "model": "big",
            "val_f1_macro": 0.95001,
            "val_accuracy": 0.95,
            "model_size_bytes": 900,
            "batch_us_per_sample": 1.0,
        },
        {
            **base,
            "model": "small",
            "val_f1_macro": 0.95002,
            "val_accuracy": 0.95,
            "model_size_bytes": 100,
            "batch_us_per_sample": 5.0,
        },
        {
            **base,
            "model": "best",
            "val_f1_macro": 0.97,
            "val_accuracy": 0.90,
            "model_size_bytes": 9999,
            "batch_us_per_sample": 9.0,
        },
    ]
    board = build_leaderboard(rows, "f1_macro", precision=3)
    assert board["model"].tolist() == ["best", "small", "big"]
    cv_rows = [{**r, "val_f1_macro": np.nan, "cv_score_mean": s} for r, s in zip(rows, (0.8, 0.9, 0.7), strict=True)]
    assert build_leaderboard(cv_rows, "f1_macro").iloc[0]["model"] == "small"


def test_feature_importance_methods(trained_run) -> None:  # type: ignore[no-untyped-def]
    _, result = trained_run
    data = load_run(result.run_dir)
    x, y = data.xy("test")
    names = data.preprocessor.feature_columns
    methods = {n: feature_importance(data.models[n], x, y, names)["method"].iloc[0]
               for n in ("random_forest", "logistic_regression", "lp_centroid")}  # fmt: skip
    assert methods == {
        "random_forest": "impurity",
        "logistic_regression": "abs_coefficient",
        "lp_centroid": "permutation",
    }


def test_registry() -> None:
    assert {"logistic_regression", "random_forest", "extra_trees", "gradient_boosting", "xgboost", "lightgbm",
            "hist_gradient_boosting", "mlp", "lp_centroid", "lp_knn", "lp_rf"} == set(REGISTRY)  # fmt: skip
    with pytest.raises(KeyError, match="Unknown model"):
        get_spec("svm")
    multiclass = [s.name for s in resolve_models(None, n_classes=4)]
    assert "lp_rf" not in multiclass and "logistic_regression" in multiclass
    with pytest.raises(ValueError, match="No trainable"):
        resolve_models(["lp_rf"], n_classes=3)
    cfg = Config()
    assert build_pipeline(get_spec("mlp"), cfg).steps[0][1] != "passthrough"
    assert build_pipeline(get_spec("lp_rf"), cfg).steps[0][1] == "passthrough"
    cfg.scaling_enabled = False
    assert build_pipeline(get_spec("mlp"), cfg).steps[0][1] == "passthrough"
    assert get_spec("lp_rf").search_space_size() == 4 * 3 * 2 * 2


def test_resolve_models_skips_missing_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "xgboost" else real(name))
    names = [s.name for s in resolve_models(["xgboost", "random_forest"], 2)]
    assert names == ["random_forest"]


def test_multiclass_training_with_missing_values(generic_df: pd.DataFrame, tmp_path: Path) -> None:
    data = tmp_path / "generic.parquet"
    generic_df.to_parquet(data, index=False)
    config = make_config(
        tmp_path, target_column="odor", feature_columns=None, models=["logistic_regression", "hist_gradient_boosting"],
        validation_size=0.0, export_format=["joblib"],
    )  # fmt: skip
    result = train_models(config, data, run_id="multi")
    assert result.preprocessor.classes == sorted(generic_df["odor"].unique())
    assert result.preprocessor.feature_columns == ["sensor_1", "sensor_2", "sensor_3", "sensor_4"]
    board = result.leaderboard
    assert board is not None and board["val_f1_macro"].isna().all()
    assert board["test_f1_macro"].min() > 0.5
    info = json.loads((result.run_dir / "run.json").read_text())
    assert info["lp_enose_compatible"] is False and info["dataset"]["cleaning"]["dropped_duplicates"] > 0


def test_fold_reduction_for_small_classes(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.integers(0, 100, size=(40, 3)), columns=["a", "b", "c"])
    df["label"] = ["x"] * 33 + ["y"] * 7  # only ~4 'y' rows reach the training split
    path = tmp_path / "small.csv"
    df.to_csv(path, index=False)
    config = make_config(tmp_path, feature_columns=None, cross_validation_folds=10, models=["lp_centroid"])
    result = train_models(config, path, run_id="small", evaluate=False)
    assert result.leaderboard is None and result.best_model is None
    assert json.loads((result.run_dir / "run.json").read_text())["cv_folds"] < 10


def test_cli_train_and_evaluate(lp_csv: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config_path = tmp_path / "cfg.toml"
    config_path.write_text(
        f"""
cross_validation_folds = 2
search_iterations = 1
n_jobs = 1
learning_curve = true
[output_directories]
models = "{(tmp_path / "models").as_posix()}"
reports = "{(tmp_path / "reports").as_posix()}"
exports = "{(tmp_path / "exports").as_posix()}"
"""
    )
    assert (
        train_main(
            ["--config", str(config_path), "--data", str(lp_csv), "--models", "lp_centroid", "logistic_regression"]
        )
        == 0
    )
    assert "lp_centroid" in capsys.readouterr().out
    assert (tmp_path / "reports" / "learning_curve.png").is_file()
    assert evaluate_main(["--config", str(config_path)]) == 0
    assert "rank" in capsys.readouterr().out
    run_dir = resolve_run_dir(None, tmp_path / "models")
    board = evaluate_run(run_dir, make_config(tmp_path), tmp_path / "other_reports")
    assert (tmp_path / "other_reports" / "model_leaderboard.csv").is_file() and len(board) == 2
    with pytest.raises(FileNotFoundError):
        resolve_run_dir(None, tmp_path / "nothing")
    with pytest.raises(FileNotFoundError):
        load_run(tmp_path)
