"""Reproducible training: cleaning, splitting, hyperparameter search and persistence.

``odorclf train --config configs/lp_enose.toml --data data/processed/lp_enose_dataset.csv``

A run writes ``models/<run_id>/``::

    run.json                    run metadata (config, dataset hash, splits, environment)
    preprocessor.joblib         fitted Preprocessor (feature order, imputation, labels)
    splits/{train,validation,test}.parquet
    <model>/model.joblib        fitted Pipeline([scaler, clf])
    <model>/training_metadata.json
    <model>/cross_validation_results.json
    <model>/hyperparameter_results.csv

and finishes by calling :func:`odorclf.evaluate.evaluate_run`, which ranks the
models and writes ``reports/``.
"""

from __future__ import annotations

import argparse
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from odorclf.config import Config, load_config
from odorclf.dataset import load_dataset, split_dataset
from odorclf.lp_enose import compatibility_problems
from odorclf.model_registry import ModelSpec, build_pipeline, resolve_models
from odorclf.preprocessing import Preprocessor, data_quality_report, quality_report_markdown
from odorclf.utils import (
    configure_logging,
    ensure_dir,
    environment_info,
    get_logger,
    make_run_id,
    save_json,
    set_global_seed,
    sha256_file,
    timer,
    utc_timestamp,
)

logger = get_logger(__name__)


@dataclass
class TrainedModel:
    """A fitted pipeline plus its search results."""

    name: str
    pipeline: Pipeline
    best_params: dict[str, Any]
    cv_score_mean: float
    cv_score_std: float
    cv_fold_scores: list[float]
    search_seconds: float
    candidates: pd.DataFrame


@dataclass
class TrainingResult:
    """Outcome of :func:`train_models`."""

    run_id: str
    run_dir: Path
    preprocessor: Preprocessor
    models: dict[str, TrainedModel]
    leaderboard: pd.DataFrame | None = None

    @property
    def best_model(self) -> str | None:
        """Name of the top-ranked model (after evaluation)."""
        return None if self.leaderboard is None else str(self.leaderboard.iloc[0]["model"])


def _class_order(classes: Sequence[str], config: Config) -> list[str] | None:
    """Fix LP-enose label order (negative -> 0, positive -> 1) when the labels match."""
    lp = config.lp_enose
    if sorted(classes) == sorted([lp.negative_class, lp.positive_class]):
        return [lp.negative_class, lp.positive_class]
    return None


def _effective_folds(y: np.ndarray, requested: int) -> int:
    smallest = int(np.bincount(y).min())
    if smallest < requested:
        logger.warning("Reducing CV folds from %d to %d (smallest class has %d rows)", requested, smallest, smallest)
    folds = min(requested, smallest)
    if folds < 2:
        raise ValueError("Every class needs at least 2 training rows for cross-validation")
    return folds


def train_single_model(spec: ModelSpec, x: np.ndarray, y: np.ndarray, config: Config, folds: int) -> TrainedModel:
    """Run the hyperparameter search for one model and refit the best candidate.

    Uses an exhaustive grid when the search space is no larger than
    ``config.search_iterations``, a seeded randomized search otherwise, and plain
    cross-validation when the model has no hyperparameters to tune.
    """
    pipeline = build_pipeline(spec, config)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.random_seed)
    space = spec.search_space()
    with timer() as elapsed, warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.filterwarnings("ignore", message=".*X does not have valid feature names.*")
        if not space:
            scores = cross_validate(pipeline, x, y, cv=cv, scoring=config.scoring, n_jobs=config.n_jobs)
            fold_scores = [float(s) for s in scores["test_score"]]
            fitted = pipeline.fit(x, y)
            best_params: dict[str, Any] = {}
            candidates = pd.DataFrame(
                [
                    {
                        "params": "{}",
                        "mean_test_score": np.mean(fold_scores),
                        "std_test_score": np.std(fold_scores),
                        "rank_test_score": 1,
                    }
                ]
            )
        else:
            if spec.search_space_size() <= config.search_iterations:
                search: GridSearchCV | RandomizedSearchCV = GridSearchCV(
                    pipeline, space, cv=cv, scoring=config.scoring, n_jobs=config.n_jobs, refit=True
                )
            else:
                search = RandomizedSearchCV(
                    pipeline, space, n_iter=config.search_iterations, cv=cv, scoring=config.scoring,
                    n_jobs=config.n_jobs, refit=True, random_state=config.random_seed,
                )  # fmt: skip
            search.fit(x, y)
            fitted = search.best_estimator_
            best_params = {k.removeprefix("clf__"): v for k, v in search.best_params_.items()}
            results = pd.DataFrame(search.cv_results_)
            best = search.best_index_
            fold_scores = [float(results.loc[best, f"split{i}_test_score"]) for i in range(folds)]
            candidates = results[
                ["params", "mean_test_score", "std_test_score", "rank_test_score", "mean_fit_time"]
            ].copy()
            candidates["params"] = candidates["params"].map(
                lambda p: str({k.removeprefix("clf__"): v for k, v in p.items()})
            )
            candidates = candidates.sort_values("rank_test_score").reset_index(drop=True)
    model = TrainedModel(
        name=spec.name,
        pipeline=fitted,
        best_params=best_params,
        cv_score_mean=float(np.mean(fold_scores)),
        cv_score_std=float(np.std(fold_scores)),
        cv_fold_scores=fold_scores,
        search_seconds=elapsed["seconds"],
        candidates=candidates,
    )
    logger.info(
        "%-24s CV %s = %.4f +/- %.4f (%.1fs) params=%s",
        spec.name, config.model_selection_metric, model.cv_score_mean, model.cv_score_std,
        model.search_seconds, best_params,
    )  # fmt: skip
    return model


def _save_model(model: TrainedModel, spec: ModelSpec, run_dir: Path, config: Config, folds: int) -> None:
    out = ensure_dir(run_dir / model.name)
    joblib.dump(model.pipeline, out / "model.joblib")
    model.candidates.to_csv(out / "hyperparameter_results.csv", index=False)
    save_json(
        {
            "model": model.name,
            "metric": config.model_selection_metric,
            "folds": folds,
            "fold_scores": model.cv_fold_scores,
            "mean": model.cv_score_mean,
            "std": model.cv_score_std,
        },
        out / "cross_validation_results.json",
    )
    save_json(
        {
            "model": model.name,
            "display_name": spec.display_name,
            "estimator": type(model.pipeline.steps[-1][1]).__name__,
            "scaler": None if model.pipeline.steps[0][1] == "passthrough" else "StandardScaler",
            "best_params": model.best_params,
            "cv_metric": config.model_selection_metric,
            "cv_score_mean": model.cv_score_mean,
            "cv_score_std": model.cv_score_std,
            "search_seconds": model.search_seconds,
            "search_candidates": len(model.candidates),
            "firmware_backend": spec.firmware_backend,
            "random_seed": config.random_seed,
            "trained_at": utc_timestamp(),
        },
        out / "training_metadata.json",
    )


def train_models(
    config: Config,
    data_path: str | Path,
    run_id: str | None = None,
    evaluate: bool = True,
) -> TrainingResult:
    """Train, compare and persist every selected model.

    Args:
        config: Validated configuration.
        data_path: CSV or Parquet dataset.
        run_id: Optional run identifier (default: timestamp).
        evaluate: Also run :func:`odorclf.evaluate.evaluate_run` (leaderboard and reports).

    Returns:
        A :class:`TrainingResult`; ``leaderboard`` is set when ``evaluate``.
    """
    set_global_seed(config.random_seed)
    run_id = run_id or make_run_id()
    models_root = ensure_dir(config.output_directories.resolve("models"))
    run_dir = ensure_dir(models_root / run_id)
    reports_dir = ensure_dir(config.output_directories.resolve("reports"))

    df = load_dataset(data_path)
    preprocessor = Preprocessor(
        feature_columns=config.feature_columns,
        target_column=config.target_column,
        missing_value_strategy=config.missing_value_strategy,
        drop_duplicates=config.drop_duplicates,
    )
    features = preprocessor.resolve_features(df)
    quality = data_quality_report(df, features, config.target_column, config.outlier_method, config.outlier_threshold)
    save_json(quality, reports_dir / "data_quality.json")
    (reports_dir / "data_quality.md").write_text(quality_report_markdown(quality), encoding="utf-8")

    clean, cleaning = preprocessor.clean_training_frame(df)
    classes = sorted(clean[config.target_column].astype(str).unique())
    preprocessor.class_order = _class_order(classes, config)
    splits = split_dataset(clean, config.target_column, config.test_size, config.validation_size, config.random_seed)
    preprocessor.fit(splits.train)
    pd.DataFrame(preprocessor.feature_ranges_).T.rename_axis("feature").to_csv(reports_dir / "feature_ranges.csv")

    split_dir = ensure_dir(run_dir / "splits")
    for name, frame in (("train", splits.train), ("validation", splits.validation), ("test", splits.test)):
        frame.to_parquet(split_dir / f"{name}.parquet", index=False)
    preprocessor.save(run_dir / "preprocessor.joblib")

    x_train = preprocessor.transform_features(splits.train)
    y_train = preprocessor.encode_labels(splits.train[config.target_column])
    folds = _effective_folds(y_train, config.cross_validation_folds)
    specs = resolve_models(config.models, len(preprocessor.classes))

    trained: dict[str, TrainedModel] = {}
    for spec in specs:
        trained[spec.name] = train_single_model(spec, x_train, y_train, config, folds)
        _save_model(trained[spec.name], spec, run_dir, config, folds)

    problems = compatibility_problems(
        preprocessor.feature_columns or [], preprocessor.classes,
        config.lp_enose.negative_class, config.lp_enose.positive_class,
    )  # fmt: skip
    save_json(
        {
            "run_id": run_id,
            "created_at": utc_timestamp(),
            "config": config.to_dict(),
            "dataset": {
                "path": str(Path(data_path)),
                "sha256": sha256_file(data_path),
                "rows": len(df),
                "rows_after_cleaning": len(clean),
                "cleaning": cleaning,
                "splits": splits.sizes,
            },
            "feature_names": preprocessor.feature_columns,
            "classes": preprocessor.classes,
            "cv_folds": folds,
            "models": list(trained),
            "lp_enose_compatible": not problems,
            "lp_enose_problems": problems,
            "environment": environment_info(),
        },
        run_dir / "run.json",
    )
    save_json({"run_id": run_id}, models_root / "latest.json")
    logger.info("Run %s saved to %s", run_id, run_dir)

    result = TrainingResult(run_id=run_id, run_dir=run_dir, preprocessor=preprocessor, models=trained)
    if evaluate:
        from odorclf.evaluate import evaluate_run

        result.leaderboard = evaluate_run(run_dir, config, reports_dir)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``odorclf train``."""
    parser = argparse.ArgumentParser(description="Train and compare odor classifiers.")
    parser.add_argument("--config", default=None, help="TOML configuration file")
    parser.add_argument("--data", required=True, help="CSV or Parquet dataset")
    parser.add_argument("--models", nargs="+", default=None, help="subset of registry model names")
    parser.add_argument("--run-id", default=None, help="explicit run identifier")
    parser.add_argument("--no-evaluate", action="store_true", help="skip leaderboard/report generation")
    args = parser.parse_args(argv)
    configure_logging()
    overrides = {"models": args.models} if args.models else None
    config = load_config(args.config, overrides)
    result = train_models(config, args.data, args.run_id, evaluate=not args.no_evaluate)
    print(f"run: {result.run_dir}")
    if result.leaderboard is not None:
        print(
            result.leaderboard[["rank", "model", "cv_score_mean", "val_f1_macro", "test_f1_macro"]].to_string(
                index=False
            )
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
