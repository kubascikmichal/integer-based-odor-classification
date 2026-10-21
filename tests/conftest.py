"""Shared fixtures: small synthetic datasets, a fast config and one trained/exported run."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from odorclf.config import Config, load_config
from odorclf.lp_enose import FEATURE_NAMES, logs_to_dataset
from odorclf.synthetic import generate_generic_dataset, generate_lp_enose_logs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FAST_MODELS = ["logistic_regression", "random_forest", "lp_centroid", "lp_knn", "lp_rf"]


def make_config(root: Path, **overrides: object) -> Config:
    """Fast configuration writing every artifact below ``root``."""
    base: dict[str, object] = {
        "feature_columns": list(FEATURE_NAMES),
        "cross_validation_folds": 3,
        "search_iterations": 2,
        "n_jobs": 1,
        "learning_curve": False,
        "models": FAST_MODELS,
        "output_directories": {
            "data_raw": str(root / "data/raw"),
            "data_processed": str(root / "data/processed"),
            "models": str(root / "models"),
            "exports": str(root / "exports"),
            "reports": str(root / "reports"),
        },
        "lp_enose": {"firmware_source_dir": str(PROJECT_ROOT / "third_party/lp_enose")},
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = {**base[key], **value}  # type: ignore[dict-item]
        else:
            base[key] = value
    return load_config(None, base)


@pytest.fixture(scope="session")
def lp_logs(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    """Three short synthetic LP-enose LOGGING-mode captures."""
    return generate_lp_enose_logs(tmp_path_factory.mktemp("logs"), n_sessions=3, cycles_per_session=300, seed=3)


@pytest.fixture(scope="session")
def lp_dataset(lp_logs: list[Path]) -> pd.DataFrame:
    """Firmware-feature dataset parsed from :func:`lp_logs`."""
    return logs_to_dataset(lp_logs)


@pytest.fixture(scope="session")
def lp_csv(lp_dataset: pd.DataFrame, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("data") / "lp_enose_dataset.csv"
    lp_dataset.to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def generic_df() -> pd.DataFrame:
    """Multiclass dataset with missing values and duplicates."""
    return generate_generic_dataset(n_samples=400, seed=5)


@pytest.fixture(scope="session")
def trained_run(lp_csv: Path, tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    """One LP-enose run (fast models) trained and evaluated once per session."""
    from odorclf.train import train_models

    root = tmp_path_factory.mktemp("run")
    config = make_config(root)
    result = train_models(config, lp_csv, run_id="test-run")
    return config, result


@pytest.fixture(scope="session")
def exported_bundle(trained_run):  # type: ignore[no-untyped-def]
    """Export of :func:`trained_run` with every format."""
    from odorclf.export import export_run

    config, result = trained_run
    return config, export_run(result.run_dir, config)
