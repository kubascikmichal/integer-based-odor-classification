"""Inference API: single and batch prediction, engines, validation and integrity."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import odorclf.inference as inference
from odorclf.inference import BundleIntegrityError, OdorClassifier
from odorclf.lp_enose import FEATURE_NAMES
from odorclf.preprocessing import FeatureValidationError

FRESH = [100, 101, 99, 2300, 5000, 101000]
TOILET = [62, 45, 55, 2400, 5600, 101000]


@pytest.fixture(scope="module")
def bundle(exported_bundle) -> Path:  # type: ignore[no-untyped-def]
    return exported_bundle[1].bundle_dir


def test_single_prediction(bundle: Path) -> None:
    model = inference.load_model(bundle)
    result = inference.predict(FRESH)
    assert set(result) == {"class", "confidence", "probabilities"}
    assert result["class"] == "fresh"
    assert set(result["probabilities"]) == {"fresh", "toilet"}
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert result["confidence"] == pytest.approx(max(result["probabilities"].values()))
    assert inference.predict(TOILET)["class"] == "toilet"
    assert inference.predict_proba(FRESH) == result["probabilities"]
    assert model.predict(np.array(FRESH)) == result


def test_batch_prediction(bundle: Path, lp_dataset: pd.DataFrame) -> None:
    inference.load_model(bundle)
    rows = lp_dataset.head(50)
    by_matrix = inference.predict_batch(rows[list(FEATURE_NAMES)].to_numpy())
    by_frame = inference.predict_batch(rows)
    by_dicts = inference.predict_batch(rows.to_dict(orient="records"))
    assert by_matrix == by_frame == by_dicts
    assert len(by_matrix) == 50
    accuracy = np.mean([r["class"] == lbl for r, lbl in zip(by_matrix, rows["label"], strict=True)])
    assert accuracy > 0.8


def test_dict_input_and_missing_value_imputation(bundle: Path) -> None:
    model = OdorClassifier(bundle)
    as_dict = dict(zip(FEATURE_NAMES, FRESH, strict=True))
    assert model.predict(as_dict) == model.predict(FRESH)
    with_missing = [*FRESH[:3], None, *FRESH[4:]]
    assert model.predict(with_missing)["class"] in ("fresh", "toilet")
    assert model.predict([float(v) for v in FRESH]) == model.predict(FRESH)


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ([1, 2, 3], "Expected 6"),
        ([100.5, 100, 100, 2300, 5000, 101000], "integer"),
        (["a", 100, 100, 2300, 5000, 101000], "integer"),
        ([True, 100, 100, 2300, 5000, 101000], "integer"),
        ("100,100", "sequence"),
        ({"gas_ratio_0": 1}, "Missing features"),
    ],
)
def test_input_validation(bundle: Path, values: object, match: str) -> None:
    model = OdorClassifier(bundle)
    with pytest.raises(FeatureValidationError, match=match):
        model.predict(values)


def test_empty_batch_rejected(bundle: Path) -> None:
    with pytest.raises(FeatureValidationError, match="No samples"):
        OdorClassifier(bundle).predict_batch([])


def test_out_of_range_warning(bundle: Path, caplog: pytest.LogCaptureFixture) -> None:
    import logging

    logger = logging.getLogger("odorclf")
    logger.propagate = True
    try:
        OdorClassifier(bundle).predict([100, 100, 100, 9000, 5000, 101000])
    finally:
        logger.propagate = False
    assert "outside the training range" in caplog.text


@pytest.mark.parametrize("backend", ["centroid", "knn", "rf", None])
def test_firmware_engine(bundle: Path, backend: str | None) -> None:
    model = OdorClassifier(bundle, engine="firmware", firmware_backend=backend)
    assert model.firmware_backend in ("centroid", "knn", "rf")
    fresh, toilet = model.predict_batch([FRESH, TOILET])
    assert fresh["class"] == "fresh" and toilet["class"] == "toilet"
    assert toilet["confidence"] > 0.5
    info = model.get_model_info()
    assert info["engine"] == "firmware" and info["model"] == f"lp_{model.firmware_backend}"
    with pytest.raises(FeatureValidationError, match="missing values"):
        model.predict([None, *FRESH[1:]])


def test_get_model_info(bundle: Path) -> None:
    inference.load_model(bundle)
    info = inference.get_model_info()
    assert info["feature_names"] == list(FEATURE_NAMES)
    assert info["classes"] == ["fresh", "toilet"] and info["n_features"] == 6
    assert info["engine"] == "python" and info["lp_enose"]["header_path"] == "main/lp_core/model_params.h"


def test_integrity_check_blocks_tampered_bundle(bundle: Path, tmp_path: Path) -> None:
    copy = tmp_path / "bundle"
    shutil.copytree(bundle, copy)
    (copy / "model" / "model.joblib").write_bytes(b"not a model")
    with pytest.raises(BundleIntegrityError):
        OdorClassifier(copy)


def test_bundle_resolution_and_errors(bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exports = bundle.parent
    assert inference.resolve_bundle(None, exports) == bundle
    assert inference.resolve_bundle("latest", exports) == bundle
    with pytest.raises(FileNotFoundError, match="latest.json"):
        inference.resolve_bundle(None, tmp_path)
    with pytest.raises(FileNotFoundError, match="metadata.json"):
        inference.resolve_bundle(tmp_path)
    with pytest.raises(ValueError, match="engine"):
        OdorClassifier(bundle, engine="tflite")
    with pytest.raises(ValueError, match="not trained"):
        OdorClassifier(bundle, engine="firmware", firmware_backend="svm")
    bare = tmp_path / "bare"
    shutil.copytree(bundle, bare)
    (bare / "model" / "model.joblib").unlink()
    shutil.rmtree(bare / "lp_enose")
    with pytest.raises(FileNotFoundError, match="joblib"):
        OdorClassifier(bare, verify_integrity=False)
    with pytest.raises(FileNotFoundError, match="lp_enose"):
        OdorClassifier(bare, engine="firmware", verify_integrity=False)
    monkeypatch.chdir(exports.parent)
    monkeypatch.setattr(inference, "_DEFAULT", None)
    assert inference.predict(FRESH)["class"] == "fresh"  # lazily loads exports/latest.json


def test_cli_predict(bundle: Path, lp_csv: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert inference.main(["--bundle", str(bundle), *map(str, FRESH)]) == 0
    assert json.loads(capsys.readouterr().out)["class"] == "fresh"
    assert inference.main(["--bundle", str(bundle), "--info"]) == 0
    assert json.loads(capsys.readouterr().out)["n_features"] == 6
    assert (
        inference.main(["--bundle", str(bundle), "--engine", "firmware", "--backend", "rf", "--input", str(lp_csv)])
        == 0
    )
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == len(pd.read_csv(lp_csv))
    with pytest.raises(SystemExit):
        inference.main(["--bundle", str(bundle)])
