"""Export bundles: integrity, metadata and LP-enose header correctness."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import joblib
import numpy as np
import pytest

from odorclf.export import ExportError, export_run, verify_bundle
from odorclf.export import main as export_main
from odorclf.lp_enose import FEATURE_NAMES, HEADER_RELATIVE_PATH, FirmwareEmulator, FirmwareModelParams

from .conftest import make_config

EXPECTED_FILES = {
    f"lp_enose/{HEADER_RELATIVE_PATH}",
    "lp_enose/model_params.json",
    "model/model.joblib",
    "model/model.pkl",
    "model/preprocessor.joblib",
    "model/label_encoder.joblib",
    "metadata.json",
    "config.json",
    "class_mapping.json",
    "feature_spec.json",
    "version.json",
    "manifest.json",
    "DEPLOY.md",
}


def test_bundle_layout_mirrors_lp_enose(exported_bundle) -> None:  # type: ignore[no-untyped-def]
    _, result = exported_bundle
    files = {p.relative_to(result.bundle_dir).as_posix() for p in result.bundle_dir.rglob("*") if p.is_file()}
    assert files >= EXPECTED_FILES
    header = (result.bundle_dir / "lp_enose" / HEADER_RELATIVE_PATH).read_text()
    assert "PLACEHOLDER" not in header  # all three backends trained
    assert "recommended backend: BME690_CLASSIFIER_" in header


def test_export_integrity(exported_bundle) -> None:  # type: ignore[no-untyped-def]
    _, result = exported_bundle
    assert verify_bundle(result.bundle_dir) == []
    manifest = json.loads((result.bundle_dir / "manifest.json").read_text())
    assert "manifest.json" not in manifest["files"]
    assert set(manifest["files"]) >= EXPECTED_FILES - {"manifest.json"}
    a = joblib.load(result.bundle_dir / "model" / "model.joblib")
    with (result.bundle_dir / "model" / "model.pkl").open("rb") as fh:
        b = pickle.load(fh)  # noqa: S301 - bundle produced by this test
    x = np.array([[100, 100, 100, 2300, 5000, 101000]])
    assert a.predict(x).tolist() == b.predict(x).tolist()


def test_metadata_validation(exported_bundle) -> None:  # type: ignore[no-untyped-def]
    _, result = exported_bundle
    root = result.bundle_dir
    meta = json.loads((root / "metadata.json").read_text())
    assert meta["model"]["name"] == result.model_name
    assert meta["classes"] == ["fresh", "toilet"]
    assert meta["class_mapping"] == {"fresh": 0, "toilet": 1}
    assert meta["feature_names"] == list(FEATURE_NAMES)
    assert meta["lp_enose"]["label_mapping"] == {"fresh": 0, "toilet": 1}
    assert set(meta["lp_enose"]["backends"]) == {"centroid", "knn", "rf"}
    assert len(meta["example_input"]) == 6
    spec = json.loads((root / "feature_spec.json").read_text())
    assert spec["feature_order"] == {n: i for i, n in enumerate(FEATURE_NAMES)}
    assert spec["lp_enose_layout"] is True and spec["dtype"] == "int64"
    mapping = json.loads((root / "class_mapping.json").read_text())
    assert mapping["lp_enose"] == {"fresh": 0, "toilet": 1}
    version = json.loads((root / "version.json").read_text())
    assert version["bundle_schema"] == "1.0" and "scikit-learn" in version["environment"]
    config = json.loads((root / "config.json").read_text())
    assert config["lp_enose"]["knn_max_examples"] == 16
    assert "cp lp_enose/main/lp_core/model_params.h" in (root / "DEPLOY.md").read_text()


def test_firmware_parity_verified(exported_bundle) -> None:  # type: ignore[no-untyped-def]
    _, result = exported_bundle
    statuses = {p.backend: p.status for p in result.parity}
    assert set(statuses) == {"centroid", "knn", "rf"}
    assert set(statuses.values()) <= {"verified", "skipped"}
    if "verified" in statuses.values():
        assert all(p.mismatches == 0 and p.samples > 0 for p in result.parity)


def test_json_tables_reproduce_trained_models(exported_bundle, trained_run) -> None:  # type: ignore[no-untyped-def]
    _, result = exported_bundle
    _, training = trained_run
    params = FirmwareModelParams.from_dict(json.loads((result.bundle_dir / "lp_enose/model_params.json").read_text()))
    emulator = FirmwareEmulator(params)
    from odorclf.evaluate import load_run

    data = load_run(training.run_dir)
    x, _ = data.xy("test")
    for backend, name in (("centroid", "lp_centroid"), ("knn", "lp_knn"), ("rf", "lp_rf")):
        assert emulator.classify(x, backend).tolist() == data.models[name].predict(x).tolist()


def test_onnx_export_matches_sklearn(trained_run, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("skl2onnx")
    ort = pytest.importorskip("onnxruntime")
    config, training = trained_run
    result = export_run(training.run_dir, config, "logistic_regression", ["onnx", "joblib"], tmp_path / "onnx")
    assert "model.onnx" in result.files and "lp_enose" not in result.skipped
    assert (tmp_path / "onnx" / "model" / "scaler.joblib").is_file()
    session = ort.InferenceSession(str(result.files["model.onnx"]), providers=["CPUExecutionProvider"])
    x = np.array([[100, 100, 100, 2300, 5000, 101000], [55, 40, 50, 2400, 5600, 101000]], dtype=np.float32)
    labels, proba = session.run(None, {"sensor_values": x})
    model = joblib.load(result.files["model.joblib"])
    assert labels.tolist() == model.predict(x.astype(np.int64)).tolist()
    assert np.allclose(proba, model.predict_proba(x.astype(np.int64)), atol=1e-4)
    meta = json.loads((tmp_path / "onnx" / "metadata.json").read_text())
    assert meta["onnx"].startswith("label agreement 1.0000")


def test_onnx_skipped_for_firmware_models(trained_run, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    config, training = trained_run
    result = export_run(training.run_dir, config, "lp_rf", ["onnx", "joblib"], tmp_path / "fw")
    assert "onnx" in result.skipped and "model.onnx" not in result.files


def test_unknown_model_rejected(trained_run, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    config, training = trained_run
    with pytest.raises(ExportError, match="not in run"):
        export_run(training.run_dir, config, "svm", None, tmp_path / "x")


def test_incompatible_run_strict_and_lenient(generic_df, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from odorclf.train import train_models

    data = tmp_path / "generic.csv"
    generic_df.to_csv(data, index=False)
    config = make_config(tmp_path, target_column="odor", feature_columns=None, models=["logistic_regression"])
    result = train_models(config, data, run_id="generic")
    with pytest.raises(ExportError, match="LP-enose export failed"):
        export_run(result.run_dir, config, formats=["lp_enose", "joblib"])
    lenient = make_config(tmp_path, target_column="odor", feature_columns=None, lp_enose={"strict": False})
    bundle = export_run(result.run_dir, lenient, formats=["lp_enose", "joblib"])
    assert "lp_enose" in bundle.skipped and "model_params.h" not in bundle.files
    meta = json.loads((bundle.bundle_dir / "metadata.json").read_text())
    assert meta["lp_enose"] is None and "binary" in meta["lp_enose_skipped"]
    assert "Not exported" in (bundle.bundle_dir / "DEPLOY.md").read_text()


def test_rf_only_run_exports_placeholders(lp_csv: Path, tmp_path: Path) -> None:
    from odorclf.train import train_models

    config = make_config(tmp_path, models=["lp_rf"], learning_curve=False)
    result = train_models(config, lp_csv, run_id="rf-only")
    bundle = export_run(result.run_dir, config, formats=["lp_enose"])
    header = bundle.files["model_params.h"].read_text()
    assert "BME690_KNN_NUM_EXAMPLES 0" in header and "PLACEHOLDER" in header
    assert "BME690_RF_NUM_TREES 5" in header


def test_tampered_bundle_detected(exported_bundle, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    import shutil

    _, result = exported_bundle
    copy = tmp_path / "copy"
    shutil.copytree(result.bundle_dir, copy)
    (copy / "model" / "model.pkl").write_bytes(b"evil")
    (copy / "DEPLOY.md").unlink()
    problems = verify_bundle(copy)
    assert "modified: model/model.pkl" in problems and "missing: DEPLOY.md" in problems


def test_cli_export_installs_into_checkout(trained_run, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:  # type: ignore[no-untyped-def]
    config, training = trained_run
    checkout = tmp_path / "LP-enose"
    (checkout / "main" / "lp_core").mkdir(parents=True)
    cfg_path = tmp_path / "cfg.toml"
    exports = config.output_directories.resolve("exports").as_posix()
    cfg_path.write_text(
        f'[output_directories]\nexports = "{exports}"\nmodels = "{training.run_dir.parent.as_posix()}"\n'
    )
    out_dir = str(tmp_path / "bundle")
    code = export_main(["--config", str(cfg_path), "--run", str(training.run_dir), "--formats", "lp_enose", "joblib",
                        "--output", out_dir, "--lp-enose-dir", str(checkout)])  # fmt: skip
    assert code == 0
    out = capsys.readouterr().out
    assert "installed:" in out and "firmware parity" in out
    assert (checkout / HEADER_RELATIVE_PATH).read_text().startswith("#pragma once")
    with pytest.raises(ExportError, match="does not exist"):
        export_main(["--config", str(cfg_path), "--run", str(training.run_dir), "--formats", "lp_enose",
                     "--output", out_dir, "--lp-enose-dir", str(tmp_path / "missing")])  # fmt: skip
    with pytest.raises(ExportError, match="No LP-enose header"):
        export_main(["--config", str(cfg_path), "--run", str(training.run_dir), "--formats", "joblib",
                     "--output", out_dir, "--lp-enose-dir", str(checkout)])  # fmt: skip
