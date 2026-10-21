"""Deployment bundles: LP-enose firmware header (default) plus host-side artifacts.

``odorclf export --run latest`` writes ``exports/<run_id>/``::

    lp_enose/main/lp_core/model_params.h   drop-in file for the LP-enose repository
    lp_enose/model_params.json             same integer tables as JSON (firmware emulator input)
    model/model.joblib                     selected host model (Pipeline)
    model/model.pkl                        same, plain pickle
    model/model.onnx                       when the estimator is convertible
    model/preprocessor.joblib              feature validation/imputation/label encoding
    model/label_encoder.joblib
    model/scaler.joblib                    only when the pipeline scales features
    metadata.json  config.json  class_mapping.json  feature_spec.json  version.json
    manifest.json                          SHA-256 of every file (checked by the inference API)
    DEPLOY.md                              copy/build instructions

The ``lp_enose/`` subtree mirrors the LP-enose repository layout, so deploying
is a single copy of ``model_params.h`` into the firmware checkout.
"""

from __future__ import annotations

import argparse
import pickle
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from odorclf import __version__
from odorclf.config import Config, load_config
from odorclf.evaluate import RunData, load_run, resolve_run_dir
from odorclf.lp_enose import (
    BACKEND_MACROS,
    BACKENDS,
    FEATURE_NAMES,
    FEATURE_UNITS,
    HEADER_RELATIVE_PATH,
    LP_ENOSE_IDF_VERSION,
    LP_ENOSE_REFERENCE_COMMIT,
    LP_ENOSE_REPOSITORY,
    FirmwareEmulator,
    FirmwareModelParams,
    ParityReport,
    check_compatibility,
    render_model_params_header,
    verify_header_with_compiler,
)
from odorclf.model_registry import FIRMWARE_MODELS, REGISTRY
from odorclf.utils import (
    configure_logging,
    ensure_dir,
    environment_info,
    get_logger,
    load_json,
    save_json,
    sha256_file,
    utc_timestamp,
)

logger = get_logger(__name__)

BUNDLE_SCHEMA_VERSION = "1.0"
MANIFEST_NAME = "manifest.json"


class ExportError(RuntimeError):
    """Raised when a requested export cannot be produced."""


@dataclass
class ExportResult:
    """Outcome of :func:`export_run`."""

    bundle_dir: Path
    model_name: str
    files: dict[str, Path] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    parity: list[ParityReport] = field(default_factory=list)


# ---------------------------------------------------------------------------
# LP-enose
# ---------------------------------------------------------------------------


def collect_firmware_params(data: RunData, config: Config) -> FirmwareModelParams:
    """Gather the trained firmware models of a run into one parameter set.

    All range-normalised backends must share the same ``bme690_feature_range``
    table, as the header has only one.

    Raises:
        ExportError: If no firmware model was trained or ranges disagree.
    """
    check_compatibility(
        data.preprocessor.feature_columns or [], data.preprocessor.classes,
        config.lp_enose.negative_class, config.lp_enose.positive_class,
    )  # fmt: skip
    trained = {b: data.models[n].steps[-1][1] for b, n in FIRMWARE_MODELS.items() if n in data.models}
    if not trained:
        raise ExportError("The run contains no LP-enose firmware models (lp_centroid, lp_knn, lp_rf)")
    ranges: tuple[list[int], list[int]] | None = None
    for backend in ("centroid", "knn"):
        if backend in trained:
            clf = trained[backend]
            current = ([int(v) for v in clf.feature_min_], [int(v) for v in clf.feature_max_])
            if ranges is not None and current != ranges:
                raise ExportError("Centroid and KNN were trained with different feature ranges")
            ranges = current
    if ranges is None:  # RF only: ranges are unused by the firmware but must be valid
        x_train, _ = data.xy("train")
        ranges = ([int(v) for v in x_train.min(axis=0)], [int(v) for v in x_train.max(axis=0)])
    board = {row["model"]: row for row in data.run_info.get("leaderboard", [])}
    scores = {
        b: f"val F1 {board[n]['val_f1_macro']:.4f}, test F1 {board[n]['test_f1_macro']:.4f}"
        for b, n in FIRMWARE_MODELS.items()
        if n in board and board[n].get("val_f1_macro") is not None and board[n].get("test_f1_macro") is not None
    }
    metadata = {
        "generator": f"odorclf {__version__}",
        "run_id": data.run_info["run_id"],
        "generated_at": utc_timestamp(),
        "dataset": Path(data.run_info["dataset"]["path"]).name,
        "dataset_sha256": data.run_info["dataset"]["sha256"],
        "training_rows": data.run_info["dataset"]["splits"]["train"],
        "negative_class": config.lp_enose.negative_class,
        "positive_class": config.lp_enose.positive_class,
        "backend_scores": scores,
    }
    if data.run_info.get("recommended_firmware_backend"):
        metadata["recommended_backend"] = data.run_info["recommended_firmware_backend"]
    return FirmwareModelParams(
        feature_min=ranges[0],
        feature_max=ranges[1],
        centroid=trained["centroid"].firmware_params() if "centroid" in trained else None,
        knn=trained["knn"].firmware_params() if "knn" in trained else None,
        rf=trained["rf"].firmware_params() if "rf" in trained else None,
        metadata=metadata,
    )


def export_lp_enose(
    data: RunData, config: Config, bundle_dir: Path
) -> tuple[dict[str, Path], FirmwareModelParams, list[ParityReport]]:
    """Write ``lp_enose/main/lp_core/model_params.h`` and verify it.

    Verification has two layers:

    1. the emulator built from the exported tables must reproduce every firmware
       model's predictions on the validation and test splits;
    2. if a C compiler and the LP-enose sources are available, the header is
       compiled with the firmware's own ``classify()`` and must agree too.

    Raises:
        ExportError: On any disagreement.
    """
    params = collect_firmware_params(data, config)
    header = render_model_params_header(params)
    header_path = bundle_dir / "lp_enose" / HEADER_RELATIVE_PATH
    ensure_dir(header_path.parent)
    header_path.write_text(header, encoding="utf-8")
    json_path = save_json(params.to_dict(), bundle_dir / "lp_enose" / "model_params.json")

    frames = [data.splits[s] for s in ("validation", "test") if not data.splits[s].empty]
    x = np.vstack([data.preprocessor.transform_features(f) for f in frames])
    emulator = FirmwareEmulator(params)
    expected: dict[str, np.ndarray] = {}
    for backend in params.available_backends():
        model = data.models[FIRMWARE_MODELS[backend]]
        want = model.predict(x)  # models are trained on encoded labels: 0 = negative, 1 = positive
        got = emulator.classify(x, backend)
        if not np.array_equal(got, want):
            raise ExportError(f"Exported {backend} tables do not reproduce the trained model")
        expected[backend] = got

    parity: list[ParityReport] = []
    if config.lp_enose.verify_with_compiler:
        parity = verify_header_with_compiler(header, x, expected, config.lp_enose.firmware_source_dir)
        failed = [p for p in parity if p.status == "mismatch"]
        if failed:
            raise ExportError(
                "Firmware parity check failed: " + "; ".join(f"{p.backend}: {p.detail or p.mismatches}" for p in failed)
            )
        for report in parity:
            logger.info(
                "LP-enose %s parity: %s (%d samples) %s", report.backend, report.status, report.samples, report.detail
            )
    return {"model_params.h": header_path, "model_params.json": json_path}, params, parity


# ---------------------------------------------------------------------------
# Host-side formats
# ---------------------------------------------------------------------------


def export_onnx(model: Any, n_features: int, path: Path) -> Path:
    """Convert a scikit-learn pipeline to ONNX.

    The graph input is ``sensor_values`` (float32, ``[batch, n_features]``);
    integer sensor values are exactly representable up to 2**24. Outputs are
    ``label`` (class index) and ``probabilities``.

    Raises:
        ExportError: If skl2onnx is missing or cannot convert the estimator.
    """
    try:
        from skl2onnx import to_onnx
        from skl2onnx.common.data_types import FloatTensorType
        from sklearn.pipeline import Pipeline
    except ImportError as exc:
        raise ExportError("skl2onnx is not installed") from exc
    steps = [(n, s) for n, s in model.steps if s != "passthrough"] if hasattr(model, "steps") else [("clf", model)]
    convertible = steps[0][1] if len(steps) == 1 else Pipeline(steps)
    try:
        onx = to_onnx(
            convertible,
            initial_types=[("sensor_values", FloatTensorType([None, n_features]))],
            options={id(steps[-1][1]): {"zipmap": False}},
            target_opset={"": 17, "ai.onnx.ml": 3},
        )
    except Exception as exc:  # skl2onnx raises many unrelated exception types
        summary = str(exc).splitlines()[0].split(" and attributes=")[0][:200] if str(exc) else type(exc).__name__
        raise ExportError(f"ONNX conversion failed for {type(steps[-1][1]).__name__}: {summary}") from exc
    path.write_bytes(onx.SerializeToString())
    return path


def verify_onnx(path: Path, model: Any, x: np.ndarray) -> str:
    """Compare ONNX Runtime predictions with the scikit-learn model."""
    try:
        import onnxruntime as ort
    except ImportError:
        return "skipped: onnxruntime not installed"
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    labels = session.run(None, {"sensor_values": x.astype(np.float32)})[0]
    agreement = float(np.mean(np.asarray(labels).ravel() == model.predict(x)))
    return f"label agreement {agreement:.4f} on {len(x)} samples"


def _deploy_markdown(meta: dict[str, Any]) -> str:
    lp = meta.get("lp_enose")
    lines = [
        f"# Deployment bundle `{meta['bundle']}`",
        "",
        f"Generated {meta['created_at']} by odorclf {meta['version']['odorclf']} from run `{meta['run_id']}`.",
        "",
        "## LP-enose (ESP32-C6 LP core)",
        "",
    ]
    if lp:
        recommended = lp.get("recommended_backend")
        lines += [
            "```bash",
            f"cp lp_enose/{HEADER_RELATIVE_PATH} /path/to/LP-enose/{HEADER_RELATIVE_PATH}",
            "```",
            "",
            "In `main/lp_core/bme690_shared_config.h` enable `BME690_MODE_PRODUCTION` and exactly one backend:",
            "",
            *[
                f"- `{BACKEND_MACROS[b]}` - {'trained' if b in lp['backends'] else 'placeholder (always fresh)'}"
                + (" **(recommended)**" if b == recommended else "")
                for b in BACKENDS
            ],
            "",
            "Then build and flash as usual (`idf.py build flash monitor`, ESP-IDF "
            f"{LP_ENOSE_IDF_VERSION}). Firmware parity: "
            + ", ".join(f"{p['backend']}={p['status']}" for p in lp.get("parity", [])),
        ]
    else:
        lines.append(f"Not exported: {meta.get('lp_enose_skipped', 'not requested')}")
    lines += [
        "",
        "## Python",
        "",
        "```python",
        "from odorclf.inference import load_model, predict",
        f'load_model("{meta["bundle_path"]}")',
        f"predict({meta['example_input']})",
        "```",
        "",
    ]
    return "\n".join(lines)


def write_manifest(bundle_dir: Path) -> Path:
    """Record SHA-256 and size of every file in the bundle."""
    files = {
        p.relative_to(bundle_dir).as_posix(): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        for p in sorted(bundle_dir.rglob("*"))
        if p.is_file() and p.name != MANIFEST_NAME
    }
    return save_json({"schema_version": BUNDLE_SCHEMA_VERSION, "files": files}, bundle_dir / MANIFEST_NAME)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def export_run(
    run_dir: str | Path,
    config: Config,
    model_name: str = "best",
    formats: Sequence[str] | None = None,
    output_dir: str | Path | None = None,
) -> ExportResult:
    """Export a trained run as a self-contained deployment bundle.

    Args:
        run_dir: Training run directory.
        config: Configuration (export formats, LP-enose settings, output paths).
        model_name: Host model to package (``"best"`` = top of the leaderboard).
        formats: Subset of ``lp_enose``/``joblib``/``pickle``/``onnx``
            (default: ``config.export_format``).
        output_dir: Bundle directory (default: ``exports/<run_id>``).

    Raises:
        ExportError: When the model is unknown, LP-enose export fails in strict
            mode, or verification fails.
    """
    data = load_run(run_dir)
    formats = list(formats or config.export_format)
    if model_name == "best":
        model_name = data.run_info.get("best_model") or next(iter(data.models))
    if model_name not in data.models:
        raise ExportError(f"Model {model_name!r} not in run; available: {sorted(data.models)}")
    model = data.models[model_name]
    exports_root = ensure_dir(config.output_directories.resolve("exports"))
    bundle_dir = Path(output_dir) if output_dir else exports_root / data.run_info["run_id"]
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    model_dir = ensure_dir(bundle_dir / "model")
    result = ExportResult(bundle_dir=bundle_dir, model_name=model_name)
    pre = data.preprocessor
    n_features = len(pre.feature_columns or [])

    lp_meta: dict[str, Any] | None = None
    if "lp_enose" in formats:
        try:
            files, params, parity = export_lp_enose(data, config, bundle_dir)
            result.files.update(files)
            result.parity = parity
            lp_meta = {
                "repository": LP_ENOSE_REPOSITORY,
                "reference_commit": LP_ENOSE_REFERENCE_COMMIT,
                "esp_idf": LP_ENOSE_IDF_VERSION,
                "header_path": HEADER_RELATIVE_PATH,
                "backends": params.available_backends(),
                "recommended_backend": params.metadata.get("recommended_backend"),
                "flash_bytes": params.flash_bytes(),
                "label_mapping": {config.lp_enose.negative_class: 0, config.lp_enose.positive_class: 1},
                "parity": [p.to_dict() for p in parity],
            }
        except (ExportError, ValueError) as exc:
            if config.lp_enose.strict:
                raise ExportError(f"LP-enose export failed: {exc}") from exc
            result.skipped["lp_enose"] = str(exc)
            logger.warning("LP-enose export skipped: %s", exc)

    if "joblib" in formats:
        result.files["model.joblib"] = Path(joblib.dump(model, model_dir / "model.joblib")[0])
    if "pickle" in formats:
        with (model_dir / "model.pkl").open("wb") as fh:
            pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
        result.files["model.pkl"] = model_dir / "model.pkl"
    onnx_status = "not requested"
    if "onnx" in formats:
        spec = REGISTRY.get(model_name)
        if spec is not None and not spec.onnx_supported:
            result.skipped["onnx"] = f"{model_name} is not convertible by skl2onnx"
        else:
            try:
                result.files["model.onnx"] = export_onnx(model, n_features, model_dir / "model.onnx")
                x_check = pre.transform_features(data.splits["test"])
                onnx_status = verify_onnx(model_dir / "model.onnx", model, x_check)
            except ExportError as exc:
                result.skipped["onnx"] = str(exc)
        if "onnx" in result.skipped:
            onnx_status = f"skipped: {result.skipped['onnx']}"
            logger.warning("ONNX export skipped: %s", result.skipped["onnx"])

    result.files["preprocessor.joblib"] = pre.save(model_dir / "preprocessor.joblib")
    result.files["label_encoder.joblib"] = Path(joblib.dump(pre.label_encoder, model_dir / "label_encoder.joblib")[0])
    scaler = model.steps[0][1] if hasattr(model, "steps") else "passthrough"
    if scaler != "passthrough":
        result.files["scaler.joblib"] = Path(joblib.dump(scaler, model_dir / "scaler.joblib")[0])

    board = {row["model"]: row for row in data.run_info.get("leaderboard", [])}
    pre_meta = pre.to_metadata()
    feature_spec = {
        "feature_names": pre.feature_columns,
        "feature_order": pre_meta["feature_order"],
        "dtype": "int64",
        "n_features": n_features,
        "missing_value_strategy": pre.missing_value_strategy,
        "fill_values": pre.fill_values_,
        "training_ranges": pre.feature_ranges_,
        "units": {n: FEATURE_UNITS.get(n, "raw sensor units") for n in pre.feature_columns or []},
        "lp_enose_layout": list(pre.feature_columns or []) == list(FEATURE_NAMES),
    }
    version = {
        "bundle_schema": BUNDLE_SCHEMA_VERSION,
        "odorclf": __version__,
        "run_id": data.run_info["run_id"],
        "created_at": utc_timestamp(),
        "environment": environment_info(),
    }
    example = [int(v) for v in pre.transform_features(data.splits["test"].head(1))[0]]
    metadata = {
        "bundle": bundle_dir.name,
        "bundle_path": bundle_dir.as_posix(),
        "created_at": version["created_at"],
        "run_id": data.run_info["run_id"],
        "model": {
            "name": model_name,
            "display_name": REGISTRY[model_name].display_name if model_name in REGISTRY else model_name,
            "estimator": type(model.steps[-1][1]).__name__,
            "firmware_backend": REGISTRY[model_name].firmware_backend if model_name in REGISTRY else None,
            "scaler": None if scaler == "passthrough" else type(scaler).__name__,
            "metrics": {
                k: board.get(model_name, {}).get(k)
                for k in (
                    "cv_score_mean",
                    "val_f1_macro",
                    "val_accuracy",
                    "test_f1_macro",
                    "test_accuracy",
                    "test_balanced_accuracy",
                    "test_roc_auc",
                    "model_size_bytes",
                    "batch_us_per_sample",
                )
            },  # fmt: skip
        },
        "classes": pre.classes,
        "class_mapping": pre.label_encoder.mapping(),
        "feature_names": pre.feature_columns,
        "preprocessing": pre_meta,
        "dataset": data.run_info["dataset"],
        "formats": sorted(result.files),
        "skipped": result.skipped,
        "onnx": onnx_status,
        "lp_enose": lp_meta,
        "lp_enose_skipped": result.skipped.get("lp_enose"),
        "example_input": example,
        "version": version,
    }
    for name, payload in (
        ("metadata.json", metadata),
        ("config.json", config.to_dict()),
        ("class_mapping.json", {"classes": pre.classes, "mapping": pre.label_encoder.mapping(),
                                "lp_enose": lp_meta["label_mapping"] if lp_meta else None}),
        ("feature_spec.json", feature_spec),
        ("version.json", version),
    ):  # fmt: skip
        result.files[name] = save_json(payload, bundle_dir / name)
    (bundle_dir / "DEPLOY.md").write_text(_deploy_markdown(metadata), encoding="utf-8")
    result.files["DEPLOY.md"] = bundle_dir / "DEPLOY.md"
    result.files[MANIFEST_NAME] = write_manifest(bundle_dir)
    if output_dir is None:
        save_json({"bundle": bundle_dir.name}, exports_root / "latest.json")
    logger.info("Exported %s to %s (%s)", model_name, bundle_dir, ", ".join(sorted(result.files)))
    return result


def verify_bundle(bundle_dir: str | Path) -> list[str]:
    """Return files whose SHA-256 differs from (or is missing in) the manifest."""
    root = Path(bundle_dir)
    manifest = load_json(root / MANIFEST_NAME)
    problems = []
    for rel, info in manifest["files"].items():
        path = root / rel
        if not path.is_file():
            problems.append(f"missing: {rel}")
        elif sha256_file(path) != info["sha256"]:
            problems.append(f"modified: {rel}")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``odorclf export``."""
    parser = argparse.ArgumentParser(description="Export a trained run as a deployment bundle.")
    parser.add_argument("--config", default=None, help="TOML configuration file")
    parser.add_argument("--run", default=None, help="run directory (default: latest)")
    parser.add_argument("--model", default="best", help="model to package (default: leaderboard winner)")
    parser.add_argument("--formats", nargs="+", default=None, choices=["lp_enose", "joblib", "pickle", "onnx"])
    parser.add_argument("--output", default=None, help="bundle directory (default: exports/<run_id>)")
    parser.add_argument("--lp-enose-dir", default=None, help="copy model_params.h into this LP-enose checkout")
    args = parser.parse_args(argv)
    configure_logging()
    config = load_config(args.config)
    run_dir = resolve_run_dir(args.run, config.output_directories.resolve("models"))
    result = export_run(run_dir, config, args.model, args.formats, args.output)
    print(f"bundle: {result.bundle_dir}")
    for name, path in sorted(result.files.items()):
        print(f"  {name:22s} {path}")
    for name, reason in result.skipped.items():
        print(f"  skipped {name}: {reason}")
    for report in result.parity:
        print(f"  firmware parity [{report.backend}]: {report.status} ({report.samples} samples) {report.detail}")
    if args.lp_enose_dir:
        if "model_params.h" not in result.files:
            raise ExportError("No LP-enose header was exported")
        target = Path(args.lp_enose_dir) / HEADER_RELATIVE_PATH
        if not target.parent.is_dir():
            raise ExportError(f"{target.parent} does not exist - is {args.lp_enose_dir} an LP-enose checkout?")
        shutil.copy2(result.files["model_params.h"], target)
        print(f"installed: {target}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
