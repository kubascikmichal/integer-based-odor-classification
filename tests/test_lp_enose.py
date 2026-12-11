"""LP-enose contract: log parsing, firmware feature engineering, emulation and header generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from odorclf.lp_enose import (
    FEATURE_NAMES,
    CentroidParams,
    FirmwareEmulator,
    FirmwareModelParams,
    KNNParams,
    LPEnoseCompatibilityError,
    RFParams,
    c_div,
    c_div_array,
    check_compatibility,
    compatibility_problems,
    compute_firmware_features,
    extract_classifier_source,
    find_firmware_source,
    knn_classify,
    normalize_features,
    parse_log_line,
    parse_log_lines,
    render_model_params_header,
    verify_header_with_compiler,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIRMWARE = PROJECT_ROOT / "third_party/lp_enose"

LINE = (
    "seq=12 label=toilet T=23.45C H=45.67% P=1013.25hPa "
    "gas0=81200ohm(target=200C range=6 valid=1 stab=1) "
    "gas1=30100ohm(target=300C range=5 valid=1 stab=1) "
    "gas2=0ohm(target=400C range=4 valid=1 stab=0)"
)


def raw_line(seq: int, label: str, gas: tuple[int, int, int]) -> str:
    steps = zip(gas, (200, 300, 400), strict=True)
    return f"seq={seq} label={label} T=21.00C H=40.00% P=1000.00hPa " + " ".join(
        f"gas{i}={g}ohm(target={t}C range=5 valid=1 stab=1)" for i, (g, t) in enumerate(steps)
    )


# -- C semantics -------------------------------------------------------------


def test_c_division_truncates_toward_zero() -> None:
    assert c_div(7, 2) == 3
    assert c_div(-7, 2) == -3  # Python's -7 // 2 == -4
    assert c_div(7, -2) == -3
    assert c_div(-7, -2) == 3
    assert c_div_array(np.array([-7, 7, -1]), 2).tolist() == [-3, 3, 0]
    with pytest.raises(ZeroDivisionError):
        c_div(1, 0)


def test_normalize_matches_firmware_formula() -> None:
    mins, maxs = np.array([0, 100, 5]), np.array([300, 100, 15])
    x = np.array([[150, 7, 4], [-10, 100, 16], [299, 101, 10]])
    out = normalize_features(x, mins, maxs)
    # clamp, then (raw - lo) * 1000 / (hi - lo) with truncation; hi == lo -> 0
    assert out.tolist() == [[500, 0, 0], [0, 0, 1000], [996, 0, 500]]


# -- log parsing -------------------------------------------------------------


def test_parse_log_line_roundtrips_integer_units() -> None:
    row = parse_log_line("\x1b[0;32m" + LINE + "\x1b[0m")
    assert row is not None
    assert row["seq"] == 12 and row["label"] == "toilet"
    assert row["temperature_c_x100"] == 2345
    assert row["humidity_rh_x100"] == 4567
    assert row["pressure_pa"] == 101325
    assert row["gas0_ohm"] == 81200 and row["gas2_ohm"] == 0 and row["gas2_stab"] == 0


def test_parse_ignores_non_measurement_lines() -> None:
    assert parse_log_line("LP I2C initialized successfully") is None
    assert parse_log_line(LINE.split(" gas2")[0].replace("gas1", "gas3")) is None  # wrong heater steps


def test_sessions_split_on_boot_and_seq_reset() -> None:
    lines = [
        raw_line(0, "fresh", (1000, 1000, 1000)),
        raw_line(1, "fresh", (1000, 1000, 1000)),
        "Hello ESP32-C6 from lp_enose (LOGGING mode)",
        raw_line(5, "fresh", (1000, 1000, 1000)),
        raw_line(0, "fresh", (1000, 1000, 1000)),
    ]
    raw = parse_log_lines(lines, "cap")
    assert raw["session"].tolist() == ["cap-000", "cap-000", "cap-001", "cap-002"]


def test_firmware_feature_engineering_matches_lp_core() -> None:
    lines = [
        raw_line(0, "fresh", (1000, 2000, 0)),  # invalid (0 ohm): skipped, does not bootstrap
        raw_line(1, "fresh", (1000, 2000, 400)),  # first valid reading bootstraps the baselines
        raw_line(2, "toilet", (500, 1000, 400)),  # toilet: baseline frozen
        raw_line(3, "fresh", (900, 2000, 800)),  # fresh: EMA update afterwards
        raw_line(4, "fresh", (900, 2000, 800)),
    ]
    feats = compute_firmware_features(parse_log_lines(lines))
    assert feats["seq"].tolist() == [1, 2, 3, 4]
    assert feats[list(FEATURE_NAMES[:3])].values.tolist() == [
        [100, 100, 100],
        [50, 50, 100],
        [90, 100, 200],
        # baseline0 = 1000 + c_div(900 - 1000, 8) = 988 -> 900*100/988 = 91
        # baseline2 = 400 + c_div(800 - 400, 8) = 450 -> 800*100/450 = 177
        [91, 100, 177],
    ]
    assert feats["pressure_pa"].tolist() == [100000] * 4
    kept = compute_firmware_features(parse_log_lines(lines), keep_invalid=True)
    assert kept["valid"].tolist() == [False, True, True, True, True]


def test_gas_ratio_saturates() -> None:
    from odorclf.lp_enose import GAS_RATIO_MAX, gas_ratio

    assert gas_ratio(4_000_000_000, 1) == GAS_RATIO_MAX
    assert gas_ratio(500, 1000) == 50


@pytest.mark.parametrize(("mode", "expected"), [("none", 90), ("all", 94)])
def test_baseline_update_modes(mode: str, expected: int) -> None:
    lines = [raw_line(0, "fresh", (1000, 1000, 1000)), raw_line(1, "toilet", (600, 600, 600)),
             raw_line(2, "fresh", (900, 900, 900))]  # fmt: skip
    feats = compute_firmware_features(parse_log_lines(lines), baseline_update=mode)
    # "none": baseline stays 1000 -> 90; "all": 1000 + c_div(600 - 1000, 8) = 950 -> 900*100/950 = 94
    assert feats["gas_ratio_0"].iloc[2] == expected


def test_compute_features_validates_input() -> None:
    with pytest.raises(ValueError, match="baseline_update"):
        compute_firmware_features(pd.DataFrame(), baseline_update="sometimes")
    with pytest.raises(ValueError, match="missing columns"):
        compute_firmware_features(pd.DataFrame({"seq": [1]}))


def test_logs_to_dataset(lp_dataset: pd.DataFrame) -> None:
    assert list(lp_dataset.columns) == ["session", "seq", *FEATURE_NAMES, "label"]
    assert set(lp_dataset["label"]) == {"fresh", "toilet"}
    assert lp_dataset["session"].nunique() == 3
    assert (lp_dataset.groupby("session").head(1)[list(FEATURE_NAMES[:3])] == 100).all().all()


def test_logs_to_dataset_errors(tmp_path: Path) -> None:
    from odorclf.lp_enose import logs_to_dataset

    empty = tmp_path / "empty.log"
    empty.write_text("nothing here\n")
    with pytest.raises(ValueError, match="No measurement lines"):
        logs_to_dataset([empty])


# -- compatibility -----------------------------------------------------------


def test_compatibility_checks() -> None:
    assert compatibility_problems(FEATURE_NAMES, ["fresh", "toilet"]) == []
    problems = compatibility_problems(["a", "b"], ["x", "y", "z"])
    assert len(problems) == 2
    assert "class order" in compatibility_problems(FEATURE_NAMES, ["toilet", "fresh"])[0]
    with pytest.raises(LPEnoseCompatibilityError):
        check_compatibility(FEATURE_NAMES, ["a", "b", "c"])


# -- emulator ----------------------------------------------------------------


def params() -> FirmwareModelParams:
    return FirmwareModelParams(
        feature_min=[0, 0, 0, 1500, 2000, 95000],
        feature_max=[300, 300, 300, 3500, 8000, 105000],
        centroid=CentroidParams([333, 333, 333, 500, 500, 500], [200, 150, 180, 500, 550, 500]),
        knn=KNNParams(
            examples=[[333, 333, 333, 500, 500, 500], [200, 150, 180, 500, 550, 500], [210, 160, 170, 500, 540, 500]],
            labels=[0, 1, 1],
            k=1,
            max_examples=16,
        ),
        rf=RFParams(
            roots=[0, 0, 0],
            nodes=[
                [(1, 70, 1, 2), (-1, 0, 1, 0), (-1, 0, 0, 0)],
                [(0, 80, 1, 2), (-1, 0, 1, 0), (-1, 0, 0, 0)],
                [(4, 6000, 1, 2), (-1, 0, 0, 0), (-1, 0, 1, 0)],
            ],
        ),
    )


def test_emulator_backends() -> None:
    emu = FirmwareEmulator(params())
    fresh = [100, 100, 100, 2500, 5000, 100000]
    toilet = [60, 45, 55, 2500, 5300, 100000]
    for backend in ("centroid", "knn", "rf"):
        assert emu.classify(np.array([fresh, toilet]), backend).tolist() == [0, 1], backend
    labels, score = emu.classify_with_score(np.array(toilet), "centroid")
    assert labels[0] == 1 and score[0] > 0.5
    with pytest.raises(ValueError, match="unknown backend"):
        emu.classify(np.array([fresh]), "svm")
    with pytest.raises(ValueError, match="expected"):
        emu.classify(np.array([[1, 2, 3]]), "rf")
    with pytest.raises(ValueError, match="integers"):
        emu.classify(np.array([[1.5, 2, 3, 4, 5, 6]]), "rf")
    with pytest.raises(ValueError, match="finite"):
        emu.classify(np.array([[np.nan, 2, 3, 4, 5, 6]]), "rf")


def test_placeholder_backends_return_fresh() -> None:
    emu = FirmwareEmulator(FirmwareModelParams([0] * 6, [1] * 6))
    x = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]])
    for backend in ("centroid", "knn", "rf"):
        assert emu.classify(x, backend).tolist() == [0, 0]


def test_knn_tie_breaking_prefers_first_stored_example() -> None:
    p = KNNParams(examples=[[0], [0], [10]], labels=[1, 0, 0], k=1)
    labels, _ = knn_classify(np.array([[0]]), p)
    assert labels.tolist() == [1]  # equal distance: the first example wins, like the insertion sort


def test_knn_majority_vote_and_small_example_count() -> None:
    p = KNNParams(examples=[[0], [1]], labels=[1, 0], k=3)  # best_n = 2 -> 1 vote of 2 is not a majority
    labels, score = knn_classify(np.array([[0]]), p)
    assert labels.tolist() == [0] and score.tolist() == [0.5]


def test_params_roundtrip_and_flash_estimate() -> None:
    p = params()
    restored = FirmwareModelParams.from_dict(p.to_dict())
    assert restored.to_dict() == p.to_dict()
    assert restored.available_backends() == ["centroid", "knn", "rf"]
    sizes = p.flash_bytes()
    assert sizes["centroid"] == 6 * 8 + 2 * 4 * 6
    assert sizes["knn"] == 6 * 8 + 28 * 16
    assert sizes["rf"] == 6 * 8 + 3 + 12 * 3 * 32


# -- header ------------------------------------------------------------------


def test_header_contains_firmware_symbols() -> None:
    header = render_model_params_header(params())
    for symbol in (
        "bme690_feature_range_t", "bme690_feature_range[BME690_NUM_FEATURES]", "bme690_centroid_fresh",
        "bme690_centroid_toilet", "BME690_KNN_MAX_EXAMPLES 16", "BME690_KNN_K 1", "bme690_knn_example_t",
        "BME690_KNN_NUM_EXAMPLES 3", "bme690_knn_examples[BME690_KNN_MAX_EXAMPLES]", "bme690_rf_node_t",
        "BME690_RF_NUM_TREES 3", "bme690_rf_tree_root[BME690_RF_NUM_TREES]",
        "bme690_rf_nodes[BME690_RF_NUM_TREES][BME690_RF_MAX_NODES]", '#include "bme690_shared_config.h"',
    ):  # fmt: skip
        assert symbol in header, symbol
    assert header.startswith("#pragma once")


def test_placeholder_header_matches_upstream_semantics() -> None:
    header = render_model_params_header(FirmwareModelParams([0] * 6, [300] * 6))
    assert "BME690_KNN_NUM_EXAMPLES 0" in header
    assert "BME690_RF_NUM_TREES 0" in header
    assert "bme690_rf_nodes[1][1] = {{{-1, 0, 0, 0}}}" in header
    assert header.count("PLACEHOLDER") >= 3


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: setattr(p, "feature_min", [0] * 5),
        lambda p: setattr(p, "feature_min", [500] * 6),
        lambda p: setattr(p, "feature_max", [2**40] * 6),
        lambda p: setattr(p.centroid, "centroid_fresh", [0] * 5),
        lambda p: setattr(p.knn, "examples", [[0] * 6] * 17),
        lambda p: setattr(p.knn, "labels", [0, 1]),
        lambda p: setattr(p.knn, "labels", [0, 1, 2]),
        lambda p: setattr(p.knn, "examples", [[0] * 5] * 3),
        lambda p: setattr(p.knn, "k", 0),
        lambda p: setattr(p.rf, "nodes", p.rf.nodes * 2),
        lambda p: setattr(p.rf, "roots", [0]),
        lambda p: setattr(p.rf, "max_nodes", 200),
        lambda p: setattr(p.rf, "nodes", [[(-1, 0, 0, 0)] * 40] * 3),
        lambda p: setattr(p.rf, "roots", [5, 0, 0]),
        lambda p: setattr(p.rf, "nodes", [[(-1, 0, 2, 0)]] * 3),
        lambda p: setattr(p.rf, "nodes", [[(9, 0, 0, 0)]] * 3),
        lambda p: setattr(p.rf, "nodes", [[(0, 0, 4, 0)]] * 3),
    ],
)
def test_header_rejects_invalid_parameters(mutate) -> None:  # type: ignore[no-untyped-def]
    p = params()
    mutate(p)
    with pytest.raises(LPEnoseCompatibilityError):
        render_model_params_header(p)


# -- compiler parity ---------------------------------------------------------


def test_extract_classifier_source_from_firmware() -> None:
    source = extract_classifier_source((FIRMWARE / "main/lp_core/main.c").read_text())
    assert source.startswith("static int32_t bme690_normalize")
    assert "rf_walk_tree" in source and "#elif defined(BME690_CLASSIFIER_KNN)" in source
    with pytest.raises(LPEnoseCompatibilityError):
        extract_classifier_source("int main(void) { return 0; }")


def test_find_firmware_source(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("LP_ENOSE_DIR", raising=False)
    assert find_firmware_source(FIRMWARE) == FIRMWARE
    assert find_firmware_source(tmp_path) is None
    monkeypatch.setenv("LP_ENOSE_DIR", str(FIRMWARE))
    assert find_firmware_source(None) == FIRMWARE


def test_compiled_header_matches_emulator() -> None:
    p = params()
    rng = np.random.default_rng(0)
    x = np.column_stack(
        [rng.integers(-20, 320, (300, 3)), rng.integers(1400, 3600, 300), rng.integers(1900, 8100, 300),
         rng.integers(94000, 106000, 300)]
    )  # fmt: skip
    emu = FirmwareEmulator(p)
    expected = {b: emu.classify(x, b) for b in ("centroid", "knn", "rf")}
    reports = verify_header_with_compiler(render_model_params_header(p), x, expected, FIRMWARE)
    if all(r.status == "skipped" for r in reports):
        pytest.skip(reports[0].detail)
    assert [(r.backend, r.status, r.mismatches) for r in reports] == [
        ("centroid", "verified", 0), ("knn", "verified", 0), ("rf", "verified", 0)
    ]  # fmt: skip


def test_compiler_detects_mismatch_and_skips_without_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = params()
    x = np.array([[100, 100, 100, 2500, 5000, 100000]])
    reports = verify_header_with_compiler(render_model_params_header(p), x, {"rf": np.array([1])}, FIRMWARE)
    if reports[0].status != "skipped":
        assert reports[0].status == "mismatch" and reports[0].mismatches == 1
    broken = verify_header_with_compiler("#error broken\n", x, {"rf": np.array([0])}, FIRMWARE)
    if broken[0].status != "skipped":
        assert broken[0].status == "mismatch" and "compile failed" in broken[0].detail
    monkeypatch.delenv("LP_ENOSE_DIR", raising=False)
    skipped = verify_header_with_compiler(render_model_params_header(p), x, {"rf": np.array([0])}, tmp_path)
    assert skipped[0].status == "skipped"
    assert skipped[0].to_dict()["backend"] == "rf"
