"""Tests for the OFAT experiment runner, summary CSV logger, and validation-only guard."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from ink2sim.domain.analysis import ParseResult
from ink2sim.domain.ir import CircuitIR, ErcDiagnostic, ErcReport, TextDetection
from ink2sim.domain.registry import ComponentType
from ink2sim.pipeline.config import PipelineConfig
from ink2sim.ports.stages import NormalizedImage, RawDetection


def _make_dummy_image(path: Path) -> Path:
    arr = np.full((64, 64, 3), 255, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return path


def test_validate_manifest_split_blocks_test_manifests_by_default() -> None:
    from training.eval.ofat import validate_manifest_split

    validate_manifest_split(Path("data/processed/eval_manifests/val.json"))
    validate_manifest_split(Path("data/processed/eval_manifests/cghd_val.json"))

    with pytest.raises(ValueError, match="Validation-only"):
        validate_manifest_split(Path("data/processed/eval_manifests/test.json"))
    with pytest.raises(ValueError, match="Validation-only"):
        validate_manifest_split(Path("data/processed/eval_manifests/synthetic_degraded_test.json"))

    # Explicitly allowed when locking in end-of-track test evaluation.
    validate_manifest_split(
        Path("data/processed/eval_manifests/synthetic_degraded_test.json"),
        allow_test=True,
    )


def test_upsert_summary_csv_creates_appends_and_updates_in_place(tmp_path: Path) -> None:
    from training.eval.ofat import OFAT_SUMMARY_COLUMNS, upsert_summary_csv

    csv_path = tmp_path / "ofat" / "summary.csv"
    e0 = {
        "exp_id": "E0",
        "track": "Base",
        "parent_anchor": "-",
        "single_factor_changed": "Frozen m2-l4-v2",
        "val_primary_metric": "L5@1%=0.830",
        "val_l1_map50": "0.997",
        "val_l1_cer": "0.006",
        "val_l2_erc": "0.890",
        "val_l3_iso": "0.910",
        "val_l3_f1": "0.972",
        "val_l4_ac": "0.890",
        "val_l5_1pct": "0.830",
        "val_l5_5pct": "0.840",
        "cghd_val_key_metric": "N/A (local)",
        "cuda_lat_ms": "194.5",
        "peak_vram_gib": "1.48",
        "decision": "ANCHOR",
        "artifact_path": "reports/ofat/E0/",
    }
    s1 = dict(e0, exp_id="S1", track="S", parent_anchor="E0", decision="TBD")

    upsert_summary_csv(csv_path, e0)
    upsert_summary_csv(csv_path, s1)
    # Re-running S1 updates in place without duplicating the row.
    upsert_summary_csv(csv_path, dict(s1, decision="PROMOTE", val_l5_1pct="0.890 (+0.060)"))

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == list(OFAT_SUMMARY_COLUMNS)
        rows = list(reader)

    assert [r["exp_id"] for r in rows] == ["E0", "S1"]
    assert rows[1]["decision"] == "PROMOTE"
    assert rows[1]["val_l5_1pct"] == "0.890 (+0.060)"


def test_compute_metric_deltas_calculates_signed_differences() -> None:
    from training.eval.ofat import compute_metric_deltas

    anchor_eval = {
        "level1_perception": {"map50": 0.997, "cer": 0.006, "mean_wire_iou": 0.977},
        "level2_erc": {"pass_rate": 0.890, "zero_dangling_rate": 0.990},
        "level3_topology": {"bipartite_isomorphism_rate": 0.910, "mean_terminal_pair_f1": 0.972},
        "level4_executability": {"overall_rate": 0.890, "op_rate": 0.890, "ac_rate": 0.890},
        "level5_functional": {"tol_1pct_rate": 0.830, "tol_5pct_rate": 0.840},
    }
    cand_eval = {
        "level1_perception": {"map50": 0.998, "cer": 0.006, "mean_wire_iou": 0.977},
        "level2_erc": {"pass_rate": 0.950, "zero_dangling_rate": 0.990},
        "level3_topology": {"bipartite_isomorphism_rate": 0.970, "mean_terminal_pair_f1": 0.991},
        "level4_executability": {"overall_rate": 0.950, "op_rate": 0.950, "ac_rate": 0.950},
        "level5_functional": {"tol_1pct_rate": 0.900, "tol_5pct_rate": 0.910},
    }

    deltas = compute_metric_deltas(cand_eval, anchor_eval)
    assert deltas["l5_tol_1pct"] == pytest.approx(0.070, abs=1e-6)
    assert deltas["l3_iso"] == pytest.approx(0.060, abs=1e-6)
    assert deltas["l2_erc_pass"] == pytest.approx(0.060, abs=1e-6)
    assert deltas["l1_map50"] == pytest.approx(0.001, abs=1e-6)


def test_collect_val_diagnostics_counts_overlapping_components_and_erc_errors(
    tmp_path: Path,
) -> None:
    from training.eval.ofat import collect_val_diagnostics

    img_path = _make_dummy_image(tmp_path / "sample.png")
    manifest_path = tmp_path / "val.json"
    manifest_path.write_text(
        json.dumps({"samples": [{"id": "s1", "image_path": str(img_path)}]}),
        encoding="utf-8",
    )

    class _FakePreprocessor:
        def normalize(self, _img: Any) -> NormalizedImage:
            rgb = np.full((64, 64, 3), 255, dtype=np.uint8)
            gray = np.full((64, 64), 255, dtype=np.uint8)
            return NormalizedImage(
                rgb_u8=rgb,
                gray_u8=gray,
                original_size=(64, 64),
                scale_factor=1.0,
                exif_applied=False,
            )

    class _FakeDetector:
        def detect(self, _norm: NormalizedImage) -> list[RawDetection]:
            return [
                RawDetection(type=ComponentType.IAC, bbox=(10.0, 10.0, 40.0, 40.0), confidence=0.9),
                RawDetection(type=ComponentType.IDC, bbox=(11.0, 11.0, 40.0, 40.0), confidence=0.5),
                RawDetection(
                    type=ComponentType.TEXT, bbox=(10.0, 10.0, 40.0, 40.0), confidence=0.9
                ),
            ]

    class _FakeOrchestrator:
        preprocessor = _FakePreprocessor()
        detector = _FakeDetector()

        def parse(self, _img: Path, analysis_mode: Any = None) -> ParseResult:
            ir = CircuitIR(
                image_size=(64, 64),
                unresolved_texts=[
                    TextDetection(raw_text="V1", bbox=(0.0, 0.0, 10.0, 10.0), confidence=0.99)
                ],
            )
            report = ErcReport(
                passed=False,
                diagnostics=[
                    ErcDiagnostic(
                        code="MISSING_VALUE",
                        severity="error",
                        message="missing value",
                    )
                ],
            )
            return ParseResult(circuit_ir=ir, erc_report=report)

    diag = collect_val_diagnostics(_FakeOrchestrator(), manifest_path, overlap_iou=0.45)  # type: ignore[arg-type]
    assert diag["n_samples"] == 1
    assert diag["erc_failed_samples"] == 1
    assert diag["erc_error_counts"] == {"MISSING_VALUE": 1}
    assert diag["unresolved_texts_total"] == 1
    assert diag["samples_with_component_overlap"] == 1
    assert diag["component_overlap_pairs_total"] == 1
    assert diag["overlap_pair_types"] == {"iac+idc": 1}


def test_benchmark_runtime_accepts_custom_pipeline_config(tmp_path: Path, monkeypatch: Any) -> None:
    import training.eval.benchmark_runtime as bench_mod

    img_path = _make_dummy_image(tmp_path / "img.png")
    captured: dict[str, Any] = {}

    class _FakeOrch:
        manifest_version = "m2-test"
        active_providers = ["CPUExecutionProvider"]

        def parse(self, _img: Path) -> ParseResult:
            return ParseResult(
                circuit_ir=CircuitIR(image_size=(64, 64)),
                erc_report=ErcReport(passed=True),
                timings_ms={"detect": 10.0},
            )

    def _fake_from_models_dir(models_dir: Path, config: PipelineConfig | None = None) -> _FakeOrch:
        captured["models_dir"] = models_dir
        captured["config"] = config
        return _FakeOrch()

    monkeypatch.setattr(bench_mod.PipelineOrchestrator, "from_models_dir", _fake_from_models_dir)
    custom_cfg = PipelineConfig(
        mode="dl_hybrid",
        wire_mode="unet",
        device="cpu",
        det_conf_threshold=0.35,
    )
    report = bench_mod.benchmark_runtime(
        tmp_path,
        [img_path],
        device="cpu",
        wire_mode="unet",
        warmup_runs=0,
        config=custom_cfg,
    )
    assert report.passed is True
    assert captured["config"] is not None
    assert captured["config"].det_conf_threshold == pytest.approx(0.35)
    assert captured["config"].models_dir == tmp_path


def test_benchmark_runtime_reuses_existing_orchestrator_without_reloading(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import training.eval.benchmark_runtime as bench_mod

    img_path = _make_dummy_image(tmp_path / "img2.png")

    class _FakeOrch:
        manifest_version = "m2-reused"
        active_providers = ["CPUExecutionProvider"]

        def parse(self, _img: Path) -> ParseResult:
            return ParseResult(
                circuit_ir=CircuitIR(image_size=(64, 64)),
                erc_report=ErcReport(passed=True),
                timings_ms={"detect": 5.0},
            )

    def _forbid_reload(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("from_models_dir should not be called when orchestrator is supplied")

    monkeypatch.setattr(bench_mod.PipelineOrchestrator, "from_models_dir", _forbid_reload)
    report = bench_mod.benchmark_runtime(
        tmp_path,
        [img_path],
        device="cpu",
        wire_mode="unet",
        warmup_runs=0,
        orchestrator=_FakeOrch(),  # type: ignore[arg-type]
    )
    assert report.passed is True
    assert report.manifest_version == "m2-reused"
