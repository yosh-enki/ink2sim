"""Tests for Task 11: port OKS/L2, unsupported refusal, live ONNX eval, and runtime profiler."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from PIL import Image
from training.eval.metrics import compute_port_oks_l2
from training.eval.runner import FiveLevelEvalRunner
from training.synthetic.generator import SyntheticRlcGenerator

from ink2sim.domain.ir import ComponentNode, SchematicPlacement, SketchGeometry
from ink2sim.domain.registry import CLASS_ID_TO_TYPE, ComponentType
from ink2sim.pipeline.config import PipelineConfig
from ink2sim.pipeline.orchestrator import PipelineOrchestrator
from ink2sim.ports.stages import RawDetection
from ink2sim.runtime.manifest import ENGINEERING_CHARSET, compute_sha256

_TYPE_TO_CLASS_ID = {ctype: cid for cid, ctype in CLASS_ID_TO_TYPE.items()}


def _build_tiny_onnx_bundle(bundle_dir: Path, *, bundle_version: str = "m2-bench") -> Path:
    """Create a minimal SHA-256-verified ONNX bundle for CPU runtime tests."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    bundle_dir.mkdir(parents=True, exist_ok=True)

    # Detector: 1 resistor + 1 text in 1024x1024 letterbox space for a 400x320 image.
    res_cls = float(_TYPE_TO_CLASS_ID[ComponentType.RESISTOR])
    txt_cls = float(_TYPE_TO_CLASS_ID[ComponentType.TEXT])
    rows = np.array(
        [
            [
                307.2,
                358.0,
                716.8,
                511.6,
                0.95,
                res_cls,
                307.2,
                434.8,
                0.99,
                716.8,
                434.8,
                0.99,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            [
                332.8,
                242.8,
                691.2,
                345.2,
                0.90,
                txt_cls,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        ],
        dtype=np.float32,
    )[None, ...]
    det_in = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 1024, 1024])
    det_out = helper.make_tensor_value_info("output", TensorProto.FLOAT, list(rows.shape))
    det_graph = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                inputs=[],
                outputs=["output"],
                value=numpy_helper.from_array(rows, name="det_rows"),
            )
        ],
        "const_yolo_pose",
        [det_in],
        [det_out],
    )
    det_model = helper.make_model(det_graph, opset_imports=[helper.make_opsetid("", 17)])
    det_model.ir_version = 9
    onnx.checker.check_model(det_model)
    det_path = bundle_dir / "det.onnx"
    det_path.write_bytes(det_model.SerializeToString())

    # Wire segmenter: dynamic-batch opset-17 graph mapping dark strokes to positive logits.
    wire_in = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 256, 256])
    wire_out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 1, 256, 256])
    neg_scale = helper.make_tensor("neg_scale", TensorProto.FLOAT, [], [-6.0])
    wire_graph = helper.make_graph(
        [
            helper.make_node(
                "ReduceMean", inputs=["input"], outputs=["channel_mean"], axes=[1], keepdims=1
            ),
            helper.make_node("Mul", inputs=["channel_mean", "neg_scale"], outputs=["logits"]),
        ],
        "dark_wire_logits",
        [wire_in],
        [wire_out],
        initializer=[neg_scale],
    )
    wire_model = helper.make_model(wire_graph, opset_imports=[helper.make_opsetid("", 17)])
    wire_model.ir_version = 9
    onnx.checker.check_model(wire_model)
    wire_path = bundle_dir / "wire.onnx"
    wire_path.write_bytes(wire_model.SerializeToString())

    # OCR: dynamic-batch constant logits decoding to "1kΩ".
    charset_list = list(ENGINEERING_CHARSET)
    vocab_size = 1 + len(charset_list) + 2
    char_to_id = {ch: idx + 1 for idx, ch in enumerate(charset_list)}
    ocr_logits = np.zeros((5, vocab_size), dtype=np.float32)
    seq = [char_to_id[ch] for ch in "1kΩ"] + [0]
    for t in range(5):
        ocr_logits[t, seq[t] if t < len(seq) else 0] = 8.0
    arr = np.ascontiguousarray(ocr_logits[None, ...], dtype=np.float32)
    tail_shape = list(ocr_logits.shape)
    ocr_in = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 32, 128])
    ocr_out = helper.make_tensor_value_info(
        "logits", TensorProto.FLOAT, ["batch", *tail_shape]
    )
    ocr_graph = helper.make_graph(
        [
            helper.make_node("Shape", inputs=["input"], outputs=["in_shape"]),
            helper.make_node("Gather", inputs=["in_shape", "idx0"], outputs=["batch_dim"], axis=0),
            helper.make_node(
                "Concat", inputs=["batch_dim", "tail"], outputs=["target_shape"], axis=0
            ),
            helper.make_node("Expand", inputs=["base_out", "target_shape"], outputs=["logits"]),
        ],
        "tiled_ocr_logits",
        [ocr_in],
        [ocr_out],
        initializer=[
            numpy_helper.from_array(np.array([0], dtype=np.int64), name="idx0"),
            numpy_helper.from_array(np.array(tail_shape, dtype=np.int64), name="tail"),
            numpy_helper.from_array(arr, name="base_out"),
        ],
    )
    ocr_model = helper.make_model(ocr_graph, opset_imports=[helper.make_opsetid("", 17)])
    ocr_model.ir_version = 9
    onnx.checker.check_model(ocr_model)
    ocr_path = bundle_dir / "ocr.onnx"
    ocr_path.write_bytes(ocr_model.SerializeToString())

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "bundle_version": bundle_version,
        "detector": {
            "filename": "det.onnx",
            "sha256": compute_sha256(det_path),
            "task": "detector_pose",
            "input_shape": [1, 3, 1024, 1024],
            "version": "1.0.0",
            "license": "AGPL-3.0-only",
            "metadata": {"output_format": "end2end_pose", "imgsz": 1024, "kpt_shape": [4, 3]},
        },
        "wire_seg": {
            "filename": "wire.onnx",
            "sha256": compute_sha256(wire_path),
            "task": "wire_seg",
            "input_shape": ["N", 3, 256, 256],
            "version": "1.0.0",
            "license": "MIT",
            "metadata": {"tile_size": 256, "output_is_logits": True},
        },
        "ocr": {
            "filename": "ocr.onnx",
            "sha256": compute_sha256(ocr_path),
            "task": "ocr",
            "input_shape": ["N", 3, 32, 128],
            "version": "1.0.0",
            "license": "Apache-2.0",
            "metadata": {"img_height": 32, "img_width": 128, "max_len": 24},
        },
        "port_head": None,
        "class_names": [CLASS_ID_TO_TYPE[i].value for i in range(12)],
        "charset": list(ENGINEERING_CHARSET),
        "training_info": {"purpose": "unit-test"},
    }
    (bundle_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return bundle_dir


def _write_circuit_image(path: Path) -> Path:
    arr = np.full((320, 400, 3), 255, dtype=np.uint8)
    arr[128:132, 40:120] = 0
    arr[128:132, 280:360] = 0
    arr[70:80, 160:240] = 0
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return path


def test_port_oks_l2_is_swap_invariant_for_resistor_and_strict_for_vdc():
    r_gt = RawDetection(
        type=ComponentType.RESISTOR,
        bbox=(100.0, 100.0, 160.0, 130.0),
        confidence=1.0,
        keypoints=[(100.0, 115.0, 2), (160.0, 115.0, 2)],
    )
    r_swapped = RawDetection(
        type=ComponentType.RESISTOR,
        bbox=(100.0, 100.0, 160.0, 130.0),
        confidence=0.9,
        keypoints=[(160.0, 115.0, 2), (100.0, 115.0, 2)],
    )
    r_res = compute_port_oks_l2([[r_swapped]], [[r_gt]])
    assert r_res["mean_oks"] == pytest.approx(1.0)
    assert r_res["mean_l2_px"] == pytest.approx(0.0)
    assert r_res["n_matched_ports"] == 2

    v_gt = RawDetection(
        type=ComponentType.VDC,
        bbox=(100.0, 100.0, 140.0, 140.0),
        confidence=1.0,
        keypoints=[(120.0, 100.0, 2), (120.0, 140.0, 2)],
    )
    v_swapped = RawDetection(
        type=ComponentType.VDC,
        bbox=(100.0, 100.0, 140.0, 140.0),
        confidence=0.9,
        keypoints=[(120.0, 140.0, 2), (120.0, 100.0, 2)],
    )
    v_res = compute_port_oks_l2([[v_swapped]], [[v_gt]])
    assert v_res["mean_l2_px"] == pytest.approx(40.0)
    assert v_res["mean_oks"] is not None and v_res["mean_oks"] < 0.2
    assert v_res["n_matched_ports"] == 2

    # Crossover accepts wire-pair & endpoint swaps but rejects cross-pair mixing.
    x_gt = RawDetection(
        type=ComponentType.CROSSOVER,
        bbox=(100.0, 100.0, 140.0, 140.0),
        confidence=1.0,
        keypoints=[
            (100.0, 120.0, 2),
            (140.0, 120.0, 2),
            (120.0, 100.0, 2),
            (120.0, 140.0, 2),
        ],
    )
    x_pair_swapped = RawDetection(
        type=ComponentType.CROSSOVER,
        bbox=(100.0, 100.0, 140.0, 140.0),
        confidence=0.9,
        keypoints=[
            (120.0, 140.0, 2),
            (120.0, 100.0, 2),
            (140.0, 120.0, 2),
            (100.0, 120.0, 2),
        ],
    )
    x_res = compute_port_oks_l2([[x_pair_swapped]], [[x_gt]])
    assert x_res["mean_oks"] == pytest.approx(1.0)
    assert x_res["mean_l2_px"] == pytest.approx(0.0)
    assert x_res["n_matched_ports"] == 4

    x_bad_cross = RawDetection(
        type=ComponentType.CROSSOVER,
        bbox=(100.0, 100.0, 140.0, 140.0),
        confidence=0.9,
        keypoints=[
            (100.0, 120.0, 2),
            (120.0, 100.0, 2),
            (140.0, 120.0, 2),
            (120.0, 140.0, 2),
        ],
    )
    x_bad_res = compute_port_oks_l2([[x_bad_cross]], [[x_gt]])
    assert x_bad_res["mean_l2_px"] is not None and x_bad_res["mean_l2_px"] > 0.0
    assert x_bad_res["mean_oks"] is not None and x_bad_res["mean_oks"] < 1.0

    # Zero visible GT keypoints (bbox-only datasets like CGHD) -> None / 0.
    r_bbox_only = RawDetection(
        type=ComponentType.RESISTOR,
        bbox=(100.0, 100.0, 160.0, 130.0),
        confidence=1.0,
        keypoints=[(0.0, 0.0, 0), (0.0, 0.0, 0)],
    )
    empty_res = compute_port_oks_l2([[r_swapped]], [[r_bbox_only]])
    assert empty_res == {"mean_oks": None, "mean_l2_px": None, "n_matched_ports": 0}

    with pytest.raises(ValueError, match="mismatch"):
        compute_port_oks_l2([[]], [[], []])


def test_eval_runner_reports_port_oks_l2_and_unsupported_refusal_precision(tmp_path: Path):
    gen = SyntheticRlcGenerator(seed=101)
    manifest_path = gen.generate_dataset(
        tmp_path / "syn",
        n_samples=2,
        degraded=False,
        split_templates=["dc_divider", "ac_rc_lowpass"],
    )
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["caveats"] = ["top_caveat", "shared_caveat"]

    # Add an unsupported_symbol detection + matching GT IR node to a copy of sample 0.
    unsupported_sample = json.loads(json.dumps(data["samples"][0]))
    unsupported_sample["sample_id"] = "unsupported_case"
    unsupported_sample["caveats"] = ["shared_caveat", "sample_caveat"]
    unsupported_sample["detections"].append(
        {
            "type": ComponentType.UNSUPPORTED_SYMBOL.value,
            "bbox": [40.0, 40.0, 80.0, 80.0],
            "confidence": 1.0,
            "keypoints": [],
        }
    )
    unsupported_sample["ground_truth_ir"]["components"].append(
        ComponentNode(
            id="U1",
            type=ComponentType.UNSUPPORTED_SYMBOL,
            refdes="U1",
            sketch_geometry=SketchGeometry(bbox=(40.0, 40.0, 80.0, 80.0)),
            schematic_layout=SchematicPlacement(gx=6, gy=2),
            pins=[],
        ).model_dump(mode="json")
    )
    unsupported_sample["ground_truth_sim"] = None
    data["samples"][0]["caveats"] = ["top_caveat"]
    data["samples"].append(unsupported_sample)

    mixed_path = manifest_path.parent / "mixed_manifest.json"
    mixed_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    report = FiveLevelEvalRunner(use_oracle_perception=True).evaluate_manifest(mixed_path)
    assert report["level1_perception"]["mean_port_oks"] == pytest.approx(1.0)
    assert report["level1_perception"]["mean_port_l2_px"] == pytest.approx(0.0)
    assert report["level2_erc"]["unsupported_refusal_precision"] == pytest.approx(1.0)
    assert report["caveats"] == ["top_caveat", "shared_caveat", "sample_caveat"]

    # Create an FP case: ERC emits UNSUPPORTED_COMPONENT_TYPE while GT lacks UNSUPPORTED_SYMBOL.
    fp_sample = json.loads(json.dumps(unsupported_sample))
    fp_sample["sample_id"] = "fp_case"
    fp_sample["ground_truth_ir"] = json.loads(json.dumps(data["samples"][0]["ground_truth_ir"]))
    fp_sample["detections"] = json.loads(json.dumps(data["samples"][0]["detections"]))
    # Keep the extra unsupported detection on oracle input by testing through a stub orchestrator.
    fp_manifest = json.loads(json.dumps(data))
    fp_manifest["samples"] = [unsupported_sample, fp_sample]
    fp_manifest_path = manifest_path.parent / "fp_manifest.json"
    fp_manifest_path.write_text(json.dumps(fp_manifest, indent=2), encoding="utf-8")

    base_runner = FiveLevelEvalRunner(use_oracle_perception=True)
    orig_orch_for_sample = base_runner._orchestrator_for_sample

    def _patched_orch(gt_dets: list[RawDetection] | None, gt_texts: Any) -> PipelineOrchestrator:
        dets = list(gt_dets or [])
        if not any(d.type == ComponentType.UNSUPPORTED_SYMBOL for d in dets):
            dets.append(
                RawDetection(
                    type=ComponentType.UNSUPPORTED_SYMBOL,
                    bbox=(40.0, 40.0, 80.0, 80.0),
                    confidence=1.0,
                )
            )
        return orig_orch_for_sample(dets, gt_texts)

    with patch.object(base_runner, "_orchestrator_for_sample", side_effect=_patched_orch):
        fp_report = base_runner.evaluate_manifest(fp_manifest_path, levels={2})
    assert fp_report["level2_erc"]["unsupported_refusal_precision"] == pytest.approx(0.5)


def test_eval_runner_models_dir_loads_once_and_runs_live_onnx(tmp_path: Path):
    bundle_dir = _build_tiny_onnx_bundle(tmp_path / "models")
    img1 = _write_circuit_image(tmp_path / "c1.png")
    img2 = _write_circuit_image(tmp_path / "c2.png")
    manifest_path = tmp_path / "onnx_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "caveats": ["onnx_caveat"],
                "samples": [
                    {
                        "sample_id": "s1",
                        "image_path": str(img1),
                        "detections": [
                            {
                                "type": "resistor",
                                "bbox": [120.0, 100.0, 280.0, 160.0],
                                "confidence": 1.0,
                                "keypoints": [[120.0, 130.0, 2], [280.0, 130.0, 2]],
                            }
                        ],
                        "caveats": ["per_sample_caveat"],
                    },
                    {
                        "sample_id": "s2",
                        "image_path": str(img2),
                        "detections": [
                            {
                                "type": "resistor",
                                "bbox": [120.0, 100.0, 280.0, 160.0],
                                "confidence": 1.0,
                                "keypoints": [[120.0, 130.0, 2], [280.0, 130.0, 2]],
                            }
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    real_from_models_dir = PipelineOrchestrator.from_models_dir
    with patch.object(
        PipelineOrchestrator,
        "from_models_dir",
        side_effect=real_from_models_dir,
    ) as spy_loader:
        runner = FiveLevelEvalRunner(
            use_oracle_perception=False,
            models_dir=bundle_dir,
            config=PipelineConfig(mode="dl_hybrid", wire_mode="unet", device="cpu"),
        )
        report = runner.evaluate_manifest(manifest_path, levels={1, 2})

    assert spy_loader.call_count == 1
    assert report["level1_perception"]["n_evaluated"] == 2
    assert report["level1_perception"]["map50"] is not None
    assert report["level1_perception"]["mean_port_oks"] is not None
    assert report["level1_perception"]["mean_port_l2_px"] is not None
    assert report["level2_erc"]["n_evaluated"] == 2
    assert report["caveats"] == ["onnx_caveat", "per_sample_caveat"]


def test_runtime_benchmark_measures_latency_and_enforces_gates(tmp_path: Path):
    from training.eval.benchmark_runtime import benchmark_runtime, main

    bundle_dir = _build_tiny_onnx_bundle(tmp_path / "models")
    img1 = _write_circuit_image(tmp_path / "img1.png")
    img2 = _write_circuit_image(tmp_path / "img2.png")

    report = benchmark_runtime(
        bundle_dir,
        [img1, img2],
        device="cpu",
        wire_mode="unet",
        warmup_runs=1,
        max_latency_s=10.0,
        max_vram_gb=2.5,
    )
    assert report.manifest_version == "m2-bench"
    assert report.device_requested == "cpu"
    assert report.wire_mode == "unet"
    assert report.n_images == 2
    assert report.warmup_runs == 1
    assert len(report.latencies_s) == 2
    assert report.median_latency_s > 0.0
    assert report.mean_latency_s > 0.0
    assert report.p95_latency_s >= report.median_latency_s
    assert "detect" in report.stage_median_ms
    assert "wire" in report.stage_median_ms
    assert "CPUExecutionProvider" in report.providers
    assert report.passed_latency_gate is True
    assert report.passed_vram_gate is True
    assert report.passed is True

    strict_report = benchmark_runtime(
        bundle_dir,
        [img1],
        device="cpu",
        wire_mode="ip",
        warmup_runs=0,
        max_latency_s=1e-9,
        max_vram_gb=2.5,
    )
    assert strict_report.wire_mode == "ip"
    assert strict_report.passed_latency_gate is False
    assert strict_report.passed is False

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"samples": [{"image_path": str(img1)}, {"image_path": str(img2)}]}),
        encoding="utf-8",
    )
    out_json = tmp_path / "bench_report.json"
    exit_code = main(
        [
            "--models-dir",
            str(bundle_dir),
            "--dataset-manifest",
            str(manifest_path),
            "--device",
            "cpu",
            "--wire-mode",
            "unet",
            "--warmup",
            "1",
            "--max-images",
            "2",
            "--max-latency-s",
            "10.0",
            "--out",
            str(out_json),
        ]
    )
    assert exit_code == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["n_images"] == 2
    assert "CPUExecutionProvider" in payload["providers"]


def test_runtime_benchmark_vram_sampling_handles_missing_nvidia_smi_and_parses_output():
    import os

    from training.eval import benchmark_runtime as br

    assert "torch" not in sys.modules or not br.__dict__.get("torch")

    with patch.object(br.shutil, "which", return_value=None):
        assert br._sample_process_vram_gb() is None

    fake_proc = subprocess.CompletedProcess(
        args=["nvidia-smi"],
        returncode=0,
        stdout=f"999999, 512\n{os.getpid()}, 1536\n",
        stderr="",
    )
    with (
        patch.object(br.shutil, "which", return_value="/usr/bin/nvidia-smi"),
        patch.object(br.subprocess, "run", return_value=fake_proc),
    ):
        assert br._sample_process_vram_gb() == pytest.approx(1.5)


def test_port_oks_l2_penalizes_unpredicted_vis_zero_keypoints():
    r_gt_origin = RawDetection(
        type=ComponentType.RESISTOR,
        bbox=(0.0, 0.0, 40.0, 20.0),
        confidence=1.0,
        keypoints=[(0.0, 0.0, 2), (40.0, 0.0, 2)],
    )
    r_pred_all_unvis = RawDetection(
        type=ComponentType.RESISTOR,
        bbox=(0.0, 0.0, 40.0, 20.0),
        confidence=0.95,
        keypoints=[(0.0, 0.0, 0), (0.0, 0.0, 0)],
    )
    all_missing = compute_port_oks_l2([[r_pred_all_unvis]], [[r_gt_origin]])
    assert all_missing["mean_oks"] == pytest.approx(0.0)
    assert all_missing["mean_l2_px"] is None
    assert all_missing["n_matched_ports"] == 0

    r_gt_second = RawDetection(
        type=ComponentType.RESISTOR,
        bbox=(100.0, 100.0, 140.0, 120.0),
        confidence=1.0,
        keypoints=[(100.0, 110.0, 2), (140.0, 110.0, 2)],
    )
    r_pred_partial = RawDetection(
        type=ComponentType.RESISTOR,
        bbox=(100.0, 100.0, 140.0, 120.0),
        confidence=0.90,
        keypoints=[(100.0, 110.0, 2), (0.0, 0.0, 0)],
    )
    partial = compute_port_oks_l2([[r_pred_partial]], [[r_gt_second]])
    assert partial["mean_oks"] == pytest.approx(0.5)
    assert partial["mean_l2_px"] == pytest.approx(0.0)
    assert partial["n_matched_ports"] == 1

    # Combined image keeps the all-missing detection (0.0) averaged with partial (0.5) -> 0.25.
    combined = compute_port_oks_l2(
        [[r_pred_all_unvis, r_pred_partial]], [[r_gt_origin, r_gt_second]]
    )
    assert combined["mean_oks"] == pytest.approx(0.25)
    assert combined["mean_l2_px"] == pytest.approx(0.0)
    assert combined["n_matched_ports"] == 1


def test_runtime_benchmark_fails_vram_gate_closed_on_cuda_when_unmeasured(tmp_path: Path):
    from types import SimpleNamespace

    from training.eval import benchmark_runtime as br

    img = _write_circuit_image(tmp_path / "img.png")
    fake_orch = SimpleNamespace(
        active_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        manifest_version="m2-cuda-test",
        parse=lambda _path: SimpleNamespace(timings_ms={"detect": 1.0, "wire": 2.0}),
    )
    with (
        patch.object(PipelineOrchestrator, "from_models_dir", return_value=fake_orch),
        patch.object(br, "_sample_process_vram_gb", return_value=None),
        patch.object(br, "_sample_torch_peak_vram_gb", return_value=None),
    ):
        report_auto = br.benchmark_runtime(
            tmp_path,
            [img],
            device="auto",
            wire_mode="unet",
            warmup_runs=0,
            max_latency_s=10.0,
            max_vram_gb=2.5,
        )
    assert report_auto.peak_vram_gb is None
    assert report_auto.passed_latency_gate is True
    assert report_auto.passed_vram_gate is False
    assert report_auto.passed is False

    # Also fail closed when device="cuda" is explicitly requested even without CUDA provider.
    cpu_orch = SimpleNamespace(
        active_providers=["CPUExecutionProvider"],
        manifest_version="m2-cuda-req",
        parse=lambda _path: SimpleNamespace(timings_ms={"detect": 1.0}),
    )
    with (
        patch.object(PipelineOrchestrator, "from_models_dir", return_value=cpu_orch),
        patch.object(br, "_sample_process_vram_gb", return_value=None),
        patch.object(br, "_sample_torch_peak_vram_gb", return_value=None),
    ):
        report_cuda_req = br.benchmark_runtime(
            tmp_path,
            [img],
            device="cuda",
            wire_mode="unet",
            warmup_runs=0,
            max_latency_s=10.0,
            max_vram_gb=2.5,
        )
    assert report_cuda_req.peak_vram_gb is None
    assert report_cuda_req.passed_vram_gate is False
    assert report_cuda_req.passed is False
