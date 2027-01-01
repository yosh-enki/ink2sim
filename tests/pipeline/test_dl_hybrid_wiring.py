"""Tests for Milestone 2 ONNX dl_hybrid / ip_baseline wiring across orchestrator, API, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from ink2sim.api.app import create_app  # noqa: E402
from ink2sim.api.schemas import ParseAndSimulateResponse  # noqa: E402
from ink2sim.cli.main import app as cli_app  # noqa: E402
from ink2sim.domain.analysis import ParseResult  # noqa: E402
from ink2sim.domain.registry import CLASS_ID_TO_TYPE, ComponentType  # noqa: E402
from ink2sim.pipeline.config import PipelineConfig  # noqa: E402
from ink2sim.pipeline.orchestrator import PipelineOrchestrator  # noqa: E402
from ink2sim.runtime.manifest import (  # noqa: E402
    ENGINEERING_CHARSET,
    ModelIntegrityError,
    compute_sha256,
)
from ink2sim.stages.detect.port_heatmap_head import CropPortHeadRefiner  # noqa: E402
from ink2sim.stages.detect.yolo_pose_detector import YoloPoseDetector  # noqa: E402
from ink2sim.stages.ocr.parseq_ocr import ParseqOcrAdapter  # noqa: E402
from ink2sim.stages.wire.ip_wire_extractor import ClassicalIpWireExtractor  # noqa: E402
from ink2sim.stages.wire.unet_wire_segmenter import UnetWireSegmenter  # noqa: E402

runner = CliRunner()
_CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"
_TYPE_TO_CLASS_ID = {ctype: cid for cid, ctype in CLASS_ID_TO_TYPE.items()}


def _build_detector_onnx_bytes() -> bytes:
    """Build an opset-17 ONNX graph emitting one resistor and one text detection.

    Coordinates are in 1024x1024 letterbox space for a 400x320 input image
    (scale=2.56, pad_x=0, pad_y=102), mapping to image bboxes:
    resistor=(120, 100, 280, 160), text=(130, 55, 270, 95).
    """
    res_cls = float(_TYPE_TO_CLASS_ID[ComponentType.RESISTOR])
    txt_cls = float(_TYPE_TO_CLASS_ID[ComponentType.TEXT])
    rows = np.array(
        [
            [
                # x1, y1, x2, y2, score, class_id, kpt0(x,y,c), kpt1(x,y,c), kpt2, kpt3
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

    input_info = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 1024, 1024])
    output_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, list(rows.shape))
    const_tensor = numpy_helper.from_array(rows, name="det_rows")
    const_node = helper.make_node("Constant", inputs=[], outputs=["output"], value=const_tensor)
    graph = helper.make_graph([const_node], "const_yolo_pose", [input_info], [output_info])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _build_wire_onnx_bytes(tile_size: int = 256) -> bytes:
    """Build a dynamic-batch opset-17 ONNX graph mapping dark ImageNet strokes to logits."""
    input_info = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, ["batch", 3, tile_size, tile_size]
    )
    output_info = helper.make_tensor_value_info(
        "logits", TensorProto.FLOAT, ["batch", 1, tile_size, tile_size]
    )
    neg_scale = helper.make_tensor("neg_scale", TensorProto.FLOAT, [], [-6.0])
    reduce_mean = helper.make_node(
        "ReduceMean", inputs=["input"], outputs=["channel_mean"], axes=[1], keepdims=1
    )
    mul = helper.make_node("Mul", inputs=["channel_mean", "neg_scale"], outputs=["logits"])
    graph = helper.make_graph(
        [reduce_mean, mul],
        "dark_wire_logits",
        [input_info],
        [output_info],
        initializer=[neg_scale],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _build_dynamic_tiled_const_onnx_bytes(
    *,
    input_name: str,
    input_shape: list[int | str],
    output_name: str,
    single_output: np.ndarray,
) -> bytes:
    """Create a dynamic-batch opset-17 graph returning ``single_output`` tiled to batch N."""
    arr = np.ascontiguousarray(single_output[None, ...], dtype=np.float32)
    tail_shape = list(single_output.shape)
    input_info = helper.make_tensor_value_info(input_name, TensorProto.FLOAT, input_shape)
    output_info = helper.make_tensor_value_info(
        output_name, TensorProto.FLOAT, ["batch", *tail_shape]
    )
    idx0 = numpy_helper.from_array(np.array([0], dtype=np.int64), name="idx0")
    tail = numpy_helper.from_array(np.array(tail_shape, dtype=np.int64), name="tail")
    base = numpy_helper.from_array(arr, name="base_out")

    nodes = [
        helper.make_node("Shape", inputs=[input_name], outputs=["in_shape"]),
        helper.make_node("Gather", inputs=["in_shape", "idx0"], outputs=["batch_dim"], axis=0),
        helper.make_node("Concat", inputs=["batch_dim", "tail"], outputs=["target_shape"], axis=0),
        helper.make_node("Expand", inputs=["base_out", "target_shape"], outputs=[output_name]),
    ]
    graph = helper.make_graph(
        nodes,
        f"tiled_{output_name}",
        [input_info],
        [output_info],
        initializer=[idx0, tail, base],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _build_ocr_onnx_bytes(text: str = "1kΩ", seq_len: int = 5) -> bytes:
    charset_list = list(ENGINEERING_CHARSET)
    vocab_size = 1 + len(charset_list) + 2
    char_to_id = {ch: idx + 1 for idx, ch in enumerate(charset_list)}
    logits = np.full((seq_len, vocab_size), 0.0, dtype=np.float32)
    seq = [char_to_id[ch] for ch in text] + [0]
    for t in range(seq_len):
        token_id = seq[t] if t < len(seq) else 0
        logits[t, token_id] = 8.0
    return _build_dynamic_tiled_const_onnx_bytes(
        input_name="input",
        input_shape=["batch", 3, 32, 128],
        output_name="logits",
        single_output=logits,
    )


def _build_port_head_onnx_bytes(crop_size: int = 320) -> bytes:
    hm = np.zeros((4, 8, 8), dtype=np.float32)
    hm[0, 4, 1] = 0.95
    hm[1, 4, 6] = 0.95
    return _build_dynamic_tiled_const_onnx_bytes(
        input_name="crops",
        input_shape=["batch", 3, crop_size, crop_size],
        output_name="heatmaps",
        single_output=hm,
    )


def _write_test_bundle(
    bundle_dir: Path,
    *,
    bundle_version: str = "m2-test",
    include_port_head: bool = False,
) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    det_path = bundle_dir / "det.onnx"
    wire_path = bundle_dir / "wire.onnx"
    ocr_path = bundle_dir / "ocr.onnx"

    det_path.write_bytes(_build_detector_onnx_bytes())
    wire_path.write_bytes(_build_wire_onnx_bytes())
    ocr_path.write_bytes(_build_ocr_onnx_bytes("1kΩ"))

    port_head_spec: dict[str, Any] | None = None
    if include_port_head:
        ph_path = bundle_dir / "port_head.onnx"
        ph_path.write_bytes(_build_port_head_onnx_bytes())
        port_head_spec = {
            "filename": "port_head.onnx",
            "sha256": compute_sha256(ph_path),
            "task": "port_heatmap",
            "input_shape": ["N", 3, 320, 320],
            "version": "1.0.0",
            "license": "MIT",
            "metadata": {"crop_size": 320, "pad_scale": 1.1, "peak_threshold": 0.25},
        }

    manifest = {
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
        "port_head": port_head_spec,
        "class_names": [CLASS_ID_TO_TYPE[i].value for i in range(12)],
        "charset": list(ENGINEERING_CHARSET),
        "training_info": {"purpose": "unit-test"},
    }
    (bundle_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return bundle_dir


def _write_circuit_image(path: Path) -> Path:
    arr = np.full((320, 400, 3), 255, dtype=np.uint8)
    # Dark horizontal wire connecting through the resistor box.
    arr[128:132, 40:120] = 0
    arr[128:132, 280:360] = 0
    # Dark stroke inside the text box so crops are non-empty.
    arr[70:80, 160:240] = 0
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return path


def test_orchestrator_from_models_dir_switches_wire_mode_without_reloading(tmp_path: Path):
    bundle_dir = _write_test_bundle(tmp_path / "bundle")
    orch = PipelineOrchestrator.from_models_dir(bundle_dir)

    assert orch.config.mode == "dl_hybrid"
    assert orch.config.wire_mode == "unet"
    assert orch.config.models_dir == bundle_dir
    assert orch.manifest_version == "m2-test"
    assert "CPUExecutionProvider" in orch.active_providers
    assert isinstance(orch.detector, YoloPoseDetector)
    assert orch.detector.port_refiner is None
    assert isinstance(orch.wire_segmenter, UnetWireSegmenter)
    assert isinstance(orch.ocr, ParseqOcrAdapter)

    ip_orch = orch.with_overrides(wire_mode="ip")
    assert ip_orch.config.wire_mode == "ip"
    assert ip_orch.detector is orch.detector
    assert ip_orch.ocr is orch.ocr
    assert isinstance(ip_orch.wire_segmenter, ClassicalIpWireExtractor)
    assert ip_orch.manifest_version == orch.manifest_version
    assert ip_orch.active_providers == orch.active_providers

    back_to_unet = ip_orch.with_overrides(wire_mode="unet")
    assert back_to_unet.wire_segmenter is orch.wire_segmenter

    ip_only = PipelineOrchestrator.from_ip_baseline(detector=orch.detector, ocr=orch.ocr)
    with pytest.raises(ValueError, match="unet"):
        ip_only.with_overrides(wire_mode="unet")


def test_orchestrator_from_models_dir_loads_optional_port_head_and_verifies_sha256(
    tmp_path: Path,
):
    bundle_dir = _write_test_bundle(tmp_path / "bundle_ph", include_port_head=True)
    img_path = _write_circuit_image(tmp_path / "circuit.png")

    orch = PipelineOrchestrator.from_models_dir(bundle_dir)
    assert isinstance(orch.detector, YoloPoseDetector)
    assert isinstance(orch.detector.port_refiner, CropPortHeadRefiner)

    parse_res = orch.parse(img_path, include_xray=True)
    assert len(parse_res.circuit_ir.components) == 1
    comp = parse_res.circuit_ir.components[0]
    assert comp.type == ComponentType.RESISTOR
    assert comp.params.raw_ocr == "1kΩ"
    # Verify optional port_head refined the keypoints inward from the normalized bbox edges.
    assert comp.sketch_geometry is not None
    x1, _, x2, _ = comp.sketch_geometry.bbox
    assert x1 < comp.sketch_geometry.port_coords[0][0] < comp.sketch_geometry.port_coords[1][0] < x2
    xray_names = {art.name for art in parse_res.xray_artifacts}
    assert {"unet_prob", "unet_binary", "unet_skeleton"}.issubset(xray_names)

    # Tamper with detector artifact -> must raise ModelIntegrityError rather than load silently.
    (bundle_dir / "det.onnx").write_bytes(b"corrupt")
    with pytest.raises(ModelIntegrityError):
        PipelineOrchestrator.from_models_dir(bundle_dir)


def test_api_health_and_mode_switching_with_loaded_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bundle_dir = _write_test_bundle(tmp_path / "bundle")
    img_path = _write_circuit_image(tmp_path / "circuit.png")
    png_bytes = img_path.read_bytes()

    monkeypatch.delenv("INK2SIM_MODELS_DIR", raising=False)
    client = TestClient(create_app(models_dir=bundle_dir))

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    hbody = health.json()
    assert hbody["status"] == "ok"
    assert hbody["models_loaded"] is True
    assert hbody["manifest_version"] == "m2-test"
    assert isinstance(hbody["onnx_providers"], list)
    assert hbody["onnx_providers"]

    dl_resp = client.post(
        "/api/v1/parse",
        files={"file": ("circuit.png", png_bytes, "image/png")},
        data={"pipeline_mode": "dl_hybrid", "include_xray": "true"},
    )
    assert dl_resp.status_code == 200, dl_resp.text
    dl_xrays = {a["name"] for a in dl_resp.json()["xray_artifacts"]}
    assert "unet_binary" in dl_xrays

    ip_resp = client.post(
        "/api/v1/parse",
        files={"file": ("circuit.png", png_bytes, "image/png")},
        data={"pipeline_mode": "ip_baseline", "include_xray": "true"},
    )
    assert ip_resp.status_code == 200, ip_resp.text
    ip_xrays = {a["name"] for a in ip_resp.json()["xray_artifacts"]}
    assert "thresholded" in ip_xrays

    # Env var auto-loading path used by `uvicorn --reload`.
    monkeypatch.setenv("INK2SIM_MODELS_DIR", str(bundle_dir))
    env_client = TestClient(create_app())
    env_health = env_client.get("/api/v1/health").json()
    assert env_health["models_loaded"] is True
    assert env_health["manifest_version"] == "m2-test"


def test_cli_parse_and_run_with_models_dir_and_missing_weights_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bundle_dir = _write_test_bundle(tmp_path / "bundle")
    img_path = _write_circuit_image(tmp_path / "circuit.png")
    monkeypatch.delenv("INK2SIM_MODELS_DIR", raising=False)

    # parse with --models-dir -> exit 0 with valid ParseResult JSON.
    parse_ok = runner.invoke(
        cli_app, ["parse", str(img_path), "--models-dir", str(bundle_dir), "--xray"]
    )
    assert parse_ok.exit_code == 0, parse_ok.output
    parsed = ParseResult.model_validate_json(parse_ok.stdout)
    assert len(parsed.circuit_ir.components) == 1
    assert parsed.circuit_ir.components[0].params.raw_ocr == "1kΩ"
    assert any(a.name == "unet_binary" for a in parsed.xray_artifacts)

    # parse honoring INK2SIM_MODELS_DIR + ip_baseline config preset.
    monkeypatch.setenv("INK2SIM_MODELS_DIR", str(bundle_dir))
    parse_ip = runner.invoke(
        cli_app,
        ["parse", str(img_path), "--config", str(_CONFIGS_DIR / "ip_baseline.yaml"), "--xray"],
    )
    assert parse_ip.exit_code == 0, parse_ip.output
    parsed_ip = ParseResult.model_validate_json(parse_ip.stdout)
    assert any(a.name == "thresholded" for a in parsed_ip.xray_artifacts)

    # run with --models-dir -> valid ParseAndSimulateResponse JSON (exits 1 on ERC failure).
    monkeypatch.delenv("INK2SIM_MODELS_DIR", raising=False)
    run_res = runner.invoke(cli_app, ["run", str(img_path), "--models-dir", str(bundle_dir)])
    assert run_res.exit_code == 1, run_res.output
    combo = ParseAndSimulateResponse.model_validate_json(run_res.stdout)
    assert combo.simulation.converged is False
    assert any(d.code == "MISSING_GROUND" for d in combo.simulation.erc_report.diagnostics)

    # parse and run without --models-dir or env var -> exit 1 with clear message.
    parse_missing = runner.invoke(cli_app, ["parse", str(img_path)])
    assert parse_missing.exit_code == 1
    assert "models-dir" in parse_missing.output.lower() or "weights" in parse_missing.output.lower()
    assert "Traceback" not in parse_missing.output

    run_missing = runner.invoke(cli_app, ["run", str(img_path)])
    assert run_missing.exit_code == 1
    assert "models-dir" in run_missing.output.lower() or "weights" in run_missing.output.lower()
    assert "Traceback" not in run_missing.output


def test_cli_eval_and_serve_wire_models_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bundle_dir = _write_test_bundle(tmp_path / "bundle")
    img_path = _write_circuit_image(tmp_path / "circuit.png")
    manifest_path = tmp_path / "eval_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "id": "s1",
                        "image_path": str(img_path),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("INK2SIM_MODELS_DIR", raising=False)

    eval_ok = runner.invoke(
        cli_app,
        [
            "eval",
            "--dataset",
            str(manifest_path),
            "--mode",
            "dl_hybrid",
            "--models-dir",
            str(bundle_dir),
        ],
    )
    assert eval_ok.exit_code == 0, eval_ok.output
    eval_body = json.loads(eval_ok.stdout)
    assert "level2_erc" in eval_body
    assert "level4_executability" in eval_body

    eval_no_weights = runner.invoke(
        cli_app,
        ["eval", "--dataset", str(manifest_path), "--mode", "dl_hybrid"],
    )
    assert eval_no_weights.exit_code == 1
    assert "dl_hybrid" in eval_no_weights.output

    captured: dict[str, Any] = {}

    def _fake_uvicorn_run(app_arg: Any, **kwargs: Any) -> None:
        captured["app"] = app_arg
        captured["kwargs"] = kwargs

    import ink2sim.cli.main as cli_main

    monkeypatch.setattr(cli_main.uvicorn, "run", _fake_uvicorn_run)

    serve_res = runner.invoke(
        cli_app, ["serve", "--models-dir", str(bundle_dir), "--port", "9999"]
    )
    assert serve_res.exit_code == 0, serve_res.output
    assert captured["kwargs"]["port"] == 9999
    assert captured["kwargs"]["reload"] is False
    health = TestClient(captured["app"]).get("/api/v1/health").json()
    assert health["models_loaded"] is True
    assert health["manifest_version"] == "m2-test"

    import os

    prev_env = os.environ.get("INK2SIM_MODELS_DIR")
    try:
        serve_reload = runner.invoke(
            cli_app, ["serve", "--models-dir", str(bundle_dir), "--reload"]
        )
        assert serve_reload.exit_code == 0, serve_reload.output
        assert captured["app"] == "ink2sim.api.app:app"
        assert captured["kwargs"]["reload"] is True
        assert os.environ["INK2SIM_MODELS_DIR"] == str(bundle_dir.resolve())
    finally:
        if prev_env is None:
            os.environ.pop("INK2SIM_MODELS_DIR", None)
        else:
            os.environ["INK2SIM_MODELS_DIR"] = prev_env


def test_pipeline_config_loads_extended_fields():
    ip_cfg = PipelineConfig.from_yaml(_CONFIGS_DIR / "ip_baseline.yaml")
    assert ip_cfg.models_dir is None
    assert ip_cfg.device == "auto"
    assert ip_cfg.det_conf_threshold == 0.25
    assert ip_cfg.det_component_nms_iou == pytest.approx(0.55)
    assert ip_cfg.det_text_nms_iou == pytest.approx(0.65)
    assert ip_cfg.wire_threshold == pytest.approx(0.55)
    assert ip_cfg.wire_low_threshold == pytest.approx(0.25)
    assert ip_cfg.ocr_decode_mode == "grammar_beam"
    assert ip_cfg.ocr_beam_width == 5
    assert ip_cfg.ocr_grammar_bonus == pytest.approx(2.0)

    dl_cfg = PipelineConfig.from_yaml(_CONFIGS_DIR / "dl_hybrid.yaml")
    assert dl_cfg.models_dir is None
    assert dl_cfg.device == "auto"
    assert dl_cfg.det_conf_threshold == 0.25
    assert dl_cfg.det_component_nms_iou == pytest.approx(0.55)
    assert dl_cfg.det_text_nms_iou == pytest.approx(0.65)
    assert dl_cfg.wire_threshold == pytest.approx(0.55)
    assert dl_cfg.wire_low_threshold == pytest.approx(0.25)
    assert dl_cfg.ocr_decode_mode == "grammar_beam"
    assert dl_cfg.ocr_beam_width == 5
    assert dl_cfg.ocr_grammar_bonus == pytest.approx(2.0)


def test_orchestrator_passes_det_component_nms_iou_to_detector(tmp_path: Path) -> None:
    bundle_dir = _write_test_bundle(tmp_path / "bundle_nms")
    cfg = PipelineConfig(
        mode="dl_hybrid",
        wire_mode="unet",
        device="cpu",
        det_component_nms_iou=0.55,
    )
    orch = PipelineOrchestrator.from_models_dir(bundle_dir, config=cfg)
    assert isinstance(orch.detector, YoloPoseDetector)
    assert orch.detector.component_nms_iou == pytest.approx(0.55)


def test_orchestrator_wires_assoc_scale_mode_and_alpha(tmp_path: Path) -> None:
    from ink2sim.stages.association.hungarian_associator import HungarianAssociator

    bundle_dir = _write_test_bundle(tmp_path / "bundle_assoc")
    cfg = PipelineConfig(
        mode="dl_hybrid",
        wire_mode="unet",
        device="cpu",
        assoc_scale_mode="edge",
        assoc_scale_alpha=1.6,
    )
    orch = PipelineOrchestrator.from_models_dir(bundle_dir, config=cfg)
    assert isinstance(orch.associator, HungarianAssociator)
    assert orch.associator.scale_mode == "edge"
    assert orch.associator.scale_alpha == pytest.approx(1.6)

    cloned = orch.with_overrides(assoc_mode="nearest")
    assert isinstance(cloned.associator, HungarianAssociator)
    assert cloned.associator.mode == "nearest"
    assert cloned.associator.scale_mode == "edge"
    assert cloned.associator.scale_alpha == pytest.approx(1.6)


def test_orchestrator_wires_ocr_grammar_beam_config(tmp_path: Path) -> None:
    bundle_dir = _write_test_bundle(tmp_path / "bundle_ocr_beam")
    cfg = PipelineConfig(
        mode="dl_hybrid",
        wire_mode="unet",
        device="cpu",
        ocr_decode_mode="grammar_beam",
        ocr_beam_width=5,
        ocr_grammar_bonus=2.0,
    )
    orch = PipelineOrchestrator.from_models_dir(bundle_dir, config=cfg)
    assert isinstance(orch.ocr, ParseqOcrAdapter)
    assert orch.ocr.decode_mode == "grammar_beam"
    assert orch.ocr.beam_width == 5
    assert orch.ocr.grammar_bonus == pytest.approx(2.0)


def test_orchestrator_passes_det_text_nms_iou_to_detector(tmp_path: Path) -> None:
    bundle_dir = _write_test_bundle(tmp_path / "bundle_text_nms")
    cfg = PipelineConfig(
        mode="dl_hybrid",
        wire_mode="unet",
        device="cpu",
        det_text_nms_iou=0.50,
    )
    orch = PipelineOrchestrator.from_models_dir(bundle_dir, config=cfg)
    assert isinstance(orch.detector, YoloPoseDetector)
    assert orch.detector.text_nms_iou == pytest.approx(0.50)


def test_orchestrator_passes_wire_low_threshold_to_unet_segmenter(tmp_path: Path) -> None:
    bundle_dir = _write_test_bundle(tmp_path / "bundle_hyst")
    cfg = PipelineConfig(
        mode="dl_hybrid",
        wire_mode="unet",
        device="cpu",
        wire_threshold=0.55,
        wire_low_threshold=0.20,
    )
    orch = PipelineOrchestrator.from_models_dir(bundle_dir, config=cfg)
    assert isinstance(orch.wire_segmenter, UnetWireSegmenter)
    assert orch.wire_segmenter.threshold == pytest.approx(0.55)
    assert orch.wire_segmenter.low_threshold == pytest.approx(0.20)


def test_orchestrator_wires_topology_scale_adaptive(tmp_path: Path) -> None:
    from ink2sim.stages.topology.wire_cc_builder import WireCcTopologyBuilder

    bundle_dir = _write_test_bundle(tmp_path / "bundle_s7")
    cfg = PipelineConfig(
        mode="dl_hybrid",
        wire_mode="unet",
        device="cpu",
        topology_scale_adaptive=True,
    )
    orch = PipelineOrchestrator.from_models_dir(bundle_dir, config=cfg)
    assert isinstance(orch.topology_builder, WireCcTopologyBuilder)
    assert orch.topology_builder.scale_adaptive is True

    cloned = orch.with_overrides(crossing_mode="twopass")
    assert isinstance(cloned.topology_builder, WireCcTopologyBuilder)
    assert cloned.topology_builder.scale_adaptive is True


def test_orchestrator_wires_topology_crossover_keypoints(tmp_path: Path) -> None:
    from ink2sim.stages.topology.wire_cc_builder import WireCcTopologyBuilder

    bundle_dir = _write_test_bundle(tmp_path / "bundle_s8")
    cfg = PipelineConfig(
        mode="dl_hybrid",
        wire_mode="unet",
        device="cpu",
        topology_crossover_keypoints=True,
    )
    orch = PipelineOrchestrator.from_models_dir(bundle_dir, config=cfg)
    assert isinstance(orch.topology_builder, WireCcTopologyBuilder)
    assert orch.topology_builder.use_crossover_keypoints is True

    cloned = orch.with_overrides(crossing_mode="twopass")
    assert isinstance(cloned.topology_builder, WireCcTopologyBuilder)
    assert cloned.topology_builder.use_crossover_keypoints is True
