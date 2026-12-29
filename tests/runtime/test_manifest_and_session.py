from __future__ import annotations

import builtins
from pathlib import Path

import onnx
import pytest
import yaml
from onnx import TensorProto, helper

from ink2sim.domain.registry import CLASS_ID_TO_TYPE
from ink2sim.pipeline.orchestrator import PipelineUnavailableError
from ink2sim.runtime.manifest import (
    ENGINEERING_CHARSET,
    ModelIntegrityError,
    ModelManifest,
    compute_sha256,
)
from ink2sim.runtime.onnx_session import create_onnx_session, select_execution_providers


def _write_dummy_bundle(
    tmp_path: Path,
    *,
    tamper: bool = False,
    tamper_port_head: bool = False,
    bad_classes: bool = False,
    include_port_head: bool = False,
    missing_wire: bool = False,
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    files: dict[str, bytes] = {
        "det.onnx": b"det-bytes",
        "wire.onnx": b"wire-bytes",
        "ocr.onnx": b"ocr-bytes",
    }
    if include_port_head:
        files["port_head.onnx"] = b"port-head-bytes"

    checksums: dict[str, str] = {}
    for name, payload in files.items():
        p = tmp_path / name
        p.write_bytes(payload)
        checksums[name] = compute_sha256(p)

    if tamper:
        (tmp_path / "wire.onnx").write_bytes(b"corrupted-bytes")
    if tamper_port_head and include_port_head:
        (tmp_path / "port_head.onnx").write_bytes(b"corrupted-port-head")
    if missing_wire:
        (tmp_path / "wire.onnx").unlink()

    class_names = [CLASS_ID_TO_TYPE[i].value for i in range(12)]
    if bad_classes:
        class_names[0], class_names[1] = class_names[1], class_names[0]

    manifest: dict[str, object] = {
        "schema_version": "1.0",
        "bundle_version": "m2-test",
        "detector": {
            "filename": "det.onnx",
            "sha256": checksums["det.onnx"],
            "task": "detector_pose",
            "input_shape": [1, 3, 1024, 1024],
            "version": "1.0",
            "license": "AGPL-3.0",
            "metadata": {"output_format": "end2end_pose", "imgsz": 1024},
        },
        "wire_seg": {
            "filename": "wire.onnx",
            "sha256": checksums["wire.onnx"],
            "task": "wire_seg",
            "input_shape": ["N", 3, 256, 256],
            "version": "1.0",
            "license": "MIT",
            "metadata": {"tile_size": 256, "output_is_logits": True},
        },
        "ocr": {
            "filename": "ocr.onnx",
            "sha256": checksums["ocr.onnx"],
            "task": "ocr",
            "input_shape": ["N", 3, 32, 128],
            "version": "1.0",
            "license": "Apache-2.0",
            "metadata": {"img_height": 32, "img_width": 128, "max_len": 24},
        },
        "class_names": class_names,
        "charset": list(ENGINEERING_CHARSET),
    }
    if include_port_head:
        manifest["port_head"] = {
            "filename": "port_head.onnx",
            "sha256": checksums["port_head.onnx"],
            "task": "port_heatmap",
            "input_shape": ["N", 3, 320, 320],
            "version": "1.0",
            "license": "Apache-2.0",
            "metadata": {"crop_size": 320},
        }
        manifest["training_info"] = {"epochs": 1, "dataset": "smoke"}

    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return manifest_path


def _write_tiny_identity_onnx(path: Path) -> Path:
    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    node = helper.make_node("Identity", inputs=["x"], outputs=["y"])
    graph = helper.make_graph([node], "tiny_identity", [x_info], [y_info])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))
    return path


def test_manifest_validates_checksums_and_exact_class_order(tmp_path: Path):
    mpath = _write_dummy_bundle(tmp_path)
    manifest = ModelManifest.from_yaml(mpath)
    manifest.verify_checksums(tmp_path)
    assert len(ENGINEERING_CHARSET) == 74
    assert len(set(ENGINEERING_CHARSET)) == 74
    assert " " in ENGINEERING_CHARSET
    assert "Ω" in ENGINEERING_CHARSET and "µ" in ENGINEERING_CHARSET
    assert manifest.port_head is None
    assert manifest.training_info == {}


def test_manifest_validates_optional_port_head_and_training_info(tmp_path: Path):
    mpath = _write_dummy_bundle(tmp_path, include_port_head=True)
    manifest = ModelManifest.from_yaml(mpath)
    manifest.verify_checksums(tmp_path)
    assert manifest.port_head is not None
    assert manifest.port_head.filename == "port_head.onnx"
    assert manifest.training_info == {"epochs": 1, "dataset": "smoke"}


def test_manifest_rejects_tampered_checksum_missing_file_and_drifted_class_order(tmp_path: Path):
    mpath_tamper = _write_dummy_bundle(tmp_path / "t", tamper=True)
    with pytest.raises(ModelIntegrityError, match="checksum"):
        ModelManifest.from_yaml(mpath_tamper).verify_checksums(tmp_path / "t")

    mpath_port = _write_dummy_bundle(
        tmp_path / "p", include_port_head=True, tamper_port_head=True
    )
    with pytest.raises(ModelIntegrityError, match="checksum"):
        ModelManifest.from_yaml(mpath_port).verify_checksums(tmp_path / "p")

    mpath_missing = _write_dummy_bundle(tmp_path / "m", missing_wire=True)
    with pytest.raises(ModelIntegrityError, match="missing"):
        ModelManifest.from_yaml(mpath_missing).verify_checksums(tmp_path / "m")

    mpath_cls = _write_dummy_bundle(tmp_path / "c", bad_classes=True)
    with pytest.raises(ValueError, match="class_names"):
        ModelManifest.from_yaml(mpath_cls)

    # Trailing newline must not pass SHA-256 regex validation.
    raw_bad_sha = yaml.safe_load(mpath_tamper.read_text(encoding="utf-8"))
    raw_bad_sha["wire_seg"]["sha256"] = raw_bad_sha["wire_seg"]["sha256"] + "\n"
    with pytest.raises(ValueError, match="SHA-256"):
        ModelManifest.model_validate(raw_bad_sha)


def test_provider_selection_prefers_cuda_and_falls_back_to_cpu():
    avail = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert select_execution_providers("auto", avail) == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert select_execution_providers("cpu", avail) == ["CPUExecutionProvider"]
    assert select_execution_providers("auto", ["CPUExecutionProvider"]) == [
        "CPUExecutionProvider"
    ]
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
        select_execution_providers("cuda", ["CPUExecutionProvider"])


def test_create_onnx_session_loads_model_on_cpu_and_handles_missing_deps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model_path = _write_tiny_identity_onnx(tmp_path / "tiny.onnx")
    session, providers = create_onnx_session(model_path, device="cpu", intra_op_threads=1)
    assert providers == ["CPUExecutionProvider"]
    assert session.get_inputs()[0].name == "x"

    with pytest.raises(ModelIntegrityError, match="missing"):
        create_onnx_session(tmp_path / "nonexistent.onnx", device="cpu")

    real_import = builtins.__import__

    def _fail_ort(name: str, *args: object, **kwargs: object):
        if name == "onnxruntime":
            raise ImportError("No module named 'onnxruntime'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fail_ort)
    with pytest.raises(PipelineUnavailableError, match="ONNX Runtime"):
        create_onnx_session(model_path, device="cpu")


def test_example_manifest_is_valid_schema():
    example_path = Path("models/manifest.example.yaml")
    manifest = ModelManifest.from_yaml(example_path)
    assert manifest.charset == list(ENGINEERING_CHARSET)
    assert manifest.port_head is None
    assert manifest.detector.task == "detector_pose"
    assert manifest.wire_seg.task == "wire_seg"
    assert manifest.ocr.task == "ocr"


def test_manifest_rejects_path_traversal_and_absolute_filename_but_allows_subdirs(
    tmp_path: Path,
):
    bundle_dir = tmp_path / "bundle"
    mpath = _write_dummy_bundle(bundle_dir)

    outside_file = tmp_path / "outside.onnx"
    outside_file.write_bytes(b"secret-outside-bytes")
    outside_sha = compute_sha256(outside_file)

    manifest = ModelManifest.from_yaml(mpath)

    # Reject "../" traversal escaping models_dir
    traversal_manifest = manifest.model_copy(
        update={
            "wire_seg": manifest.wire_seg.model_copy(
                update={"filename": "../outside.onnx", "sha256": outside_sha}
            )
        }
    )
    with pytest.raises(ModelIntegrityError, match="escapes"):
        traversal_manifest.verify_checksums(bundle_dir)

    # Reject absolute filename path
    abs_manifest = manifest.model_copy(
        update={
            "wire_seg": manifest.wire_seg.model_copy(
                update={"filename": str(outside_file), "sha256": outside_sha}
            )
        }
    )
    with pytest.raises(ModelIntegrityError, match="relative"):
        abs_manifest.verify_checksums(bundle_dir)

    # Allow subdirectory relative paths inside models_dir
    subdir_file = bundle_dir / "nested" / "wire.onnx"
    subdir_file.parent.mkdir(parents=True, exist_ok=True)
    subdir_file.write_bytes(b"nested-wire-bytes")
    subdir_manifest = manifest.model_copy(
        update={
            "wire_seg": manifest.wire_seg.model_copy(
                update={
                    "filename": "nested/wire.onnx",
                    "sha256": compute_sha256(subdir_file),
                }
            )
        }
    )
    subdir_manifest.verify_checksums(bundle_dir)


def test_create_onnx_session_cuda_fails_loudly_on_silent_cpu_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import onnxruntime as ort

    model_path = _write_tiny_identity_onnx(tmp_path / "tiny.onnx")

    class _FakeCpuOnlySession:
        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        ort,
        "InferenceSession",
        lambda *args, **kwargs: _FakeCpuOnlySession(),
    )

    with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
        create_onnx_session(model_path, device="cuda")


def test_create_onnx_session_preloads_dlls_only_for_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import onnxruntime as ort

    model_path = _write_tiny_identity_onnx(tmp_path / "tiny.onnx")
    calls: list[str] = []

    class _FakeCudaSession:
        def get_providers(self) -> list[str]:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(ort, "preload_dlls", lambda: calls.append("preload"))
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        ort,
        "InferenceSession",
        lambda *args, **kwargs: _FakeCudaSession(),
    )

    # CPU mode should skip preload_dlls().
    create_onnx_session(model_path, device="cpu")
    assert calls == []

    # CUDA mode should invoke preload_dlls() before creating the session.
    _, providers = create_onnx_session(model_path, device="cuda")
    assert calls == ["preload"]
    assert "CUDAExecutionProvider" in providers


