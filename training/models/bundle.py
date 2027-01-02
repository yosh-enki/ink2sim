"""Model bundle manifest builder verifying ONNX loadability and SHA-256 integrity."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Literal

import onnxruntime as ort
import yaml

from ink2sim.domain.registry import CLASS_ID_TO_TYPE
from ink2sim.runtime.manifest import (
    ENGINEERING_CHARSET,
    ModelArtifactSpec,
    ModelManifest,
    compute_sha256,
)
from ink2sim.stages.ocr.parseq_ocr import OcrCropPadMode

DetectorFormat = Literal["end2end_pose", "raw_pose", "end2end_det", "raw_det", "rtdetr_det"]

_VALID_DETECTOR_FORMATS: frozenset[str] = frozenset(
    {"end2end_pose", "raw_pose", "end2end_det", "raw_det", "rtdetr_det"}
)
_END2END_POSE_ROW_WIDTH = 18
_END2END_DET_ROW_WIDTH = 6


def _normalize_shape(shape: list[Any] | tuple[Any, ...]) -> list[int | str]:
    normalized: list[int | str] = []
    for dim in shape:
        if isinstance(dim, int) and not isinstance(dim, bool) and dim > 0:
            normalized.append(dim)
        else:
            normalized.append("N")
    return normalized


def _stage_artifact(
    src_path: Path,
    models_dir: Path,
    used_filenames: set[str],
    slot: str,
) -> tuple[str, Path]:
    src = Path(src_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"ONNX artifact for '{slot}' not found: {src}")

    if src.is_relative_to(models_dir):
        rel_name = src.relative_to(models_dir).as_posix()
        target = src
    else:
        rel_name = src.name
        target = models_dir / rel_name
        if rel_name in used_filenames and target.resolve() != src:
            raise ValueError(
                f"Filename collision staging '{slot}' artifact {rel_name!r} into {models_dir}."
            )
        shutil.copy2(src, target)

    if rel_name in used_filenames:
        raise ValueError(
            f"Duplicate artifact filename {rel_name!r} assigned to slot '{slot}'."
        )
    used_filenames.add(rel_name)
    return rel_name, target


def _inspect_onnx(path: Path, slot: str) -> tuple[list[int | str], list[int | str]]:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if not inputs:
        raise ValueError(f"ONNX model '{slot}' ({path}) exposes no inputs.")
    if not outputs:
        raise ValueError(f"ONNX model '{slot}' ({path}) exposes no outputs.")
    return _normalize_shape(inputs[0].shape), _normalize_shape(outputs[0].shape)


def _int_dim(shape: list[int | str], idx: int, default: int) -> int:
    if idx < len(shape) and isinstance(shape[idx], int):
        return shape[idx]
    return default


def build_model_manifest(
    models_dir: Path,
    *,
    detector_onnx: Path,
    wire_onnx: Path,
    ocr_onnx: Path,
    port_head_onnx: Path | None = None,
    bundle_version: str = "m2",
    detector_output_format: DetectorFormat = "end2end_pose",
    detector_license: str | None = None,
    detector_extra_metadata: dict[str, Any] | None = None,
    ocr_crop_pad_mode: OcrCropPadMode = "stretch",
    ocr_extra_metadata: dict[str, Any] | None = None,
    training_info: dict[str, Any] | None = None,
) -> Path:
    """Stage/verify ONNX models under ``models_dir`` and write validated ``manifest.yaml``."""
    if detector_output_format not in _VALID_DETECTOR_FORMATS:
        raise ValueError(
            f"detector_output_format must be one of {sorted(_VALID_DETECTOR_FORMATS)}, "
            f"got {detector_output_format!r}."
        )

    resolved_dir = Path(models_dir).resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    used_filenames: set[str] = set()

    det_rel, det_path = _stage_artifact(detector_onnx, resolved_dir, used_filenames, "detector")
    wire_rel, wire_path = _stage_artifact(wire_onnx, resolved_dir, used_filenames, "wire_seg")
    ocr_rel, ocr_path = _stage_artifact(ocr_onnx, resolved_dir, used_filenames, "ocr")

    det_in, det_out = _inspect_onnx(det_path, "detector")
    extra_det_meta = dict(detector_extra_metadata) if detector_extra_metadata else {}
    raw_nc = int(extra_det_meta.get("num_raw_classes", 12))
    if detector_output_format == "end2end_pose":
        if len(det_out) != 3 or det_out[2] != _END2END_POSE_ROW_WIDTH:
            raise ValueError(
                f"Detector output shape {det_out} does not match 'end2end_pose' "
                f"([1, N, {_END2END_POSE_ROW_WIDTH}])."
            )
    elif detector_output_format == "raw_pose":
        expected_ch = 4 + raw_nc + 12
        if len(det_out) != 3 or det_out[1] != expected_ch:
            raise ValueError(
                f"Detector output shape {det_out} does not match 'raw_pose' "
                f"([1, {expected_ch}, M])."
            )
    elif detector_output_format in ("end2end_det", "rtdetr_det"):
        if len(det_out) != 3 or det_out[2] != _END2END_DET_ROW_WIDTH:
            raise ValueError(
                f"Detector output shape {det_out} does not match '{detector_output_format}' "
                f"([1, N, {_END2END_DET_ROW_WIDTH}])."
            )
    else:  # raw_det
        expected_ch = 4 + raw_nc
        if len(det_out) != 3 or det_out[1] != expected_ch:
            raise ValueError(
                f"Detector output shape {det_out} does not match 'raw_det' "
                f"([1, {expected_ch}, M])."
            )

    wire_in, _wire_out = _inspect_onnx(wire_path, "wire_seg")
    ocr_in, ocr_out = _inspect_onnx(ocr_path, "ocr")
    if len(ocr_out) != 3:
        raise ValueError(f"OCR output shape {ocr_out} must be 3D [B, max_len, vocab_size].")
    min_vocab = 1 + len(ENGINEERING_CHARSET)
    if isinstance(ocr_out[2], int) and ocr_out[2] < min_vocab:
        raise ValueError(
            f"OCR output vocab size {ocr_out[2]} is smaller than required minimum {min_vocab}."
        )

    is_pose = detector_output_format in ("end2end_pose", "raw_pose")
    resolved_det_license = (
        detector_license
        if detector_license is not None
        else ("Apache-2.0" if detector_output_format == "rtdetr_det" else "AGPL-3.0-only")
    )
    det_metadata: dict[str, Any] = {
        "output_format": detector_output_format,
        "imgsz": _int_dim(det_in, 2, 1024),
    }
    if is_pose:
        det_metadata["kpt_shape"] = [4, 3]
    if extra_det_meta:
        det_metadata.update(extra_det_meta)

    det_spec = ModelArtifactSpec(
        filename=det_rel,
        sha256=compute_sha256(det_path),
        task="detector_pose" if is_pose else "detector_box",
        input_shape=det_in,
        version=bundle_version,
        license=resolved_det_license,
        metadata=det_metadata,
    )
    wire_spec = ModelArtifactSpec(
        filename=wire_rel,
        sha256=compute_sha256(wire_path),
        task="wire_seg",
        input_shape=wire_in,
        version=bundle_version,
        license="MIT",
        metadata={
            "tile_size": _int_dim(wire_in, 2, 256),
            "output_is_logits": True,
        },
    )
    ocr_metadata: dict[str, Any] = {
        "img_height": _int_dim(ocr_in, 2, 32),
        "img_width": _int_dim(ocr_in, 3, 128),
        "max_len": _int_dim(ocr_out, 1, 24),
        "crop_pad_mode": ocr_crop_pad_mode,
    }
    if ocr_extra_metadata:
        ocr_metadata.update(ocr_extra_metadata)
    ocr_spec = ModelArtifactSpec(
        filename=ocr_rel,
        sha256=compute_sha256(ocr_path),
        task="ocr",
        input_shape=ocr_in,
        version=bundle_version,
        license="Apache-2.0",
        metadata=ocr_metadata,
    )

    port_spec: ModelArtifactSpec | None = None
    if port_head_onnx is not None:
        ph_rel, ph_path = _stage_artifact(port_head_onnx, resolved_dir, used_filenames, "port_head")
        ph_in, ph_out = _inspect_onnx(ph_path, "port_head")
        if len(ph_out) != 4 or (isinstance(ph_out[1], int) and ph_out[1] < 4):
            raise ValueError(
                f"Port-head output shape {ph_out} must be [B, >=4, H, W]."
            )
        port_spec = ModelArtifactSpec(
            filename=ph_rel,
            sha256=compute_sha256(ph_path),
            task="port_heatmap",
            input_shape=ph_in,
            version=bundle_version,
            license="Apache-2.0",
            metadata={
                "crop_size": _int_dim(ph_in, 2, 320),
                "heatmap_size": _int_dim(ph_out, 2, 80),
                "pad_scale": 1.1,
                "peak_threshold": 0.25,
            },
        )

    manifest = ModelManifest(
        bundle_version=bundle_version,
        detector=det_spec,
        wire_seg=wire_spec,
        ocr=ocr_spec,
        port_head=port_spec,
        class_names=[CLASS_ID_TO_TYPE[i].value for i in range(12)],
        charset=list(ENGINEERING_CHARSET),
        training_info=dict(training_info) if training_info is not None else {},
    )

    manifest_path = resolved_dir / "manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(manifest.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    verified = ModelManifest.from_yaml(manifest_path)
    verified.verify_checksums(resolved_dir)
    return manifest_path


__all__ = ["build_model_manifest"]
