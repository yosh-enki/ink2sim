"""Track D (Detector) OFAT evaluator, refusal/confusion audit, and experiment runner.

Enforces Validation-Only Selection (refusing ``*test*`` manifests unless ``allow_test=True``),
evaluates exported ONNX detectors directly through the production ``YoloPoseDetector``
(supporting ``end2end_pose``, ``raw_pose``, ``end2end_det``, ``raw_det``, ``rtdetr_det``,
Track D4 ``17->12`` auxiliary unsupported collapse, and Track D6 2x2 SAHI + WBF tiling),
reports per-dataset mAP@0.5, mAP@0.5:0.95, RLC-only mAP@0.5, small-object AP
(``text``, ``junction``, ``crossover``), Refusal Precision/Recall + silent substitutions,
cross-class confusions, and CUDA latency/VRAM, and logs every run under
``reports/ofat/<EXP_ID>/`` plus ``reports/ofat/summary.csv``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from ink2sim.domain.registry import REGISTRY, ComponentType
from ink2sim.ports.stages import NormalizedImage, RawDetection
from ink2sim.runtime.onnx_session import DevicePreference
from ink2sim.stages.detect.yolo_pose_detector import OutputFormat, YoloPoseDetector
from training.datasets.schema import AUX17_TO_CANONICAL_CLASS_ID
from training.eval.benchmark_runtime import _sample_process_vram_gb
from training.eval.metrics import _average_precision_for_class, bbox_iou, compute_box_map
from training.eval.ofat import upsert_summary_csv, validate_manifest_split
from training.models.yolo_pose import (
    YoloPoseTrainConfig,
    export_detector_onnx,
    train_yolo_pose,
)

RLC_SIMULATABLE_TYPES: tuple[ComponentType, ...] = tuple(
    ctype for ctype, spec in REGISTRY.items() if spec.v1_simulatable
)
SMALL_OBJECT_TYPES: tuple[ComponentType, ...] = (
    ComponentType.TEXT,
    ComponentType.JUNCTION,
    ComponentType.CROSSOVER,
)
_RLC_TYPE_SET: frozenset[ComponentType] = frozenset(RLC_SIMULATABLE_TYPES)


def _deserialize_detection(raw: Mapping[str, Any]) -> RawDetection:
    bbox_vals = raw["bbox"]
    bbox = (float(bbox_vals[0]), float(bbox_vals[1]), float(bbox_vals[2]), float(bbox_vals[3]))
    keypoints = [(float(kp[0]), float(kp[1]), int(kp[2])) for kp in raw.get("keypoints", [])]
    return RawDetection(
        type=ComponentType(raw["type"]),
        bbox=bbox,
        confidence=float(raw.get("confidence", 1.0)),
        keypoints=keypoints,
    )


def _scale_detection(det: RawDetection, scale: float) -> RawDetection:
    if scale == 1.0:
        return det
    return RawDetection(
        type=det.type,
        bbox=(
            det.bbox[0] * scale,
            det.bbox[1] * scale,
            det.bbox[2] * scale,
            det.bbox[3] * scale,
        ),
        confidence=det.confidence,
        keypoints=[(kx * scale, ky * scale, vis) for kx, ky, vis in det.keypoints],
    )


def _load_normalized_image(img_path: Path, max_long_side: int | None = None) -> NormalizedImage:
    with Image.open(img_path) as img:
        transposed = ImageOps.exif_transpose(img).convert("RGB")
        rgb = np.ascontiguousarray(np.asarray(transposed, dtype=np.uint8))
    orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])
    scale = 1.0
    if max_long_side is not None and max(orig_h, orig_w) > max_long_side:
        scale = float(max_long_side) / float(max(orig_h, orig_w))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        rgb = np.ascontiguousarray(cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA))
    gray = np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    return NormalizedImage(
        rgb_u8=rgb,
        gray_u8=gray,
        original_size=(orig_h, orig_w),
        scale_factor=scale,
        exif_applied=True,
    )


def _compute_refusal_and_confusions(
    preds_per_image: Sequence[Sequence[RawDetection]],
    gts_per_image: Sequence[Sequence[RawDetection]],
    *,
    iou_threshold: float = 0.50,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute unsupported_symbol refusal metrics, silent substitutions, and class confusions."""
    unsup_tp = 0
    unsup_fp = 0
    unsup_fn = 0
    unsup_gt_total = 0
    unsup_pred_total = 0
    silent_substitutions = 0
    confusion_counts: Counter[tuple[str, str]] = Counter()

    for img_preds, img_gts in zip(preds_per_image, gts_per_image, strict=True):
        sorted_preds = sorted(img_preds, key=lambda d: float(d.confidence), reverse=True)
        matched_gt_same: list[bool] = [False] * len(img_gts)
        matched_pred_same: list[bool] = [False] * len(sorted_preds)

        # Pass 1: greedy same-class matching at IoU >= iou_threshold.
        for p_idx, pred in enumerate(sorted_preds):
            best_iou = 0.0
            best_g: int | None = None
            for g_idx, gt in enumerate(img_gts):
                if matched_gt_same[g_idx] or gt.type != pred.type:
                    continue
                iou = bbox_iou(pred.bbox, gt.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_g = g_idx
            if best_g is not None and best_iou >= iou_threshold:
                matched_gt_same[best_g] = True
                matched_pred_same[p_idx] = True

        for g_idx, gt in enumerate(img_gts):
            if gt.type == ComponentType.UNSUPPORTED_SYMBOL:
                unsup_gt_total += 1
                if matched_gt_same[g_idx]:
                    unsup_tp += 1
                else:
                    unsup_fn += 1

        for p_idx, pred in enumerate(sorted_preds):
            if pred.type == ComponentType.UNSUPPORTED_SYMBOL:
                unsup_pred_total += 1
                if not matched_pred_same[p_idx]:
                    unsup_fp += 1

        # Pass 2: cross-class confusions and silent substitutions on unmatched GTs.
        used_cross_pred: set[int] = set()
        for g_idx, gt in enumerate(img_gts):
            if matched_gt_same[g_idx]:
                continue
            best_iou = 0.0
            best_p: int | None = None
            for p_idx, pred in enumerate(sorted_preds):
                if matched_pred_same[p_idx] or p_idx in used_cross_pred or pred.type == gt.type:
                    continue
                iou = bbox_iou(pred.bbox, gt.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_p = p_idx
            if best_p is not None and best_iou >= iou_threshold:
                used_cross_pred.add(best_p)
                pred_type = sorted_preds[best_p].type
                confusion_counts[(gt.type.value, pred_type.value)] += 1
                if gt.type == ComponentType.UNSUPPORTED_SYMBOL and pred_type in _RLC_TYPE_SET:
                    silent_substitutions += 1

    precision = (
        float(unsup_tp) / float(unsup_tp + unsup_fp) if (unsup_tp + unsup_fp) > 0 else None
    )
    recall = float(unsup_tp) / float(unsup_gt_total) if unsup_gt_total > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0.0:
        f1: float | None = 2.0 * precision * recall / (precision + recall)
    elif precision is not None and recall is not None:
        f1 = 0.0
    else:
        f1 = None

    refusal = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": unsup_tp,
        "fp": unsup_fp,
        "fn": unsup_fn,
        "gt_count": unsup_gt_total,
        "pred_count": unsup_pred_total,
        "silent_substitutions": silent_substitutions,
    }
    top_confusions = [
        {"gt": gt_cls, "pred": pred_cls, "count": int(cnt)}
        for (gt_cls, pred_cls), cnt in confusion_counts.most_common(10)
    ]
    return refusal, top_confusions


def _compute_bucket_metrics(
    preds_per_image: Sequence[Sequence[RawDetection]],
    gts_per_image: Sequence[Sequence[RawDetection]],
    latencies_ms: Sequence[float],
) -> dict[str, Any]:
    map_res = compute_box_map(preds_per_image, gts_per_image)
    gt_classes = sorted(
        {det.type for img_gts in gts_per_image for det in img_gts},
        key=lambda t: REGISTRY[t].class_id,
    )
    per_class_ap50: dict[str, float] = {
        cls_type.value: _average_precision_for_class(cls_type, preds_per_image, gts_per_image, 0.50)
        for cls_type in gt_classes
    }
    rlc_present = [
        per_class_ap50[t.value] for t in RLC_SIMULATABLE_TYPES if t.value in per_class_ap50
    ]
    rlc_map50 = float(np.mean(rlc_present)) if rlc_present else None

    small_ap50 = {
        t.value: per_class_ap50[t.value] for t in SMALL_OBJECT_TYPES if t.value in per_class_ap50
    }
    small_mean = float(np.mean(list(small_ap50.values()))) if small_ap50 else None

    refusal, top_confusions = _compute_refusal_and_confusions(preds_per_image, gts_per_image)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.zeros(0)
    return {
        "n_images": len(gts_per_image),
        "map50": float(map_res["map50"]),
        "map50_95": float(map_res["map50_95"]),
        "rlc_map50": rlc_map50,
        "small_object_mean_ap50": small_mean,
        "small_object_ap50": small_ap50,
        "per_class_ap50": per_class_ap50,
        "refusal": refusal,
        "top_confusions": top_confusions,
        "latency_ms_median": float(np.median(lat_arr)) if lat_arr.size else 0.0,
        "latency_ms_mean": float(np.mean(lat_arr)) if lat_arr.size else 0.0,
        "latency_ms_p95": float(np.percentile(lat_arr, 95)) if lat_arr.size else 0.0,
    }


def evaluate_detector_onnx_manifests(
    onnx_path: Path,
    eval_manifests: Mapping[str, Path] | Sequence[Path],
    *,
    imgsz: int = 1024,
    output_format: OutputFormat = "end2end_pose",
    conf_threshold: float = 0.25,
    component_nms_iou: float | None = 0.55,
    text_nms_iou: float | None = 0.65,
    class_id_remap: Mapping[int | str, int] | None = None,
    num_raw_classes: int | None = None,
    tiling_enabled: bool = False,
    tiling_overlap: float = 0.25,
    tiling_min_dim: int = 1600,
    wbf_iou_threshold: float = 0.55,
    max_long_side: int | None = None,
    device: DevicePreference = "auto",
    warmup_runs: int = 2,
    allow_test: bool = False,
) -> dict[str, Any]:
    """Evaluate an exported ONNX detector across validation manifests with production parity."""
    if isinstance(eval_manifests, Mapping):
        manifest_items: list[tuple[str | None, Path]] = [
            (str(label), Path(path)) for label, path in eval_manifests.items()
        ]
    else:
        manifest_items = [(None, Path(path)) for path in eval_manifests]
    if not manifest_items:
        raise ValueError("eval_manifests must be non-empty.")

    # Load and validate all manifests upfront (strict validation-only guard).
    records: list[tuple[str, Path, list[RawDetection]]] = []
    for ds_override, mpath in manifest_items:
        validate_manifest_split(mpath, allow_test=allow_test)
        if not mpath.is_file():
            raise FileNotFoundError(f"Detector eval manifest not found: {mpath}")
        payload = json.loads(mpath.read_text(encoding="utf-8"))
        mdir = mpath.parent
        for sample in payload.get("samples", []):
            raw_dets = sample.get("detections")
            raw_img = sample.get("image_path")
            if raw_dets is None or raw_img is None:
                continue
            p_raw = Path(str(raw_img))
            img_path = p_raw if p_raw.is_absolute() else mdir / p_raw
            if not img_path.is_file():
                raise FileNotFoundError(f"Detector eval image missing: {img_path}")
            gt_dets = [_deserialize_detection(d) for d in raw_dets]
            ds_name = ds_override or str(sample.get("dataset_name") or mpath.stem)
            records.append((ds_name, img_path, gt_dets))

    if not records:
        raise ValueError("No evaluation samples with detection GT found across manifests.")

    detector = YoloPoseDetector(
        model_path=Path(onnx_path),
        device=device,
        imgsz=imgsz,
        conf_threshold=conf_threshold,
        component_nms_iou=component_nms_iou,
        text_nms_iou=text_nms_iou,
        output_format=output_format,
        class_id_remap=class_id_remap,
        num_raw_classes=num_raw_classes,
        tiling_enabled=tiling_enabled,
        tiling_overlap=tiling_overlap,
        tiling_min_dim=tiling_min_dim,
        wbf_iou_threshold=wbf_iou_threshold,
    )

    # Warmup ONNX Runtime session before measuring latencies.
    n_warmup = min(max(0, int(warmup_runs)), len(records))
    for i in range(n_warmup):
        warm_norm = _load_normalized_image(records[i][1], max_long_side=max_long_side)
        detector.detect(warm_norm)

    all_preds: list[list[RawDetection]] = []
    all_gts: list[list[RawDetection]] = []
    all_lats_ms: list[float] = []
    by_ds_preds: dict[str, list[list[RawDetection]]] = defaultdict(list)
    by_ds_gts: dict[str, list[list[RawDetection]]] = defaultdict(list)
    by_ds_lats: dict[str, list[float]] = defaultdict(list)

    peak_vram_gb: float | None = None
    is_cuda = "CUDAExecutionProvider" in detector.active_providers

    for idx, (ds_name, img_path, gt_dets) in enumerate(records):
        norm = _load_normalized_image(img_path, max_long_side=max_long_side)
        scaled_gts = [_scale_detection(d, float(norm.scale_factor)) for d in gt_dets]
        t0 = time.perf_counter()
        preds = detector.detect(norm)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        all_preds.append(preds)
        all_gts.append(scaled_gts)
        all_lats_ms.append(dt_ms)
        by_ds_preds[ds_name].append(preds)
        by_ds_gts[ds_name].append(scaled_gts)
        by_ds_lats[ds_name].append(dt_ms)

        if is_cuda and (idx == 0 or idx == len(records) - 1 or idx % 25 == 0):
            sample_vram = _sample_process_vram_gb()
            if sample_vram is not None:
                peak_vram_gb = (
                    sample_vram if peak_vram_gb is None else max(peak_vram_gb, sample_vram)
                )

    per_dataset = {
        ds_name: _compute_bucket_metrics(
            by_ds_preds[ds_name], by_ds_gts[ds_name], by_ds_lats[ds_name]
        )
        for ds_name in sorted(by_ds_gts)
    }
    overall = _compute_bucket_metrics(all_preds, all_gts, all_lats_ms)

    return {
        "onnx_path": str(onnx_path),
        "active_providers": detector.active_providers,
        "output_format": output_format,
        "imgsz": int(imgsz),
        "conf_threshold": float(conf_threshold),
        "component_nms_iou": component_nms_iou,
        "text_nms_iou": text_nms_iou,
        "num_raw_classes": detector.num_raw_classes,
        "tiling_enabled": bool(tiling_enabled),
        "overall": overall,
        "per_dataset": per_dataset,
        "peak_vram_gib": round(peak_vram_gb, 3) if peak_vram_gb is not None else None,
    }


def _format_summary_row(
    *,
    exp_id: str,
    parent_anchor: str,
    single_factor: str,
    eval_res: dict[str, Any],
    decision: str,
    artifact_dir: Path,
) -> dict[str, Any]:
    per_ds = eval_res["per_dataset"]
    overall = eval_res["overall"]
    cghd = per_ds.get("cghd")
    dig = per_ds.get("digitize_hcd")
    syn = per_ds.get("synthetic_degraded")
    stress = per_ds.get("synthetic_stress") or per_ds.get("synthetic_stress_val")

    primary_parts: list[str] = [f"overall_mAP50={overall['map50']:.4f}"]
    if cghd is not None:
        primary_parts.append(f"cghd_mAP50={cghd['map50']:.4f}")
    if dig is not None:
        primary_parts.append(f"dig_mAP50={dig['map50']:.4f}")
    if stress is not None:
        primary_parts.append(f"stress_mAP50={stress['map50']:.4f}")

    cghd_key = ""
    if cghd is not None:
        rlc_s = f"{cghd['rlc_map50']:.4f}" if cghd["rlc_map50"] is not None else "n/a"
        ref_p = cghd["refusal"]["precision"]
        ref_s = f"{ref_p:.4f}" if ref_p is not None else "n/a"
        cghd_key = (
            f"mAP50={cghd['map50']:.4f} mAP50_95={cghd['map50_95']:.4f} "
            f"RLC={rlc_s} RefPrec={ref_s}"
        )

    syn_map50 = syn["map50"] if syn is not None else overall["map50"]
    vram = eval_res.get("peak_vram_gib")
    return {
        "exp_id": exp_id,
        "track": "D",
        "parent_anchor": parent_anchor,
        "single_factor_changed": single_factor,
        "val_primary_metric": "; ".join(primary_parts),
        "val_l1_map50": f"{syn_map50:.4f}",
        "val_l1_cer": "",
        "val_l2_erc": "",
        "val_l3_iso": "",
        "val_l3_f1": "",
        "val_l4_ac": "",
        "val_l5_1pct": "",
        "val_l5_5pct": "",
        "cghd_val_key_metric": cghd_key,
        "cuda_lat_ms": f"{overall['latency_ms_median']:.2f}",
        "peak_vram_gib": f"{vram:.3f}" if vram is not None else "",
        "decision": decision,
        "artifact_path": str(artifact_dir),
    }


def evaluate_existing_detector_anchor(
    *,
    exp_id: str,
    onnx_path: Path,
    eval_val_manifests: Mapping[str, Path] | Sequence[Path],
    reports_dir: Path,
    summary_csv: Path,
    imgsz: int = 1024,
    output_format: OutputFormat = "end2end_pose",
    single_factor: str = "Frozen D0 baseline (m2-l4-v2 yolo26s_pose.onnx)",
    parent_anchor: str = "E0",
    decision: str = "ANCHOR",
    class_id_remap: Mapping[int | str, int] | None = None,
    num_raw_classes: int | None = None,
    tiling_enabled: bool = False,
    tiling_overlap: float = 0.25,
    tiling_min_dim: int = 1600,
    wbf_iou_threshold: float = 0.55,
    eval_device: DevicePreference = "auto",
    allow_test: bool = False,
) -> dict[str, Any]:
    """Evaluate a pre-existing ONNX detector (e.g. frozen ``D0`` or zero-train ``D6``) & log."""
    eval_res = evaluate_detector_onnx_manifests(
        onnx_path,
        eval_val_manifests,
        imgsz=imgsz,
        output_format=output_format,
        class_id_remap=class_id_remap,
        num_raw_classes=num_raw_classes,
        tiling_enabled=tiling_enabled,
        tiling_overlap=tiling_overlap,
        tiling_min_dim=tiling_min_dim,
        wbf_iou_threshold=wbf_iou_threshold,
        device=eval_device,
        allow_test=allow_test,
    )
    exp_dir = Path(reports_dir) / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "exp_id": exp_id,
        "track": "D",
        "parent_anchor": parent_anchor,
        "single_factor_changed": single_factor,
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "onnx_path": str(onnx_path),
        "output_format": output_format,
        "imgsz": int(imgsz),
        "tiling_enabled": bool(tiling_enabled),
        "eval": eval_res,
        "decision": decision,
    }
    (exp_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    upsert_summary_csv(
        summary_csv,
        _format_summary_row(
            exp_id=exp_id,
            parent_anchor=parent_anchor,
            single_factor=single_factor,
            eval_res=eval_res,
            decision=decision,
            artifact_dir=exp_dir,
        ),
    )
    return report


def run_track_d_experiment(
    *,
    exp_id: str,
    parent_anchor: str,
    single_factor: str,
    train_cfg: YoloPoseTrainConfig,
    eval_val_manifests: Mapping[str, Path] | Sequence[Path],
    reports_dir: Path,
    summary_csv: Path,
    decision: str = "PENDING",
    parity_tolerance: float = 1e-3,
    eval_device: DevicePreference = "auto",
    tiling_enabled: bool = False,
    tiling_overlap: float = 0.25,
    tiling_min_dim: int = 1600,
    wbf_iou_threshold: float = 0.55,
    allow_test: bool = False,
) -> dict[str, Any]:
    """Train, export ONNX with FP32 parity gate, evaluate on val manifests, and log Track D OFAT."""
    weights_path = train_yolo_pose(train_cfg)
    onnx_path = Path(train_cfg.out_dir) / f"{exp_id.lower()}_detector.onnx"
    parity = export_detector_onnx(
        weights_path,
        onnx_path,
        imgsz=train_cfg.imgsz,
        task_mode=train_cfg.task_mode,
        taxonomy_mode=train_cfg.taxonomy_mode,
        arch_family=train_cfg.arch_family,
        end2end=train_cfg.end2end,
        tolerance=parity_tolerance,
    )
    if not parity.passed:
        raise AssertionError(f"Track D {exp_id} failed ONNX FP32 parity: {parity}")

    is_rtdetr = (
        train_cfg.arch_family == "rtdetr"
        or "rtdetr" in Path(train_cfg.model_spec).name.lower()
    )
    output_format: OutputFormat
    if is_rtdetr:
        output_format = "rtdetr_det"
    elif train_cfg.task_mode == "pose":
        output_format = "end2end_pose" if train_cfg.end2end else "raw_pose"
    else:
        output_format = "end2end_det" if train_cfg.end2end else "raw_det"

    is_aux17 = train_cfg.taxonomy_mode == "aux_17"
    class_id_remap = AUX17_TO_CANONICAL_CLASS_ID if is_aux17 else None
    num_raw_classes = 17 if is_aux17 else 12

    eval_res = evaluate_detector_onnx_manifests(
        onnx_path,
        eval_val_manifests,
        imgsz=train_cfg.imgsz,
        output_format=output_format,
        class_id_remap=class_id_remap,
        num_raw_classes=num_raw_classes,
        tiling_enabled=tiling_enabled,
        tiling_overlap=tiling_overlap,
        tiling_min_dim=tiling_min_dim,
        wbf_iou_threshold=wbf_iou_threshold,
        device=eval_device,
        allow_test=allow_test,
    )

    exp_dir = Path(reports_dir) / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "exp_id": exp_id,
        "track": "D",
        "parent_anchor": parent_anchor,
        "single_factor_changed": single_factor,
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "weights_path": str(weights_path),
        "onnx_path": str(onnx_path),
        "output_format": output_format,
        "license": (
            "Apache-2.0 (upstream RT-DETR; trained via Ultralytics AGPL-3.0-only)"
            if is_rtdetr
            else "AGPL-3.0-only"
        ),
        "config": {
            "model_spec": train_cfg.model_spec,
            "task_mode": train_cfg.task_mode,
            "taxonomy_mode": train_cfg.taxonomy_mode,
            "aug_profile": train_cfg.aug_profile,
            "arch_family": train_cfg.arch_family,
            "imgsz": train_cfg.imgsz,
            "epochs": train_cfg.epochs,
            "batch": train_cfg.batch,
            "lr0": train_cfg.lr0,
            "end2end": train_cfg.end2end,
            "seed": train_cfg.seed,
            "num_raw_classes": num_raw_classes,
            "tiling_enabled": bool(tiling_enabled),
        },
        "parity": asdict(parity),
        "eval": eval_res,
        "decision": decision,
    }
    (exp_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    upsert_summary_csv(
        summary_csv,
        _format_summary_row(
            exp_id=exp_id,
            parent_anchor=parent_anchor,
            single_factor=single_factor,
            eval_res=eval_res,
            decision=decision,
            artifact_dir=exp_dir,
        ),
    )
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.eval.ofat_detector",
        description="Evaluate a Track D ONNX detector on validation manifests (validation-only).",
    )
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument(
        "--output-format",
        choices=("end2end_pose", "raw_pose", "end2end_det", "raw_det", "rtdetr_det"),
        default="end2end_pose",
    )
    parser.add_argument("--aux17", action="store_true")
    parser.add_argument("--tiling", action="store_true")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/ofat"))
    parser.add_argument("--summary-csv", type=Path, default=Path("reports/ofat/summary.csv"))
    parser.add_argument("--factor", default="Track D detector evaluation")
    parser.add_argument("--parent-anchor", default="E0")
    parser.add_argument("--decision", default="ANCHOR")
    parser.add_argument("--allow-test", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for evaluating a Track D ONNX detector."""
    args = _build_parser().parse_args(argv)
    rep = evaluate_existing_detector_anchor(
        exp_id=args.exp_id,
        onnx_path=args.onnx,
        eval_val_manifests=args.manifest,
        reports_dir=args.reports_dir,
        summary_csv=args.summary_csv,
        imgsz=args.imgsz,
        output_format=args.output_format,
        single_factor=args.factor,
        parent_anchor=args.parent_anchor,
        decision=args.decision,
        class_id_remap=AUX17_TO_CANONICAL_CLASS_ID if args.aux17 else None,
        num_raw_classes=17 if args.aux17 else 12,
        tiling_enabled=args.tiling,
        eval_device=args.device,
        allow_test=args.allow_test,
    )
    print(json.dumps(rep["eval"]["overall"], indent=2))
    return 0


__all__ = [
    "RLC_SIMULATABLE_TYPES",
    "SMALL_OBJECT_TYPES",
    "evaluate_detector_onnx_manifests",
    "evaluate_existing_detector_anchor",
    "main",
    "run_track_d_experiment",
]

if __name__ == "__main__":
    raise SystemExit(main())
