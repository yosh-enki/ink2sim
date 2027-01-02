"""Ultralytics YOLO26 (Pose / Detect) & RT-DETR trainer and FP32-parity ONNX exporter."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml
from ultralytics import RTDETR, YOLO

from ink2sim.domain.registry import CLASS_ID_TO_TYPE
from training.datasets.schema import AUX17_CLASS_NAMES
from training.models.parity import ParityReport, assert_onnx_parity

DetectorAugProfile = Literal["default", "schematic_safe"]
DetectorTaskMode = Literal["pose", "detect"]
DetectorTaxonomyMode = Literal["canonical_12", "aux_17"]
DetectorArchFamily = Literal["auto", "yolo", "rtdetr"]

_EXPECTED_KPT_SHAPE = [4, 3]
_CANONICAL_12_NAMES = [CLASS_ID_TO_TYPE[i].value for i in range(12)]
_AUX_17_NAMES = list(AUX17_CLASS_NAMES)
_END2END_POSE_ROW_WIDTH = 18  # [x1, y1, x2, y2, score, cls_id, 4 * (kx, ky, conf)]
_END2END_DET_ROW_WIDTH = 6  # [x1, y1, x2, y2, score, cls_id] or [cx, cy, w, h, score, cls_id]

SCHEMATIC_SAFE_AUG_KWARGS: dict[str, float] = {
    "fliplr": 0.0,
    "flipud": 0.0,
    "degrees": 10.0,
    "scale": 0.5,
    "mosaic": 0.7,
    "hsv_h": 0.005,
    "hsv_s": 0.25,
    "hsv_v": 0.30,
}


@dataclass
class YoloPoseTrainConfig:
    """Configuration for YOLO26 (Pose / Detect) or RT-DETR circuit symbol training."""

    data_yaml: Path
    out_dir: Path
    model_spec: str = "yolo26s-pose.pt"
    imgsz: int = 1024
    epochs: int = 100
    batch: int = 16
    seed: int = 42
    device: str = "auto"
    lr0: float = 0.01
    patience: int = 20
    project: Path | None = None
    name: str = "yolo26_pose"
    pretrained: bool = True
    end2end: bool = True
    workers: int = 2
    cache: bool | str = False
    smoke: bool = False
    task_mode: DetectorTaskMode = "pose"
    taxonomy_mode: DetectorTaxonomyMode = "canonical_12"
    aug_profile: DetectorAugProfile = "default"
    arch_family: DetectorArchFamily = "auto"
    close_mosaic: int | None = None


def _expected_class_names(taxonomy_mode: DetectorTaxonomyMode) -> list[str]:
    if taxonomy_mode == "canonical_12":
        return list(_CANONICAL_12_NAMES)
    if taxonomy_mode == "aux_17":
        return list(_AUX_17_NAMES)
    raise ValueError(
        f"taxonomy_mode must be 'canonical_12' or 'aux_17', got {taxonomy_mode!r}."
    )


def _resolve_arch_family(
    model_spec: str, arch_family: DetectorArchFamily
) -> Literal["yolo", "rtdetr"]:
    if arch_family == "yolo":
        return "yolo"
    if arch_family == "rtdetr":
        return "rtdetr"
    if arch_family != "auto":
        raise ValueError(
            f"arch_family must be 'auto', 'yolo', or 'rtdetr', got {arch_family!r}."
        )
    if "rtdetr" in Path(model_spec).name.lower():
        return "rtdetr"
    return "yolo"


def _is_rtdetr_checkpoint(weights_file: Path) -> bool:
    if "rtdetr" in weights_file.name.lower():
        return True
    try:
        ckpt = torch.load(str(weights_file), map_location="cpu", weights_only=False)
    except Exception:
        return False
    if isinstance(ckpt, dict):
        model_obj = ckpt.get("ema") or ckpt.get("model")
        if model_obj is not None and hasattr(model_obj, "model"):
            try:
                head = model_obj.model[-1]
                return head.__class__.__name__ == "RTDETRDecoder"
            except Exception:
                return False
    return False


def _load_ultralytics_model(
    model_spec: str,
    *,
    arch_family: DetectorArchFamily = "auto",
) -> tuple[Any, Literal["yolo", "rtdetr"]]:
    resolved = _resolve_arch_family(model_spec, arch_family)
    if resolved == "yolo" and arch_family == "auto":
        cand = Path(model_spec)
        if cand.is_file() and cand.suffix == ".pt" and _is_rtdetr_checkpoint(cand):
            resolved = "rtdetr"
    if resolved == "rtdetr":
        return RTDETR(model_spec), "rtdetr"
    return YOLO(model_spec), "yolo"


def _assert_no_external_data(onnx_path: Path) -> None:
    sidecar = Path(f"{onnx_path}.data")
    if sidecar.exists():
        raise AssertionError(f"Unexpected external ONNX data sidecar created: {sidecar}")
    proto = onnx.load(str(onnx_path), load_external_data=False)
    for tensor in proto.graph.initializer:
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            raise AssertionError(
                f"ONNX initializer {tensor.name!r} references external data instead of single file."
            )


def _resolve_yolo_device(preference: str) -> str:
    if preference == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    if preference in {"cpu", "mps"}:
        return preference
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
        return "0"
    return preference


def _validate_data_yaml(
    data_yaml: Path,
    *,
    task_mode: DetectorTaskMode = "pose",
    taxonomy_mode: DetectorTaxonomyMode = "canonical_12",
) -> dict[str, Any]:
    yaml_path = Path(data_yaml)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"YOLO dataset YAML not found: {yaml_path}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {yaml_path}, got {type(raw).__name__}.")

    if task_mode == "pose":
        kpt_shape = raw.get("kpt_shape")
        if not isinstance(kpt_shape, (list, tuple)) or list(kpt_shape) != _EXPECTED_KPT_SHAPE:
            raise ValueError(
                f"Dataset YAML {yaml_path} must declare kpt_shape={_EXPECTED_KPT_SHAPE}, "
                f"got {kpt_shape!r}."
            )
    elif task_mode != "detect":
        raise ValueError(f"task_mode must be 'pose' or 'detect', got {task_mode!r}.")

    expected_names = _expected_class_names(taxonomy_mode)
    expected_nc = len(expected_names)
    names = raw.get("names")
    if isinstance(names, dict):
        ordered = [names.get(i, names.get(str(i))) for i in range(expected_nc)]
    elif isinstance(names, list):
        ordered = list(names)
    else:
        raise ValueError(
            f"Dataset YAML {yaml_path} must define {expected_nc} class names, got {names!r}."
        )

    if ordered != expected_names:
        raise ValueError(
            f"Dataset YAML class names {ordered!r} do not match {taxonomy_mode} taxonomy "
            f"{expected_names!r}."
        )
    return raw


def build_yolo_train_kwargs(
    cfg: YoloPoseTrainConfig,
    *,
    resolved_device: str,
) -> dict[str, Any]:
    """Build Ultralytics ``model.train`` kwargs for ``default`` vs ``schematic_safe`` profiles."""
    if cfg.aug_profile not in ("default", "schematic_safe"):
        raise ValueError(
            f"aug_profile must be 'default' or 'schematic_safe', got {cfg.aug_profile!r}."
        )
    data_yaml = Path(cfg.data_yaml).resolve()
    out_dir = Path(cfg.out_dir).resolve()
    project_dir = Path(cfg.project).resolve() if cfg.project is not None else out_dir

    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "imgsz": int(cfg.imgsz),
        "epochs": int(cfg.epochs),
        "batch": int(cfg.batch),
        "seed": int(cfg.seed),
        "device": resolved_device,
        "lr0": float(cfg.lr0),
        "patience": int(cfg.patience),
        "project": str(project_dir),
        "name": cfg.name,
        "exist_ok": True,
        "pretrained": bool(cfg.pretrained),
        "workers": 0 if cfg.smoke else int(cfg.workers),
        "cache": cfg.cache,
        "amp": resolved_device != "cpu",
        "plots": not cfg.smoke,
        "verbose": False,
    }
    if cfg.aug_profile == "schematic_safe":
        train_kwargs.update(SCHEMATIC_SAFE_AUG_KWARGS)
    if cfg.close_mosaic is not None:
        train_kwargs["close_mosaic"] = int(cfg.close_mosaic)
    if cfg.smoke:
        train_kwargs["mosaic"] = 0.0
        train_kwargs["mixup"] = 0.0
    return train_kwargs


def train_yolo_pose(cfg: YoloPoseTrainConfig) -> Path:
    """Train YOLO26 (Pose / Detect) or RT-DETR and return the saved ``best.pt`` path."""
    if cfg.imgsz <= 0:
        raise ValueError(f"imgsz must be positive, got {cfg.imgsz}.")
    if cfg.epochs <= 0:
        raise ValueError(f"epochs must be positive, got {cfg.epochs}.")
    if cfg.batch <= 0:
        raise ValueError(f"batch must be positive, got {cfg.batch}.")
    if cfg.lr0 <= 0.0:
        raise ValueError(f"lr0 must be positive, got {cfg.lr0}.")

    resolved_arch = _resolve_arch_family(cfg.model_spec, cfg.arch_family)
    if resolved_arch == "rtdetr" and cfg.task_mode != "detect":
        raise ValueError(
            f"RT-DETR model {cfg.model_spec!r} supports task_mode='detect' only, "
            f"got {cfg.task_mode!r}."
        )

    data_yaml = Path(cfg.data_yaml).resolve()
    _validate_data_yaml(data_yaml, task_mode=cfg.task_mode, taxonomy_mode=cfg.taxonomy_mode)

    resolved_device = _resolve_yolo_device(cfg.device)
    out_dir = Path(cfg.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    project_dir = Path(cfg.project).resolve() if cfg.project is not None else out_dir

    model, resolved_arch = _load_ultralytics_model(cfg.model_spec, arch_family=cfg.arch_family)
    head = model.model.model[-1]
    if resolved_arch == "yolo" and cfg.end2end:
        # In Ultralytics 8.4+, end2end is an architecture YAML flag; verify one2one head exists.
        if getattr(head, "one2one_cv2", None) is None:
            raise ValueError(
                f"Model {cfg.model_spec!r} does not define an end-to-end one2one head."
            )

    train_kwargs = build_yolo_train_kwargs(cfg, resolved_device=resolved_device)
    model.train(**train_kwargs)

    trainer = getattr(model, "trainer", None)
    save_dir = Path(trainer.save_dir) if trainer is not None else project_dir / cfg.name
    best_path = save_dir / "weights" / "best.pt"
    last_path = save_dir / "weights" / "last.pt"
    if best_path.is_file():
        return best_path
    if last_path.is_file():
        return last_path
    raise FileNotFoundError(
        f"Ultralytics training completed without saving weights under {save_dir / 'weights'}."
    )


def _verify_rtdetr_topk_parity(
    *,
    pt_out: np.ndarray,
    ort_out: np.ndarray,
    pre_boxes: np.ndarray,
    pre_scores: np.ndarray,
    num_classes: int,
    tolerance: float,
    input_shape: tuple[int, ...],
) -> ParityReport:
    if (
        pt_out.shape != ort_out.shape
        or not np.all(np.isfinite(pt_out))
        or not np.all(np.isfinite(ort_out))
    ):
        raise AssertionError("RT-DETR ONNX parity mismatch with non-finite values or shape drift.")

    boxes = pre_boxes[0]  # (num_queries, 4)
    scores = pre_scores[0]  # (num_queries, nc)
    pt_scores_sorted = np.sort(pt_out[0, :, 4])[::-1]
    ort_scores_sorted = np.sort(ort_out[0, :, 4])[::-1]
    cutoff_score = float(pt_scores_sorted[-1])
    pt_matched = np.empty_like(ort_out)
    used_pairs: set[tuple[int, int]] = set()

    for row_idx, ort_row in enumerate(ort_out[0]):
        cls_f = float(ort_row[5])
        cls_id = int(round(cls_f))
        if abs(cls_f - cls_id) > 1e-4 or not (0 <= cls_id < num_classes):
            raise AssertionError(
                f"RT-DETR ONNX row {row_idx} has invalid class index {cls_f!r}."
            )
        if float(ort_row[4]) < cutoff_score - float(tolerance):
            raise AssertionError(
                f"RT-DETR ONNX row {row_idx} score {float(ort_row[4]):.6e} falls below "
                f"PyTorch top-K cutoff {cutoff_score:.6e} beyond tolerance {tolerance:.3e}."
            )
        cand = np.concatenate(
            [
                boxes,
                scores[:, cls_id : cls_id + 1],
                np.full((boxes.shape[0], 1), float(cls_id), dtype=np.float32),
            ],
            axis=1,
        )
        row_diffs = np.max(np.abs(cand - ort_row[None, :]), axis=1)
        chosen: tuple[int, int] | None = None
        for query_idx in np.argsort(row_diffs):
            pair = (int(query_idx), cls_id)
            if pair not in used_pairs:
                chosen = pair
                break
        if chosen is None:
            raise AssertionError("Unable to match RT-DETR ORT rows uniquely to pre-TopK queries.")
        used_pairs.add(chosen)
        pt_matched[0, row_idx] = cand[chosen[0]]

    return assert_onnx_parity(
        [pt_matched, pt_scores_sorted],
        [ort_out, ort_scores_sorted],
        tolerance=tolerance,
        input_shape=input_shape,
    )


def _verify_yolo_end2end_topk_parity(
    *,
    pt_out: np.ndarray,
    ort_out: np.ndarray,
    pre: np.ndarray,
    num_classes: int,
    extra_cols: int,
    tolerance: float,
    input_shape: tuple[int, ...],
) -> ParityReport:
    if (
        pt_out.shape != ort_out.shape
        or not np.all(np.isfinite(pt_out))
        or not np.all(np.isfinite(ort_out))
        or pre.shape[1] != 4 + num_classes + extra_cols
    ):
        raise AssertionError("YOLO end2end ONNX parity mismatch with shape or finiteness failure.")

    pt_scores_sorted = np.sort(pt_out[0, :, 4])[::-1]
    ort_scores_sorted = np.sort(ort_out[0, :, 4])[::-1]
    cutoff_score = float(pt_scores_sorted[-1])
    pt_matched = np.empty_like(ort_out)
    used_pairs: set[tuple[int, int]] = set()
    for row_idx, ort_row in enumerate(ort_out[0]):
        cls_f = float(ort_row[5])
        cls_id = int(round(cls_f))
        if abs(cls_f - cls_id) > 1e-4 or not (0 <= cls_id < num_classes):
            raise AssertionError(
                f"ONNX end2end row {row_idx} has invalid class index {cls_f!r}."
            )
        if float(ort_row[4]) < cutoff_score - float(tolerance):
            raise AssertionError(
                f"ONNX end2end row {row_idx} score {float(ort_row[4]):.6e} falls below "
                f"PyTorch top-K cutoff {cutoff_score:.6e} beyond tolerance {tolerance:.3e}."
            )
        parts = [
            pre[:, :4],
            pre[:, 4 + cls_id : 5 + cls_id],
            np.full((pre.shape[0], 1), float(cls_id), dtype=np.float32),
        ]
        if extra_cols > 0:
            parts.append(pre[:, 4 + num_classes :])
        cand = np.concatenate(parts, axis=1)
        row_diffs = np.max(np.abs(cand - ort_row[None, :]), axis=1)
        chosen: tuple[int, int] | None = None
        for anchor_idx in np.argsort(row_diffs):
            pair = (int(anchor_idx), cls_id)
            if pair not in used_pairs:
                chosen = pair
                break
        if chosen is None:
            raise AssertionError("Unable to match ORT detections uniquely to pre-TopK anchors.")
        used_pairs.add(chosen)
        pt_matched[0, row_idx] = cand[chosen[0]]

    return assert_onnx_parity(
        [pt_matched, pt_scores_sorted],
        [ort_out, ort_scores_sorted],
        tolerance=tolerance,
        input_shape=input_shape,
    )


def export_detector_onnx(
    weights_path: Path,
    out_onnx_path: Path,
    *,
    imgsz: int = 1024,
    task_mode: DetectorTaskMode | None = None,
    taxonomy_mode: DetectorTaxonomyMode = "canonical_12",
    arch_family: DetectorArchFamily = "auto",
    end2end: bool = True,
    max_det: int = 300,
    tolerance: float = 1e-3,
) -> ParityReport:
    """Export YOLO26 (Pose/Detect) or RT-DETR checkpoint to opset-17 ONNX and verify FP32 parity."""
    if imgsz <= 0:
        raise ValueError(f"imgsz must be positive, got {imgsz}.")
    if max_det <= 0:
        raise ValueError(f"max_det must be positive, got {max_det}.")
    weights_file = Path(weights_path).resolve()
    if not weights_file.is_file():
        raise FileNotFoundError(f"Detector checkpoint not found: {weights_file}")

    expected_nc = len(_expected_class_names(taxonomy_mode))
    onnx_file = Path(out_onnx_path).resolve()
    onnx_file.parent.mkdir(parents=True, exist_ok=True)

    export_wrapper, resolved_arch = _load_ultralytics_model(
        str(weights_file), arch_family=arch_family
    )
    head_check = export_wrapper.model.model[-1]
    is_rtdetr = resolved_arch == "rtdetr" or head_check.__class__.__name__ == "RTDETRDecoder"
    raw_kpt_shape = getattr(head_check, "kpt_shape", None)
    has_pose_head = isinstance(raw_kpt_shape, (list, tuple)) and len(raw_kpt_shape) == 2

    resolved_task: DetectorTaskMode
    if task_mode is not None:
        resolved_task = task_mode
    else:
        resolved_task = "pose" if has_pose_head else "detect"

    head_nc = int(getattr(head_check, "nc", -1))
    if head_nc != expected_nc:
        raise ValueError(
            f"Checkpoint {weights_file} has nc={head_nc}, expected {expected_nc} "
            f"for taxonomy_mode={taxonomy_mode!r}."
        )
    if resolved_task == "pose":
        head_kpt_shape = list(raw_kpt_shape) if has_pose_head else []
        if head_kpt_shape != _EXPECTED_KPT_SHAPE:
            raise ValueError(
                f"Checkpoint {weights_file} has kpt_shape={head_kpt_shape}, "
                f"expected {_EXPECTED_KPT_SHAPE}."
            )
    elif is_rtdetr and not end2end:
        raise ValueError("RT-DETR is inherently end-to-end; set end2end=True.")

    if not is_rtdetr and end2end and getattr(head_check, "one2one_cv2", None) is None:
        raise RuntimeError(
            f"Checkpoint {weights_file} lacks one2one_cv2 branch required for end2end=True export."
        )

    export_kwargs: dict[str, Any] = {
        "format": "onnx",
        "opset": 17,
        "imgsz": int(imgsz),
        "simplify": False,
    }
    if not is_rtdetr:
        export_kwargs["nms"] = False if end2end else None
        if end2end:
            export_kwargs["max_det"] = int(max_det)
    else:
        export_kwargs["max_det"] = int(max_det)

    exported_raw = export_wrapper.export(**export_kwargs)
    exported_path = Path(exported_raw).resolve()
    _assert_no_external_data(exported_path)
    if exported_path != onnx_file:
        shutil.copy2(exported_path, onnx_file)

    _assert_no_external_data(onnx_file)
    onnx.checker.check_model(str(onnx_file))

    pt_wrapper, _ = _load_ultralytics_model(str(weights_file), arch_family=resolved_arch)
    pt_model = pt_wrapper.model
    pt_model.to(device="cpu", dtype=torch.float32).eval()
    if not is_rtdetr and hasattr(pt_model, "end2end"):
        pt_model.end2end = bool(end2end)
    pt_model.fuse()
    head = pt_model.model[-1]
    head.export = True
    head.format = "onnx"
    if not is_rtdetr:
        head.agnostic_nms = False
        head.shape = None
        if end2end:
            available = sum(
                int(imgsz / s) * int(imgsz / s) for s in pt_model.stride.tolist()
            )
            head.max_det = min(int(max_det), available)
    else:
        head.max_det = int(max_det)

    captured_yolo_pre: list[np.ndarray] = []
    captured_rtdetr_pre: list[tuple[np.ndarray, np.ndarray]] = []
    orig_postprocess = getattr(head, "postprocess", None)
    if callable(orig_postprocess):
        if is_rtdetr:
            def _capture_rt(boxes: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
                captured_rtdetr_pre.append(
                    (
                        boxes.detach().cpu().numpy().astype(np.float32),
                        scores.detach().cpu().numpy().astype(np.float32),
                    )
                )
                return orig_postprocess(boxes, scores)

            head.postprocess = _capture_rt
        elif end2end:
            def _capture_yolo(preds: torch.Tensor) -> torch.Tensor:
                captured_yolo_pre.append(preds.detach().cpu().numpy().astype(np.float32))
                return orig_postprocess(preds)

            head.postprocess = _capture_yolo

    rng = np.random.default_rng(0)
    sample_np = rng.random((1, 3, int(imgsz), int(imgsz)), dtype=np.float32)
    try:
        with torch.no_grad():
            pt_raw = pt_model(torch.from_numpy(sample_np))
    finally:
        if callable(orig_postprocess):
            head.postprocess = orig_postprocess

    if isinstance(pt_raw, (tuple, list)):
        pt_out = pt_raw[0].cpu().numpy().astype(np.float32)
    else:
        pt_out = pt_raw.cpu().numpy().astype(np.float32)

    session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_out = np.asarray(session.run(None, {input_name: sample_np})[0], dtype=np.float32)

    extra_cols = 12 if resolved_task == "pose" else 0
    if is_rtdetr:
        if ort_out.ndim != 3 or ort_out.shape[0] != 1 or ort_out.shape[2] != _END2END_DET_ROW_WIDTH:
            raise AssertionError(
                f"Expected rtdetr_det ONNX output shape (1, N, {_END2END_DET_ROW_WIDTH}), "
                f"got {ort_out.shape}."
            )
    elif end2end:
        exp_width = _END2END_POSE_ROW_WIDTH if resolved_task == "pose" else _END2END_DET_ROW_WIDTH
        if ort_out.ndim != 3 or ort_out.shape[0] != 1 or ort_out.shape[2] != exp_width:
            raise AssertionError(
                f"Expected end2end ONNX output shape (1, N, {exp_width}), got {ort_out.shape}."
            )
    else:
        exp_ch = 4 + expected_nc + extra_cols
        if ort_out.ndim != 3 or ort_out.shape[0] != 1 or ort_out.shape[1] != exp_ch:
            raise AssertionError(
                f"Expected raw ONNX output shape (1, {exp_ch}, M), got {ort_out.shape}."
            )

    if not end2end and not is_rtdetr:
        return assert_onnx_parity(
            [pt_out],
            [ort_out],
            tolerance=tolerance,
            input_shape=tuple(sample_np.shape),
        )

    try:
        return assert_onnx_parity(
            [pt_out],
            [ort_out],
            tolerance=tolerance,
            input_shape=tuple(sample_np.shape),
        )
    except AssertionError:
        if is_rtdetr and captured_rtdetr_pre:
            pre_boxes, pre_scores = captured_rtdetr_pre[0]
            return _verify_rtdetr_topk_parity(
                pt_out=pt_out,
                ort_out=ort_out,
                pre_boxes=pre_boxes,
                pre_scores=pre_scores,
                num_classes=expected_nc,
                tolerance=tolerance,
                input_shape=tuple(sample_np.shape),
            )
        if not is_rtdetr and captured_yolo_pre:
            return _verify_yolo_end2end_topk_parity(
                pt_out=pt_out,
                ort_out=ort_out,
                pre=captured_yolo_pre[0][0],
                num_classes=expected_nc,
                extra_cols=extra_cols,
                tolerance=tolerance,
                input_shape=tuple(sample_np.shape),
            )
        raise


def export_yolo_pose_onnx(
    weights_path: Path,
    out_onnx_path: Path,
    *,
    imgsz: int = 1024,
    end2end: bool = True,
    max_det: int = 300,
    tolerance: float = 1e-3,
) -> ParityReport:
    """Export a YOLO26-Pose checkpoint to opset-17 ONNX and verify FP32 parity."""
    return export_detector_onnx(
        weights_path,
        out_onnx_path,
        imgsz=imgsz,
        task_mode="pose",
        taxonomy_mode="canonical_12",
        arch_family="yolo",
        end2end=end2end,
        max_det=max_det,
        tolerance=tolerance,
    )


__all__ = [
    "SCHEMATIC_SAFE_AUG_KWARGS",
    "DetectorArchFamily",
    "DetectorAugProfile",
    "DetectorTaskMode",
    "DetectorTaxonomyMode",
    "YoloPoseTrainConfig",
    "build_yolo_train_kwargs",
    "export_detector_onnx",
    "export_yolo_pose_onnx",
    "train_yolo_pose",
]
