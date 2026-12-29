"""Ultralytics YOLO26s-Pose trainer and FP32-parity ONNX exporter."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml
from ultralytics import YOLO

from ink2sim.domain.registry import CLASS_ID_TO_TYPE
from training.models.parity import ParityReport, assert_onnx_parity

_EXPECTED_KPT_SHAPE = [4, 3]
_EXPECTED_CLASS_NAMES = [CLASS_ID_TO_TYPE[i].value for i in range(12)]
_END2END_ROW_WIDTH = 18  # [x1, y1, x2, y2, score, cls_id, 4 * (kx, ky, conf)]
_RAW_CHANNEL_COUNT = 28  # 4 bbox + 12 classes + 4 * 3 keypoints


@dataclass
class YoloPoseTrainConfig:
    """Configuration for YOLO26s-Pose circuit symbol and terminal keypoint training."""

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


def _validate_data_yaml(data_yaml: Path) -> dict[str, Any]:
    yaml_path = Path(data_yaml)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"YOLO dataset YAML not found: {yaml_path}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {yaml_path}, got {type(raw).__name__}.")

    kpt_shape = raw.get("kpt_shape")
    if not isinstance(kpt_shape, (list, tuple)) or list(kpt_shape) != _EXPECTED_KPT_SHAPE:
        raise ValueError(
            f"Dataset YAML {yaml_path} must declare kpt_shape={_EXPECTED_KPT_SHAPE}, "
            f"got {kpt_shape!r}."
        )

    names = raw.get("names")
    if isinstance(names, dict):
        ordered = [names.get(i, names.get(str(i))) for i in range(12)]
    elif isinstance(names, list):
        ordered = list(names)
    else:
        raise ValueError(f"Dataset YAML {yaml_path} must define 12 class names, got {names!r}.")

    if ordered != _EXPECTED_CLASS_NAMES:
        raise ValueError(
            f"Dataset YAML class names {ordered!r} do not match canonical 12-class taxonomy "
            f"{_EXPECTED_CLASS_NAMES!r}."
        )
    return raw


def train_yolo_pose(cfg: YoloPoseTrainConfig) -> Path:
    """Train YOLO26s-Pose using Ultralytics and return the saved ``best.pt`` path."""
    if cfg.imgsz <= 0:
        raise ValueError(f"imgsz must be positive, got {cfg.imgsz}.")
    if cfg.epochs <= 0:
        raise ValueError(f"epochs must be positive, got {cfg.epochs}.")
    if cfg.batch <= 0:
        raise ValueError(f"batch must be positive, got {cfg.batch}.")
    if cfg.lr0 <= 0.0:
        raise ValueError(f"lr0 must be positive, got {cfg.lr0}.")

    data_yaml = Path(cfg.data_yaml).resolve()
    _validate_data_yaml(data_yaml)

    resolved_device = _resolve_yolo_device(cfg.device)
    out_dir = Path(cfg.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    project_dir = Path(cfg.project).resolve() if cfg.project is not None else out_dir

    model = YOLO(cfg.model_spec)
    # In Ultralytics 8.4+, end2end is an architecture YAML flag (not a DEFAULT_CFG train kwarg);
    # verify the loaded pose model actually carries one-to-one NMS-free head branches.
    if cfg.end2end:
        head = model.model.model[-1]
        if getattr(head, "one2one_cv2", None) is None:
            raise ValueError(
                f"Model {cfg.model_spec!r} does not define an end-to-end one2one pose head."
            )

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
    if cfg.smoke:
        train_kwargs["mosaic"] = 0.0
        train_kwargs["mixup"] = 0.0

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


def export_yolo_pose_onnx(
    weights_path: Path,
    out_onnx_path: Path,
    *,
    imgsz: int = 1024,
    end2end: bool = True,
    max_det: int = 300,
    tolerance: float = 1e-3,
) -> ParityReport:
    """Export a YOLO26-Pose checkpoint to opset-17 ONNX and verify FP32 parity.

    Ultralytics 8.4+ toggles the NMS-Free ``end2end`` branch during ONNX export via
    ``nms=False`` (yielding ``[1, min(max_det, anchors), 18]``); ``end2end=False``
    passes ``nms=None`` (yielding raw ``[1, 28, M]``).
    """
    if imgsz <= 0:
        raise ValueError(f"imgsz must be positive, got {imgsz}.")
    if max_det <= 0:
        raise ValueError(f"max_det must be positive, got {max_det}.")
    weights_file = Path(weights_path).resolve()
    if not weights_file.is_file():
        raise FileNotFoundError(f"YOLO-Pose checkpoint not found: {weights_file}")

    onnx_file = Path(out_onnx_path).resolve()
    onnx_file.parent.mkdir(parents=True, exist_ok=True)

    export_wrapper = YOLO(str(weights_file))
    head_check = export_wrapper.model.model[-1]
    head_nc = int(getattr(head_check, "nc", -1))
    raw_kpt_shape = getattr(head_check, "kpt_shape", None)
    head_kpt_shape = list(raw_kpt_shape) if isinstance(raw_kpt_shape, (list, tuple)) else []
    if head_nc != len(_EXPECTED_CLASS_NAMES):
        raise ValueError(
            f"Checkpoint {weights_file} has nc={head_nc}, expected {len(_EXPECTED_CLASS_NAMES)}."
        )
    if head_kpt_shape != _EXPECTED_KPT_SHAPE:
        raise ValueError(
            f"Checkpoint {weights_file} has kpt_shape={head_kpt_shape}, "
            f"expected {_EXPECTED_KPT_SHAPE}."
        )
    if end2end and getattr(head_check, "one2one_cv2", None) is None:
        raise RuntimeError(
            f"Checkpoint {weights_file} lacks one2one_cv2 branch required for end2end=True export."
        )

    export_kwargs: dict[str, Any] = {
        "format": "onnx",
        "opset": 17,
        "imgsz": int(imgsz),
        "simplify": False,
        "nms": (False if end2end else None),
    }
    if end2end:
        export_kwargs["max_det"] = int(max_det)
    exported_raw = export_wrapper.export(**export_kwargs)
    exported_path = Path(exported_raw).resolve()
    _assert_no_external_data(exported_path)
    if exported_path != onnx_file:
        shutil.copy2(exported_path, onnx_file)

    _assert_no_external_data(onnx_file)
    onnx.checker.check_model(str(onnx_file))

    # Reload, select branch BEFORE fuse() (fuse prunes the inactive head branch), and mirror
    # Exporter's Conv+BN fused graph and head settings prior to comparing FP32 outputs.
    pt_model = YOLO(str(weights_file)).model
    pt_model.to(device="cpu", dtype=torch.float32).eval()
    if hasattr(pt_model, "end2end"):
        pt_model.end2end = bool(end2end)
    pt_model.fuse()
    head = pt_model.model[-1]
    head.export = True
    head.format = "onnx"
    head.agnostic_nms = False
    head.shape = None
    if end2end:
        available = sum(
            int(imgsz / s) * int(imgsz / s) for s in pt_model.stride.tolist()
        )
        head.max_det = min(int(max_det), available)

    captured_pre_topk: list[np.ndarray] = []
    orig_postprocess = getattr(head, "postprocess", None)
    if end2end and callable(orig_postprocess):
        def _capture_postprocess(preds: torch.Tensor) -> torch.Tensor:
            captured_pre_topk.append(preds.detach().cpu().numpy().astype(np.float32))
            return orig_postprocess(preds)

        head.postprocess = _capture_postprocess

    rng = np.random.default_rng(0)
    sample_np = rng.random((1, 3, int(imgsz), int(imgsz)), dtype=np.float32)
    try:
        with torch.no_grad():
            pt_raw = pt_model(torch.from_numpy(sample_np))
    finally:
        if end2end and callable(orig_postprocess):
            head.postprocess = orig_postprocess

    if isinstance(pt_raw, (tuple, list)):
        pt_out = pt_raw[0].cpu().numpy().astype(np.float32)
    else:
        pt_out = pt_raw.cpu().numpy().astype(np.float32)

    session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_out = np.asarray(session.run(None, {input_name: sample_np})[0], dtype=np.float32)

    if end2end:
        if ort_out.ndim != 3 or ort_out.shape[0] != 1 or ort_out.shape[2] != _END2END_ROW_WIDTH:
            raise AssertionError(
                f"Expected end2end_pose ONNX output shape (1, N, {_END2END_ROW_WIDTH}), "
                f"got {ort_out.shape}."
            )
    else:
        if ort_out.ndim != 3 or ort_out.shape[0] != 1 or ort_out.shape[1] != _RAW_CHANNEL_COUNT:
            raise AssertionError(
                f"Expected raw_pose ONNX output shape (1, {_RAW_CHANNEL_COUNT}, M), "
                f"got {ort_out.shape}."
            )

    if not end2end:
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
        # TopK breaks near-identical FP32 score ties differently between PyTorch and ONNX Runtime;
        # verify exact numerical parity by aligning each ORT row uniquely to its pre-TopK anchor
        # and checking the sorted top-K score multiset.
        if (
            pt_out.shape != ort_out.shape
            or not np.all(np.isfinite(pt_out))
            or not np.all(np.isfinite(ort_out))
            or not captured_pre_topk
        ):
            raise
        pre = captured_pre_topk[0][0]  # (anchors, 4 + nc + 12)
        num_classes = int(getattr(head, "nc", 12))
        if pre.shape[1] != 4 + num_classes + 12:
            raise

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
            cand = np.concatenate(
                [
                    pre[:, :4],
                    pre[:, 4 + cls_id : 5 + cls_id],
                    np.full((pre.shape[0], 1), float(cls_id), dtype=np.float32),
                    pre[:, 4 + num_classes :],
                ],
                axis=1,
            )
            row_diffs = np.max(np.abs(cand - ort_row[None, :]), axis=1)
            order = np.argsort(row_diffs)
            chosen = None
            for anchor_idx in order:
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
            input_shape=tuple(sample_np.shape),
        )


__all__ = [
    "YoloPoseTrainConfig",
    "export_yolo_pose_onnx",
    "train_yolo_pose",
]
