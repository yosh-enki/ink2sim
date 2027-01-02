"""ONNX YOLO26s-Pose detector adapter (Stage 2, DetectorPort)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from ink2sim.domain.registry import CLASS_ID_TO_TYPE, ComponentType
from ink2sim.ports.stages import NormalizedImage, RawDetection
from ink2sim.runtime.onnx_session import DevicePreference
from ink2sim.stages.detect.port_heatmap_head import (
    MAX_KEYPOINTS,
    CropPortHeadRefiner,
    expected_keypoint_count,
    is_finite_real,
    is_valid_int,
    resolve_onnx_session,
    validate_rgb_image,
)

OutputFormat = Literal["end2end_pose", "raw_pose", "end2end_det", "raw_det", "rtdetr_det"]

_NUM_CLASSES = len(CLASS_ID_TO_TYPE)
_KPT_STRIDE = 3
_END2END_DET_ROW_WIDTH = 6  # [x1, y1, x2, y2, score, cls_id] or [cx, cy, w, h, score, cls_id]
_END2END_ROW_WIDTH = 6 + MAX_KEYPOINTS * _KPT_STRIDE  # 18
_VALID_OUTPUT_FORMATS: frozenset[str] = frozenset(
    {"end2end_pose", "raw_pose", "end2end_det", "raw_det", "rtdetr_det"}
)
_STRUCTURAL_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.TEXT, ComponentType.JUNCTION, ComponentType.CROSSOVER}
)


def letterbox_rgb(
    rgb_u8: np.ndarray,
    target_size: int = 1024,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize ``rgb_u8`` preserving aspect ratio and pad symmetrically to a square canvas.

    Returns ``(padded_rgb, scale, (pad_x, pad_y))`` where ``(pad_x, pad_y)`` is the
    top-left offset of the resized image inside the ``target_size x target_size`` canvas.
    """
    h, w = validate_rgb_image(rgb_u8)
    if not is_valid_int(target_size) or target_size <= 0:
        raise ValueError(f"target_size must be a positive integer, got {target_size!r}.")
    if not is_valid_int(pad_value) or not (0 <= pad_value <= 255):
        raise ValueError(f"pad_value must be an integer in [0, 255], got {pad_value!r}.")

    scale = min(target_size / float(w), target_size / float(h))
    new_w = min(target_size, max(1, int(round(w * scale))))
    new_h = min(target_size, max(1, int(round(h * scale))))

    rgb_c = np.ascontiguousarray(rgb_u8)
    if new_w == w and new_h == h:
        resized = rgb_c
    else:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb_c, (new_w, new_h), interpolation=interp)

    pad_w = target_size - new_w
    pad_h = target_size - new_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )
    return np.ascontiguousarray(padded, dtype=np.uint8), float(scale), (
        float(pad_left),
        float(pad_top),
    )


def _nms_indices(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy IoU-based non-maximum suppression returning kept indices."""
    order = np.argsort(-scores, kind="stable")
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []

    while order.size > 0:
        cur = int(order[0])
        keep.append(cur)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[cur, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[cur, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[cur, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[cur, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[cur] + areas[rest] - inter
        ious = np.where(union > 0.0, inter / union, 0.0)
        order = rest[ious <= iou_threshold]

    return keep


def _apply_nms_to_subset(
    detections: list[RawDetection], iou_threshold: float
) -> list[RawDetection]:
    if len(detections) <= 1:
        return list(detections)
    boxes = np.asarray([d.bbox for d in detections], dtype=np.float32)
    scores = np.asarray([d.confidence for d in detections], dtype=np.float32)
    keep = _nms_indices(boxes, scores, iou_threshold)
    return [detections[idx] for idx in keep]


def _apply_component_agnostic_nms(
    detections: list[RawDetection], iou_threshold: float
) -> list[RawDetection]:
    """Suppress overlapping same/cross-class component ghosts without dropping refusals.

    Structural classes (``text``, ``junction``, ``crossover``) are kept untouched.
    ``unsupported_symbol`` undergoes same-class NMS only so a simulatable component can
    never suppress a refusal detection (Refusal > Silent Substitution).
    """
    if len(detections) <= 1:
        return list(detections)

    structural: list[RawDetection] = []
    unsupported: list[RawDetection] = []
    simulatable: list[RawDetection] = []
    for det in detections:
        if det.type in _STRUCTURAL_TYPES:
            structural.append(det)
        elif det.type == ComponentType.UNSUPPORTED_SYMBOL:
            unsupported.append(det)
        else:
            simulatable.append(det)

    kept = (
        structural
        + _apply_nms_to_subset(unsupported, iou_threshold)
        + _apply_nms_to_subset(simulatable, iou_threshold)
    )
    kept.sort(key=lambda d: d.confidence, reverse=True)
    return kept


def _apply_text_nms(
    detections: list[RawDetection], iou_threshold: float
) -> list[RawDetection]:
    """Suppress duplicate overlapping ``text`` detections via same-class NMS only."""
    if len(detections) <= 1:
        return list(detections)

    texts = [d for d in detections if d.type == ComponentType.TEXT]
    if len(texts) <= 1:
        return list(detections)
    others = [d for d in detections if d.type != ComponentType.TEXT]
    kept = others + _apply_nms_to_subset(texts, iou_threshold)
    kept.sort(key=lambda d: d.confidence, reverse=True)
    return kept


def _normalize_class_id_remap(
    class_id_remap: Mapping[int | str, int] | None,
) -> dict[int, int] | None:
    if class_id_remap is None:
        return None
    normalized: dict[int, int] = {}
    for raw_k, raw_v in class_id_remap.items():
        if isinstance(raw_k, bool):
            raise ValueError(f"class_id_remap key must be an int or numeric str, got {raw_k!r}.")
        try:
            src_id = int(raw_k)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"class_id_remap key must be an int or numeric str, got {raw_k!r}."
            ) from exc
        if src_id < 0:
            raise ValueError(f"class_id_remap source class_id must be >= 0, got {src_id}.")
        if not is_valid_int(raw_v) or int(raw_v) not in CLASS_ID_TO_TYPE:
            raise ValueError(
                f"class_id_remap target {raw_v!r} for source {src_id} is not a canonical "
                f"class ID in {sorted(CLASS_ID_TO_TYPE)}."
            )
        dst_id = int(raw_v)
        if src_id in CLASS_ID_TO_TYPE and src_id != dst_id:
            raise ValueError(
                f"class_id_remap cannot silently remap canonical class {src_id} -> {dst_id}."
            )
        normalized[src_id] = dst_id
    return normalized


def _validate_class_id(
    raw_cls_id: float,
    class_id_remap: Mapping[int, int] | None = None,
) -> int:
    if not math.isfinite(raw_cls_id) or abs(raw_cls_id - round(raw_cls_id)) > 1e-4:
        raise ValueError(
            f"Unknown detector class_id {raw_cls_id!r}; expected integer ID in "
            f"{sorted(CLASS_ID_TO_TYPE)}."
        )
    cls_id = int(round(raw_cls_id))
    if class_id_remap is not None and cls_id in class_id_remap:
        cls_id = class_id_remap[cls_id]
    if cls_id not in CLASS_ID_TO_TYPE:
        valid_ids = (
            sorted(set(CLASS_ID_TO_TYPE) | set(class_id_remap))
            if class_id_remap is not None
            else sorted(CLASS_ID_TO_TYPE)
        )
        raise ValueError(
            f"Unknown detector class_id {cls_id}; expected one of {valid_ids}."
        )
    return cls_id


def _build_detection(
    *,
    bbox_lb: tuple[float, float, float, float],
    score: float,
    raw_cls_id: float,
    kpts_raw: np.ndarray | None,
    scale: float,
    pad_x: float,
    pad_y: float,
    img_w: int,
    img_h: int,
    kpt_threshold: float,
    class_id_remap: Mapping[int, int] | None = None,
) -> RawDetection | None:
    cls_id = _validate_class_id(raw_cls_id, class_id_remap=class_id_remap)
    cls_type = CLASS_ID_TO_TYPE[cls_id]

    if not all(math.isfinite(v) for v in bbox_lb):
        return None
    x1 = float(np.clip((bbox_lb[0] - pad_x) / scale, 0.0, float(img_w)))
    y1 = float(np.clip((bbox_lb[1] - pad_y) / scale, 0.0, float(img_h)))
    x2 = float(np.clip((bbox_lb[2] - pad_x) / scale, 0.0, float(img_w)))
    y2 = float(np.clip((bbox_lb[3] - pad_y) / scale, 0.0, float(img_h)))
    if x2 <= x1 or y2 <= y1:
        return None

    keypoints: list[tuple[float, float, int]] = []
    if kpts_raw is not None:
        kpt_count = expected_keypoint_count(cls_type)
        for k in range(kpt_count):
            base = k * _KPT_STRIDE
            kx_raw = float(kpts_raw[base])
            ky_raw = float(kpts_raw[base + 1])
            kp_conf = float(kpts_raw[base + 2])
            if math.isfinite(kx_raw) and math.isfinite(ky_raw) and math.isfinite(kp_conf):
                kx = float(np.clip((kx_raw - pad_x) / scale, 0.0, float(img_w)))
                ky = float(np.clip((ky_raw - pad_y) / scale, 0.0, float(img_h)))
                vis = 2 if kp_conf >= kpt_threshold else 0
            else:
                kx, ky, vis = 0.0, 0.0, 0
            keypoints.append((kx, ky, vis))

    return RawDetection(
        type=cls_type,
        bbox=(x1, y1, x2, y2),
        confidence=float(score),
        keypoints=keypoints,
    )


def _compute_tile_windows(
    img_w: int,
    img_h: int,
    grid: tuple[int, int],
    overlap: float,
) -> list[tuple[int, int, int, int]]:
    """Compute overlapping ``(x0, y0, x1, y1)`` SAHI tile windows covering the full image."""
    cols, rows = grid
    tile_w = img_w if cols <= 1 else max(1, int(math.ceil(img_w / (cols - overlap * (cols - 1)))))
    tile_h = img_h if rows <= 1 else max(1, int(math.ceil(img_h / (rows - overlap * (rows - 1)))))
    tile_w = min(img_w, tile_w)
    tile_h = min(img_h, tile_h)

    xs = (
        [0]
        if cols <= 1
        else [int(round(i * (img_w - tile_w) / float(cols - 1))) for i in range(cols)]
    )
    ys = (
        [0]
        if rows <= 1
        else [int(round(j * (img_h - tile_h) / float(rows - 1))) for j in range(rows)]
    )
    windows: list[tuple[int, int, int, int]] = []
    for y0 in ys:
        y1 = min(img_h, y0 + tile_h)
        for x0 in xs:
            x1 = min(img_w, x0 + tile_w)
            windows.append((x0, y0, x1, y1))
    return windows


def _box_iou_xyxy(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _fuse_detections_wbf(
    all_detections: list[RawDetection],
    view_windows: list[tuple[int, int, int, int]],
    iou_threshold: float,
) -> list[RawDetection]:
    """Per-class Weighted Boxes Fusion across full-image and SAHI tile views.

    Strictly groups by canonical ``ComponentType`` so simulatable classes can never fuse
    with or suppress ``ComponentType.UNSUPPORTED_SYMBOL``.
    """
    if len(all_detections) <= 1:
        return list(all_detections)

    by_type: dict[ComponentType, list[RawDetection]] = {}
    for det in all_detections:
        by_type.setdefault(det.type, []).append(det)

    fused: list[RawDetection] = []
    for cls_type, cls_dets in by_type.items():
        ordered = sorted(cls_dets, key=lambda d: d.confidence, reverse=True)
        clusters: list[list[RawDetection]] = []
        cluster_boxes: list[tuple[float, float, float, float]] = []

        for det in ordered:
            best_idx = -1
            best_iou = 0.0
            for idx, cbox in enumerate(cluster_boxes):
                iou = _box_iou_xyxy(det.bbox, cbox)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx < 0:
                clusters.append([det])
                cluster_boxes.append(det.bbox)
            else:
                members = clusters[best_idx]
                members.append(det)
                weights = [max(1e-6, float(m.confidence)) for m in members]
                w_sum = sum(weights)
                bx1 = sum(w * m.bbox[0] for w, m in zip(weights, members, strict=True)) / w_sum
                by1 = sum(w * m.bbox[1] for w, m in zip(weights, members, strict=True)) / w_sum
                bx2 = sum(w * m.bbox[2] for w, m in zip(weights, members, strict=True)) / w_sum
                by2 = sum(w * m.bbox[3] for w, m in zip(weights, members, strict=True)) / w_sum
                cluster_boxes[best_idx] = (bx1, by1, bx2, by2)

        for members, fbox in zip(clusters, cluster_boxes, strict=True):
            cx = 0.5 * (fbox[0] + fbox[2])
            cy = 0.5 * (fbox[1] + fbox[3])
            covering_views = sum(
                1 for (wx0, wy0, wx1, wy1) in view_windows if wx0 <= cx <= wx1 and wy0 <= cy <= wy1
            )
            n_views = max(1, covering_views)
            max_conf = max(float(m.confidence) for m in members)
            support_ratio = min(len(members), n_views) / float(n_views)
            fused_conf = min(1.0, max_conf * (0.85 + 0.15 * support_ratio))
            # Preserve keypoints from the highest-confidence member without averaging unpolarized
            # slot pairs together.
            best_member = members[0]
            fused.append(
                RawDetection(
                    type=cls_type,
                    bbox=fbox,
                    confidence=float(fused_conf),
                    keypoints=list(best_member.keypoints),
                )
            )

    fused.sort(key=lambda d: d.confidence, reverse=True)
    return fused


class YoloPoseDetector:
    """Detects circuit symbol classes (and optional terminal keypoints) via ONNXRuntime.

    Supports YOLO pose (``end2end_pose``, ``raw_pose``), decoupled detection-only YOLO
    (``end2end_det``, ``raw_det``), and RT-DETR (``rtdetr_det``), optional auxiliary-to-canonical
    class remapping (e.g. Track D4 17->12 collapse), and optional 2x2 SAHI tiled + WBF inference.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        session: Any | None = None,
        device: DevicePreference = "auto",
        imgsz: int = 1024,
        conf_threshold: float = 0.25,
        kpt_threshold: float = 0.3,
        iou_threshold: float = 0.45,
        component_nms_iou: float | None = None,
        text_nms_iou: float | None = None,
        output_format: OutputFormat = "end2end_pose",
        port_refiner: CropPortHeadRefiner | None = None,
        class_id_remap: Mapping[int | str, int] | None = None,
        num_raw_classes: int | None = None,
        tiling_enabled: bool = False,
        tiling_grid: tuple[int, int] = (2, 2),
        tiling_overlap: float = 0.25,
        tiling_min_dim: int = 1600,
        tiling_dense_threshold: int | None = None,
        wbf_iou_threshold: float = 0.55,
    ) -> None:
        if not is_valid_int(imgsz) or imgsz <= 0:
            raise ValueError(f"imgsz must be a positive integer, got {imgsz!r}.")
        if not is_finite_real(conf_threshold) or not (0.0 <= float(conf_threshold) <= 1.0):
            raise ValueError(
                f"conf_threshold must be a finite number in [0, 1], got {conf_threshold!r}."
            )
        if not is_finite_real(kpt_threshold) or not (0.0 <= float(kpt_threshold) <= 1.0):
            raise ValueError(
                f"kpt_threshold must be a finite number in [0, 1], got {kpt_threshold!r}."
            )
        if not is_finite_real(iou_threshold) or not (0.0 <= float(iou_threshold) <= 1.0):
            raise ValueError(
                f"iou_threshold must be a finite number in [0, 1], got {iou_threshold!r}."
            )
        if component_nms_iou is not None and (
            not is_finite_real(component_nms_iou) or not (0.0 <= float(component_nms_iou) <= 1.0)
        ):
            raise ValueError(
                "component_nms_iou must be None or a finite number in [0, 1], "
                f"got {component_nms_iou!r}."
            )
        if text_nms_iou is not None and (
            not is_finite_real(text_nms_iou) or not (0.0 <= float(text_nms_iou) <= 1.0)
        ):
            raise ValueError(
                "text_nms_iou must be None or a finite number in [0, 1], "
                f"got {text_nms_iou!r}."
            )
        if output_format not in _VALID_OUTPUT_FORMATS:
            raise ValueError(
                f"output_format must be one of {sorted(_VALID_OUTPUT_FORMATS)}, "
                f"got {output_format!r}."
            )
        normalized_remap = _normalize_class_id_remap(class_id_remap)
        if num_raw_classes is not None and (
            not is_valid_int(num_raw_classes) or int(num_raw_classes) < _NUM_CLASSES
        ):
            raise ValueError(
                f"num_raw_classes must be None or an integer >= {_NUM_CLASSES}, "
                f"got {num_raw_classes!r}."
            )
        if (
            not isinstance(tiling_grid, tuple)
            or len(tiling_grid) != 2
            or not all(is_valid_int(v) and v >= 1 for v in tiling_grid)
        ):
            raise ValueError(
                f"tiling_grid must be a (cols, rows) tuple of positive ints, got {tiling_grid!r}."
            )
        if not is_finite_real(tiling_overlap) or not (0.0 <= float(tiling_overlap) < 0.5):
            raise ValueError(
                f"tiling_overlap must be in [0.0, 0.5), got {tiling_overlap!r}."
            )
        if not is_valid_int(tiling_min_dim) or tiling_min_dim < 0:
            raise ValueError(
                f"tiling_min_dim must be a non-negative integer, got {tiling_min_dim!r}."
            )
        if tiling_dense_threshold is not None and (
            not is_valid_int(tiling_dense_threshold) or tiling_dense_threshold <= 0
        ):
            raise ValueError(
                "tiling_dense_threshold must be None or a positive integer, "
                f"got {tiling_dense_threshold!r}."
            )
        if not is_finite_real(wbf_iou_threshold) or not (0.0 <= float(wbf_iou_threshold) <= 1.0):
            raise ValueError(
                f"wbf_iou_threshold must be a finite number in [0, 1], got {wbf_iou_threshold!r}."
            )

        self.model_path, self._session, self.active_providers, self._input_name = (
            resolve_onnx_session(
                model_path=model_path,
                session=session,
                device=device,
                label="detector",
            )
        )
        self.device: DevicePreference = device
        self.imgsz = imgsz
        self.conf_threshold = float(conf_threshold)
        self.kpt_threshold = float(kpt_threshold)
        self.iou_threshold = float(iou_threshold)
        self.component_nms_iou: float | None = (
            None if component_nms_iou is None else float(component_nms_iou)
        )
        self.text_nms_iou: float | None = (
            None if text_nms_iou is None else float(text_nms_iou)
        )
        self.output_format: OutputFormat = output_format
        self.port_refiner = port_refiner
        self.class_id_remap: dict[int, int] | None = normalized_remap
        inferred_raw_nc = (
            max(_NUM_CLASSES, max(normalized_remap.keys()) + 1)
            if normalized_remap
            else _NUM_CLASSES
        )
        self.num_raw_classes: int = (
            int(num_raw_classes) if num_raw_classes is not None else inferred_raw_nc
        )
        self.tiling_enabled: bool = bool(tiling_enabled)
        self.tiling_grid: tuple[int, int] = (int(tiling_grid[0]), int(tiling_grid[1]))
        self.tiling_overlap: float = float(tiling_overlap)
        self.tiling_min_dim: int = int(tiling_min_dim)
        self.tiling_dense_threshold: int | None = tiling_dense_threshold
        self.wbf_iou_threshold: float = float(wbf_iou_threshold)

    def _decode_end2end_pose(
        self,
        raw: np.ndarray,
        scale: float,
        pad_x: float,
        pad_y: float,
        img_w: int,
        img_h: int,
    ) -> list[RawDetection]:
        if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[2] != _END2END_ROW_WIDTH:
            raise ValueError(
                f"Expected end2end_pose output shape (1, N, {_END2END_ROW_WIDTH}), "
                f"got {raw.shape}."
            )
        detections: list[RawDetection] = []
        for row in raw[0]:
            score = float(row[4])
            if not math.isfinite(score) or score < self.conf_threshold:
                continue
            det = _build_detection(
                bbox_lb=(float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                score=score,
                raw_cls_id=float(row[5]),
                kpts_raw=row[6:],
                scale=scale,
                pad_x=pad_x,
                pad_y=pad_y,
                img_w=img_w,
                img_h=img_h,
                kpt_threshold=self.kpt_threshold,
                class_id_remap=self.class_id_remap,
            )
            if det is not None:
                detections.append(det)
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def _decode_end2end_det(
        self,
        raw: np.ndarray,
        scale: float,
        pad_x: float,
        pad_y: float,
        img_w: int,
        img_h: int,
    ) -> list[RawDetection]:
        if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[2] != _END2END_DET_ROW_WIDTH:
            raise ValueError(
                f"Expected end2end_det output shape (1, N, {_END2END_DET_ROW_WIDTH}), "
                f"got {raw.shape}."
            )
        detections: list[RawDetection] = []
        for row in raw[0]:
            score = float(row[4])
            if not math.isfinite(score) or score < self.conf_threshold:
                continue
            det = _build_detection(
                bbox_lb=(float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                score=score,
                raw_cls_id=float(row[5]),
                kpts_raw=None,
                scale=scale,
                pad_x=pad_x,
                pad_y=pad_y,
                img_w=img_w,
                img_h=img_h,
                kpt_threshold=self.kpt_threshold,
                class_id_remap=self.class_id_remap,
            )
            if det is not None:
                detections.append(det)
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def _decode_rtdetr_det(
        self,
        raw: np.ndarray,
        img_w: int,
        img_h: int,
    ) -> list[RawDetection]:
        if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[2] != _END2END_DET_ROW_WIDTH:
            raise ValueError(
                f"Expected rtdetr_det output shape (1, N, {_END2END_DET_ROW_WIDTH}), "
                f"got {raw.shape}."
            )
        detections: list[RawDetection] = []
        for row in raw[0]:
            score = float(row[4])
            if not math.isfinite(score) or score < self.conf_threshold:
                continue
            cx_n, cy_n, bw_n, bh_n = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            if not all(math.isfinite(v) for v in (cx_n, cy_n, bw_n, bh_n)):
                continue
            x1 = (cx_n - 0.5 * bw_n) * float(img_w)
            y1 = (cy_n - 0.5 * bh_n) * float(img_h)
            x2 = (cx_n + 0.5 * bw_n) * float(img_w)
            y2 = (cy_n + 0.5 * bh_n) * float(img_h)
            det = _build_detection(
                bbox_lb=(x1, y1, x2, y2),
                score=score,
                raw_cls_id=float(row[5]),
                kpts_raw=None,
                scale=1.0,
                pad_x=0.0,
                pad_y=0.0,
                img_w=img_w,
                img_h=img_h,
                kpt_threshold=self.kpt_threshold,
                class_id_remap=self.class_id_remap,
            )
            if det is not None:
                detections.append(det)
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def _decode_raw_yolo(
        self,
        raw: np.ndarray,
        scale: float,
        pad_x: float,
        pad_y: float,
        img_w: int,
        img_h: int,
        *,
        with_keypoints: bool,
    ) -> list[RawDetection]:
        kpt_channels = MAX_KEYPOINTS * _KPT_STRIDE if with_keypoints else 0
        expected_channels = 4 + self.num_raw_classes + kpt_channels
        fmt_label = "raw_pose" if with_keypoints else "raw_det"
        if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != expected_channels:
            raise ValueError(
                f"Expected {fmt_label} output shape (1, {expected_channels}, M), got {raw.shape}."
            )
        preds = np.transpose(raw[0], (1, 0))  # (M, expected_channels)
        if preds.shape[0] == 0:
            return []

        cls_scores = preds[:, 4 : 4 + self.num_raw_classes]
        safe_cls_scores = np.where(np.isfinite(cls_scores), cls_scores, -np.inf)
        cls_ids = np.argmax(safe_cls_scores, axis=1)
        scores = cls_scores[np.arange(preds.shape[0]), cls_ids]
        mask = np.isfinite(scores) & (scores >= self.conf_threshold)
        if not np.any(mask):
            return []

        kept_preds = preds[mask]
        kept_scores = scores[mask]
        kept_cls_ids = cls_ids[mask]

        cx = kept_preds[:, 0]
        cy = kept_preds[:, 1]
        bw = kept_preds[:, 2]
        bh = kept_preds[:, 3]
        boxes_lb = np.stack(
            [cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh],
            axis=1,
        )
        valid_boxes = (
            np.all(np.isfinite(boxes_lb), axis=1)
            & (boxes_lb[:, 2] > boxes_lb[:, 0])
            & (boxes_lb[:, 3] > boxes_lb[:, 1])
        )
        if not np.any(valid_boxes):
            return []

        boxes_lb = boxes_lb[valid_boxes]
        kept_scores = kept_scores[valid_boxes]
        kept_cls_ids = kept_cls_ids[valid_boxes]
        kept_kpts = kept_preds[valid_boxes, 4 + self.num_raw_classes :] if with_keypoints else None

        detections: list[RawDetection] = []
        for cls_id in np.unique(kept_cls_ids):
            cls_mask = np.flatnonzero(kept_cls_ids == cls_id)
            cls_keep = _nms_indices(
                boxes_lb[cls_mask], kept_scores[cls_mask], self.iou_threshold
            )
            for local_idx in cls_keep:
                idx = int(cls_mask[local_idx])
                det = _build_detection(
                    bbox_lb=(
                        float(boxes_lb[idx, 0]),
                        float(boxes_lb[idx, 1]),
                        float(boxes_lb[idx, 2]),
                        float(boxes_lb[idx, 3]),
                    ),
                    score=float(kept_scores[idx]),
                    raw_cls_id=float(kept_cls_ids[idx]),
                    kpts_raw=(kept_kpts[idx] if kept_kpts is not None else None),
                    scale=scale,
                    pad_x=pad_x,
                    pad_y=pad_y,
                    img_w=img_w,
                    img_h=img_h,
                    kpt_threshold=self.kpt_threshold,
                    class_id_remap=self.class_id_remap,
                )
                if det is not None:
                    detections.append(det)

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def _detect_single_rgb(self, rgb_u8: np.ndarray) -> list[RawDetection]:
        img_h, img_w = validate_rgb_image(rgb_u8)
        if self.output_format == "rtdetr_det":
            rgb_c = np.ascontiguousarray(rgb_u8)
            if img_w == self.imgsz and img_h == self.imgsz:
                prepared = rgb_c
            else:
                interp = cv2.INTER_AREA if self.imgsz < max(img_w, img_h) else cv2.INTER_LINEAR
                prepared = cv2.resize(rgb_c, (self.imgsz, self.imgsz), interpolation=interp)
            scale, pad_x, pad_y = 1.0, 0.0, 0.0
        else:
            prepared, scale, (pad_x, pad_y) = letterbox_rgb(
                rgb_u8,
                target_size=self.imgsz,
                pad_value=114,
            )

        tensor = np.ascontiguousarray(
            np.transpose(prepared.astype(np.float32) / np.float32(255.0), (2, 0, 1))[None, ...],
            dtype=np.float32,
        )
        outputs = self._session.run(None, {self._input_name: tensor})
        if not outputs:
            raise RuntimeError("ONNX detector session returned no outputs.")
        raw = np.asarray(outputs[0], dtype=np.float32)

        if self.output_format == "end2end_pose":
            return self._decode_end2end_pose(raw, scale, pad_x, pad_y, img_w, img_h)
        if self.output_format == "raw_pose":
            return self._decode_raw_yolo(
                raw, scale, pad_x, pad_y, img_w, img_h, with_keypoints=True
            )
        if self.output_format == "end2end_det":
            return self._decode_end2end_det(raw, scale, pad_x, pad_y, img_w, img_h)
        if self.output_format == "raw_det":
            return self._decode_raw_yolo(
                raw, scale, pad_x, pad_y, img_w, img_h, with_keypoints=False
            )
        return self._decode_rtdetr_det(raw, img_w, img_h)

    def detect(self, image: NormalizedImage) -> list[RawDetection]:
        """Run ONNX detection on full-intensity RGB and return un-letterboxed detections."""
        img_h, img_w = validate_rgb_image(image.rgb_u8)
        detections = self._detect_single_rgb(image.rgb_u8)

        should_tile = self.tiling_enabled and (
            max(img_h, img_w) >= self.tiling_min_dim
            or (
                self.tiling_dense_threshold is not None
                and len(detections) >= self.tiling_dense_threshold
            )
        )
        if should_tile:
            tile_windows = _compute_tile_windows(
                img_w, img_h, self.tiling_grid, self.tiling_overlap
            )
            all_views: list[tuple[int, int, int, int]] = [(0, 0, img_w, img_h), *tile_windows]
            pooled: list[RawDetection] = list(detections)
            for x0, y0, x1, y1 in tile_windows:
                tile_rgb = np.ascontiguousarray(image.rgb_u8[y0:y1, x0:x1])
                for det in self._detect_single_rgb(tile_rgb):
                    bx1 = float(np.clip(det.bbox[0] + x0, 0.0, float(img_w)))
                    by1 = float(np.clip(det.bbox[1] + y0, 0.0, float(img_h)))
                    bx2 = float(np.clip(det.bbox[2] + x0, 0.0, float(img_w)))
                    by2 = float(np.clip(det.bbox[3] + y0, 0.0, float(img_h)))
                    if bx2 <= bx1 or by2 <= by1:
                        continue
                    shifted_kpts = [
                        (
                            float(np.clip(kx + x0, 0.0, float(img_w))) if vis > 0 else 0.0,
                            float(np.clip(ky + y0, 0.0, float(img_h))) if vis > 0 else 0.0,
                            vis,
                        )
                        for kx, ky, vis in det.keypoints
                    ]
                    pooled.append(
                        RawDetection(
                            type=det.type,
                            bbox=(bx1, by1, bx2, by2),
                            confidence=det.confidence,
                            keypoints=shifted_kpts,
                        )
                    )
            detections = _fuse_detections_wbf(pooled, all_views, self.wbf_iou_threshold)

        if self.component_nms_iou is not None:
            detections = _apply_component_agnostic_nms(detections, self.component_nms_iou)
        if self.text_nms_iou is not None:
            detections = _apply_text_nms(detections, self.text_nms_iou)

        if self.port_refiner is not None:
            detections = self.port_refiner.refine_detections(image, detections)
        return detections
