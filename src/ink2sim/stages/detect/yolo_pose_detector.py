"""ONNX YOLO26s-Pose detector adapter (Stage 2, DetectorPort)."""

from __future__ import annotations

import math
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

OutputFormat = Literal["end2end_pose", "raw_pose"]

_NUM_CLASSES = len(CLASS_ID_TO_TYPE)
_KPT_STRIDE = 3
_END2END_ROW_WIDTH = 6 + MAX_KEYPOINTS * _KPT_STRIDE  # 18
_RAW_CHANNEL_COUNT = 4 + _NUM_CLASSES + MAX_KEYPOINTS * _KPT_STRIDE  # 28
_VALID_OUTPUT_FORMATS: frozenset[str] = frozenset({"end2end_pose", "raw_pose"})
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


def _validate_class_id(raw_cls_id: float) -> int:
    if not math.isfinite(raw_cls_id) or abs(raw_cls_id - round(raw_cls_id)) > 1e-4:
        raise ValueError(
            f"Unknown detector class_id {raw_cls_id!r}; expected integer ID in "
            f"{sorted(CLASS_ID_TO_TYPE)}."
        )
    cls_id = int(round(raw_cls_id))
    if cls_id not in CLASS_ID_TO_TYPE:
        raise ValueError(
            f"Unknown detector class_id {cls_id}; expected one of {sorted(CLASS_ID_TO_TYPE)}."
        )
    return cls_id


def _build_detection(
    *,
    bbox_lb: tuple[float, float, float, float],
    score: float,
    raw_cls_id: float,
    kpts_raw: np.ndarray,
    scale: float,
    pad_x: float,
    pad_y: float,
    img_w: int,
    img_h: int,
    kpt_threshold: float,
) -> RawDetection | None:
    cls_id = _validate_class_id(raw_cls_id)
    cls_type = CLASS_ID_TO_TYPE[cls_id]

    if not all(math.isfinite(v) for v in bbox_lb):
        return None
    x1 = float(np.clip((bbox_lb[0] - pad_x) / scale, 0.0, float(img_w)))
    y1 = float(np.clip((bbox_lb[1] - pad_y) / scale, 0.0, float(img_h)))
    x2 = float(np.clip((bbox_lb[2] - pad_x) / scale, 0.0, float(img_w)))
    y2 = float(np.clip((bbox_lb[3] - pad_y) / scale, 0.0, float(img_h)))
    if x2 <= x1 or y2 <= y1:
        return None

    kpt_count = expected_keypoint_count(cls_type)
    keypoints: list[tuple[float, float, int]] = []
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


class YoloPoseDetector:
    """Detects 12 circuit symbol classes and ordered terminal keypoints via ONNXRuntime."""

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
            )
            if det is not None:
                detections.append(det)
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def _decode_raw_pose(
        self,
        raw: np.ndarray,
        scale: float,
        pad_x: float,
        pad_y: float,
        img_w: int,
        img_h: int,
    ) -> list[RawDetection]:
        if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != _RAW_CHANNEL_COUNT:
            raise ValueError(
                f"Expected raw_pose output shape (1, {_RAW_CHANNEL_COUNT}, M), got {raw.shape}."
            )
        preds = np.transpose(raw[0], (1, 0))  # (M, 28)
        if preds.shape[0] == 0:
            return []

        cls_scores = preds[:, 4 : 4 + _NUM_CLASSES]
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
        kept_kpts = kept_preds[valid_boxes, 4 + _NUM_CLASSES :]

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
                    kpts_raw=kept_kpts[idx],
                    scale=scale,
                    pad_x=pad_x,
                    pad_y=pad_y,
                    img_w=img_w,
                    img_h=img_h,
                    kpt_threshold=self.kpt_threshold,
                )
                if det is not None:
                    detections.append(det)

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def detect(self, image: NormalizedImage) -> list[RawDetection]:
        """Run ONNX pose detection on full-intensity RGB and return un-letterboxed detections."""
        img_h, img_w = validate_rgb_image(image.rgb_u8)
        padded, scale, (pad_x, pad_y) = letterbox_rgb(
            image.rgb_u8,
            target_size=self.imgsz,
            pad_value=114,
        )
        tensor = np.ascontiguousarray(
            np.transpose(padded.astype(np.float32) / np.float32(255.0), (2, 0, 1))[None, ...],
            dtype=np.float32,
        )
        outputs = self._session.run(None, {self._input_name: tensor})
        if not outputs:
            raise RuntimeError("ONNX detector session returned no outputs.")
        raw = np.asarray(outputs[0], dtype=np.float32)

        if self.output_format == "end2end_pose":
            detections = self._decode_end2end_pose(raw, scale, pad_x, pad_y, img_w, img_h)
        else:
            detections = self._decode_raw_pose(raw, scale, pad_x, pad_y, img_w, img_h)

        if self.component_nms_iou is not None:
            detections = _apply_component_agnostic_nms(detections, self.component_nms_iou)
        if self.text_nms_iou is not None:
            detections = _apply_text_nms(detections, self.text_nms_iou)

        if self.port_refiner is not None:
            detections = self.port_refiner.refine_detections(image, detections)
        return detections
