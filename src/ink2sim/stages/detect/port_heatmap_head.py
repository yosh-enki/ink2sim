"""Optional 2nd-stage crop 2D Gaussian heatmap port refiner (Digitize-HCD contingency)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ink2sim.domain.registry import REGISTRY, ComponentType
from ink2sim.ports.stages import NormalizedImage, RawDetection
from ink2sim.runtime.onnx_session import DevicePreference, create_onnx_session

MAX_KEYPOINTS = 4
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def is_valid_int(value: object) -> bool:
    """Return True iff ``value`` is a Python ``int`` (excluding ``bool``)."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_real(value: object) -> bool:
    """Return True iff ``value`` is a finite real scalar (excluding ``bool``)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_rgb_image(rgb: np.ndarray) -> tuple[int, int]:
    """Validate that ``rgb`` is a non-empty ``(H, W, 3)`` ``uint8`` array."""
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.shape[0] == 0
        or rgb.shape[1] == 0
        or rgb.dtype != np.uint8
    ):
        raise ValueError(
            "image.rgb_u8 must be a non-empty (H, W, 3) uint8 numpy array, "
            f"got shape={getattr(rgb, 'shape', None)} dtype={getattr(rgb, 'dtype', None)}."
        )
    return int(rgb.shape[0]), int(rgb.shape[1])


def expected_keypoint_count(component_type: ComponentType) -> int:
    """Return the expected keypoint slot count for ``component_type``.

    ``REGISTRY[ComponentType.CROSSOVER].pin_slots`` is empty because crossovers are
    structural (non-simulatable) elements, yet pose/heatmap models predict up to 4
    endpoints ``[a0, a1, b0, b1]`` for crossover disambiguation.
    """
    if component_type is ComponentType.CROSSOVER:
        return MAX_KEYPOINTS
    return len(REGISTRY[component_type].pin_slots)


def resolve_onnx_session(
    *,
    model_path: Path | None,
    session: Any | None,
    device: DevicePreference,
    label: str,
) -> tuple[Path | None, Any, list[str], str]:
    """Load or attach an ONNX session and return ``(path, session, providers, input_name)``."""
    if session is None and model_path is None:
        raise ValueError("Either model_path or session must be provided.")
    if session is not None and model_path is not None:
        raise ValueError("Pass either model_path or session, not both.")

    resolved_path: Path | None = Path(model_path) if model_path is not None else None
    if session is not None:
        active_session = session
        get_providers = getattr(session, "get_providers", None)
        active_providers = list(get_providers()) if callable(get_providers) else []
    else:
        assert resolved_path is not None
        active_session, active_providers = create_onnx_session(resolved_path, device=device)

    inputs = active_session.get_inputs()
    if not inputs:
        raise ValueError(f"ONNX {label} session exposes no model inputs.")
    return resolved_path, active_session, active_providers, str(inputs[0].name)


@dataclass(frozen=True)
class _CropMeta:
    det_index: int
    crop_x0: int
    crop_y0: int
    side: int
    kpt_count: int


def _extract_white_padded_square_crop(
    rgb: np.ndarray,
    bbox: tuple[float, float, float, float],
    pad_scale: float,
    crop_size: int,
) -> tuple[np.ndarray, int, int, int] | None:
    """Extract a white-padded square crop centered on ``bbox`` resized to ``crop_size``."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0.0 or bh <= 0.0:
        return None

    h, w = rgb.shape[:2]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = max(1, int(round(pad_scale * max(bw, bh))))
    half = side / 2.0
    crop_x0 = int(math.floor(cx - half))
    crop_y0 = int(math.floor(cy - half))
    crop_x1 = crop_x0 + side
    crop_y1 = crop_y0 + side

    crop = np.full((side, side, 3), 255, dtype=np.uint8)
    src_x0 = max(0, crop_x0)
    src_y0 = max(0, crop_y0)
    src_x1 = min(w, crop_x1)
    src_y1 = min(h, crop_y1)
    if src_x1 > src_x0 and src_y1 > src_y0:
        dst_x0 = src_x0 - crop_x0
        dst_y0 = src_y0 - crop_y0
        crop[dst_y0 : dst_y0 + (src_y1 - src_y0), dst_x0 : dst_x0 + (src_x1 - src_x0)] = rgb[
            src_y0:src_y1, src_x0:src_x1
        ]

    if side == crop_size:
        resized = crop
    else:
        interp = cv2.INTER_AREA if crop_size < side else cv2.INTER_LINEAR
        resized = cv2.resize(crop, (crop_size, crop_size), interpolation=interp)

    # Normalize with ImageNet statistics to match timm MobileNetV3 training/export.
    chw = np.transpose(resized.astype(np.float32) / np.float32(255.0), (2, 0, 1))
    chw = (chw - _IMAGENET_MEAN) / _IMAGENET_STD
    return chw, crop_x0, crop_y0, side


class CropPortHeadRefiner:
    """Refines component and crossover keypoints using a cropped 2D Gaussian heatmap ONNX model.

    Input crops are normalized to RGB float32 ``[0, 1]`` and standardized with ImageNet
    mean/std (matching ``timm`` MobileNetV3 backbones and ``UnetWireSegmenter``).
    Only detections whose type is ``CROSSOVER`` or has non-empty ``REGISTRY[type].pin_slots``
    are refined; ``TEXT``, ``JUNCTION``, and ``UNSUPPORTED_SYMBOL`` remain untouched.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        session: Any | None = None,
        device: DevicePreference = "auto",
        crop_size: int = 320,
        pad_scale: float = 1.1,
        peak_threshold: float = 0.25,
        max_batch_size: int = 32,
    ) -> None:
        if not is_valid_int(crop_size) or crop_size <= 0:
            raise ValueError(f"crop_size must be a positive integer, got {crop_size!r}.")
        if not is_finite_real(pad_scale) or float(pad_scale) <= 0.0:
            raise ValueError(f"pad_scale must be a finite positive number, got {pad_scale!r}.")
        if not is_finite_real(peak_threshold) or not (0.0 <= float(peak_threshold) <= 1.0):
            raise ValueError(
                f"peak_threshold must be a finite number in [0, 1], got {peak_threshold!r}."
            )
        if not is_valid_int(max_batch_size) or max_batch_size <= 0:
            raise ValueError(
                f"max_batch_size must be a positive integer, got {max_batch_size!r}."
            )

        self.model_path, self._session, self.active_providers, self._input_name = (
            resolve_onnx_session(
                model_path=model_path,
                session=session,
                device=device,
                label="port heatmap",
            )
        )
        self.device: DevicePreference = device
        self.crop_size = crop_size
        self.pad_scale = float(pad_scale)
        self.peak_threshold = float(peak_threshold)
        self.max_batch_size = int(max_batch_size)

    def refine_detections(
        self,
        image: NormalizedImage,
        detections: list[RawDetection],
    ) -> list[RawDetection]:
        """Return detections with eligible symbol/crossover keypoints refined from heatmaps."""
        img_h, img_w = validate_rgb_image(image.rgb_u8)
        rgb = np.ascontiguousarray(image.rgb_u8)

        results = list(detections)
        crops: list[np.ndarray] = []
        metas: list[_CropMeta] = []
        max_kpts = 0

        for idx, det in enumerate(detections):
            kpt_count = expected_keypoint_count(det.type)
            if kpt_count == 0:
                continue
            extracted = _extract_white_padded_square_crop(
                rgb, det.bbox, self.pad_scale, self.crop_size
            )
            if extracted is None:
                continue
            chw, crop_x0, crop_y0, side = extracted
            crops.append(chw)
            metas.append(
                _CropMeta(
                    det_index=idx,
                    crop_x0=crop_x0,
                    crop_y0=crop_y0,
                    side=side,
                    kpt_count=kpt_count,
                )
            )
            if kpt_count > max_kpts:
                max_kpts = kpt_count

        if not metas:
            return results

        hm_chunks: list[np.ndarray] = []
        for start in range(0, len(crops), self.max_batch_size):
            chunk_crops = crops[start : start + self.max_batch_size]
            batch = np.ascontiguousarray(np.stack(chunk_crops, axis=0), dtype=np.float32)
            outputs = self._session.run(None, {self._input_name: batch})
            if not outputs:
                raise RuntimeError("ONNX port heatmap session returned no outputs.")
            chunk_hm = np.asarray(outputs[0], dtype=np.float32)
            if (
                chunk_hm.ndim != 4
                or chunk_hm.shape[0] != len(chunk_crops)
                or chunk_hm.shape[1] < max_kpts
                or chunk_hm.shape[2] == 0
                or chunk_hm.shape[3] == 0
            ):
                raise ValueError(
                    f"Expected port heatmap output shape ({len(chunk_crops)}, >={max_kpts}, H, W), "
                    f"got {chunk_hm.shape}."
                )
            hm_chunks.append(chunk_hm)

        heatmaps = hm_chunks[0] if len(hm_chunks) == 1 else np.concatenate(hm_chunks, axis=0)

        hm_h, hm_w = int(heatmaps.shape[2]), int(heatmaps.shape[3])
        for batch_idx, meta in enumerate(metas):
            det = detections[meta.det_index]
            refined_kpts: list[tuple[float, float, int]] = []
            for ch in range(meta.kpt_count):
                channel_hm = heatmaps[batch_idx, ch]
                py, px = np.unravel_index(int(np.argmax(channel_hm)), (hm_h, hm_w))
                peak_val = float(channel_hm[py, px])
                gx = float(
                    np.clip(meta.crop_x0 + (px + 0.5) / hm_w * meta.side, 0.0, float(img_w))
                )
                gy = float(
                    np.clip(meta.crop_y0 + (py + 0.5) / hm_h * meta.side, 0.0, float(img_h))
                )
                vis = 2 if (math.isfinite(peak_val) and peak_val >= self.peak_threshold) else 0
                refined_kpts.append((gx, gy, vis))

            results[meta.det_index] = RawDetection(
                type=det.type,
                bbox=det.bbox,
                confidence=det.confidence,
                keypoints=refined_kpts,
            )

        return results
