"""4-origin tiled ONNX U-Net++ wire segmentation adapter (Stage 3, WireSegmenterPort)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize

from ink2sim.ports.stages import NormalizedImage, WireMaskResult
from ink2sim.runtime.onnx_session import DevicePreference, create_onnx_session

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _is_valid_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _axis_origins(dim: int, tile_size: int) -> list[int]:
    """Compute deduplicated sorted 1D tile origins covering ``[0, dim)`` from both ends."""
    if dim <= tile_size:
        return [0]
    max_origin = dim - tile_size
    origins = set(range(0, max_origin + 1, tile_size))
    origins.update(range(max_origin, -1, -tile_size))
    # When dim is an exact multiple of tile_size (> tile_size), forward and reverse grids
    # coincide; add a half-tile shifted grid so boundaries still blend smoothly.
    if dim % tile_size == 0:
        half = tile_size // 2
        if half > 0:
            origins.update(range(half, max_origin + 1, tile_size))
    return sorted(origins)


def compute_four_origin_tile_coords(
    height: int,
    width: int,
    tile_size: int = 256,
) -> list[tuple[int, int]]:
    """Return deduplicated ``(y0, x0)`` origins covering a canvas from all four corners.

    Forward grids start at ``0`` and reverse grids anchor at ``dim - tile_size`` along
    each axis, forming top-left, top-right, bottom-left, and bottom-right origins.
    For exact multiples of ``tile_size`` larger than one tile, a half-tile shifted grid
    is added to keep tile seams blended.
    """
    if not _is_valid_int(height) or height <= 0:
        raise ValueError(f"height must be a positive integer, got {height!r}.")
    if not _is_valid_int(width) or width <= 0:
        raise ValueError(f"width must be a positive integer, got {width!r}.")
    if not _is_valid_int(tile_size) or tile_size <= 0:
        raise ValueError(f"tile_size must be a positive integer, got {tile_size!r}.")

    ys = _axis_origins(height, tile_size)
    xs = _axis_origins(width, tile_size)
    return [(y0, x0) for y0 in ys for x0 in xs]


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -88.0, 88.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _apply_hysteresis_threshold(
    prob_map: np.ndarray,
    high_threshold: float,
    low_threshold: float,
) -> np.ndarray:
    """Keep 8-connected components of ``prob >= low`` seeded by ``prob >= high``."""
    strong = prob_map >= high_threshold
    if not np.any(strong):
        return np.zeros(prob_map.shape, dtype=bool)
    weak = prob_map >= low_threshold
    num_labels, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return np.zeros(prob_map.shape, dtype=bool)
    strong_labels = np.unique(labels[strong])
    keep = np.zeros(num_labels, dtype=bool)
    keep[strong_labels] = True
    keep[0] = False
    return np.ascontiguousarray(keep[labels], dtype=bool)


class UnetWireSegmenter:
    """Segments wire strokes via 4-origin tiled ONNX inference, blending, and 1px thinning."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        session: Any | None = None,
        device: DevicePreference = "auto",
        tile_size: int = 256,
        threshold: float = 0.5,
        low_threshold: float | None = None,
        batch_size: int = 8,
        min_component_area: int = 16,
        output_is_logits: bool = True,
    ) -> None:
        if not _is_valid_int(tile_size) or tile_size <= 0:
            raise ValueError(f"tile_size must be a positive integer, got {tile_size!r}.")
        if not _is_finite_real(threshold) or not (0.0 <= float(threshold) <= 1.0):
            raise ValueError(f"threshold must be a finite number in [0, 1], got {threshold!r}.")
        if low_threshold is not None and (
            not _is_finite_real(low_threshold)
            or not (0.0 <= float(low_threshold) <= float(threshold))
        ):
            raise ValueError(
                "low_threshold must be None or a finite number in [0, threshold], "
                f"got {low_threshold!r} (threshold={threshold!r})."
            )
        if not _is_valid_int(batch_size) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")
        if not _is_valid_int(min_component_area) or min_component_area < 0:
            raise ValueError(
                f"min_component_area must be a non-negative integer, got {min_component_area!r}."
            )
        if not isinstance(output_is_logits, bool):
            raise ValueError(f"output_is_logits must be a bool, got {output_is_logits!r}.")

        if session is None and model_path is None:
            raise ValueError("Either model_path or session must be provided.")
        if session is not None and model_path is not None:
            raise ValueError("Pass either model_path or session, not both.")

        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self.device: DevicePreference = device
        self.tile_size = tile_size
        self.threshold = float(threshold)
        self.low_threshold: float | None = (
            None if low_threshold is None else float(low_threshold)
        )
        self.batch_size = batch_size
        self.min_component_area = min_component_area
        self.output_is_logits = output_is_logits

        if session is not None:
            self._session = session
            get_providers = getattr(session, "get_providers", None)
            self.active_providers: list[str] = (
                list(get_providers()) if callable(get_providers) else []
            )
        else:
            assert self.model_path is not None
            self._session, self.active_providers = create_onnx_session(
                self.model_path,
                device=device,
            )

        inputs = self._session.get_inputs()
        if not inputs:
            raise ValueError("ONNX wire segmentation session exposes no model inputs.")
        self._input_name: str = inputs[0].name

    def _run_batch(self, batch_nchw: np.ndarray, expected_count: int) -> np.ndarray:
        outputs = self._session.run(None, {self._input_name: batch_nchw})
        if not outputs:
            raise RuntimeError("ONNX wire segmentation session returned no outputs.")
        raw = np.asarray(outputs[0], dtype=np.float32)
        if raw.ndim == 4 and raw.shape[1] == 1:
            preds = raw[:, 0, :, :]
        elif raw.ndim == 3:
            preds = raw
        else:
            raise ValueError(
                f"Expected wire segmentation output shape (N, 1, {self.tile_size}, "
                f"{self.tile_size}) or (N, {self.tile_size}, {self.tile_size}), got {raw.shape}."
            )
        if preds.shape != (expected_count, self.tile_size, self.tile_size):
            raise ValueError(
                f"Expected wire segmentation batch shape ({expected_count}, {self.tile_size}, "
                f"{self.tile_size}), got {preds.shape}."
            )
        if self.output_is_logits:
            return _sigmoid(preds)
        return np.clip(preds, 0.0, 1.0)

    def extract_wires(self, image: NormalizedImage) -> WireMaskResult:
        """Run 4-origin tiled ONNX inference and return binary wire mask, skeleton, and X-Rays."""
        rgb = image.rgb_u8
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

        h, w = rgb.shape[:2]
        ts = self.tile_size
        pad_h = max(0, ts - h)
        pad_w = max(0, ts - w)
        rgb_c = np.ascontiguousarray(rgb)
        if pad_h > 0 or pad_w > 0:
            border_type = cv2.BORDER_REPLICATE if (h == 1 or w == 1) else cv2.BORDER_REFLECT_101
            padded = cv2.copyMakeBorder(rgb_c, 0, pad_h, 0, pad_w, border_type)
        else:
            padded = rgb_c

        h_pad, w_pad = padded.shape[:2]
        # Normalize once in CHW float32 using ImageNet statistics matching training.
        norm_chw = np.transpose(padded.astype(np.float32) / np.float32(255.0), (2, 0, 1))
        norm_chw = np.ascontiguousarray((norm_chw - _IMAGENET_MEAN) / _IMAGENET_STD)

        coords = compute_four_origin_tile_coords(h_pad, w_pad, tile_size=ts)
        prob_sum = np.zeros((h_pad, w_pad), dtype=np.float32)
        counts = np.zeros((h_pad, w_pad), dtype=np.float32)

        for start in range(0, len(coords), self.batch_size):
            tile_batch = coords[start : start + self.batch_size]
            batch = np.ascontiguousarray(
                np.stack(
                    [norm_chw[:, y0 : y0 + ts, x0 : x0 + ts] for (y0, x0) in tile_batch],
                    axis=0,
                ),
                dtype=np.float32,
            )
            probs = self._run_batch(batch, expected_count=len(tile_batch))
            for idx, (y0, x0) in enumerate(tile_batch):
                prob_sum[y0 : y0 + ts, x0 : x0 + ts] += probs[idx]
                counts[y0 : y0 + ts, x0 : x0 + ts] += 1.0

        prob_map = np.clip(
            prob_sum[:h, :w] / np.maximum(counts[:h, :w], 1.0),
            0.0,
            1.0,
        ).astype(np.float32, copy=False)

        if self.low_threshold is not None:
            raw_binary = _apply_hysteresis_threshold(
                prob_map, self.threshold, self.low_threshold
            )
        else:
            raw_binary = prob_map >= self.threshold
        if self.min_component_area > 0:
            binary_u8 = np.ascontiguousarray(raw_binary.astype(np.uint8) * 255)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(binary_u8, connectivity=8)
            keep = stats[:, cv2.CC_STAT_AREA] >= self.min_component_area
            keep[0] = False
            binary_mask = np.ascontiguousarray(keep[labels], dtype=bool)
        else:
            binary_mask = np.ascontiguousarray(raw_binary, dtype=bool)

        skeleton = np.ascontiguousarray(skeletonize(binary_mask), dtype=bool)
        prob_u8 = np.ascontiguousarray(np.clip(np.rint(prob_map * 255.0), 0, 255).astype(np.uint8))
        xray_steps = {
            "unet_prob": prob_u8,
            "unet_binary": np.ascontiguousarray(binary_mask.astype(np.uint8) * 255),
            "unet_skeleton": np.ascontiguousarray(skeleton.astype(np.uint8) * 255),
        }
        return WireMaskResult(
            binary_mask=binary_mask,
            skeleton=skeleton,
            xray_steps=xray_steps,
            prob_map=prob_map,
        )
