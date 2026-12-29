"""EXIF-safe, aspect-preserving image normalizer (Stage 1, PreprocessorPort)."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ink2sim.ports.stages import NormalizedImage

_EXIF_ORIENTATION_TAG = 274
_ALPHA_MODES = frozenset({"RGBA", "LA", "PA", "RGBa", "La"})
_WHITE_BG_RGBA = (255, 255, 255, 255)


def _is_valid_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _pil_to_rgb_on_white(image: Image.Image, *, has_transparency: bool) -> np.ndarray:
    """Convert any PIL image mode to contiguous uint8 RGB, compositing alpha onto white."""
    if image.mode in _ALPHA_MODES or has_transparency:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, _WHITE_BG_RGBA)
        composited = Image.alpha_composite(background, rgba).convert("RGB")
        return np.ascontiguousarray(np.asarray(composited, dtype=np.uint8))
    if image.mode != "RGB":
        return np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))
    return np.ascontiguousarray(np.asarray(image, dtype=np.uint8))


def _decode_bytes(image_bytes: bytes) -> tuple[np.ndarray, bool]:
    """Decode encoded image bytes via Pillow, applying EXIF orientation upright."""
    if not image_bytes:
        raise ValueError("Image bytes must not be empty.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as raw_img:
            orientation = raw_img.getexif().get(_EXIF_ORIENTATION_TAG)
            exif_applied = orientation is not None and orientation != 1
            has_transparency = "transparency" in raw_img.info
            transposed = ImageOps.exif_transpose(raw_img)
            transposed.load()
            rgb_u8 = _pil_to_rgb_on_white(
                transposed,
                has_transparency=has_transparency or "transparency" in transposed.info,
            )
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Failed to decode image bytes: {exc}") from exc
    return rgb_u8, exif_applied


def _to_uint8_array(array: np.ndarray) -> np.ndarray:
    """Validate and convert uint8 or finite float [0, 1] array to uint8."""
    if array.size == 0:
        raise ValueError("Input image array must not be empty.")
    if array.dtype == np.uint8:
        return array
    if np.issubdtype(array.dtype, np.floating):
        arr_f = array.astype(np.float64, copy=False)
        if not np.all(np.isfinite(arr_f)):
            raise ValueError("Floating-point image array must contain only finite values.")
        min_val = float(arr_f.min())
        max_val = float(arr_f.max())
        if min_val < -1e-6 or max_val > 1.0 + 1e-6:
            raise ValueError(
                "Floating-point image values must lie in [0, 1], "
                f"got [{min_val:.4g}, {max_val:.4g}]."
            )
        return np.rint(np.clip(arr_f, 0.0, 1.0) * 255.0).astype(np.uint8)
    raise ValueError(
        f"Unsupported image dtype: {array.dtype}. Expected uint8 or float in [0, 1]."
    )


def _normalize_ndarray(array: np.ndarray) -> np.ndarray:
    """Convert 2D gray, 3-channel RGB, or 4-channel RGBA array to uint8 RGB."""
    arr_u8 = _to_uint8_array(array)
    if arr_u8.ndim == 2:
        return np.ascontiguousarray(cv2.cvtColor(arr_u8, cv2.COLOR_GRAY2RGB))
    if arr_u8.ndim == 3 and arr_u8.shape[2] == 3:
        return np.ascontiguousarray(arr_u8)
    if arr_u8.ndim == 3 and arr_u8.shape[2] == 4:
        # Composite straight RGBA onto white so transparent margins never become fake ink.
        alpha = arr_u8[:, :, 3:4].astype(np.float32) / 255.0
        rgb_f = arr_u8[:, :, :3].astype(np.float32)
        composited = rgb_f * alpha + 255.0 * (1.0 - alpha)
        return np.ascontiguousarray(np.rint(np.clip(composited, 0.0, 255.0)).astype(np.uint8))
    raise ValueError(
        f"Invalid image shape {arr_u8.shape}; expected (H, W), (H, W, 3), or (H, W, 4)."
    )


class ImageNormalizer:
    """Normalizes encoded bytes, paths, or arrays into EXIF-upright RGB and gray tensors."""

    def __init__(self, long_side: int = 1024) -> None:
        if not _is_valid_int(long_side) or long_side < 1:
            raise ValueError(f"long_side must be a positive integer, got {long_side!r}.")
        self.long_side = long_side

    def normalize(self, image_input: bytes | Path | np.ndarray) -> NormalizedImage:
        """Orient upright, composite alpha onto white, resize long side, and emit RGB + gray."""
        exif_applied = False
        if isinstance(image_input, Path):
            rgb_orig, exif_applied = _decode_bytes(image_input.read_bytes())
        elif isinstance(image_input, bytes):
            rgb_orig, exif_applied = _decode_bytes(image_input)
        elif isinstance(image_input, np.ndarray):
            rgb_orig = _normalize_ndarray(image_input)
        else:
            raise TypeError(
                f"Expected bytes, Path, or np.ndarray, got {type(image_input).__name__}."
            )

        orig_h, orig_w = rgb_orig.shape[:2]
        original_size = (orig_w, orig_h)
        max_dim = max(orig_w, orig_h)
        scale_factor = float(self.long_side) / float(max_dim)

        if max_dim == self.long_side:
            rgb_u8 = np.ascontiguousarray(rgb_orig.copy())
        else:
            if orig_w >= orig_h:
                new_w = self.long_side
                new_h = max(1, int(round(orig_h * scale_factor)))
            else:
                new_h = self.long_side
                new_w = max(1, int(round(orig_w * scale_factor)))
            interp = cv2.INTER_AREA if scale_factor < 1.0 else cv2.INTER_CUBIC
            resized = cv2.resize(rgb_orig, (new_w, new_h), interpolation=interp)
            rgb_u8 = np.ascontiguousarray(resized)

        gray_u8 = np.ascontiguousarray(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY))
        return NormalizedImage(
            rgb_u8=rgb_u8,
            gray_u8=gray_u8,
            original_size=original_size,
            scale_factor=scale_factor,
            exif_applied=exif_applied,
        )
