"""Handwritten & smartphone-camera text-crop augmentations for Track O (O3).

All operations are strictly non-flipping (never horizontal or vertical flip) so
engineering characters, polarity signs, and left-to-right reading order remain valid.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from ink2sim.stages.ocr.parseq_ocr import estimate_crop_paper_color

CropAugProfile = Literal["none", "basic", "handwritten_camera"]
_VALID_PROFILES: frozenset[str] = frozenset({"none", "basic", "handwritten_camera"})


def _paper_tuple(rgb: np.ndarray) -> tuple[int, int, int]:
    col = estimate_crop_paper_color(rgb)
    return (int(col[0]), int(col[1]), int(col[2]))


class OcrCropAugmenter:
    """Deterministic text-crop augmenter implementing Track O ``O3`` camera & handwriting ops."""

    def __init__(
        self,
        *,
        profile: CropAugProfile = "handwritten_camera",
        seed: int = 42,
        max_rotation_deg: float = 8.0,
        crop_jitter_frac: float = 0.12,
        perspective_frac: float = 0.045,
    ) -> None:
        if profile not in _VALID_PROFILES:
            raise ValueError(
                f"Unsupported profile {profile!r}; expected one of {sorted(_VALID_PROFILES)}."
            )
        self.profile: CropAugProfile = profile
        self._rng = np.random.default_rng(seed)
        self.max_rotation_deg = float(max_rotation_deg)
        self.crop_jitter_frac = float(crop_jitter_frac)
        self.perspective_frac = float(perspective_frac)

    def apply_crop_jitter(self, rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Apply random ±12% per-side bbox jitter (pad with paper color or gentle inset crop)."""
        h, w = rgb.shape[:2]
        if h < 6 or w < 6:
            return rgb
        paper = _paper_tuple(rgb)
        max_dx = max(1, int(round(w * self.crop_jitter_frac)))
        max_dy = max(1, int(round(h * self.crop_jitter_frac)))

        # Positive values pad outward; negative values crop gently inward (capped so text survives).
        dx_l = int(rng.integers(-max_dx // 2, max_dx + 1))
        dx_r = int(rng.integers(-max_dx // 2, max_dx + 1))
        dy_t = int(rng.integers(-max_dy // 2, max_dy + 1))
        dy_b = int(rng.integers(-max_dy // 2, max_dy + 1))
        if dx_l == 0 and dx_r == 0 and dy_t == 0 and dy_b == 0:
            dx_r = max(1, max_dx // 2)

        x1 = max(0, -dx_l)
        x2 = min(w, w + min(0, dx_r))
        y1 = max(0, -dy_t)
        y2 = min(h, h + min(0, dy_b))
        if (x2 - x1) < max(4, int(0.75 * w)):
            x1, x2 = 0, w
        if (y2 - y1) < max(4, int(0.75 * h)):
            y1, y2 = 0, h

        cropped = rgb[y1:y2, x1:x2]
        pad_l = max(0, dx_l)
        pad_r = max(0, dx_r)
        pad_t = max(0, dy_t)
        pad_b = max(0, dy_b)
        if pad_l or pad_r or pad_t or pad_b:
            return cv2.copyMakeBorder(
                cropped,
                pad_t,
                pad_b,
                pad_l,
                pad_r,
                borderType=cv2.BORDER_CONSTANT,
                value=paper,
            )
        return np.ascontiguousarray(cropped)

    def apply_rotation(self, rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Rotate crop within ``±max_rotation_deg`` with paper-color border fill."""
        h, w = rgb.shape[:2]
        angle = float(rng.uniform(-self.max_rotation_deg, self.max_rotation_deg))
        if abs(angle) < 0.35:
            angle = 1.5 if rng.random() < 0.5 else -1.5
        mat = cv2.getRotationMatrix2D(((w - 1) * 0.5, (h - 1) * 0.5), angle, 1.0)
        return cv2.warpAffine(
            rgb,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=_paper_tuple(rgb),
        )

    def apply_perspective(self, rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Apply mild 4-corner perspective tilt simulating handheld smartphone angle."""
        h, w = rgb.shape[:2]
        src = np.array(
            [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]],
            dtype=np.float32,
        )
        max_jit = max(1.0, self.perspective_frac * float(min(h, w)))
        jitter = rng.uniform(-max_jit, max_jit, size=(4, 2)).astype(np.float32)
        if float(np.max(np.abs(jitter))) < 0.5:
            jitter[0, 0] = max_jit * 0.5
        dst = src + jitter
        hom = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(
            rgb,
            hom,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=_paper_tuple(rgb),
        )

    def apply_elastic_warp(self, rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Apply smooth low-frequency elastic displacement mimicking handwritten stroke wobble."""
        h, w = rgb.shape[:2]
        if h < 4 or w < 4:
            return rgb
        alpha = float(rng.uniform(1.4, 3.2))
        sigma = float(rng.uniform(4.0, 7.0))
        dx = rng.uniform(-1.0, 1.0, size=(h, w)).astype(np.float32)
        dy = rng.uniform(-1.0, 1.0, size=(h, w)).astype(np.float32)
        ksize = int(max(3, (int(sigma * 3) * 2) + 1))
        dx = cv2.GaussianBlur(dx, (ksize, ksize), sigmaX=sigma) * alpha
        dy = cv2.GaussianBlur(dy, (ksize, ksize), sigmaX=sigma) * alpha

        grid_x, grid_y = np.meshgrid(
            np.arange(w, dtype=np.float32),
            np.arange(h, dtype=np.float32),
        )
        map_x = grid_x + dx
        map_y = grid_y + dy
        return cv2.remap(
            rgb,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=_paper_tuple(rgb),
        )

    def apply_faint_ink(self, rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Thin dark strokes and compress contrast to simulate light pencil / faded ink."""
        kernel = np.ones((2, 2), dtype=np.uint8)
        thinned = cv2.dilate(rgb, kernel, iterations=1)
        blend = float(rng.uniform(0.20, 0.55))
        out = rgb.astype(np.float32) * (1.0 - blend) + thinned.astype(np.float32) * blend
        fade = float(rng.uniform(0.08, 0.28))
        paper = estimate_crop_paper_color(rgb).astype(np.float32)
        out = out * (1.0 - fade) + paper[None, None, :] * fade
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    def apply_grid_overlay(self, rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Overlay faint notebook ruled or graph-paper lines onto the text crop."""
        h, w = rgb.shape[:2]
        pattern = np.ones((h, w, 3), dtype=np.float32)
        spacing = int(rng.integers(max(6, min(10, h)), max(12, min(22, max(h, 13)))))
        strength = float(rng.uniform(0.10, 0.24))
        tint = np.array([0.52, 0.66, 0.88], dtype=np.float32)
        factor = 1.0 - strength * (1.0 - tint)

        off_y = int(rng.integers(0, max(1, spacing)))
        for y in range(off_y, h, spacing):
            pattern[y, :, :] *= factor
        if rng.random() < 0.7:
            off_x = int(rng.integers(0, max(1, spacing)))
            for x in range(off_x, w, spacing):
                pattern[:, x, :] *= factor
        return np.clip(rgb.astype(np.float32) * pattern, 0.0, 255.0).astype(np.uint8)

    def _apply_photometric_camera(self, rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = rgb.astype(np.float32)
        alpha = float(rng.uniform(0.80, 1.20))
        beta = float(rng.uniform(-22.0, 20.0))
        out = out * alpha + beta

        # Gentle illumination gradient across the crop.
        if rng.random() < 0.45:
            h, w = rgb.shape[:2]
            xs = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :]
            ys = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None]
            theta = float(rng.uniform(0.0, 2.0 * np.pi))
            amp = float(rng.uniform(0.08, 0.25))
            grad = 1.0 - amp * (xs * np.cos(theta) + ys * np.sin(theta) + 0.5)
            out = out * np.clip(grad, 0.65, 1.08)[:, :, None]

        out_u8 = np.clip(out, 0.0, 255.0).astype(np.uint8)
        if rng.random() < 0.30:
            sigma = float(rng.uniform(0.4, 0.9))
            out_u8 = cv2.GaussianBlur(out_u8, (3, 3), sigmaX=sigma)
        if rng.random() < 0.35:
            quality = int(rng.integers(45, 86))
            bgr = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok:
                dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if dec is not None:
                    out_u8 = np.ascontiguousarray(cv2.cvtColor(dec, cv2.COLOR_BGR2RGB))
        return out_u8

    def apply(self, rgb_u8: np.ndarray) -> np.ndarray:
        """Apply configured augmentation profile to an ``(H, W, 3)`` uint8 RGB text crop."""
        img = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
        if self.profile == "none":
            return img
        if self.profile == "basic":
            alpha = float(self._rng.uniform(0.85, 1.15))
            beta = float(self._rng.uniform(-15.0, 15.0))
            out = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
            if self._rng.random() < 0.25:
                out = cv2.GaussianBlur(out, (3, 3), sigmaX=0.6)
            return out

        # handwritten_camera profile (O3): stochastic combination of geometry + ink + paper ops.
        out = img
        if self._rng.random() < 0.65:
            out = self.apply_crop_jitter(out, self._rng)
        if self._rng.random() < 0.60:
            out = self.apply_rotation(out, self._rng)
        if self._rng.random() < 0.45:
            out = self.apply_perspective(out, self._rng)
        if self._rng.random() < 0.45:
            out = self.apply_elastic_warp(out, self._rng)
        if self._rng.random() < 0.40:
            out = self.apply_faint_ink(out, self._rng)
        if self._rng.random() < 0.45:
            out = self.apply_grid_overlay(out, self._rng)
        out = self._apply_photometric_camera(out, self._rng)
        return np.ascontiguousarray(out, dtype=np.uint8)


__all__ = ["CropAugProfile", "OcrCropAugmenter"]
