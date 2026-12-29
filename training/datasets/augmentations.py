"""Deterministic camera/document degradation augmenter with exact homography propagation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ink2sim.domain.ir import TextDetection
from ink2sim.ports.stages import RawDetection


@dataclass
class AugmentedSample:
    """Photometrically degraded and geometrically warped sample with exact homography."""

    image_rgb: np.ndarray
    wire_mask: np.ndarray | None
    detections: list[RawDetection]
    texts: list[TextDetection]
    homography: np.ndarray


def _project_points(points_xy: np.ndarray, homography: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project ``(N, 2)`` points through a 3×3 homography, returning ``(xy, w)``."""
    ones = np.ones((len(points_xy), 1), dtype=np.float64)
    hom = np.concatenate([points_xy.astype(np.float64), ones], axis=1)
    proj = hom @ homography.T
    w = proj[:, 2]
    safe_w = np.where(np.abs(w) > 1e-8, w, 1.0)
    return proj[:, :2] / safe_w[:, None], w


def _transform_bbox(
    bbox: tuple[float, float, float, float],
    homography: np.ndarray,
    width: int,
    height: int,
) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = (float(v) for v in bbox)
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
    proj, w = _project_points(corners, homography)
    if np.any(w <= 1e-6):
        return None
    nx1 = float(np.clip(np.min(proj[:, 0]), 0.0, float(width)))
    ny1 = float(np.clip(np.min(proj[:, 1]), 0.0, float(height)))
    nx2 = float(np.clip(np.max(proj[:, 0]), 0.0, float(width)))
    ny2 = float(np.clip(np.max(proj[:, 1]), 0.0, float(height)))
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return (nx1, ny1, nx2, ny2)


def _transform_keypoints(
    keypoints: Sequence[tuple[float, float, int]],
    homography: np.ndarray,
    width: int,
    height: int,
) -> list[tuple[float, float, int]]:
    out: list[tuple[float, float, int]] = []
    for kx, ky, vis in keypoints:
        if int(vis) <= 0:
            out.append((0.0, 0.0, 0))
            continue
        proj, w = _project_points(np.array([[kx, ky]], dtype=np.float64), homography)
        px, py = float(proj[0, 0]), float(proj[0, 1])
        if w[0] <= 1e-6 or px < 0.0 or px >= float(width) or py < 0.0 or py >= float(height):
            out.append(
                (
                    float(np.clip(px, 0.0, float(width))),
                    float(np.clip(py, 0.0, float(height))),
                    0,
                )
            )
        else:
            out.append((px, py, int(vis)))
    return out


class CameraDegradationAugmenter:
    """Applies smartphone-camera and paper degradations while keeping geometry aligned.

    A single 3×3 perspective/rotation/scale homography ``H`` is applied identically to
    ``image_rgb``, ``wire_mask``, component bounding boxes & ordered keypoints, and text
    bounding boxes. Photometric artifacts (paper grids/ruled lines, uneven lighting
    shadows, subtle creases, stroke thinning/fading, slight optical blur, and JPEG
    compression) are applied exclusively to ``image_rgb``.
    """

    def __init__(
        self,
        seed: int = 42,
        *,
        max_rotation_deg: float = 5.0,
        scale_range: tuple[float, float] = (0.92, 1.03),
        perspective_frac: float = 0.025,
        jpeg_quality_range: tuple[int, int] = (48, 78),
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self._max_rotation_deg = float(max_rotation_deg)
        self._scale_range = scale_range
        self._perspective_frac = float(perspective_frac)
        self._jpeg_quality_range = jpeg_quality_range

    def _sample_homography(self, width: int, height: int) -> np.ndarray:
        angle_deg = float(self._rng.uniform(-self._max_rotation_deg, self._max_rotation_deg))
        scale = float(self._rng.uniform(self._scale_range[0], self._scale_range[1]))
        cx, cy = (width - 1) * 0.5, (height - 1) * 0.5
        rot_2x3 = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
        h_rot = np.vstack([rot_2x3, np.array([0.0, 0.0, 1.0], dtype=np.float64)])

        base_corners = np.array(
            [
                [0.0, 0.0],
                [float(width - 1), 0.0],
                [float(width - 1), float(height - 1)],
                [0.0, float(height - 1)],
            ],
            dtype=np.float64,
        )
        max_jit = self._perspective_frac * float(min(width, height))
        jitter = self._rng.uniform(-max_jit, max_jit, size=(4, 2))
        rot_corners, _ = _project_points(base_corners, h_rot)
        dst_corners = (rot_corners + jitter).astype(np.float32)
        src_corners = base_corners.astype(np.float32)
        homography = cv2.getPerspectiveTransform(src_corners, dst_corners)
        return homography.astype(np.float64)

    def _estimate_paper_color(self, image_rgb: np.ndarray) -> tuple[float, float, float]:
        # High percentile reliably represents paper background on dark-ink sketches.
        med = np.percentile(image_rgb.reshape(-1, 3), 90, axis=0)
        return (float(med[0]), float(med[1]), float(med[2]))

    def _apply_paper_lines(self, img_f32: np.ndarray) -> np.ndarray:
        h, w = img_f32.shape[:2]
        pattern = np.ones((h, w, 3), dtype=np.float32)
        spacing = int(self._rng.integers(20, 36))
        strength = float(self._rng.uniform(0.08, 0.18))
        is_grid = bool(self._rng.random() < 0.65)
        line_tint = np.array([0.55, 0.68, 0.88], dtype=np.float32)  # subtle bluish-gray paper ink
        factor = 1.0 - strength * (1.0 - line_tint)

        offset_y = int(self._rng.integers(0, spacing))
        for y in range(offset_y, h, spacing):
            pattern[y, :, :] *= factor
        if is_grid:
            offset_x = int(self._rng.integers(0, spacing))
            for x in range(offset_x, w, spacing):
                pattern[:, x, :] *= factor

        return img_f32 * pattern

    def _apply_illumination_shadow(self, img_f32: np.ndarray) -> np.ndarray:
        h, w = img_f32.shape[:2]
        ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

        theta = float(self._rng.uniform(0.0, 2.0 * np.pi))
        grad_amp = float(self._rng.uniform(0.08, 0.22))
        proj = (xs - 0.5) * np.cos(theta) + (ys - 0.5) * np.sin(theta)
        illum = 1.0 - grad_amp * (proj + 0.5)

        scx = float(self._rng.uniform(0.15, 0.85))
        scy = float(self._rng.uniform(0.15, 0.85))
        sigma = float(self._rng.uniform(0.28, 0.55))
        shadow_depth = float(self._rng.uniform(0.08, 0.24))
        dist2 = (xs - scx) ** 2 + (ys - scy) ** 2
        illum *= 1.0 - shadow_depth * np.exp(-dist2 / (2.0 * sigma * sigma))

        illum = np.clip(illum, 0.52, 1.05)
        return img_f32 * illum[:, :, None]

    def _apply_paper_crease(self, img_f32: np.ndarray) -> np.ndarray:
        h, w = img_f32.shape[:2]
        ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

        theta = float(self._rng.uniform(0.0, np.pi))
        nx, ny = np.cos(theta), np.sin(theta)
        cx = float(self._rng.uniform(0.25, 0.75))
        cy = float(self._rng.uniform(0.25, 0.75))
        signed_dist = (xs - cx) * nx + (ys - cy) * ny
        width = float(self._rng.uniform(0.008, 0.02))
        amp = float(self._rng.uniform(0.05, 0.12))
        # Soft dark/light ridge pair mimicking folded paper under angled lighting.
        band = np.exp(-((signed_dist / width) ** 2))
        ridge = 1.0 - amp * band + 0.6 * amp * np.exp(-(((signed_dist - width * 1.4) / width) ** 2))
        return img_f32 * np.clip(ridge, 0.8, 1.08)[:, :, None]

    def _apply_stroke_fading(self, img_u8: np.ndarray) -> np.ndarray:
        # In bright-paper images, dilation mildly thins dark ink strokes.
        kernel = np.ones((2, 2), dtype=np.uint8)
        thinned = cv2.dilate(img_u8, kernel, iterations=1)
        alpha = float(self._rng.uniform(0.15, 0.35))
        blended = img_u8.astype(np.float32) * (1.0 - alpha) + thinned.astype(np.float32) * alpha
        # Mild contrast compression simulates faded ballpoint/pencil ink.
        fade = float(self._rng.uniform(0.04, 0.12))
        lift = float(self._rng.uniform(12.0, 28.0))
        return np.clip(blended * (1.0 - fade) + lift * fade * 8.0, 0.0, 255.0)

    def _apply_jpeg_artifacts(self, img_u8: np.ndarray) -> np.ndarray:
        q_low, q_high = self._jpeg_quality_range
        quality = int(self._rng.integers(q_low, q_high + 1))
        bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return img_u8
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if decoded is None:
            return img_u8
        return np.ascontiguousarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))

    def apply(
        self,
        image_rgb: np.ndarray,
        wire_mask: np.ndarray | None = None,
        detections: Sequence[RawDetection] = (),
        texts: Sequence[TextDetection] = (),
    ) -> AugmentedSample:
        """Apply synchronized geometric warp and image-only camera degradations."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB image, got shape {image_rgb.shape!r}.")
        img_u8 = np.ascontiguousarray(image_rgb, dtype=np.uint8)
        height, width = img_u8.shape[:2]

        if wire_mask is not None and wire_mask.shape[:2] != (height, width):
            raise ValueError(
                f"wire_mask shape {wire_mask.shape[:2]!r} does not match image "
                f"{(height, width)!r}."
            )

        homography = self._sample_homography(width, height)
        paper_color = self._estimate_paper_color(img_u8)

        warped_img = cv2.warpPerspective(
            img_u8,
            homography,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=paper_color,
        )

        # Photometric degradations apply strictly to image_rgb (never wire_mask).
        img_f32 = self._apply_stroke_fading(warped_img)
        img_f32 = self._apply_paper_lines(img_f32)
        img_f32 = self._apply_paper_crease(img_f32)
        img_f32 = self._apply_illumination_shadow(img_f32)
        out_u8 = np.clip(img_f32, 0.0, 255.0).astype(np.uint8)
        blur_sigma = float(self._rng.uniform(0.4, 0.85))
        out_u8 = cv2.GaussianBlur(out_u8, (3, 3), sigmaX=blur_sigma)
        out_u8 = self._apply_jpeg_artifacts(out_u8)

        warped_mask: np.ndarray | None = None
        if wire_mask is not None:
            src_mask_u8 = np.ascontiguousarray((wire_mask > 0).astype(np.uint8))
            raw_warped = cv2.warpPerspective(
                src_mask_u8,
                homography,
                (width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            if wire_mask.dtype == np.bool_:
                warped_mask = raw_warped > 0
            elif int(np.max(wire_mask)) > 1:
                warped_mask = np.where(raw_warped > 0, 255, 0).astype(wire_mask.dtype)
            else:
                warped_mask = (raw_warped > 0).astype(wire_mask.dtype)

        warped_dets: list[RawDetection] = []
        for det in detections:
            new_bbox = _transform_bbox(det.bbox, homography, width, height)
            if new_bbox is None:
                continue
            new_kpts = _transform_keypoints(det.keypoints, homography, width, height)
            warped_dets.append(
                RawDetection(
                    type=det.type,
                    bbox=new_bbox,
                    confidence=det.confidence,
                    keypoints=new_kpts,
                )
            )

        warped_texts: list[TextDetection] = []
        for txt in texts:
            new_bbox = _transform_bbox(txt.bbox, homography, width, height)
            if new_bbox is None:
                continue
            warped_texts.append(
                TextDetection(
                    raw_text=txt.raw_text,
                    bbox=new_bbox,
                    confidence=txt.confidence,
                )
            )

        return AugmentedSample(
            image_rgb=out_u8,
            wire_mask=warped_mask,
            detections=warped_dets,
            texts=warped_texts,
            homography=homography,
        )


__all__ = ["AugmentedSample", "CameraDegradationAugmenter"]
