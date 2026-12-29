"""Classical IP wire extractor baseline (Stage 3, WireSegmenterPort)."""

from __future__ import annotations

import math

import cv2
import numpy as np
from skimage.morphology import skeletonize

from ink2sim.ports.stages import NormalizedImage, WireMaskResult


def _is_valid_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class ClassicalIpWireExtractor:
    """Extracts binary wire masks and 1px skeletons via NLM -> CLAHE -> Adaptive -> Morph."""

    def __init__(
        self,
        block_size: int = 31,
        c_offset: float = 11,
        morph_kernel: int = 3,
        min_component_area: int = 16,
        nlm_h: float = 7.0,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: tuple[int, int] = (8, 8),
    ) -> None:
        if not _is_valid_int(block_size) or block_size < 3 or block_size % 2 == 0:
            raise ValueError(f"block_size must be an odd integer >= 3, got {block_size!r}.")
        if not _is_finite_real(c_offset):
            raise ValueError(f"c_offset must be a finite number, got {c_offset!r}.")
        if not _is_valid_int(morph_kernel) or morph_kernel < 1 or morph_kernel % 2 == 0:
            raise ValueError(f"morph_kernel must be an odd integer >= 1, got {morph_kernel!r}.")
        if not _is_valid_int(min_component_area) or min_component_area < 0:
            raise ValueError(
                f"min_component_area must be a non-negative integer, got {min_component_area!r}."
            )
        if not _is_finite_real(nlm_h) or nlm_h < 0.0:
            raise ValueError(f"nlm_h must be a finite number >= 0, got {nlm_h!r}.")
        if not _is_finite_real(clahe_clip_limit) or clahe_clip_limit <= 0.0:
            raise ValueError(
                f"clahe_clip_limit must be a finite number > 0, got {clahe_clip_limit!r}."
            )
        if (
            not isinstance(clahe_tile_grid_size, tuple)
            or len(clahe_tile_grid_size) != 2
            or not all(_is_valid_int(dim) and dim >= 1 for dim in clahe_tile_grid_size)
        ):
            raise ValueError(
                "clahe_tile_grid_size must be a 2-tuple of positive integers, "
                f"got {clahe_tile_grid_size!r}."
            )

        self.block_size = block_size
        self.c_offset = float(c_offset)
        self.morph_kernel = morph_kernel
        self.min_component_area = min_component_area
        self.nlm_h = float(nlm_h)
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.clahe_tile_grid_size = clahe_tile_grid_size

    def extract_wires(self, image: NormalizedImage) -> WireMaskResult:
        """Run the classical IP wire extraction pipeline and capture display-ready X-Ray steps."""
        gray = image.gray_u8
        if (
            not isinstance(gray, np.ndarray)
            or gray.ndim != 2
            or gray.size == 0
            or gray.dtype != np.uint8
        ):
            raise ValueError(
                "image.gray_u8 must be a non-empty 2D uint8 numpy array, "
                f"got shape={getattr(gray, 'shape', None)} dtype={getattr(gray, 'dtype', None)}."
            )
        gray_c = np.ascontiguousarray(gray)

        # 1. Non-local means denoising suppresses paper grain while keeping crisp stroke edges.
        if self.nlm_h > 0.0:
            denoised = cv2.fastNlMeansDenoising(
                gray_c, None, h=self.nlm_h, templateWindowSize=7, searchWindowSize=21
            )
        else:
            denoised = gray_c.copy()

        # 2. CLAHE evens out local contrast across uneven camera shadows.
        clahe_op = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=self.clahe_tile_grid_size,
        )
        clahe = clahe_op.apply(denoised)

        # 3. Gaussian adaptive thresholding extracts dark ink under smooth illumination gradients.
        thresholded = cv2.adaptiveThreshold(
            clahe,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            self.block_size,
            self.c_offset,
        )

        # 4. Morphological closing bridges tiny ink breaks; CC stats remove isolated dust speckles.
        if self.morph_kernel > 1:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (self.morph_kernel, self.morph_kernel)
            )
            closed = cv2.morphologyEx(thresholded, cv2.MORPH_CLOSE, kernel)
        else:
            closed = thresholded.copy()

        if self.min_component_area > 0:
            _, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
            keep = stats[:, cv2.CC_STAT_AREA] >= self.min_component_area
            keep[0] = False  # background label
            morphed = np.where(keep[labels], np.uint8(255), np.uint8(0))
        else:
            morphed = closed

        # 5. Thin connected foreground strokes into a 1px topological skeleton.
        binary_mask = np.ascontiguousarray(morphed > 0, dtype=bool)
        skeleton = np.ascontiguousarray(skeletonize(binary_mask), dtype=bool)

        xray_steps = {
            "denoised": np.ascontiguousarray(denoised, dtype=np.uint8),
            "clahe": np.ascontiguousarray(clahe, dtype=np.uint8),
            "thresholded": np.ascontiguousarray(thresholded, dtype=np.uint8),
            "morphed": np.ascontiguousarray(morphed, dtype=np.uint8),
            "skeleton": np.ascontiguousarray(skeleton.astype(np.uint8) * 255),
        }
        return WireMaskResult(
            binary_mask=binary_mask,
            skeleton=skeleton,
            xray_steps=xray_steps,
        )

    def extract(self, image: NormalizedImage) -> WireMaskResult:
        """Alias for ``extract_wires`` matching the Task 5 brief snippet."""
        return self.extract_wires(image)
