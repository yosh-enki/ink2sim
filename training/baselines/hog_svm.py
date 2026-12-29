"""Standalone Classical IPPR HOG + Linear SVM isolated-symbol classifier baseline.

Pipeline isolation:
- Classical IP: grayscale conversion + resize to 64x64.
- Feature Extraction (IP/PR): Histogram of Oriented Gradients (``skimage.feature.hog``).
- Classical ML: ``StandardScaler`` + ``LinearSVC``.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def _crop_to_gray_square(crop: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Convert an RGB, RGBA, or grayscale crop into a contiguous uint8 grayscale array."""
    if not isinstance(crop, np.ndarray) or crop.size == 0:
        raise ValueError("Each symbol crop must be a non-empty numpy array.")
    if crop.dtype != np.uint8:
        crop = np.clip(crop, 0, 255).astype(np.uint8)
    if crop.ndim == 2:
        gray = crop
    elif crop.ndim == 3 and crop.shape[2] == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    elif crop.ndim == 3 and crop.shape[2] == 4:
        alpha = crop[:, :, 3:4].astype(np.float32) / 255.0
        rgb = crop[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        gray = cv2.cvtColor(np.rint(np.clip(rgb, 0.0, 255.0)).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError(
            f"Unsupported crop shape {crop.shape}; expected (H, W), (H, W, 3), or (H, W, 4)."
        )
    interp = (
        cv2.INTER_AREA
        if (gray.shape[0] > size[1] or gray.shape[1] > size[0])
        else cv2.INTER_LINEAR
    )
    return np.ascontiguousarray(cv2.resize(gray, size, interpolation=interp))


class HogSvmSymbolClassifier:
    """Classifies isolated schematic symbol crops using HOG descriptors and a linear SVM."""

    def __init__(
        self,
        crop_size: tuple[int, int] = (64, 64),
        orientations: int = 9,
        pixels_per_cell: tuple[int, int] = (8, 8),
        cells_per_block: tuple[int, int] = (2, 2),
        c_reg: float = 1.0,
        random_state: int = 42,
    ) -> None:
        self.crop_size = crop_size
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.c_reg = c_reg
        self.random_state = random_state
        self._model: Pipeline | None = None

    def _extract_features(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            raise ValueError("crops must not be empty.")
        feats = [
            hog(
                _crop_to_gray_square(crop, self.crop_size),
                orientations=self.orientations,
                pixels_per_cell=self.pixels_per_cell,
                cells_per_block=self.cells_per_block,
                block_norm="L2-Hys",
                feature_vector=True,
            )
            for crop in crops
        ]
        return np.asarray(feats, dtype=np.float32)

    def fit(self, crops: list[np.ndarray], labels: list[int]) -> None:
        """Fit ``StandardScaler + LinearSVC`` on isolated symbol crops and integer class IDs."""
        if not crops:
            raise ValueError("crops must not be empty.")
        if len(crops) != len(labels):
            raise ValueError(f"Mismatched crop/label counts: {len(crops)} != {len(labels)}.")
        x_train = self._extract_features(crops)
        y_train = np.asarray(labels, dtype=np.int64)
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svm",
                    LinearSVC(
                        C=self.c_reg,
                        dual="auto",
                        max_iter=20000,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        pipeline.fit(x_train, y_train)
        self._model = pipeline

    def predict(self, crops: list[np.ndarray]) -> list[int]:
        """Predict integer class IDs for isolated symbol crops."""
        if self._model is None:
            raise RuntimeError("HogSvmSymbolClassifier must be fitted before calling predict().")
        x_eval = self._extract_features(crops)
        preds = self._model.predict(x_eval)
        return [int(v) for v in preds]

    def evaluate(self, crops: list[np.ndarray], labels: list[int]) -> dict[str, float]:
        """Evaluate accuracy and macro-F1 on held-out symbol crops."""
        if len(crops) != len(labels):
            raise ValueError(f"Mismatched crop/label counts: {len(crops)} != {len(labels)}.")
        preds = self.predict(crops)
        acc = float(accuracy_score(labels, preds))
        macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
        return {
            "accuracy": acc,
            "macro_f1": macro_f1,
            "n_samples": float(len(labels)),
        }


__all__ = ["HogSvmSymbolClassifier"]
