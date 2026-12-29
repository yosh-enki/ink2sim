"""ONNX PARSeq engineering OCR adapter with 0/90-deg CCW orientation testing (Stage 5)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ink2sim.domain.ir import TextDetection
from ink2sim.ports.stages import NormalizedImage, OcrResult, RawDetection
from ink2sim.runtime.manifest import ENGINEERING_CHARSET
from ink2sim.runtime.onnx_session import DevicePreference, create_onnx_session


def _is_valid_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _is_finite_real(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return False
    return math.isfinite(float(value))


def _validate_rgb_image(rgb: np.ndarray) -> tuple[int, int]:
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


def decode_parseq_logits(
    logits: np.ndarray,
    charset: Sequence[str],
    eos_id: int = 0,
) -> list[tuple[str, float]]:
    """Greedily decode ``[B, T, V]`` PARSeq logits into ``(text, mean_prob)`` pairs.

    Token ``eos_id`` (default ``0``) terminates decoding. Tokens ``1..len(charset)`` map
    to ``charset[idx - 1]`` and contribute their softmax probability to the mean
    confidence. Extra special tokens (``idx > len(charset)``, such as ``<bos>`` and
    ``<pad>`` in ``ParseqEngineeringModel`` where ``V = len(charset) + 3``) and any
    non-EOS token ``0`` are skipped cleanly. Returns ``("", 0.0)`` when no characters
    are emitted before ``<eos>``.
    """
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D logits with shape [B, T, V], got shape {arr.shape}.")

    batch_size, seq_len, vocab_size = arr.shape
    charset_tuple = tuple(charset)
    charset_len = len(charset_tuple)

    if vocab_size < 1 + charset_len:
        raise ValueError(
            f"Logits vocab size {vocab_size} is smaller than required minimum "
            f"{1 + charset_len} (1 + len(charset))."
        )
    if not _is_valid_int(eos_id) or not (0 <= int(eos_id) < vocab_size):
        raise ValueError(
            f"eos_id must be an integer in [0, {vocab_size - 1}], got {eos_id!r}."
        )
    eos_idx = int(eos_id)

    if batch_size == 0:
        return []
    if seq_len == 0:
        return [("", 0.0)] * batch_size

    row_max = np.max(arr, axis=-1, keepdims=True)
    exp_vals = np.exp(arr - row_max)
    probs = exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)
    pred_ids = np.argmax(arr, axis=-1)

    decoded: list[tuple[str, float]] = []
    for b in range(batch_size):
        chars: list[str] = []
        confs: list[float] = []
        for t in range(seq_len):
            idx = int(pred_ids[b, t])
            if idx == eos_idx:
                break
            if 1 <= idx <= charset_len:
                chars.append(charset_tuple[idx - 1])
                confs.append(float(probs[b, t, idx]))
        if not chars:
            decoded.append(("", 0.0))
        else:
            decoded.append(("".join(chars), float(sum(confs) / len(confs))))
    return decoded


class ParseqOcrAdapter:
    """Recognizes handwritten engineering text crops via batched ONNX PARSeq inference."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        session: Any | None = None,
        device: DevicePreference = "auto",
        charset: Sequence[str] = ENGINEERING_CHARSET,
        img_height: int = 32,
        img_width: int = 128,
        crop_pad_ratio: float = 0.10,
        vertical_aspect_ratio: float = 1.2,
        near_square_low: float = 0.8,
    ) -> None:
        if not _is_valid_int(img_height) or int(img_height) <= 0:
            raise ValueError(f"img_height must be a positive integer, got {img_height!r}.")
        if not _is_valid_int(img_width) or int(img_width) <= 0:
            raise ValueError(f"img_width must be a positive integer, got {img_width!r}.")
        if not _is_finite_real(crop_pad_ratio) or float(crop_pad_ratio) < 0.0:
            raise ValueError(
                f"crop_pad_ratio must be a finite non-negative number, got {crop_pad_ratio!r}."
            )
        if not _is_finite_real(vertical_aspect_ratio) or float(vertical_aspect_ratio) <= 0.0:
            raise ValueError(
                "vertical_aspect_ratio must be a finite positive number, "
                f"got {vertical_aspect_ratio!r}."
            )
        if not _is_finite_real(near_square_low) or float(near_square_low) < 0.0:
            raise ValueError(
                f"near_square_low must be a finite non-negative number, got {near_square_low!r}."
            )
        if float(near_square_low) > float(vertical_aspect_ratio):
            raise ValueError(
                f"near_square_low ({near_square_low}) must not exceed "
                f"vertical_aspect_ratio ({vertical_aspect_ratio})."
            )

        charset_tuple = tuple(charset)
        if not charset_tuple:
            raise ValueError("charset must be non-empty.")

        if session is None and model_path is None:
            raise ValueError("Either model_path or session must be provided.")
        if session is not None and model_path is not None:
            raise ValueError("Pass either model_path or session, not both.")

        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self.device: DevicePreference = device
        self.charset: tuple[str, ...] = charset_tuple
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.crop_pad_ratio = float(crop_pad_ratio)
        self.vertical_aspect_ratio = float(vertical_aspect_ratio)
        self.near_square_low = float(near_square_low)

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
            raise ValueError("ONNX PARSeq OCR session exposes no model inputs.")
        self._input_name: str = inputs[0].name

    def _preprocess_crop(self, crop_rgb: np.ndarray) -> np.ndarray:
        ch, cw = crop_rgb.shape[:2]
        interp = (
            cv2.INTER_AREA if (ch > self.img_height and cw > self.img_width) else cv2.INTER_LINEAR
        )
        resized = cv2.resize(
            np.ascontiguousarray(crop_rgb),
            (self.img_width, self.img_height),
            interpolation=interp,
        )
        normalized = (
            resized.astype(np.float32) / np.float32(255.0) - np.float32(0.5)
        ) / np.float32(0.5)
        return np.transpose(normalized, (2, 0, 1))

    def recognize(
        self,
        image: NormalizedImage,
        text_detections: list[RawDetection],
    ) -> OcrResult:
        """Crop, optionally rotate 90° CCW, and recognize text detections in one ONNX batch."""
        img_h, img_w = _validate_rgb_image(image.rgb_u8)
        rgb = np.ascontiguousarray(image.rgb_u8)

        candidate_tensors: list[np.ndarray] = []
        candidate_det_indices: list[int] = []
        valid_bboxes: dict[int, tuple[float, float, float, float]] = {}

        for det_idx, det in enumerate(text_detections):
            if len(det.bbox) != 4 or not all(_is_finite_real(coord) for coord in det.bbox):
                continue
            x1, y1, x2, y2 = (float(c) for c in det.bbox)
            box_w = x2 - x1
            box_h = y2 - y1
            if box_w <= 0.0 or box_h <= 0.0:
                continue

            pad_x = self.crop_pad_ratio * box_w
            pad_y = self.crop_pad_ratio * box_h
            cx1 = max(0, int(math.floor(x1 - pad_x)))
            cy1 = max(0, int(math.floor(y1 - pad_y)))
            cx2 = min(img_w, int(math.ceil(x2 + pad_x)))
            cy2 = min(img_h, int(math.ceil(y2 + pad_y)))
            if (cx2 - cx1) < 2 or (cy2 - cy1) < 2:
                continue

            crop = rgb[cy1:cy2, cx1:cx2]
            aspect_ratio = box_h / box_w
            # Test 0° and 90° CCW for both near-square and tall vertical labels (Spec §7.3).
            orientations = (0, 90) if aspect_ratio >= self.near_square_low else (0,)
            valid_bboxes[det_idx] = (x1, y1, x2, y2)

            for angle in orientations:
                oriented = (
                    crop
                    if angle == 0
                    else cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
                )
                candidate_tensors.append(self._preprocess_crop(oriented))
                candidate_det_indices.append(det_idx)

        if not candidate_tensors:
            return OcrResult(texts=[])

        batch = np.ascontiguousarray(np.stack(candidate_tensors, axis=0), dtype=np.float32)
        outputs = self._session.run(None, {self._input_name: batch})
        if not outputs:
            raise RuntimeError("ONNX PARSeq OCR session returned no outputs.")

        logits = np.asarray(outputs[0])
        if logits.ndim != 3 or logits.shape[0] != len(candidate_tensors):
            raise ValueError(
                f"Expected OCR logits shape ({len(candidate_tensors)}, T, V), got {logits.shape}."
            )

        decoded = decode_parseq_logits(logits, self.charset, eos_id=0)
        best_by_det: dict[int, tuple[str, float]] = {}
        for det_idx, (raw_text, conf) in zip(candidate_det_indices, decoded, strict=True):
            cleaned = raw_text.strip()
            if not cleaned:
                continue
            prev = best_by_det.get(det_idx)
            if prev is None or conf > prev[1]:
                best_by_det[det_idx] = (cleaned, conf)

        texts = [
            TextDetection(
                raw_text=text,
                bbox=valid_bboxes[det_idx],
                confidence=float(conf),
            )
            for det_idx, (text, conf) in sorted(best_by_det.items())
        ]
        return OcrResult(texts=texts)
