"""ONNX PARSeq engineering OCR adapter with 0/90-deg CCW orientation testing (Stage 5)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from ink2sim.domain.ir import TextDetection
from ink2sim.domain.registry import ComponentType
from ink2sim.ports.stages import NormalizedImage, OcrResult, RawDetection
from ink2sim.runtime.manifest import ENGINEERING_CHARSET
from ink2sim.runtime.onnx_session import DevicePreference, create_onnx_session
from ink2sim.stages.association.grammar import (
    score_component_conditioned_grammar,
    score_engineering_grammar,
)

OcrDecodeMode = Literal["greedy", "grammar_beam"]
OcrCropPadMode = Literal["stretch", "aspect_pad"]
_VALID_CROP_PAD_MODES: frozenset[str] = frozenset({"stretch", "aspect_pad"})


def estimate_crop_paper_color(rgb_u8: np.ndarray) -> np.ndarray:
    """Estimate RGB paper background color from border pixels of a text crop."""
    ch, cw = rgb_u8.shape[:2]
    if ch <= 2 or cw <= 2:
        border = rgb_u8.reshape(-1, 3)
    else:
        top = rgb_u8[0, :, :]
        bottom = rgb_u8[-1, :, :]
        left = rgb_u8[1:-1, 0, :]
        right = rgb_u8[1:-1, -1, :]
        border = np.concatenate([top, bottom, left, right], axis=0)
    color = np.percentile(border, 90, axis=0)
    return np.clip(np.rint(color), 0.0, 255.0).astype(np.uint8)


def preprocess_ocr_crop(
    rgb_u8: np.ndarray,
    *,
    img_height: int = 32,
    img_width: int = 128,
    pad_mode: OcrCropPadMode = "stretch",
) -> np.ndarray:
    """Resize/pad and normalize an RGB text crop into ``(3, H, W)`` float32 in ``[-1, 1]``.

    Shared identically between training (``OcrCropsDataset``), evaluation, and
    production (``ParseqOcrAdapter``) to guarantee zero train/inference skew.
    """
    if pad_mode not in _VALID_CROP_PAD_MODES:
        raise ValueError(
            f"Unsupported pad_mode {pad_mode!r}; expected one of {sorted(_VALID_CROP_PAD_MODES)}."
        )
    if not _is_valid_int(img_height) or int(img_height) <= 0:
        raise ValueError(f"img_height must be a positive integer, got {img_height!r}.")
    if not _is_valid_int(img_width) or int(img_width) <= 0:
        raise ValueError(f"img_width must be a positive integer, got {img_width!r}.")

    target_h = int(img_height)
    target_w = int(img_width)
    contig = np.ascontiguousarray(rgb_u8)
    ch, cw = contig.shape[:2]

    if pad_mode == "stretch":
        interp = cv2.INTER_AREA if (ch > target_h and cw > target_w) else cv2.INTER_LINEAR
        canvas = cv2.resize(contig, (target_w, target_h), interpolation=interp)
    else:
        paper = estimate_crop_paper_color(contig)
        canvas = np.broadcast_to(paper, (target_h, target_w, 3)).copy()
        scaled_w = max(1, int(round(cw * (target_h / float(ch)))))
        if scaled_w <= target_w:
            interp = cv2.INTER_AREA if ch > target_h else cv2.INTER_LINEAR
            resized = cv2.resize(contig, (scaled_w, target_h), interpolation=interp)
            canvas[:, :scaled_w, :] = resized
        else:
            scaled_h = max(1, min(target_h, int(round(ch * (target_w / float(cw))))))
            interp = cv2.INTER_AREA if cw > target_w else cv2.INTER_LINEAR
            resized = cv2.resize(contig, (target_w, scaled_h), interpolation=interp)
            y0 = (target_h - scaled_h) // 2
            canvas[y0 : y0 + scaled_h, :, :] = resized

    normalized = (
        canvas.astype(np.float32) / np.float32(255.0) - np.float32(0.5)
    ) / np.float32(0.5)
    return np.ascontiguousarray(np.transpose(normalized, (2, 0, 1)), dtype=np.float32)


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


def decode_parseq_logits_grammar_beam(
    logits: np.ndarray,
    charset: Sequence[str],
    eos_id: int = 0,
    *,
    beam_width: int = 5,
    grammar_bonus: float = 2.0,
    component_hint: ComponentType | None = None,
    require_ac: bool = False,
) -> list[tuple[str, float]]:
    """Decode ``[B, T, V]`` PARSeq logits via top-K beam search + engineering grammar reranking.

    Expands only high-probability token paths directly from the model's log-softmax matrix
    and scores completed top-``beam_width`` candidates by
    ``seq_log_prob + grammar_bonus * score_engineering_grammar(text)``.
    Because already-valid greedy strings share the maximum grammar score (``1.0``),
    they are never overridden by lower-probability paths; and because ``grammar_bonus``
    is finite, high-confidence unparseable garbage stays refused rather than hallucinated.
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
    if not _is_valid_int(beam_width) or int(beam_width) <= 0:
        raise ValueError(f"beam_width must be a positive integer, got {beam_width!r}.")
    if not _is_finite_real(grammar_bonus) or float(grammar_bonus) < 0.0:
        raise ValueError(
            f"grammar_bonus must be a finite non-negative number, got {grammar_bonus!r}."
        )

    eos_idx = int(eos_id)
    width = int(beam_width)
    bonus = float(grammar_bonus)

    if batch_size == 0:
        return []
    if seq_len == 0:
        return [("", 0.0)] * batch_size
    if width == 1 or bonus == 0.0:
        return decode_parseq_logits(arr, charset_tuple, eos_id=eos_idx)

    row_max = np.max(arr, axis=-1, keepdims=True)
    shifted = arr - row_max
    log_denom = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_probs = shifted - log_denom
    probs = np.exp(log_probs)

    top_k = min(width, vocab_size)
    decoded: list[tuple[str, float]] = []

    for b in range(batch_size):
        # Active hypotheses: (cum_log_prob, text, prob_sum, char_count)
        active: list[tuple[float, str, float, int]] = [(0.0, "", 0.0, 0)]
        completed_by_text: dict[str, tuple[float, float]] = {}

        def _record_completed(
            cum_lp: float,
            text: str,
            prob_sum: float,
            char_count: int,
            store: dict[str, tuple[float, float]] = completed_by_text,
        ) -> None:
            mean_p = (prob_sum / char_count) if char_count > 0 else 0.0
            prev = store.get(text)
            if prev is None or cum_lp > prev[0]:
                store[text] = (cum_lp, mean_p)

        for t in range(seq_len):
            if not active:
                break
            if len(completed_by_text) >= width:
                kth_lp = sorted(
                    (val[0] for val in completed_by_text.values()), reverse=True
                )[width - 1]
                if active[0][0] <= kth_lp:
                    break

            step_lp = log_probs[b, t]
            step_p = probs[b, t]
            top_ids = np.argpartition(-step_lp, top_k - 1)[:top_k]
            top_ids = top_ids[np.argsort(-step_lp[top_ids], kind="stable")]

            next_by_text: dict[str, tuple[float, str, float, int]] = {}
            for cum_lp, text, prob_sum, char_count in active:
                for raw_tok in top_ids:
                    tok = int(raw_tok)
                    new_lp = cum_lp + float(step_lp[tok])
                    if tok == eos_idx:
                        _record_completed(new_lp, text, prob_sum, char_count)
                    elif 1 <= tok <= charset_len:
                        new_text = text + charset_tuple[tok - 1]
                        new_sum = prob_sum + float(step_p[tok])
                        new_cnt = char_count + 1
                        prev_a = next_by_text.get(new_text)
                        if prev_a is None or new_lp > prev_a[0]:
                            next_by_text[new_text] = (new_lp, new_text, new_sum, new_cnt)
                    else:
                        prev_a = next_by_text.get(text)
                        if prev_a is None or new_lp > prev_a[0]:
                            next_by_text[text] = (new_lp, text, prob_sum, char_count)

            active = sorted(next_by_text.values(), key=lambda x: (-x[0], x[1]))[:width]

        for cum_lp, text, prob_sum, char_count in active:
            _record_completed(cum_lp, text, prob_sum, char_count)

        top_candidates = sorted(
            completed_by_text.items(), key=lambda kv: (-kv[1][0], kv[0])
        )[:width]

        best_text = ""
        best_conf = 0.0
        best_key: tuple[float, float] | None = None
        for text, (cum_lp, mean_p) in top_candidates:
            if not text.strip():
                g_score = 0.0
            elif component_hint is not None:
                g_score = score_component_conditioned_grammar(
                    text, component_hint, require_ac=require_ac
                )
            else:
                g_score = score_engineering_grammar(text)
            total_score = cum_lp + bonus * g_score
            cand_key = (total_score, cum_lp)
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best_text = text
                best_conf = mean_p

        if not best_text:
            decoded.append(("", 0.0))
        else:
            decoded.append((best_text, float(best_conf)))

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
        crop_pad_mode: OcrCropPadMode = "stretch",
        vertical_aspect_ratio: float = 1.2,
        near_square_low: float = 0.8,
        decode_mode: OcrDecodeMode = "greedy",
        beam_width: int = 5,
        grammar_bonus: float = 2.0,
    ) -> None:
        if decode_mode not in ("greedy", "grammar_beam"):
            raise ValueError(
                f"Unsupported decode_mode {decode_mode!r}; expected 'greedy' or 'grammar_beam'."
            )
        if crop_pad_mode not in _VALID_CROP_PAD_MODES:
            raise ValueError(
                f"Unsupported crop_pad_mode {crop_pad_mode!r}; "
                f"expected one of {sorted(_VALID_CROP_PAD_MODES)}."
            )
        if not _is_valid_int(beam_width) or int(beam_width) <= 0:
            raise ValueError(f"beam_width must be a positive integer, got {beam_width!r}.")
        if not _is_finite_real(grammar_bonus) or float(grammar_bonus) < 0.0:
            raise ValueError(
                f"grammar_bonus must be a finite non-negative number, got {grammar_bonus!r}."
            )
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
        self.crop_pad_mode: OcrCropPadMode = crop_pad_mode
        self.vertical_aspect_ratio = float(vertical_aspect_ratio)
        self.near_square_low = float(near_square_low)
        self.decode_mode: OcrDecodeMode = decode_mode
        self.beam_width = int(beam_width)
        self.grammar_bonus = float(grammar_bonus)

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
        return preprocess_ocr_crop(
            crop_rgb,
            img_height=self.img_height,
            img_width=self.img_width,
            pad_mode=self.crop_pad_mode,
        )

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
            return OcrResult(texts=[], charset=self.charset)

        batch = np.ascontiguousarray(np.stack(candidate_tensors, axis=0), dtype=np.float32)
        outputs = self._session.run(None, {self._input_name: batch})
        if not outputs:
            raise RuntimeError("ONNX PARSeq OCR session returned no outputs.")

        logits = np.asarray(outputs[0])
        if logits.ndim != 3 or logits.shape[0] != len(candidate_tensors):
            raise ValueError(
                f"Expected OCR logits shape ({len(candidate_tensors)}, T, V), got {logits.shape}."
            )

        if self.decode_mode == "grammar_beam":
            decoded = decode_parseq_logits_grammar_beam(
                logits,
                self.charset,
                eos_id=0,
                beam_width=self.beam_width,
                grammar_bonus=self.grammar_bonus,
            )
        else:
            decoded = decode_parseq_logits(logits, self.charset, eos_id=0)
        best_by_det: dict[int, tuple[str, float]] = {}
        logits_by_det: dict[int, list[np.ndarray]] = {}
        for cand_idx, (det_idx, (raw_text, conf)) in enumerate(
            zip(candidate_det_indices, decoded, strict=True)
        ):
            logits_by_det.setdefault(det_idx, []).append(
                np.ascontiguousarray(logits[cand_idx], dtype=np.float32)
            )
            cleaned = raw_text.strip()
            if not cleaned:
                continue
            prev = best_by_det.get(det_idx)
            if prev is None or conf > prev[1]:
                best_by_det[det_idx] = (cleaned, conf)

        texts: list[TextDetection] = []
        logits_by_text_idx: dict[int, list[np.ndarray]] = {}
        for det_idx, (text, conf) in sorted(best_by_det.items()):
            text_idx = len(texts)
            texts.append(
                TextDetection(
                    raw_text=text,
                    bbox=valid_bboxes[det_idx],
                    confidence=float(conf),
                )
            )
            if det_idx in logits_by_det:
                logits_by_text_idx[text_idx] = logits_by_det[det_idx]
        return OcrResult(
            texts=texts,
            logits_by_text_idx=logits_by_text_idx,
            charset=self.charset,
        )
