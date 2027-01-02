"""Tests for ParseqOcrAdapter (ONNX engineering OCR with 0/90-deg CCW orientation test)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from ink2sim.domain.ir import TextDetection
from ink2sim.domain.registry import ComponentType
from ink2sim.ports.stages import NormalizedImage, OcrPort, OcrResult, RawDetection
from ink2sim.runtime.manifest import ENGINEERING_CHARSET
from ink2sim.stages.ocr import ParseqOcrAdapter, decode_parseq_logits


def _make_normalized_image(rgb_u8: np.ndarray) -> NormalizedImage:
    gray_u8 = np.ascontiguousarray(np.mean(rgb_u8, axis=2).astype(np.uint8))
    return NormalizedImage(
        rgb_u8=np.ascontiguousarray(rgb_u8, dtype=np.uint8),
        gray_u8=gray_u8,
        original_size=(rgb_u8.shape[0], rgb_u8.shape[1]),
        scale_factor=1.0,
        exif_applied=False,
    )


def _encode_logits(
    text: str,
    charset: tuple[str, ...] | list[str],
    *,
    seq_len: int,
    vocab_size: int,
    high_logit: float = 8.0,
    low_logit: float = 0.0,
    eos_id: int = 0,
    trailing_ids: list[int] | None = None,
) -> np.ndarray:
    """Build [T, V] float32 logits encoding ``text`` + ``<eos>`` + optional trailing tokens."""
    char_to_id = {ch: idx + 1 for idx, ch in enumerate(charset)}
    logits = np.full((seq_len, vocab_size), low_logit, dtype=np.float32)
    seq = [char_to_id[ch] for ch in text] + [eos_id]
    if trailing_ids:
        seq.extend(trailing_ids)
    for t in range(seq_len):
        token_id = seq[t] if t < len(seq) else eos_id
        logits[t, token_id] = high_logit
    return logits


def _expected_softmax_prob(high_logit: float, low_logit: float, vocab_size: int) -> float:
    e_high = np.exp(high_logit - high_logit)
    e_low = np.exp(low_logit - high_logit)
    return float(e_high / (e_high + (vocab_size - 1) * e_low))


class _DummyInputMeta:
    def __init__(self, name: str = "input") -> None:
        self.name = name


class _OrientationScoringSession:
    """Fake ONNX session scoring horizontally spread dark strokes higher than vertical ones."""

    def __init__(
        self,
        *,
        charset: tuple[str, ...] = ENGINEERING_CHARSET,
        seq_len: int = 8,
        extra_special_tokens: int = 2,
        providers: list[str] | None = None,
        horizontal_text: str = "4.7µF",
        vertical_text: str = "I7",
    ) -> None:
        self.charset = charset
        self.seq_len = seq_len
        self.vocab_size = 1 + len(charset) + extra_special_tokens
        self._providers = providers if providers is not None else ["CPUExecutionProvider"]
        self.horizontal_text = horizontal_text
        self.vertical_text = vertical_text
        self.call_batches: list[np.ndarray] = []

    def get_inputs(self) -> list[_DummyInputMeta]:
        return [_DummyInputMeta("images")]

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def run(self, output_names: Any, feed_dict: dict[str, np.ndarray]) -> list[np.ndarray]:
        batch = feed_dict["images"]
        self.call_batches.append(batch.copy())
        outputs = np.zeros((batch.shape[0], self.seq_len, self.vocab_size), dtype=np.float32)

        for i in range(batch.shape[0]):
            # Denormalize from [-1, 1] back to [0, 1] grayscale; dark strokes have value < 0.5.
            gray = (batch[i].mean(axis=0) * 0.5) + 0.5
            ink = gray < 0.5
            ys, xs = np.nonzero(ink)
            if ys.size == 0:
                outputs[i] = _encode_logits(
                    "",
                    self.charset,
                    seq_len=self.seq_len,
                    vocab_size=self.vocab_size,
                    high_logit=10.0,
                )
                continue
            span_x = int(xs.max() - xs.min()) + 1
            span_y = int(ys.max() - ys.min()) + 1
            # Count how many columns vs rows have ink: horizontal text spans more x columns.
            cols_with_ink = int(np.any(ink, axis=0).sum())
            rows_with_ink = int(np.any(ink, axis=1).sum())
            if cols_with_ink > rows_with_ink and span_x >= span_y:
                outputs[i] = _encode_logits(
                    self.horizontal_text,
                    self.charset,
                    seq_len=self.seq_len,
                    vocab_size=self.vocab_size,
                    high_logit=9.0,
                )
            else:
                outputs[i] = _encode_logits(
                    self.vertical_text,
                    self.charset,
                    seq_len=self.seq_len,
                    vocab_size=self.vocab_size,
                    high_logit=4.0,
                )
        return [outputs]


class _ConstantTextSession:
    """Fake session returning caller-configured (text, high_logit) entries per batch index."""

    def __init__(
        self,
        responses: list[tuple[str, float]],
        *,
        charset: tuple[str, ...] = ENGINEERING_CHARSET,
        seq_len: int = 8,
    ) -> None:
        self.responses = responses
        self.charset = charset
        self.seq_len = seq_len
        self.vocab_size = 1 + len(charset) + 2
        self.call_count = 0
        self.call_batches: list[np.ndarray] = []

    def get_inputs(self) -> list[_DummyInputMeta]:
        return [_DummyInputMeta("input")]

    def get_providers(self) -> list[str]:
        return ["CPUExecutionProvider"]

    def run(self, output_names: Any, feed_dict: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.call_count += 1
        batch = feed_dict["input"]
        self.call_batches.append(batch.copy())
        out = np.zeros((batch.shape[0], self.seq_len, self.vocab_size), dtype=np.float32)
        for idx in range(batch.shape[0]):
            text, high = self.responses[idx % len(self.responses)]
            out[idx] = _encode_logits(
                text,
                self.charset,
                seq_len=self.seq_len,
                vocab_size=self.vocab_size,
                high_logit=high,
            )
        return [out]


def test_decode_parseq_logits_stops_at_eos_and_preserves_engineering_symbols() -> None:
    charset = ENGINEERING_CHARSET
    vocab_min = 1 + len(charset)
    vocab_full = vocab_min + 2  # [<eos>, *charset, <bos>, <pad>] matching Task 9

    # Minimal vocab: "10kΩ" + <eos> + trailing garbage tokens (should be ignored).
    sample_min = _encode_logits(
        "10kΩ",
        charset,
        seq_len=8,
        vocab_size=vocab_min,
        high_logit=7.5,
        low_logit=-0.5,
        trailing_ids=[1, 2, 3],
    )
    # Use distinct logits per emitted character to verify mean softmax calculation directly.
    char_to_id = {ch: idx + 1 for idx, ch in enumerate(charset)}
    sample_min_varied = np.full((8, vocab_min), -1.0, dtype=np.float32)
    emitted_highs = [6.0, 4.0, 8.0, 5.0]
    for t, (ch, high) in enumerate(zip("10kΩ", emitted_highs, strict=True)):
        sample_min_varied[t, char_to_id[ch]] = high
    sample_min_varied[4, 0] = 9.0  # <eos>
    sample_min_varied[5, char_to_id["Z"]] = 10.0  # trailing garbage after <eos>
    sample_min_varied[6, char_to_id["9"]] = 10.0

    # Immediate <eos> -> ("", 0.0)
    sample_empty = _encode_logits("", charset, seq_len=8, vocab_size=vocab_min, high_logit=8.0)

    decoded_min = decode_parseq_logits(
        np.stack([sample_min, sample_min_varied, sample_empty], axis=0),
        charset,
        eos_id=0,
    )
    assert decoded_min[0][0] == "10kΩ"
    assert decoded_min[0][1] == pytest.approx(
        _expected_softmax_prob(7.5, -0.5, vocab_min), rel=1e-6
    )

    expected_varied_conf = float(
        np.mean([_expected_softmax_prob(h, -1.0, vocab_min) for h in emitted_highs])
    )
    assert decoded_min[1][0] == "10kΩ"
    assert decoded_min[1][1] == pytest.approx(expected_varied_conf, rel=1e-6)
    assert decoded_min[2] == ("", 0.0)

    # Full vocab (V = len(charset) + 3): <bos> and <pad> tokens before <eos> are skipped cleanly.
    bos_id = len(charset) + 1
    pad_id = len(charset) + 2
    sample_full = np.full((8, vocab_full), 0.0, dtype=np.float32)
    sample_full[0, bos_id] = 8.0
    sample_full[1, char_to_id["4"]] = 8.0
    sample_full[2, char_to_id["."]] = 8.0
    sample_full[3, pad_id] = 8.0
    sample_full[4, char_to_id["7"]] = 8.0
    sample_full[5, char_to_id["µ"]] = 8.0
    sample_full[6, char_to_id["F"]] = 8.0
    sample_full[7, 0] = 8.0

    decoded_full = decode_parseq_logits(sample_full[None, :, :], charset, eos_id=0)
    assert decoded_full[0][0] == "4.7µF"
    assert decoded_full[0][1] == pytest.approx(
        _expected_softmax_prob(8.0, 0.0, vocab_full), rel=1e-6
    )


def test_decode_parseq_logits_validation_and_custom_eos() -> None:
    charset = ("a", "b", "c")
    with pytest.raises(ValueError, match="3D"):
        decode_parseq_logits(np.zeros((4, 4), dtype=np.float32), charset)
    with pytest.raises(ValueError, match="vocab"):
        decode_parseq_logits(np.zeros((1, 4, 3), dtype=np.float32), charset)
    with pytest.raises(ValueError, match="eos_id"):
        decode_parseq_logits(np.zeros((1, 4, 4), dtype=np.float32), charset, eos_id=4)

    # Custom eos_id=4 stops before trailing token while skipping token 0 cleanly.
    logits = np.zeros((1, 5, 5), dtype=np.float32)
    logits[0, 0, 0] = 6.0  # skipped non-eos special token
    logits[0, 1, 1] = 6.0  # 'a'
    logits[0, 2, 2] = 6.0  # 'b'
    logits[0, 3, 4] = 6.0  # custom <eos>
    logits[0, 4, 3] = 6.0  # ignored after <eos>
    decoded = decode_parseq_logits(logits, charset, eos_id=4)
    assert decoded[0][0] == "ab"
    assert decoded[0][1] == pytest.approx(_expected_softmax_prob(6.0, 0.0, 5), rel=1e-6)


def test_vertical_crop_tests_0_and_90_ccw_and_picks_higher_confidence() -> None:
    # Draw a tall vertical stroke strip inside a vertical box (w=30, h=120 -> h/w = 4.0 > 1.2).
    rgb = np.full((200, 200, 3), 245, dtype=np.uint8)
    # A vertical line of text-like ink inside (50, 40, 80, 160).
    cv2.line(rgb, (65, 50), (65, 150), (15, 15, 15), thickness=4)

    session = _OrientationScoringSession(
        horizontal_text="4.7µF",
        vertical_text="I7",
        providers=["CPUExecutionProvider"],
    )
    adapter = ParseqOcrAdapter(session=session)
    assert isinstance(adapter, OcrPort)
    assert adapter.active_providers == ["CPUExecutionProvider"]

    orig_bbox = (50.0, 40.0, 80.0, 160.0)
    det = RawDetection(type=ComponentType.TEXT, bbox=orig_bbox, confidence=0.92)
    result = adapter.recognize(_make_normalized_image(rgb), [det])

    assert isinstance(result, OcrResult)
    assert len(session.call_batches) == 1
    batch = session.call_batches[0]
    assert batch.shape == (2, 3, 32, 128)
    assert batch.dtype == np.float32
    assert float(batch.min()) >= -1.0 and float(batch.max()) <= 1.0

    # Verify the second candidate is 90 deg CCW rotated (horizontal bar spanning x).
    ink_0 = batch[0].mean(axis=0) < 0.0
    ink_90 = batch[1].mean(axis=0) < 0.0
    assert int(np.any(ink_0, axis=1).sum()) > int(np.any(ink_0, axis=0).sum())
    assert int(np.any(ink_90, axis=0).sum()) > int(np.any(ink_90, axis=1).sum())

    assert len(result.texts) == 1
    item = result.texts[0]
    assert isinstance(item, TextDetection)
    assert item.raw_text == "4.7µF"
    assert item.bbox == orig_bbox
    expected_conf = _expected_softmax_prob(9.0, 0.0, session.vocab_size)
    assert item.confidence == pytest.approx(expected_conf, rel=1e-6)


def test_horizontal_vs_near_square_orientation_candidates() -> None:
    rgb = np.full((200, 200, 3), 245, dtype=np.uint8)
    cv2.rectangle(rgb, (10, 20), (110, 50), (20, 20, 20), thickness=-1)
    cv2.rectangle(rgb, (120, 60), (160, 100), (20, 20, 20), thickness=-1)

    session = _ConstantTextSession([("10kΩ", 8.0), ("R1", 5.0), ("1R", 9.0)])
    adapter = ParseqOcrAdapter(session=session)

    horiz = RawDetection(type=ComponentType.TEXT, bbox=(10.0, 20.0, 110.0, 50.0))  # h/w = 0.3
    square = RawDetection(type=ComponentType.TEXT, bbox=(120.0, 60.0, 160.0, 100.0))  # h/w = 1.0
    result = adapter.recognize(_make_normalized_image(rgb), [horiz, square])

    assert session.call_count == 1
    assert session.call_batches[0].shape == (3, 3, 32, 128)  # 1 for horiz + 2 for near-square
    assert [t.raw_text for t in result.texts] == ["10kΩ", "1R"]
    assert result.texts[0].bbox == (10.0, 20.0, 110.0, 50.0)
    assert result.texts[1].bbox == (120.0, 60.0, 160.0, 100.0)


def test_border_padded_and_degenerate_crops_handled_safely() -> None:
    rgb = np.full((120, 120, 3), 255, dtype=np.uint8)
    cv2.rectangle(rgb, (0, 0), (60, 24), (0, 0, 0), thickness=-1)

    session = _ConstantTextSession([("5V", 8.0)])
    adapter = ParseqOcrAdapter(session=session)

    dets = [
        RawDetection(type=ComponentType.TEXT, bbox=(0.0, 0.0, 60.0, 24.0)),  # touches border
        RawDetection(type=ComponentType.TEXT, bbox=(50.0, 50.0, 50.0, 50.0)),  # zero-area
        RawDetection(type=ComponentType.TEXT, bbox=(60.0, 60.0, 20.0, 20.0)),  # inverted
        RawDetection(type=ComponentType.TEXT, bbox=(float("nan"), 0.0, 10.0, 10.0)),  # non-finite
        RawDetection(type=ComponentType.TEXT, bbox=(0.0, 10.0, 0.8, 20.0)),  # clamped width < 2
        RawDetection(type=ComponentType.TEXT, bbox=(500.0, 500.0, 520.0, 520.0)),  # outside image
    ]
    result = adapter.recognize(_make_normalized_image(rgb), dets)

    assert session.call_count == 1
    assert session.call_batches[0].shape == (1, 3, 32, 128)
    assert len(result.texts) == 1
    assert result.texts[0].raw_text == "5V"
    assert result.texts[0].bbox == (0.0, 0.0, 60.0, 24.0)

    # Zero valid crops skips ONNX call completely.
    empty_session = _ConstantTextSession([("5V", 8.0)])
    empty_adapter = ParseqOcrAdapter(session=empty_session)
    empty_res = empty_adapter.recognize(
        _make_normalized_image(rgb),
        [RawDetection(type=ComponentType.TEXT, bbox=(50.0, 50.0, 50.0, 50.0))],
    )
    assert empty_res.texts == []
    assert empty_session.call_count == 0
    assert empty_adapter.recognize(_make_normalized_image(rgb), []).texts == []
    assert empty_session.call_count == 0

    # Empty/whitespace transcript cannot beat non-empty transcript, and all-empty are omitted.
    ws_charset = (*ENGINEERING_CHARSET, " ")
    filter_session = _ConstantTextSession(
        [("   ", 10.0), ("2kΩ", 5.0), ("", 12.0), (" ", 12.0)],
        charset=ws_charset,
    )
    filter_adapter = ParseqOcrAdapter(session=filter_session, charset=ws_charset)
    filtered = filter_adapter.recognize(
        _make_normalized_image(rgb),
        [
            RawDetection(type=ComponentType.TEXT, bbox=(10.0, 10.0, 40.0, 40.0)),
            RawDetection(type=ComponentType.TEXT, bbox=(50.0, 10.0, 80.0, 40.0)),
        ],
    )
    assert [t.raw_text for t in filtered.texts] == ["2kΩ"]


def test_parseq_ocr_adapter_real_onnx_session_end_to_end(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    seq_len = 4
    vocab_size = 1 + len(ENGINEERING_CHARSET) + 2  # matches Task 9 vocab layout
    # Emit "5V" + <eos> + <pad> regardless of pixel values while validating input shape.
    raw_logits = _encode_logits(
        "5V",
        ENGINEERING_CHARSET,
        seq_len=seq_len,
        vocab_size=vocab_size,
        high_logit=7.0,
    )
    input_info = helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, 32, 128])
    output_info = helper.make_tensor_value_info(
        "logits", TensorProto.FLOAT, ["batch", seq_len, vocab_size]
    )
    const_logits = numpy_helper.from_array(raw_logits[None, :, :], name="const_logits")
    shape_zero = helper.make_tensor("zero_shape", TensorProto.INT64, [1], [0])
    shape_node = helper.make_node("Shape", inputs=["images"], outputs=["in_shape"])
    batch_slice = helper.make_node(
        "Gather", inputs=["in_shape", "zero_shape"], outputs=["batch_dim"]
    )
    # Build target shape [batch_dim, 1, 1] for Tile.
    ones_two = helper.make_tensor("ones_two", TensorProto.INT64, [2], [1, 1])
    reps = helper.make_node("Concat", inputs=["batch_dim", "ones_two"], outputs=["reps"], axis=0)
    tile = helper.make_node("Tile", inputs=["const_logits", "reps"], outputs=["logits"])
    graph = helper.make_graph(
        [shape_node, batch_slice, reps, tile],
        "const_parseq_ocr",
        [input_info],
        [output_info],
        initializer=[const_logits, shape_zero, ones_two],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)

    model_path = tmp_path / "parseq.onnx"
    model_path.write_bytes(model.SerializeToString())

    rgb = np.full((100, 160, 3), 240, dtype=np.uint8)
    cv2.rectangle(rgb, (20, 20), (100, 50), (10, 10, 10), thickness=-1)

    adapter = ParseqOcrAdapter(model_path=model_path, device="cpu")
    assert adapter.active_providers == ["CPUExecutionProvider"]

    result = adapter.recognize(
        _make_normalized_image(rgb),
        [RawDetection(type=ComponentType.TEXT, bbox=(20.0, 20.0, 100.0, 50.0))],
    )
    assert len(result.texts) == 1
    assert result.texts[0].raw_text == "5V"
    assert result.texts[0].confidence == pytest.approx(
        _expected_softmax_prob(7.0, 0.0, vocab_size), rel=1e-6
    )


def test_grammar_beam_recovers_valid_runner_up_without_hallucinating() -> None:
    from ink2sim.stages.ocr import decode_parseq_logits_grammar_beam

    charset = ENGINEERING_CHARSET
    vocab_size = 1 + len(charset) + 2
    char_to_id = {ch: idx + 1 for idx, ch in enumerate(charset)}

    # Case 1: Reproduces real val failure ('470FF' greedy vs '470nF' runner-up at t=3).
    # t=3 has 'F' slightly ahead of 'n' (logit 5.0 vs 4.8), t=4 has 'F' strong, t=5 has <eos>.
    s_recover = np.full((8, vocab_size), -4.0, dtype=np.float32)
    s_recover[0, char_to_id["4"]] = 8.0
    s_recover[1, char_to_id["7"]] = 8.0
    s_recover[2, char_to_id["0"]] = 8.0
    s_recover[3, char_to_id["F"]] = 5.0
    s_recover[3, char_to_id["n"]] = 4.8
    s_recover[4, char_to_id["F"]] = 8.0
    s_recover[5, 0] = 8.0
    s_recover[6:, 0] = 8.0

    # Case 2: Already-valid greedy string ('220F' vs '220nF') must NOT be overridden.
    s_valid = np.full((8, vocab_size), -4.0, dtype=np.float32)
    s_valid[0, char_to_id["2"]] = 8.0
    s_valid[1, char_to_id["2"]] = 8.0
    s_valid[2, char_to_id["0"]] = 8.0
    s_valid[3, char_to_id["F"]] = 5.0
    s_valid[3, char_to_id["n"]] = 4.5
    s_valid[4, 0] = 8.0
    s_valid[4, char_to_id["F"]] = 4.0
    s_valid[5:, 0] = 8.0

    # Case 3: High-confidence garbage ('XYZ') with no plausible valid runner-up must stay
    # refused ('XYZ'), NEVER hallucinated into a low-probability valid string.
    s_garbage = _encode_logits(
        "XYZ",
        charset,
        seq_len=8,
        vocab_size=vocab_size,
        high_logit=10.0,
        low_logit=-2.0,
    )

    # Case 4: Blank crop (immediate <eos>) must stay ("", 0.0).
    s_blank = _encode_logits(
        "",
        charset,
        seq_len=8,
        vocab_size=vocab_size,
        high_logit=10.0,
        low_logit=-2.0,
    )

    batch = np.stack([s_recover, s_valid, s_garbage, s_blank], axis=0)
    greedy = decode_parseq_logits(batch, charset, eos_id=0)
    assert [t for t, _ in greedy] == ["470FF", "220F", "XYZ", ""]

    beam = decode_parseq_logits_grammar_beam(
        batch, charset, eos_id=0, beam_width=5, grammar_bonus=2.0
    )
    assert beam[0][0] == "470nF"
    assert 0.0 < beam[0][1] < 1.0
    assert beam[1][0] == "220F"
    assert beam[2][0] == "XYZ"
    assert beam[3] == ("", 0.0)


def test_parseq_ocr_adapter_grammar_beam_mode_and_validation() -> None:
    charset = ENGINEERING_CHARSET
    vocab_size = 1 + len(charset) + 2
    char_to_id = {ch: idx + 1 for idx, ch in enumerate(charset)}

    ambiguous = np.full((8, vocab_size), -4.0, dtype=np.float32)
    ambiguous[0, char_to_id["4"]] = 8.0
    ambiguous[1, char_to_id["7"]] = 8.0
    ambiguous[2, char_to_id["0"]] = 8.0
    ambiguous[3, char_to_id["F"]] = 5.0
    ambiguous[3, char_to_id["n"]] = 4.8
    ambiguous[4, char_to_id["F"]] = 8.0
    ambiguous[5:, 0] = 8.0

    class _FixedLogitSession:
        def get_inputs(self) -> list[_DummyInputMeta]:
            return [_DummyInputMeta("input")]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def run(self, output_names: Any, feed_dict: dict[str, np.ndarray]) -> list[np.ndarray]:
            n = feed_dict["input"].shape[0]
            return [np.repeat(ambiguous[None, :, :], n, axis=0)]

    rgb = np.full((100, 160, 3), 240, dtype=np.uint8)
    cv2.rectangle(rgb, (20, 20), (100, 50), (10, 10, 10), thickness=-1)
    det = RawDetection(type=ComponentType.TEXT, bbox=(20.0, 20.0, 100.0, 50.0))

    greedy_adapter = ParseqOcrAdapter(session=_FixedLogitSession(), decode_mode="greedy")
    assert greedy_adapter.recognize(_make_normalized_image(rgb), [det]).texts[0].raw_text == "470FF"

    beam_adapter = ParseqOcrAdapter(
        session=_FixedLogitSession(),
        decode_mode="grammar_beam",
        beam_width=5,
        grammar_bonus=2.0,
    )
    assert beam_adapter.recognize(_make_normalized_image(rgb), [det]).texts[0].raw_text == "470nF"

    with pytest.raises(ValueError, match="decode_mode"):
        ParseqOcrAdapter(session=_FixedLogitSession(), decode_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="beam_width"):
        ParseqOcrAdapter(session=_FixedLogitSession(), beam_width=0)
    with pytest.raises(ValueError, match="grammar_bonus"):
        ParseqOcrAdapter(session=_FixedLogitSession(), grammar_bonus=-1.0)


def test_preprocess_ocr_crop_aspect_pad_preserves_square_and_wide_geometry() -> None:
    from ink2sim.stages.ocr import preprocess_ocr_crop

    paper = np.array([230, 220, 200], dtype=np.uint8)

    # Square crop (40x40) with dark stroke in its middle: aspect_pad must keep it in x in [0, 32)
    # and fill the right padding [32, 128) with estimated paper color (NOT pure white 255).
    sq = np.broadcast_to(paper, (40, 40, 3)).copy()
    sq[10:30, 10:30] = (20, 20, 20)

    chw_stretch = preprocess_ocr_crop(sq, img_height=32, img_width=128, pad_mode="stretch")
    chw_aspect = preprocess_ocr_crop(sq, img_height=32, img_width=128, pad_mode="aspect_pad")

    assert chw_stretch.shape == (3, 32, 128)
    assert chw_aspect.shape == (3, 32, 128)
    assert chw_aspect.dtype == np.float32

    # Stretch smears dark ink past x=64; aspect_pad confines ink strictly to x < 32.
    stretch_dark_cols = np.where(chw_stretch.mean(axis=0).min(axis=0) < 0.0)[0]
    aspect_dark_cols = np.where(chw_aspect.mean(axis=0).min(axis=0) < 0.0)[0]
    assert int(stretch_dark_cols.max()) > 80
    assert int(aspect_dark_cols.max()) < 32

    # Right padding region [40:] should match warm cream paper color (~230, 220, 200), not 255.
    expected_norm = (paper.astype(np.float32) / 255.0 - 0.5) / 0.5
    pad_region = chw_aspect[:, :, 40:]
    for c in range(3):
        assert float(np.median(pad_region[c])) == pytest.approx(float(expected_norm[c]), abs=0.05)

    # Ultra-wide crop (20x200 -> 10:1 > 4:1): scales to width 128, height ~13, vertically centered.
    wide = np.broadcast_to(paper, (20, 200, 3)).copy()
    wide[6:14, 10:190] = (15, 15, 15)
    chw_wide = preprocess_ocr_crop(wide, img_height=32, img_width=128, pad_mode="aspect_pad")
    assert chw_wide.shape == (3, 32, 128)
    wide_dark_rows = np.where(chw_wide.mean(axis=0).min(axis=1) < 0.0)[0]
    assert int(wide_dark_rows.min()) >= 8
    assert int(wide_dark_rows.max()) <= 24

    with pytest.raises(ValueError, match="pad_mode"):
        preprocess_ocr_crop(sq, pad_mode="unknown")  # type: ignore[arg-type]


def test_parseq_ocr_adapter_crop_pad_mode_matches_canonical_preprocessor() -> None:
    from ink2sim.stages.ocr import preprocess_ocr_crop

    paper = (225, 220, 210)
    rgb = np.full((120, 120, 3), paper, dtype=np.uint8)
    cv2.rectangle(rgb, (30, 30), (62, 62), (15, 15, 15), thickness=3)

    session = _ConstantTextSession([("R1", 8.0)])
    adapter = ParseqOcrAdapter(
        session=session,
        crop_pad_ratio=0.0,
        crop_pad_mode="aspect_pad",
    )
    assert adapter.crop_pad_mode == "aspect_pad"

    res = adapter.recognize(
        _make_normalized_image(rgb),
        [RawDetection(type=ComponentType.TEXT, bbox=(20.0, 20.0, 72.0, 72.0))],
    )
    assert [t.raw_text for t in res.texts] == ["R1"]
    expected = preprocess_ocr_crop(rgb[20:72, 20:72], pad_mode="aspect_pad")
    # Candidate 0 is 0-deg orientation; must match canonical preprocess_ocr_crop bit-for-bit.
    np.testing.assert_allclose(session.call_batches[0][0], expected, atol=1e-6)

    with pytest.raises(ValueError, match="crop_pad_mode"):
        ParseqOcrAdapter(session=session, crop_pad_mode="invalid")  # type: ignore[arg-type]
