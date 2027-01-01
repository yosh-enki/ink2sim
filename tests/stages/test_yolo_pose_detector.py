"""Tests for YoloPoseDetector (ONNX YOLO26s-Pose) and CropPortHeadRefiner contingency."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from ink2sim.domain.registry import REGISTRY, ComponentType  # noqa: E402
from ink2sim.ports.stages import DetectorPort, NormalizedImage, RawDetection  # noqa: E402
from ink2sim.stages.detect import (  # noqa: E402
    CropPortHeadRefiner,
    YoloPoseDetector,
    letterbox_rgb,
)


def _make_normalized_image(rgb_u8: np.ndarray) -> NormalizedImage:
    gray_u8 = np.ascontiguousarray(np.mean(rgb_u8, axis=2).astype(np.uint8))
    return NormalizedImage(
        rgb_u8=np.ascontiguousarray(rgb_u8, dtype=np.uint8),
        gray_u8=gray_u8,
        original_size=(rgb_u8.shape[0], rgb_u8.shape[1]),
        scale_factor=1.0,
        exif_applied=False,
    )


def _build_constant_output_onnx_bytes(
    output_array: np.ndarray,
    *,
    input_shape: list[int | str],
    output_name: str = "output",
) -> bytes:
    """Create a minimal opset-17 ONNX graph emitting a fixed tensor for any input."""
    arr = np.ascontiguousarray(output_array, dtype=np.float32)
    input_info = helper.make_tensor_value_info("images", TensorProto.FLOAT, input_shape)
    output_info = helper.make_tensor_value_info(output_name, TensorProto.FLOAT, list(arr.shape))
    const_tensor = numpy_helper.from_array(arr, name="const_out")
    const_node = helper.make_node("Constant", inputs=[], outputs=[output_name], value=const_tensor)
    graph = helper.make_graph(
        [const_node],
        "constant_detector_output",
        [input_info],
        [output_info],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _build_batched_heatmap_onnx_bytes(
    single_heatmap_chw: np.ndarray,
    *,
    crop_size: int = 320,
) -> bytes:
    """Create a minimal opset-17 ONNX graph returning ``single_heatmap_chw`` tiled to batch N."""
    hm = np.ascontiguousarray(single_heatmap_chw[None, ...], dtype=np.float32)
    channels, hm_h, hm_w = single_heatmap_chw.shape
    input_info = helper.make_tensor_value_info(
        "crops", TensorProto.FLOAT, ["batch", 3, crop_size, crop_size]
    )
    output_info = helper.make_tensor_value_info(
        "heatmaps", TensorProto.FLOAT, ["batch", channels, hm_h, hm_w]
    )
    # Build target shape [batch_dim, channels, hm_h, hm_w] dynamically from input batch size.
    in_shape_node = helper.make_node("Shape", inputs=["crops"], outputs=["in_shape"])
    idx0 = numpy_helper.from_array(np.array([0], dtype=np.int64), name="idx0")
    gather_batch = helper.make_node(
        "Gather", inputs=["in_shape", "idx0"], outputs=["batch_dim"], axis=0
    )
    chw_shape = numpy_helper.from_array(
        np.array([channels, hm_h, hm_w], dtype=np.int64), name="chw_shape"
    )
    concat_shape = helper.make_node(
        "Concat", inputs=["batch_dim", "chw_shape"], outputs=["target_shape"], axis=0
    )
    base_hm = numpy_helper.from_array(hm, name="base_hm")
    expand_node = helper.make_node(
        "Expand", inputs=["base_hm", "target_shape"], outputs=["heatmaps"]
    )
    graph = helper.make_graph(
        [in_shape_node, gather_batch, concat_shape, expand_node],
        "batched_gaussian_heatmap",
        [input_info],
        [output_info],
        initializer=[idx0, chw_shape, base_hm],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _gaussian_channel(
    hm_h: int,
    hm_w: int,
    peak_x: int,
    peak_y: int,
    amplitude: float = 0.95,
    sigma: float = 2.0,
) -> np.ndarray:
    yy, xx = np.meshgrid(
        np.arange(hm_h, dtype=np.float32),
        np.arange(hm_w, dtype=np.float32),
        indexing="ij",
    )
    dist2 = (xx - float(peak_x)) ** 2 + (yy - float(peak_y)) ** 2
    return (float(amplitude) * np.exp(-dist2 / (2.0 * sigma * sigma))).astype(np.float32)


def _make_ort_session(model_bytes: bytes) -> Any:
    return ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])


def test_letterbox_and_end2end_pose_unletterbox_exact_coords() -> None:
    h, w = 600, 1024
    rgb = np.full((h, w, 3), 240, dtype=np.uint8)
    padded, scale, (pad_x, pad_y) = letterbox_rgb(rgb, target_size=1024, pad_value=114)

    assert padded.shape == (1024, 1024, 3)
    assert padded.dtype == np.uint8
    assert scale == pytest.approx(1.0, abs=1e-6)
    assert (pad_x, pad_y) == pytest.approx((0.0, 212.0), abs=1e-6)
    assert int(padded[0, 0, 0]) == 114
    assert int(padded[212, 512, 0]) == 240
    assert int(padded[811, 512, 0]) == 240
    assert int(padded[812, 512, 0]) == 114

    def to_lb(x: float, y: float) -> tuple[float, float]:
        return (x * scale + pad_x, y * scale + pad_y)

    # 4 valid detections (resistor, vdc polarized [pos, neg], crossover 4-kpt, unsupported_symbol)
    # plus 1 low-confidence detection filtered out by conf_threshold=0.25.
    r_id = float(REGISTRY[ComponentType.RESISTOR].class_id)
    vdc_id = float(REGISTRY[ComponentType.VDC].class_id)
    xo_id = float(REGISTRY[ComponentType.CROSSOVER].class_id)
    unsup_id = float(REGISTRY[ComponentType.UNSUPPORTED_SYMBOL].class_id)

    preds = np.array(
        [
            [
                *to_lb(100.0, 80.0),
                *to_lb(240.0, 140.0),
                0.92,
                r_id,
                *to_lb(100.0, 110.0),
                0.95,
                *to_lb(240.0, 110.0),
                0.91,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            [
                *to_lb(320.0, 200.0),
                *to_lb(400.0, 340.0),
                0.88,
                vdc_id,
                # Ordered [pos, neg] keypoints: intentionally placed top/bottom to test ordering.
                *to_lb(360.0, 205.0),
                0.94,
                *to_lb(360.0, 335.0),
                0.15,  # below kpt_threshold=0.3 -> vis=0
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            [
                *to_lb(520.0, 220.0),
                *to_lb(600.0, 300.0),
                0.81,
                xo_id,
                *to_lb(520.0, 260.0),
                0.85,
                *to_lb(600.0, 260.0),
                0.84,
                *to_lb(560.0, 220.0),
                0.83,
                *to_lb(560.0, 300.0),
                0.82,
            ],
            [
                *to_lb(750.0, 300.0),
                *to_lb(860.0, 410.0),
                0.76,
                unsup_id,
                *to_lb(760.0, 350.0),
                0.99,  # ignored because unsupported_symbol expects 0 keypoints
                *to_lb(850.0, 350.0),
                0.99,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            [
                *to_lb(10.0, 10.0),
                *to_lb(50.0, 50.0),
                0.19,  # filtered out by conf_threshold=0.25
                r_id,
                *to_lb(10.0, 30.0),
                0.9,
                *to_lb(50.0, 30.0),
                0.9,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        ],
        dtype=np.float32,
    )[None, ...]

    model_bytes = _build_constant_output_onnx_bytes(preds, input_shape=[1, 3, 1024, 1024])
    detector = YoloPoseDetector(
        session=_make_ort_session(model_bytes),
        imgsz=1024,
        conf_threshold=0.25,
        kpt_threshold=0.3,
        output_format="end2end_pose",
    )
    assert isinstance(detector, DetectorPort)
    assert detector.active_providers == ["CPUExecutionProvider"]

    dets = detector.detect(_make_normalized_image(rgb))
    assert len(dets) == 4

    by_type = {det.type: det for det in dets}
    assert set(by_type.keys()) == {
        ComponentType.RESISTOR,
        ComponentType.VDC,
        ComponentType.CROSSOVER,
        ComponentType.UNSUPPORTED_SYMBOL,
    }

    res = by_type[ComponentType.RESISTOR]
    assert res.bbox == pytest.approx((100.0, 80.0, 240.0, 140.0), abs=1e-3)
    assert res.confidence == pytest.approx(0.92, abs=1e-5)
    assert len(res.keypoints) == 2
    assert res.keypoints[0] == pytest.approx((100.0, 110.0, 2), abs=1e-3)
    assert res.keypoints[1] == pytest.approx((240.0, 110.0, 2), abs=1e-3)

    vdc = by_type[ComponentType.VDC]
    assert vdc.bbox == pytest.approx((320.0, 200.0, 400.0, 340.0), abs=1e-3)
    assert len(vdc.keypoints) == 2
    # Polarized slot order [pos, neg] strictly preserved, visibility reflects kpt_threshold.
    assert vdc.keypoints[0] == pytest.approx((360.0, 205.0, 2), abs=1e-3)
    assert vdc.keypoints[1] == pytest.approx((360.0, 335.0, 0), abs=1e-3)

    xo = by_type[ComponentType.CROSSOVER]
    assert xo.bbox == pytest.approx((520.0, 220.0, 600.0, 300.0), abs=1e-3)
    assert len(xo.keypoints) == 4
    assert xo.keypoints == [
        pytest.approx((520.0, 260.0, 2), abs=1e-3),
        pytest.approx((600.0, 260.0, 2), abs=1e-3),
        pytest.approx((560.0, 220.0, 2), abs=1e-3),
        pytest.approx((560.0, 300.0, 2), abs=1e-3),
    ]

    unsup = by_type[ComponentType.UNSUPPORTED_SYMBOL]
    assert unsup.bbox == pytest.approx((750.0, 300.0, 860.0, 410.0), abs=1e-3)
    assert unsup.keypoints == []


def test_raw_pose_format_applies_class_aware_nms() -> None:
    # Square 1024x1024 image -> scale=1.0, pad=(0, 0) for direct raw-pose verification.
    rgb = np.full((1024, 1024, 3), 255, dtype=np.uint8)
    raw = np.zeros((1, 4 + 12 + 12, 3), dtype=np.float32)

    r_id = REGISTRY[ComponentType.RESISTOR].class_id
    c_id = REGISTRY[ComponentType.CAPACITOR].class_id

    # Anchor 0: resistor, lower confidence (0.60), overlapping anchor 1.
    raw[0, :4, 0] = [200.0, 200.0, 120.0, 60.0]
    raw[0, 4 + r_id, 0] = 0.60
    raw[0, 16:22, 0] = [142.0, 202.0, 0.9, 258.0, 202.0, 0.9]

    # Anchor 1: resistor, higher confidence (0.91), high IoU with anchor 0 -> MUST WIN.
    raw[0, :4, 1] = [204.0, 202.0, 120.0, 60.0]
    raw[0, 4 + r_id, 1] = 0.91
    raw[0, 16:22, 1] = [144.0, 202.0, 0.95, 264.0, 202.0, 0.95]

    # Anchor 2: capacitor at the exact same location -> MUST SURVIVE class-aware NMS.
    raw[0, :4, 2] = [204.0, 202.0, 120.0, 60.0]
    raw[0, 4 + c_id, 2] = 0.78
    raw[0, 16:22, 2] = [144.0, 198.0, 0.88, 264.0, 206.0, 0.87]

    model_bytes = _build_constant_output_onnx_bytes(raw, input_shape=[1, 3, 1024, 1024])
    detector = YoloPoseDetector(
        session=_make_ort_session(model_bytes),
        imgsz=1024,
        conf_threshold=0.25,
        iou_threshold=0.45,
        kpt_threshold=0.3,
        output_format="raw_pose",
    )

    dets = detector.detect(_make_normalized_image(rgb))
    assert len(dets) == 2

    assert dets[0].type == ComponentType.RESISTOR
    assert dets[0].confidence == pytest.approx(0.91, abs=1e-5)
    assert dets[0].bbox == pytest.approx((144.0, 172.0, 264.0, 232.0), abs=1e-3)
    assert dets[0].keypoints == [
        pytest.approx((144.0, 202.0, 2), abs=1e-3),
        pytest.approx((264.0, 202.0, 2), abs=1e-3),
    ]

    assert dets[1].type == ComponentType.CAPACITOR
    assert dets[1].confidence == pytest.approx(0.78, abs=1e-5)


def test_raw_pose_mixed_nan_class_scores_keeps_valid_class_and_drops_all_nan_row() -> None:
    rgb = np.full((1024, 1024, 3), 255, dtype=np.uint8)
    raw = np.zeros((1, 4 + 12 + 12, 2), dtype=np.float32)

    r_id = REGISTRY[ComponentType.RESISTOR].class_id
    vdc_id = REGISTRY[ComponentType.VDC].class_id

    # Anchor 0: NaN on resistor score, valid 0.95 on VDC -> must keep VDC.
    raw[0, :4, 0] = [300.0, 300.0, 100.0, 80.0]
    raw[0, 4 + r_id, 0] = np.nan
    raw[0, 4 + vdc_id, 0] = 0.95
    raw[0, 16:22, 0] = [250.0, 300.0, 0.9, 350.0, 300.0, 0.9]

    # Anchor 1: all class scores NaN -> must be dropped cleanly.
    raw[0, :4, 1] = [600.0, 600.0, 100.0, 80.0]
    raw[0, 4 : 4 + 12, 1] = np.nan

    model_bytes = _build_constant_output_onnx_bytes(raw, input_shape=[1, 3, 1024, 1024])
    detector = YoloPoseDetector(
        session=_make_ort_session(model_bytes),
        imgsz=1024,
        conf_threshold=0.25,
        iou_threshold=0.45,
        kpt_threshold=0.3,
        output_format="raw_pose",
    )

    dets = detector.detect(_make_normalized_image(rgb))
    assert len(dets) == 1
    assert dets[0].type == ComponentType.VDC
    assert dets[0].confidence == pytest.approx(0.95, abs=1e-5)



def test_unknown_class_id_raises_value_error() -> None:
    rgb = np.full((512, 512, 3), 255, dtype=np.uint8)
    preds = np.zeros((1, 1, 18), dtype=np.float32)
    preds[0, 0, :6] = [100.0, 100.0, 200.0, 200.0, 0.95, 99.0]

    model_bytes = _build_constant_output_onnx_bytes(preds, input_shape=[1, 3, 1024, 1024])
    detector = YoloPoseDetector(
        session=_make_ort_session(model_bytes),
        output_format="end2end_pose",
    )

    with pytest.raises(ValueError, match="99"):
        detector.detect(_make_normalized_image(rgb))


def test_crop_port_head_refiner_replaces_component_keypoints_from_heatmaps() -> None:
    h, w = 600, 1024
    rgb = np.full((h, w, 3), 245, dtype=np.uint8)
    hm_h, hm_w = 80, 80
    # Crisp Gaussian peaks on channels 0..3 (channel 3 intentionally below peak_threshold=0.25).
    peaks = [(20, 16, 0.96), (60, 64, 0.91), (12, 62, 0.87), (66, 18, 0.12)]
    single_hm = np.stack(
        [_gaussian_channel(hm_h, hm_w, px, py, amp) for (px, py, amp) in peaks],
        axis=0,
    )
    hm_session = _make_ort_session(_build_batched_heatmap_onnx_bytes(single_hm, crop_size=320))
    refiner = CropPortHeadRefiner(
        session=hm_session,
        crop_size=320,
        pad_scale=1.1,
        peak_threshold=0.25,
    )
    assert refiner.active_providers == ["CPUExecutionProvider"]

    vdc_id = float(REGISTRY[ComponentType.VDC].class_id)
    xo_id = float(REGISTRY[ComponentType.CROSSOVER].class_id)
    text_id = float(REGISTRY[ComponentType.TEXT].class_id)
    unsup_id = float(REGISTRY[ComponentType.UNSUPPORTED_SYMBOL].class_id)

    # 1024x600 -> scale=1.0, pad=(0.0, 212.0)
    def lb(x: float, y: float) -> tuple[float, float]:
        return (x, y + 212.0)

    preds = np.array(
        [
            [
                *lb(200.0, 100.0),
                *lb(300.0, 200.0),
                0.95,
                vdc_id,
                *lb(210.0, 110.0),
                0.5,
                *lb(290.0, 190.0),
                0.5,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            [
                *lb(600.0, 250.0),
                *lb(680.0, 330.0),
                0.90,
                xo_id,
                *lb(605.0, 290.0),
                0.4,
                *lb(675.0, 290.0),
                0.4,
                *lb(640.0, 255.0),
                0.4,
                *lb(640.0, 325.0),
                0.4,
            ],
            [
                *lb(100.0, 400.0),
                *lb(180.0, 430.0),
                0.85,
                text_id,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            [
                *lb(800.0, 120.0),
                *lb(900.0, 220.0),
                0.80,
                unsup_id,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        ],
        dtype=np.float32,
    )[None, ...]

    det_session = _make_ort_session(
        _build_constant_output_onnx_bytes(preds, input_shape=[1, 3, 1024, 1024])
    )
    detector = YoloPoseDetector(session=det_session, port_refiner=refiner)
    dets = detector.detect(_make_normalized_image(rgb))
    by_type = {det.type: det for det in dets}

    def expected_kpt(
        bbox: tuple[float, float, float, float], px: int, py: int, amp: float
    ) -> tuple[float, float, int]:
        x1, y1, x2, y2 = bbox
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        side = max(1, int(round(1.1 * max(x2 - x1, y2 - y1))))
        crop_x0 = math.floor(cx - side / 2.0)
        crop_y0 = math.floor(cy - side / 2.0)
        gx = float(np.clip(crop_x0 + (px + 0.5) / hm_w * side, 0.0, float(w)))
        gy = float(np.clip(crop_y0 + (py + 0.5) / hm_h * side, 0.0, float(h)))
        return (gx, gy, 2 if amp >= 0.25 else 0)

    vdc = by_type[ComponentType.VDC]
    assert len(vdc.keypoints) == 2
    assert vdc.keypoints[0] == pytest.approx(
        expected_kpt((200.0, 100.0, 300.0, 200.0), *peaks[0]), abs=1e-3
    )
    assert vdc.keypoints[1] == pytest.approx(
        expected_kpt((200.0, 100.0, 300.0, 200.0), *peaks[1]), abs=1e-3
    )

    xo = by_type[ComponentType.CROSSOVER]
    assert len(xo.keypoints) == 4
    for ch in range(4):
        assert xo.keypoints[ch] == pytest.approx(
            expected_kpt((600.0, 250.0, 680.0, 330.0), *peaks[ch]), abs=1e-3
        )
    assert xo.keypoints[3][2] == 0

    text_det = by_type[ComponentType.TEXT]
    assert text_det.bbox == pytest.approx((100.0, 400.0, 180.0, 430.0), abs=1e-3)
    assert text_det.keypoints == []

    unsup_det = by_type[ComponentType.UNSUPPORTED_SYMBOL]
    assert unsup_det.bbox == pytest.approx((800.0, 120.0, 900.0, 220.0), abs=1e-3)
    assert unsup_det.keypoints == []


def test_refiner_handles_border_clipping_and_skips_non_keypoint_detections() -> None:
    class _SpyHeatmapSession:
        def __init__(self) -> None:
            self.calls: list[np.ndarray] = []

        def get_inputs(self) -> list[Any]:
            class _Input:
                name = "crops"

            return [_Input()]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def run(self, output_names: Any, feed_dict: dict[str, np.ndarray]) -> list[np.ndarray]:
            batch = feed_dict["crops"]
            self.calls.append(batch.copy())
            out = np.zeros((batch.shape[0], 4, 16, 16), dtype=np.float32)
            # Peak at far top-left corner to verify clipping to [0, W] x [0, H].
            out[:, 0, 0, 0] = 0.9
            return [out]

    spy = _SpyHeatmapSession()
    refiner = CropPortHeadRefiner(session=spy, crop_size=320, pad_scale=1.1, peak_threshold=0.25)
    rgb = np.full((100, 120, 3), 200, dtype=np.uint8)
    img = _make_normalized_image(rgb)

    # Non-keypoint detections only must not invoke the ONNX session.
    only_non_kpt = [
        RawDetection(type=ComponentType.TEXT, bbox=(10.0, 10.0, 40.0, 25.0)),
        RawDetection(type=ComponentType.JUNCTION, bbox=(50.0, 50.0, 60.0, 60.0)),
        RawDetection(type=ComponentType.UNSUPPORTED_SYMBOL, bbox=(70.0, 20.0, 95.0, 45.0)),
    ]
    assert refiner.refine_detections(img, only_non_kpt) == only_non_kpt
    assert len(spy.calls) == 0

    # Ground box hugging (0, 0) border -> white padding applied, output clipped to >= 0.0.
    border_det = [
        RawDetection(type=ComponentType.GND, bbox=(0.0, 0.0, 40.0, 40.0)),
        RawDetection(type=ComponentType.RESISTOR, bbox=(20.0, 20.0, 20.0, 20.0)),  # zero-area
    ]
    refined = refiner.refine_detections(img, border_det)
    assert len(spy.calls) == 1
    assert spy.calls[0].shape == (1, 3, 320, 320)
    assert refined[0].keypoints == [(0.0, 0.0, 2)]
    assert refined[1] == border_det[1]


def test_detector_and_refiner_load_from_model_path_and_validate_args(tmp_path: Path) -> None:
    preds = np.zeros((1, 0, 18), dtype=np.float32)
    det_path = tmp_path / "yolo_pose.onnx"
    det_path.write_bytes(_build_constant_output_onnx_bytes(preds, input_shape=[1, 3, 1024, 1024]))

    hm_path = tmp_path / "port_hm.onnx"
    hm_path.write_bytes(
        _build_batched_heatmap_onnx_bytes(np.zeros((4, 16, 16), dtype=np.float32))
    )

    det = YoloPoseDetector(model_path=det_path, device="cpu")
    ref = CropPortHeadRefiner(model_path=hm_path, device="cpu")
    assert "CPUExecutionProvider" in det.active_providers
    assert "CPUExecutionProvider" in ref.active_providers

    rgb = np.full((300, 400, 3), 255, dtype=np.uint8)
    assert det.detect(_make_normalized_image(rgb)) == []

    with pytest.raises(ValueError, match="model_path or session"):
        YoloPoseDetector()
    with pytest.raises(ValueError, match="model_path or session"):
        CropPortHeadRefiner()
    with pytest.raises(ValueError, match="output_format"):
        YoloPoseDetector(model_path=det_path, output_format="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="conf_threshold"):
        YoloPoseDetector(model_path=det_path, conf_threshold=1.5)
    with pytest.raises(ValueError, match="crop_size"):
        CropPortHeadRefiner(model_path=hm_path, crop_size=0)
    with pytest.raises(ValueError, match="pad_scale"):
        CropPortHeadRefiner(model_path=hm_path, pad_scale=0.0)
    with pytest.raises(ValueError, match="component_nms_iou"):
        YoloPoseDetector(model_path=det_path, component_nms_iou=1.2)
    with pytest.raises(ValueError, match="component_nms_iou"):
        YoloPoseDetector(model_path=det_path, component_nms_iou=-0.1)


def test_component_agnostic_nms_suppresses_same_and_cross_class_ghost_boxes() -> None:
    """S1: class-agnostic NMS removes duplicate/cross-class ghosts while preserving structural
    boxes and guaranteeing Refusal > Silent Substitution for unsupported_symbol."""
    rgb = np.full((1024, 1024, 3), 255, dtype=np.uint8)
    iac_id = float(REGISTRY[ComponentType.IAC].class_id)
    idc_id = float(REGISTRY[ComponentType.IDC].class_id)
    r_id = float(REGISTRY[ComponentType.RESISTOR].class_id)
    txt_id = float(REGISTRY[ComponentType.TEXT].class_id)
    junc_id = float(REGISTRY[ComponentType.JUNCTION].class_id)
    unsup_id = float(REGISTRY[ComponentType.UNSUPPORTED_SYMBOL].class_id)

    def row(
        x1: float, y1: float, x2: float, y2: float, score: float, cls_id: float
    ) -> list[float]:
        return [
            x1,
            y1,
            x2,
            y2,
            score,
            cls_id,
            x1,
            0.5 * (y1 + y2),
            0.9,
            x2,
            0.5 * (y1 + y2),
            0.9,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]

    preds = np.array(
        [
            # 1. Cross-class ghost pair: iac (0.91) vs idc (0.58) at high IoU -> keep iac only.
            row(100.0, 100.0, 200.0, 200.0, 0.91, iac_id),
            row(104.0, 102.0, 202.0, 198.0, 0.58, idc_id),
            # 2. Same-class ghost pair: resistor (0.87) vs resistor (0.42) -> keep 0.87 only.
            row(300.0, 100.0, 420.0, 180.0, 0.87, r_id),
            row(305.0, 102.0, 422.0, 178.0, 0.42, r_id),
            # 3. Structural boxes overlapping resistor -> MUST survive.
            row(305.0, 102.0, 415.0, 175.0, 0.70, txt_id),
            row(302.0, 104.0, 418.0, 176.0, 0.65, junc_id),
            # 4. Refusal safety: resistor (0.65) overlapping unsupported_symbol (0.55)
            #    -> unsupported_symbol MUST survive (never silently suppressed by a component).
            row(600.0, 300.0, 700.0, 400.0, 0.65, r_id),
            row(602.0, 302.0, 698.0, 398.0, 0.55, unsup_id),
            # 5. Duplicate unsupported_symbol (0.40) overlapping (0.55) -> dropped.
            row(604.0, 304.0, 696.0, 396.0, 0.40, unsup_id),
            # 6. Distinct non-overlapping resistor -> MUST survive.
            row(800.0, 600.0, 920.0, 660.0, 0.82, r_id),
        ],
        dtype=np.float32,
    )[None, ...]

    model_bytes = _build_constant_output_onnx_bytes(preds, input_shape=[1, 3, 1024, 1024])

    # Baseline (component_nms_iou=None) preserves all 10 raw end2end detections.
    det_off = YoloPoseDetector(
        session=_make_ort_session(model_bytes),
        imgsz=1024,
        conf_threshold=0.25,
        output_format="end2end_pose",
        component_nms_iou=None,
    )
    assert len(det_off.detect(_make_normalized_image(rgb))) == 10

    # With component_nms_iou=0.55: idc ghost, duplicate resistor, and duplicate unsupported dropped.
    det_on = YoloPoseDetector(
        session=_make_ort_session(model_bytes),
        imgsz=1024,
        conf_threshold=0.25,
        output_format="end2end_pose",
        component_nms_iou=0.55,
    )
    kept = det_on.detect(_make_normalized_image(rgb))
    assert len(kept) == 7
    kept_types_confs = [(d.type, round(d.confidence, 2)) for d in kept]
    assert (ComponentType.IAC, 0.91) in kept_types_confs
    assert (ComponentType.IDC, 0.58) not in kept_types_confs
    assert (ComponentType.RESISTOR, 0.87) in kept_types_confs
    assert (ComponentType.RESISTOR, 0.42) not in kept_types_confs
    assert (ComponentType.TEXT, 0.70) in kept_types_confs
    assert (ComponentType.JUNCTION, 0.65) in kept_types_confs
    assert (ComponentType.UNSUPPORTED_SYMBOL, 0.55) in kept_types_confs
    assert (ComponentType.UNSUPPORTED_SYMBOL, 0.40) not in kept_types_confs
    assert (ComponentType.RESISTOR, 0.82) in kept_types_confs
    # Still sorted by descending confidence.
    confs = [d.confidence for d in kept]
    assert confs == sorted(confs, reverse=True)


def test_component_agnostic_nms_runs_before_port_refiner() -> None:
    """Ghost component boxes must be pruned before invoking CropPortHeadRefiner."""
    rgb = np.full((1024, 1024, 3), 255, dtype=np.uint8)
    r_id = float(REGISTRY[ComponentType.RESISTOR].class_id)
    preds = np.array(
        [
            [100.0, 100.0, 200.0, 160.0, 0.92, r_id, *([0.0] * 12)],
            [102.0, 101.0, 198.0, 159.0, 0.48, r_id, *([0.0] * 12)],
        ],
        dtype=np.float32,
    )[None, ...]

    class _SpyPortRefiner:
        def __init__(self) -> None:
            self.seen_counts: list[int] = []

        def refine_detections(
            self, _image: NormalizedImage, detections: list[RawDetection]
        ) -> list[RawDetection]:
            self.seen_counts.append(len(detections))
            return detections

    spy = _SpyPortRefiner()
    det = YoloPoseDetector(
        session=_make_ort_session(
            _build_constant_output_onnx_bytes(preds, input_shape=[1, 3, 1024, 1024])
        ),
        component_nms_iou=0.55,
        port_refiner=spy,  # type: ignore[arg-type]
    )
    out = det.detect(_make_normalized_image(rgb))
    assert len(out) == 1
    assert spy.seen_counts == [1]


def test_text_nms_suppresses_duplicate_text_boxes_only() -> None:
    """S1b: same-class text NMS removes duplicate overlapping text boxes while preserving
    separate nearby labels, components, junctions, crossovers, and unsupported symbols."""
    rgb = np.full((1024, 1024, 3), 255, dtype=np.uint8)
    txt_id = float(REGISTRY[ComponentType.TEXT].class_id)
    r_id = float(REGISTRY[ComponentType.RESISTOR].class_id)
    junc_id = float(REGISTRY[ComponentType.JUNCTION].class_id)
    unsup_id = float(REGISTRY[ComponentType.UNSUPPORTED_SYMBOL].class_id)

    preds = np.array(
        [
            # Duplicate text boxes (IoU ~0.92) -> lower-confidence duplicate dropped.
            [100.0, 100.0, 160.0, 130.0, 0.94, txt_id, *([0.0] * 12)],
            [101.0, 101.0, 159.0, 129.0, 0.61, txt_id, *([0.0] * 12)],
            # Distinct nearby text box (IoU = 0.0) -> must survive.
            [100.0, 136.0, 150.0, 162.0, 0.88, txt_id, *([0.0] * 12)],
            # Overlapping component / junction / unsupported_symbol -> never suppressed by text NMS.
            [100.0, 100.0, 160.0, 130.0, 0.50, r_id, *([0.0] * 12)],
            [100.0, 100.0, 160.0, 130.0, 0.45, junc_id, *([0.0] * 12)],
            [100.0, 100.0, 160.0, 130.0, 0.40, unsup_id, *([0.0] * 12)],
        ],
        dtype=np.float32,
    )[None, ...]
    model_bytes = _build_constant_output_onnx_bytes(preds, input_shape=[1, 3, 1024, 1024])

    det_off = YoloPoseDetector(session=_make_ort_session(model_bytes), text_nms_iou=None)
    assert len(det_off.detect(_make_normalized_image(rgb))) == 6

    det_on = YoloPoseDetector(session=_make_ort_session(model_bytes), text_nms_iou=0.50)
    kept = det_on.detect(_make_normalized_image(rgb))
    assert len(kept) == 5
    kept_pairs = [(d.type, round(d.confidence, 2)) for d in kept]
    assert (ComponentType.TEXT, 0.94) in kept_pairs
    assert (ComponentType.TEXT, 0.61) not in kept_pairs
    assert (ComponentType.TEXT, 0.88) in kept_pairs
    assert (ComponentType.RESISTOR, 0.50) in kept_pairs
    assert (ComponentType.JUNCTION, 0.45) in kept_pairs
    assert (ComponentType.UNSUPPORTED_SYMBOL, 0.40) in kept_pairs

    with pytest.raises(ValueError, match="text_nms_iou"):
        YoloPoseDetector(session=_make_ort_session(model_bytes), text_nms_iou=1.5)
    with pytest.raises(ValueError, match="text_nms_iou"):
        YoloPoseDetector(session=_make_ort_session(model_bytes), text_nms_iou=-0.1)
