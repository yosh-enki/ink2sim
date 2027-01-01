"""Tests for UnetWireSegmenter (4-origin tiled 256x256 ONNX wire extractor)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from ink2sim.ports.stages import NormalizedImage, WireMaskResult, WireSegmenterPort
from ink2sim.stages.wire import UnetWireSegmenter, compute_four_origin_tile_coords

TILE_SIZE = 256
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _build_dark_pixel_onnx_bytes(tile_size: int = TILE_SIZE) -> bytes:
    """Create a tiny valid opset-17 ONNX model mapping ImageNet RGB -> dark-stroke logits."""
    input_info = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, ["batch", 3, tile_size, tile_size]
    )
    output_info = helper.make_tensor_value_info(
        "logits", TensorProto.FLOAT, ["batch", 1, tile_size, tile_size]
    )
    neg_scale = helper.make_tensor("neg_scale", TensorProto.FLOAT, [], [-6.0])
    reduce_mean = helper.make_node(
        "ReduceMean", inputs=["input"], outputs=["channel_mean"], axes=[1], keepdims=1
    )
    mul = helper.make_node("Mul", inputs=["channel_mean", "neg_scale"], outputs=["logits"])
    graph = helper.make_graph(
        [reduce_mean, mul],
        "dark_pixel_wire_logits",
        [input_info],
        [output_info],
        initializer=[neg_scale],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _make_ort_session(tile_size: int = TILE_SIZE) -> ort.InferenceSession:
    return ort.InferenceSession(
        _build_dark_pixel_onnx_bytes(tile_size),
        providers=["CPUExecutionProvider"],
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


class _DummyInputMeta:
    def __init__(self, name: str = "input") -> None:
        self.name = name


class _SeamBiasedSession:
    """Fake session producing smooth probabilities plus a deliberate tile-border offset."""

    def __init__(self, *, border_bias: float = 0.0, providers: list[str] | None = None) -> None:
        self.border_bias = border_bias
        self._providers = providers if providers is not None else ["CPUExecutionProvider"]
        self.call_batches: list[np.ndarray] = []

    def get_inputs(self) -> list[_DummyInputMeta]:
        return [_DummyInputMeta("input")]

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def run(self, output_names: Any, feed_dict: dict[str, np.ndarray]) -> list[np.ndarray]:
        batch = feed_dict["input"]
        self.call_batches.append(batch.copy())
        # Recover red channel in [0, 1] and add a deterministic bias on tile borders.
        prob = np.clip(batch[:, 0:1, :, :] * IMAGENET_STD[0, 0, 0] + IMAGENET_MEAN[0, 0, 0], 0, 1)
        if self.border_bias != 0.0:
            prob = prob.copy()
            prob[:, :, :4, :] = np.clip(prob[:, :, :4, :] + self.border_bias, 0.0, 1.0)
            prob[:, :, -4:, :] = np.clip(prob[:, :, -4:, :] + self.border_bias, 0.0, 1.0)
            prob[:, :, :, :4] = np.clip(prob[:, :, :, :4] + self.border_bias, 0.0, 1.0)
            prob[:, :, :, -4:] = np.clip(prob[:, :, :, -4:] + self.border_bias, 0.0, 1.0)
        return [prob.astype(np.float32)]


def test_unet_wire_segmenter_recovers_lines_on_non_multiple_256_image() -> None:
    h, w = 613, 1024
    rgb = np.full((h, w, 3), 245, dtype=np.uint8)
    # Bright background notebook grid that must remain suppressed.
    rgb[::32, :, :] = 205
    rgb[:, ::32, :] = 205

    # Ground-truth dark horizontal/vertical wire cross spanning tile boundaries.
    gt_wire = np.zeros((h, w), dtype=bool)
    gt_wire[254:259, 60:960] = True
    gt_wire[50:560, 510:515] = True
    rgb[gt_wire] = (15, 15, 15)

    segmenter = UnetWireSegmenter(session=_make_ort_session(), batch_size=4)
    assert isinstance(segmenter, WireSegmenterPort)
    assert segmenter.active_providers == ["CPUExecutionProvider"]

    result = segmenter.extract_wires(_make_normalized_image(rgb))
    assert isinstance(result, WireMaskResult)
    assert result.binary_mask.shape == (h, w)
    assert result.binary_mask.dtype == bool
    assert result.skeleton.shape == (h, w)
    assert result.skeleton.dtype == bool

    intersection = np.logical_and(result.binary_mask, gt_wire).sum()
    union = np.logical_or(result.binary_mask, gt_wire).sum()
    iou = float(intersection) / float(union)
    assert iou >= 0.90

    assert {"unet_prob", "unet_binary", "unet_skeleton"} <= set(result.xray_steps.keys())
    for key in ("unet_prob", "unet_binary", "unet_skeleton"):
        assert result.xray_steps[key].shape == (h, w)
        assert result.xray_steps[key].dtype == np.uint8
    assert int(result.xray_steps["unet_prob"][256, 512]) > 220
    assert int(result.xray_steps["unet_prob"][10, 10]) < 35
    assert np.array_equal(result.xray_steps["unet_binary"] > 0, result.binary_mask)
    assert np.array_equal(result.xray_steps["unet_skeleton"] > 0, result.skeleton)


def test_unet_wire_segmenter_handles_small_image_below_tile_size() -> None:
    h, w = 140, 180
    rgb = np.full((h, w, 3), 240, dtype=np.uint8)
    rgb[68:73, 20:160] = (12, 12, 12)
    rgb[20:120, 88:93] = (12, 12, 12)

    segmenter = UnetWireSegmenter(session=_make_ort_session(), tile_size=256)
    result = segmenter.extract_wires(_make_normalized_image(rgb))

    assert result.binary_mask.shape == (h, w)
    assert result.binary_mask.dtype == bool
    assert result.skeleton.shape == (h, w)
    assert result.skeleton.dtype == bool
    assert result.binary_mask[70, 90]
    assert not result.binary_mask[10, 10]
    assert result.skeleton.any()


def test_four_origin_tiling_blends_overlapping_predictions_without_seams() -> None:
    h, w = 300, 400
    coords = compute_four_origin_tile_coords(h, w, tile_size=256)
    assert len(coords) == len(set(coords))
    assert (0, 0) in coords
    assert (0, w - 256) in coords
    assert (h - 256, 0) in coords
    assert (h - 256, w - 256) in coords

    counts = np.zeros((h, w), dtype=np.int32)
    for y0, x0 in coords:
        counts[y0 : y0 + 256, x0 : x0 + 256] += 1
    assert counts.min() >= 1
    # Interior region shared by all 4 origins must be covered >= 4 times.
    assert counts[44:256, 144:256].min() >= 4

    # Smooth spatial ramp passed through a session returning [0, 1] probabilities.
    yy, xx = np.meshgrid(
        np.linspace(60, 200, h, dtype=np.float32),
        np.linspace(60, 200, w, dtype=np.float32),
        indexing="ij",
    )
    ramp = np.rint((yy + xx) * 0.5).astype(np.uint8)
    rgb = np.stack([ramp, ramp, ramp], axis=-1)

    session = _SeamBiasedSession(border_bias=0.0)
    segmenter = UnetWireSegmenter(session=session, output_is_logits=False, threshold=0.5)
    result = segmenter.extract_wires(_make_normalized_image(rgb))
    prob = result.xray_steps["unet_prob"].astype(np.float32) / 255.0
    assert float(np.abs(prob[:, 255] - prob[:, 256]).max()) < 0.02
    assert float(np.abs(prob[255, :] - prob[256, :]).max()) < 0.02

    # Exact multiple of tile_size (512x512, 1024x1024) must include half-tile shifted grid.
    coords_512 = compute_four_origin_tile_coords(512, 512, tile_size=256)
    assert (128, 128) in coords_512
    assert (0, 128) in coords_512
    assert (128, 0) in coords_512
    counts_512 = np.zeros((512, 512), dtype=np.int32)
    for y0, x0 in coords_512:
        counts_512[y0 : y0 + 256, x0 : x0 + 256] += 1
    assert counts_512[255:257, 255:257].min() >= 4

    coords_1024 = compute_four_origin_tile_coords(1024, 1024, tile_size=256)
    for boundary in (256, 512, 768):
        assert (boundary - 128, boundary - 128) in coords_1024

    # With a deliberate +0.20 tile-border artifact on 512x512, blending attenuates seam jumps.
    flat = np.full((512, 512, 3), 128, dtype=np.uint8)
    biased_session = _SeamBiasedSession(border_bias=0.20)
    biased_seg = UnetWireSegmenter(session=biased_session, output_is_logits=False)
    biased_res = biased_seg.extract_wires(_make_normalized_image(flat))
    biased_prob = biased_res.xray_steps["unet_prob"].astype(np.float32) / 255.0
    assert float(np.abs(biased_prob[:, 255] - biased_prob[:, 256]).max()) < 0.08
    assert float(np.abs(biased_prob[255, :] - biased_prob[256, :]).max()) < 0.08


def test_unet_wire_segmenter_loads_from_model_path_and_filters_speckles(tmp_path: Path) -> None:
    model_path = tmp_path / "wire.onnx"
    model_path.write_bytes(_build_dark_pixel_onnx_bytes())

    rgb = np.full((256, 256, 3), 250, dtype=np.uint8)
    rgb[100:103, 100:103] = (0, 0, 0)  # 9 px dust speckle < min_component_area=16
    rgb[150:154, 40:210] = (0, 0, 0)  # real wire stroke

    segmenter = UnetWireSegmenter(model_path=model_path, device="cpu", min_component_area=16)
    assert "CPUExecutionProvider" in segmenter.active_providers

    result = segmenter.extract_wires(_make_normalized_image(rgb))
    assert not result.binary_mask[101, 101]
    assert result.binary_mask[152, 120]


def test_unet_wire_segmenter_validates_inputs() -> None:
    with pytest.raises(ValueError, match="model_path or session"):
        UnetWireSegmenter()
    with pytest.raises(ValueError, match="height"):
        compute_four_origin_tile_coords(0, 256, tile_size=256)
    with pytest.raises(ValueError, match="tile_size"):
        UnetWireSegmenter(session=_SeamBiasedSession(), tile_size=0)
    with pytest.raises(ValueError, match="threshold"):
        UnetWireSegmenter(session=_SeamBiasedSession(), threshold=1.5)
    with pytest.raises(ValueError, match="batch_size"):
        UnetWireSegmenter(session=_SeamBiasedSession(), batch_size=0)
    with pytest.raises(ValueError, match="min_component_area"):
        UnetWireSegmenter(session=_SeamBiasedSession(), min_component_area=-1)

    seg = UnetWireSegmenter(session=_SeamBiasedSession())
    bad_img = NormalizedImage(
        rgb_u8=np.zeros((10, 10), dtype=np.uint8),
        gray_u8=np.zeros((10, 10), dtype=np.uint8),
        original_size=(10, 10),
        scale_factor=1.0,
        exif_applied=False,
    )
    with pytest.raises(ValueError, match="rgb_u8"):
        seg.extract_wires(bad_img)


def test_hysteresis_thresholding_reconnects_faint_wire_gap_without_keeping_isolated_noise() -> None:
    """S6: dual-threshold hysteresis recovers faint wire segments connected to strong wire
    seeds while rejecting isolated mid-probability background noise."""
    h, w = 128, 128
    prob = np.zeros((h, w), dtype=np.float32)
    # Strong wire on left and right (p=0.85), bridged by a faint pencil gap (p=0.28).
    prob[60:64, 10:50] = 0.85
    prob[60:64, 50:78] = 0.28
    prob[60:64, 78:118] = 0.85
    # Isolated grid/shadow speckle (p=0.35, large enough to survive min_component_area) -> reject!
    prob[10:20, 10:20] = 0.35

    class _FixedProbSession:
        def get_inputs(self) -> list[_DummyInputMeta]:
            return [_DummyInputMeta("input")]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def run(self, output_names: Any, feed_dict: dict[str, np.ndarray]) -> list[np.ndarray]:
            n = feed_dict["input"].shape[0]
            tile = np.zeros((n, 1, 256, 256), dtype=np.float32)
            tile[:, 0, :h, :w] = prob
            return [tile]

    rgb = np.full((h, w, 3), 240, dtype=np.uint8)
    img = _make_normalized_image(rgb)

    # Single threshold (0.50): misses the faint gap at x=64.
    single = UnetWireSegmenter(
        session=_FixedProbSession(),
        tile_size=256,
        threshold=0.50,
        low_threshold=None,
        output_is_logits=False,
    )
    res_single = single.extract_wires(img)
    assert not res_single.binary_mask[62, 64]
    assert not res_single.binary_mask[15, 15]

    # Hysteresis (high=0.55, low=0.20): bridges the faint gap while still rejecting isolated noise.
    hyst = UnetWireSegmenter(
        session=_FixedProbSession(),
        tile_size=256,
        threshold=0.55,
        low_threshold=0.20,
        output_is_logits=False,
    )
    res_hyst = hyst.extract_wires(img)
    assert res_hyst.binary_mask[62, 64]
    assert not res_hyst.binary_mask[15, 15]

    with pytest.raises(ValueError, match="low_threshold"):
        UnetWireSegmenter(
            session=_FixedProbSession(),
            threshold=0.50,
            low_threshold=0.60,
            output_is_logits=False,
        )
