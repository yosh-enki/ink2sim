"""Tests for ONNX parity verification, U-Net++ tiled wire training, and ONNX export."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from training.datasets import HarmonizedSample, export_unet_wire_dataset

from ink2sim.ports.stages import NormalizedImage
from ink2sim.stages.wire.unet_wire_segmenter import UnetWireSegmenter


def _make_synthetic_circuit_pair(
    img_path: Path,
    mask_path: Path,
    *,
    width: int,
    height: int,
    seed: int,
) -> None:
    """Create a white-background RGB image with crisp dark lines and matching binary mask."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 245, dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)

    # Subtle background grid noise so hard-negative crops carry real variation.
    for y in range(24, height, 32):
        img[y, :, :] = (225, 232, 240)
    for x in range(24, width, 32):
        img[:, x, :] = (225, 232, 240)

    # Draw a few orthogonal wire strokes in both RGB and binary mask.
    margin_x = max(12, width // 8)
    margin_y = max(12, height // 8)
    y_top = int(rng.integers(margin_y, max(margin_y + 1, height // 2)))
    y_bot = int(rng.integers(max(y_top + 10, height // 2), max(y_top + 11, height - margin_y)))
    x_left = int(rng.integers(margin_x, max(margin_x + 1, width // 2)))
    x_right = int(rng.integers(max(x_left + 10, width // 2), max(x_left + 11, width - margin_x)))

    pts = [(x_left, y_top), (x_right, y_top), (x_right, y_bot), (x_left, y_bot)]
    for i in range(len(pts)):
        p1 = pts[i]
        p2 = pts[(i + 1) % len(pts)]
        cv2.line(img, p1, p2, (20, 20, 25), thickness=3)
        cv2.line(mask, p1, p2, 255, thickness=3)

    img_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="RGB").save(img_path)
    Image.fromarray(mask, mode="L").save(mask_path)


def test_assert_onnx_parity_passes_within_tol_and_fails_on_drift() -> None:
    from training.models.parity import ParityReport, assert_onnx_parity

    pt_ok = [np.zeros((2, 1, 8, 8), dtype=np.float32)]
    ort_ok = [np.full((2, 1, 8, 8), 1e-5, dtype=np.float32)]
    report = assert_onnx_parity(pt_ok, ort_ok, tolerance=1e-4, input_shape=(2, 3, 8, 8))
    assert isinstance(report, ParityReport)
    assert report.passed is True
    assert report.max_abs_diff == pytest.approx(1e-5, abs=1e-7)
    assert report.mean_abs_diff == pytest.approx(1e-5, abs=1e-7)
    assert report.tolerance == pytest.approx(1e-4)
    assert report.input_shape == (2, 3, 8, 8)
    assert report.output_shape == (2, 1, 8, 8)

    ort_drift = [np.full((2, 1, 8, 8), 5e-3, dtype=np.float32)]
    with pytest.raises(AssertionError, match="parity"):
        assert_onnx_parity(pt_ok, ort_drift, tolerance=1e-4)

    with pytest.raises(AssertionError, match="shape"):
        assert_onnx_parity(pt_ok, [np.zeros((2, 8, 8), dtype=np.float32)], tolerance=1e-4)

    with pytest.raises(AssertionError, match="finite"):
        nan_out = np.zeros((2, 1, 8, 8), dtype=np.float32)
        nan_out[0, 0, 0, 0] = np.nan
        assert_onnx_parity(pt_ok, [nan_out], tolerance=1e-4)


def test_parity_module_has_no_torch_import() -> None:
    import sys

    from training.models import parity

    assert parity.ParityReport is not None
    # Verify parity.py itself never declares a torch import.
    parity_src = Path(parity.__file__).read_text(encoding="utf-8")
    assert "import torch" not in parity_src
    assert "segmentation_models_pytorch" not in parity_src
    assert "parity" in sys.modules["training.models.parity"].__name__


def test_tiled_stroke_dataset_manifest_direct_small_padding_and_norm(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from training.models.unet_wire import IMAGENET_MEAN, IMAGENET_STD, TiledStrokeDataset

    # Build a small dataset with both >256 and <256 images via export_unet_wire_dataset.
    raw_dir = tmp_path / "raw"
    samples: list[HarmonizedSample] = []
    specs = [
        ("s_train_big", "train", "d1", 320, 300, 1),
        ("s_train_small", "train", "d1", 160, 140, 2),
        ("s_val_small", "val", "d2", 180, 150, 3),
    ]
    for sample_id, split, drafter_id, w, h, seed in specs:
        ip = raw_dir / f"{sample_id}.png"
        mp = raw_dir / f"{sample_id}_mask.png"
        _make_synthetic_circuit_pair(ip, mp, width=w, height=h, seed=seed)
        samples.append(
            HarmonizedSample(
                sample_id=sample_id,
                dataset_name="synthetic",
                split=split,  # type: ignore[arg-type]
                drafter_id=drafter_id,
                template_id=f"tpl_{seed}",
                image_path=ip,
                image_size=(w, h),
                detections=[],
                texts=[],
                wire_mask_path=mp,
            )
        )

    manifest_ds_dir = tmp_path / "ds_manifest"
    manifest_path = export_unet_wire_dataset(samples, manifest_ds_dir)
    assert manifest_path.is_file()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(payload["splits"]["train"]) == 2

    # 1) Manifest-backed loading
    ds_manifest = TiledStrokeDataset(
        manifest_ds_dir,
        split="train",
        tile_size=256,
        is_train=True,
        augment=False,
        seed=7,
    )
    assert len(ds_manifest) == 2
    img_t, mask_t = ds_manifest[1]  # 160x140 padded to 256x256
    assert tuple(img_t.shape) == (3, 256, 256)
    assert tuple(mask_t.shape) == (1, 256, 256)
    assert str(img_t.dtype) == "torch.float32"
    assert str(mask_t.dtype) == "torch.float32"
    assert set(np.unique(mask_t.numpy())).issubset({0.0, 1.0})

    # Verify exact ImageNet normalization matches UnetWireSegmenter constants and pixel values.
    from ink2sim.stages.wire.unet_wire_segmenter import (
        _IMAGENET_MEAN as SEG_MEAN,
    )
    from ink2sim.stages.wire.unet_wire_segmenter import (
        _IMAGENET_STD as SEG_STD,
    )

    assert np.array_equal(IMAGENET_MEAN, SEG_MEAN)
    assert np.array_equal(IMAGENET_STD, SEG_STD)
    rgb_245_expected = ((245.0 / 255.0) - IMAGENET_MEAN.reshape(3)) / IMAGENET_STD.reshape(3)
    sample_px = img_t[:, 0, 0].numpy()
    assert np.allclose(sample_px, rgb_245_expected, atol=1e-4)

    # 2) Direct directory discovery (without manifest.json)
    direct_dir = tmp_path / "ds_direct"
    _make_synthetic_circuit_pair(
        direct_dir / "images" / "train" / "a.png",
        direct_dir / "masks" / "train" / "a.png",
        width=180,
        height=140,
        seed=10,
    )
    ds_direct = TiledStrokeDataset(
        direct_dir,
        split="train",
        tile_size=256,
        is_train=False,
        augment=False,
    )
    assert len(ds_direct) == 1
    di, dm = ds_direct[0]
    assert tuple(di.shape) == (3, 256, 256)
    assert tuple(dm.shape) == (1, 256, 256)


def test_tiled_stroke_dataset_positive_hard_negative_ratio(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from training.models.unet_wire import TiledStrokeDataset

    # Large 768x768 image with a single small wire cluster in the top-left corner so
    # positive crops contain wire pixels and background crops do not.
    img = np.full((768, 768, 3), 245, dtype=np.uint8)
    mask = np.zeros((768, 768), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (80, 80), (15, 15, 15), thickness=4)
    cv2.rectangle(mask, (20, 20), (80, 80), 255, thickness=4)
    # Add grid lines in the empty area so hard negatives have texture.
    for p in range(300, 768, 24):
        img[p, :, :] = (210, 220, 235)
        img[:, p, :] = (210, 220, 235)

    ip = tmp_path / "images" / "train" / "sparse.png"
    mp = tmp_path / "masks" / "train" / "sparse.png"
    ip.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="RGB").save(ip)
    Image.fromarray(mask, mode="L").save(mp)

    ds = TiledStrokeDataset(
        tmp_path,
        split="train",
        tile_size=256,
        is_train=True,
        augment=False,
        positive_prob=0.7,
        seed=123,
    )
    n_draws = 100
    pos_count = sum(1 for _ in range(n_draws) if float(ds[0][1].sum().item()) > 0.0)
    # Expect ~70% positive / ~30% negative within wide binomial margin.
    assert 50 <= pos_count <= 90


def test_unet_wire_module_false_weights_disables_pretrained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    smp = pytest.importorskip("segmentation_models_pytorch")
    timm = pytest.importorskip("timm")
    from training.models.unet_wire import UnetWireModule

    captured_smp_weights: list[object] = []
    orig_unet_pp = smp.UnetPlusPlus

    def spy_unet_pp(*args: object, **kwargs: object) -> object:
        captured_smp_weights.append(kwargs.get("encoder_weights"))
        return orig_unet_pp(*args, **kwargs)

    captured_timm_pretrained: list[object] = []
    orig_create_model = timm.create_model

    def spy_create_model(*args: object, **kwargs: object) -> object:
        if "pretrained" in kwargs:
            captured_timm_pretrained.append(kwargs["pretrained"])
        return orig_create_model(*args, **kwargs)

    monkeypatch.setattr(smp, "UnetPlusPlus", spy_unet_pp)
    monkeypatch.setattr(timm, "create_model", spy_create_model)

    _ = UnetWireModule(encoder_name="mobilenet_v3_large", encoder_weights=False)  # type: ignore[arg-type]
    _ = UnetWireModule(encoder_name="mobilenet_v3_large", encoder_weights=None)
    assert captured_smp_weights == [None, None]
    assert captured_timm_pretrained == [False, False]

    # Also verify non-timm encoder normalizes False -> None and "imagenet" stays enabled (mocked).
    def capture_only(*args: object, **kwargs: object) -> None:
        captured_smp_weights.append(kwargs.get("encoder_weights"))

    monkeypatch.setattr(smp, "UnetPlusPlus", capture_only)
    _ = UnetWireModule(encoder_name="resnet34", encoder_weights=False)  # type: ignore[arg-type]
    _ = UnetWireModule(encoder_name="mobilenet_v3_large", encoder_weights="imagenet")
    assert captured_smp_weights == [None, None, None, True]


def test_val_crop_targets_off_center_wire_and_empty_union_iou_is_zero(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader, TensorDataset
    from training.models.unet_wire import TiledStrokeDataset, _evaluate_val_iou

    # Large 768x768 image with wire strictly in the top-left corner; center crop [256:512] is empty.
    img = np.full((768, 768, 3), 245, dtype=np.uint8)
    mask = np.zeros((768, 768), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (80, 80), (15, 15, 15), thickness=4)
    cv2.rectangle(mask, (20, 20), (80, 80), 255, thickness=4)

    ip = tmp_path / "images" / "val" / "off_center.png"
    mp = tmp_path / "masks" / "val" / "off_center.png"
    ip.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="RGB").save(ip)
    Image.fromarray(mask, mode="L").save(mp)

    ds_val = TiledStrokeDataset(
        tmp_path,
        split="val",
        tile_size=256,
        is_train=False,
        augment=False,
    )
    _, val_mask = ds_val[0]
    assert float(val_mask.sum().item()) > 0.0

    # Two equal disconnected wire clusters in opposite corners: positive-pixel nearest-to-mean
    # must still yield a crop containing wire pixels (unlike raw midpoint).
    mask_two = np.zeros((768, 768), dtype=np.uint8)
    cv2.rectangle(mask_two, (10, 10), (30, 30), 255, thickness=-1)
    cv2.rectangle(mask_two, (730, 730), (750, 750), 255, thickness=-1)
    Image.fromarray(mask_two, mode="L").save(mp)
    _, val_mask_two = ds_val[0]
    assert float(val_mask_two.sum().item()) > 0.0

    # Empty predictions against empty masks must return 0.0 (not 1.0).
    class _AlwaysZeroLogits(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((x.shape[0], 1, x.shape[2], x.shape[3]), -10.0, device=x.device)

    empty_loader = DataLoader(
        TensorDataset(torch.zeros((2, 3, 16, 16)), torch.zeros((2, 1, 16, 16))),
        batch_size=2,
    )
    assert _evaluate_val_iou(_AlwaysZeroLogits(), empty_loader, torch.device("cpu")) == 0.0


def test_unet_wire_smoke_train_export_parity_and_runtime_load(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from training.models.unet_wire import (
        UnetTrainConfig,
        export_unet_onnx,
        resolve_smp_encoder_name,
        train_unet_wire,
    )

    assert resolve_smp_encoder_name("mobilenet_v3_large") == "tu-mobilenetv3_large_100"
    assert resolve_smp_encoder_name("resnet34") == "resnet34"

    data_dir = tmp_path / "wire_data"
    specs = [
        ("train_0", "train", "d0", 300, 280, 11),
        ("train_1", "train", "d0", 260, 260, 12),
        ("val_0", "val", "d1", 290, 270, 13),
        ("val_1", "val", "d1", 200, 180, 14),
    ]
    raw_dir = tmp_path / "raw_src"
    samples: list[HarmonizedSample] = []
    for sample_id, split, drafter_id, w, h, seed in specs:
        ip = raw_dir / f"{sample_id}.png"
        mp = raw_dir / f"{sample_id}_mask.png"
        _make_synthetic_circuit_pair(ip, mp, width=w, height=h, seed=seed)
        samples.append(
            HarmonizedSample(
                sample_id=sample_id,
                dataset_name="synthetic",
                split=split,  # type: ignore[arg-type]
                drafter_id=drafter_id,
                template_id=f"t_{seed}",
                image_path=ip,
                image_size=(w, h),
                detections=[],
                texts=[],
                wire_mask_path=mp,
            )
        )
    export_unet_wire_dataset(samples, data_dir)

    out_dir = tmp_path / "run_out"
    cfg = UnetTrainConfig(
        data_dir=data_dir,
        out_dir=out_dir,
        encoder_name="mobilenet_v3_large",
        encoder_weights=None,
        tile_size=256,
        epochs=1,
        batch_size=2,
        lr=1e-3,
        seed=42,
        device="cpu",
        smoke=True,
    )
    ckpt_path = train_unet_wire(cfg)
    assert ckpt_path.is_file()
    assert ckpt_path.suffix == ".pt"

    onnx_path = out_dir / "unet_wire.onnx"
    report = export_unet_onnx(
        ckpt_path,
        onnx_path,
        encoder_name="mobilenet_v3_large",
        tile_size=256,
        tolerance=1e-4,
    )
    assert report.passed is True
    assert report.max_abs_diff <= 1e-4
    assert report.input_shape == (2, 3, 256, 256)
    assert report.output_shape == (2, 1, 256, 256)
    assert onnx_path.is_file()
    assert not Path(f"{onnx_path}.data").exists()

    # Load exported ONNX directly into the production runtime adapter (non-multiple-of-256).
    segmenter = UnetWireSegmenter(model_path=onnx_path, device="cpu", tile_size=256)
    test_img = np.full((313, 417, 3), 245, dtype=np.uint8)
    cv2.line(test_img, (40, 60), (380, 60), (20, 20, 20), thickness=3)
    test_gray = cv2.cvtColor(test_img, cv2.COLOR_RGB2GRAY)
    res = segmenter.extract_wires(
        NormalizedImage(
            rgb_u8=test_img,
            gray_u8=test_gray,
            original_size=(417, 313),
            scale_factor=1.0,
            exif_applied=False,
        )
    )
    assert res.binary_mask.shape == (313, 417)
    assert res.binary_mask.dtype == np.bool_
    assert res.skeleton.shape == (313, 417)
    assert res.skeleton.dtype == np.bool_
    assert "unet_prob" in res.xray_steps
