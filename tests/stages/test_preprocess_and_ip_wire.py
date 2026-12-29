"""Tests for Stage 1 ImageNormalizer and Stage 3 ClassicalIpWireExtractor."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ink2sim.ports.stages import PreprocessorPort, WireSegmenterPort
from ink2sim.stages.preprocess.normalizer import ImageNormalizer
from ink2sim.stages.wire.ip_wire_extractor import ClassicalIpWireExtractor


def test_normalizer_handles_exif_rotation_rgba_and_grayscale():
    # Create 400x200 image with EXIF orientation=6
    # (90° CW -> becomes 200x400 portrait -> long_side=1024 -> 512x1024)
    img = Image.new("RGB", (400, 200), color=(255, 255, 255))
    exif = img.getexif()
    exif[274] = 6
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)

    norm = ImageNormalizer(long_side=1024).normalize(buf.getvalue())
    assert norm.rgb_u8.shape == (1024, 512, 3)
    assert norm.gray_u8.shape == (1024, 512)
    assert norm.exif_applied is True

    rgba_arr = np.full((300, 600, 4), 255, dtype=np.uint8)
    norm_rgba = ImageNormalizer(long_side=1024).normalize(rgba_arr)
    assert norm_rgba.rgb_u8.shape == (512, 1024, 3)

    gray_arr = np.full((300, 600), 255, dtype=np.uint8)
    norm_gray = ImageNormalizer(long_side=1024).normalize(gray_arr)
    assert norm_gray.rgb_u8.shape == (512, 1024, 3)


def test_ip_wire_extractor_recovers_dark_wires_under_illumination_gradient():
    h, w = 512, 512
    # Create uneven shadow gradient 140..250 with a 4px dark rectangular wire loop
    x = np.linspace(140, 250, w, dtype=np.uint8)
    canvas = np.tile(x, (h, 1))
    canvas[100:104, 100:400] = 25
    canvas[400:404, 100:400] = 25
    canvas[100:404, 100:104] = 25
    canvas[100:404, 396:400] = 25
    norm = ImageNormalizer(long_side=512).normalize(canvas)

    res = ClassicalIpWireExtractor().extract(norm)
    assert res.binary_mask.shape == (512, 512)
    assert res.skeleton.shape == (512, 512)
    # Wire pixels recovered; bright/shadow background suppressed
    assert res.binary_mask[102, 250]
    assert not res.binary_mask[250, 250]
    assert {"denoised", "clahe", "thresholded", "morphed", "skeleton"} <= set(res.xray_steps.keys())


def test_protocol_conformance():
    normalizer = ImageNormalizer()
    extractor = ClassicalIpWireExtractor()
    assert isinstance(normalizer, PreprocessorPort)
    assert isinstance(extractor, WireSegmenterPort)

    canvas = np.full((128, 128), 255, dtype=np.uint8)
    canvas[60:64, 20:108] = 10
    norm = normalizer.normalize(canvas)
    via_port = extractor.extract_wires(norm)
    via_alias = extractor.extract(norm)
    assert np.array_equal(via_port.binary_mask, via_alias.binary_mask)
    assert np.array_equal(via_port.skeleton, via_alias.skeleton)


def test_normalizer_exif_orientation_8_and_scale_factor():
    # Raw 400x200 image with black square near top-left; orientation=8 rotates 90° CCW
    # so the marker moves to bottom-left in the upright 200x400 image.
    img = Image.new("RGB", (400, 200), color=(255, 255, 255))
    arr = np.array(img)
    arr[0:40, 0:40] = (0, 0, 0)
    img = Image.fromarray(arr)
    exif = img.getexif()
    exif[274] = 8
    buf = io.BytesIO()
    img.save(buf, format="PNG", exif=exif)

    norm = ImageNormalizer(long_side=1024).normalize(buf.getvalue())
    assert norm.exif_applied is True
    assert norm.original_size == (200, 400)
    assert norm.scale_factor == pytest.approx(1024 / 400)
    assert norm.rgb_u8.shape == (1024, 512, 3)
    assert norm.gray_u8.shape == (1024, 512)
    assert norm.rgb_u8.dtype == np.uint8 and norm.rgb_u8.flags.c_contiguous
    assert norm.gray_u8.dtype == np.uint8 and norm.gray_u8.flags.c_contiguous
    # Marker should now be at bottom-left, not top-left.
    assert norm.gray_u8[-20, 20] < 30
    assert norm.gray_u8[20, 20] > 240

    # Orientation=1 must report exif_applied=False.
    exif[274] = 1
    buf_no_rot = io.BytesIO()
    img.save(buf_no_rot, format="PNG", exif=exif)
    norm_no_rot = ImageNormalizer(long_side=400).normalize(buf_no_rot.getvalue())
    assert norm_no_rot.exif_applied is False
    assert norm_no_rot.original_size == (400, 200)
    assert norm_no_rot.scale_factor == pytest.approx(1.0)


def test_normalizer_rgba_transparent_composited_to_white():
    rgba_u8 = np.zeros((100, 200, 4), dtype=np.uint8)  # RGB=0, A=0 (transparent black)
    rgba_u8[40:60, 80:120] = (0, 0, 0, 255)  # opaque black
    rgba_u8[10:20, 10:20] = (0, 0, 0, 128)  # semi-transparent black

    norm_u8 = ImageNormalizer(long_side=200).normalize(rgba_u8)
    assert tuple(norm_u8.rgb_u8[0, 0]) == (255, 255, 255)
    assert tuple(norm_u8.rgb_u8[50, 100]) == (0, 0, 0)
    assert 125 <= int(norm_u8.gray_u8[15, 15]) <= 130

    # Float [0, 1] RGBA behaves identically.
    rgba_f = rgba_u8.astype(np.float32) / 255.0
    norm_f = ImageNormalizer(long_side=200).normalize(rgba_f)
    assert tuple(norm_f.rgb_u8[0, 0]) == (255, 255, 255)
    assert tuple(norm_f.rgb_u8[50, 100]) == (0, 0, 0)

    # Encoded RGBA PNG bytes also composite onto white.
    buf = io.BytesIO()
    Image.fromarray(rgba_u8, mode="RGBA").save(buf, format="PNG")
    norm_png = ImageNormalizer(long_side=200).normalize(buf.getvalue())
    assert tuple(norm_png.rgb_u8[0, 0]) == (255, 255, 255)
    assert tuple(norm_png.rgb_u8[50, 100]) == (0, 0, 0)

    # Palette ("P") PNG with transparency key composites transparent index to white.
    pal_img = Image.new("P", (100, 100), color=0)
    pal_img.putpalette([0, 0, 0, 255, 0, 0] + [255] * (254 * 3))
    pal_img.info["transparency"] = 0
    for y in range(40, 60):
        for x in range(40, 60):
            pal_img.putpixel((x, y), 1)
    pal_buf = io.BytesIO()
    pal_img.save(pal_buf, format="PNG")
    norm_pal = ImageNormalizer(long_side=100).normalize(pal_buf.getvalue())
    assert tuple(norm_pal.rgb_u8[0, 0]) == (255, 255, 255)
    assert tuple(norm_pal.rgb_u8[50, 50]) == (255, 0, 0)


def test_normalizer_path_downscale_and_cmyk(tmp_path: Path):
    large = Image.new("CMYK", (1600, 800), color=(0, 0, 0, 0))
    path = tmp_path / "sheet.tiff"
    large.save(path, format="TIFF")

    norm = ImageNormalizer(long_side=512).normalize(path)
    assert norm.original_size == (1600, 800)
    assert norm.scale_factor == pytest.approx(512 / 1600)
    assert norm.rgb_u8.shape == (256, 512, 3)
    assert norm.gray_u8.shape == (256, 512)
    assert norm.exif_applied is False


def test_normalizer_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="long_side"):
        ImageNormalizer(long_side=0)
    with pytest.raises(ValueError, match="long_side"):
        ImageNormalizer(long_side=-10)
    with pytest.raises(ValueError, match="long_side"):
        ImageNormalizer(long_side=True)  # type: ignore[arg-type]

    norm = ImageNormalizer(long_side=64)
    with pytest.raises(ValueError, match="empty"):
        norm.normalize(b"")
    with pytest.raises(ValueError, match="decode"):
        norm.normalize(b"not-an-image")
    with pytest.raises(ValueError, match="empty"):
        norm.normalize(np.empty((0, 0), dtype=np.uint8))
    with pytest.raises(ValueError, match="shape"):
        norm.normalize(np.zeros((16,), dtype=np.uint8))
    with pytest.raises(ValueError, match="shape"):
        norm.normalize(np.zeros((16, 16, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="shape"):
        norm.normalize(np.zeros((16, 16, 5), dtype=np.uint8))
    with pytest.raises(ValueError, match="shape"):
        norm.normalize(np.zeros((1, 16, 16, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="dtype"):
        norm.normalize(np.zeros((16, 16), dtype=np.int32))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        norm.normalize(np.full((16, 16), 2.0, dtype=np.float32))
    nan_img = np.zeros((16, 16), dtype=np.float32)
    nan_img[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        norm.normalize(nan_img)


def test_ip_wire_extractor_removes_speckles_bridges_gap_and_returns_valid_dtypes():
    canvas = np.full((256, 256), 245, dtype=np.uint8)
    # Horizontal wire with a 1px break at x=128 (closed by morph_kernel=3).
    canvas[120:124, 40:128] = 20
    canvas[120:124, 129:220] = 20
    # Tiny 2x2 dust speckles (area 4 < default min_component_area 16).
    canvas[40:42, 40:42] = 20
    canvas[200:202, 180:182] = 20

    norm = ImageNormalizer(long_side=256).normalize(canvas)
    res = ClassicalIpWireExtractor(block_size=31, c_offset=11, morph_kernel=3).extract_wires(norm)

    assert res.binary_mask.dtype == bool
    assert res.skeleton.dtype == bool
    assert res.binary_mask[122, 128]  # 1px gap bridged
    assert res.binary_mask[122, 80]
    assert not res.binary_mask[40, 40]  # speckle filtered
    assert not res.binary_mask[200, 180]  # speckle filtered
    assert res.skeleton.any()
    assert not np.any(res.skeleton & ~res.binary_mask)

    for key in ("denoised", "clahe", "thresholded", "morphed", "skeleton"):
        step = res.xray_steps[key]
        assert step.dtype == np.uint8
        assert step.shape == (256, 256)
        assert step.flags.c_contiguous


def test_ip_wire_extractor_validates_parameters():
    with pytest.raises(ValueError, match="block_size"):
        ClassicalIpWireExtractor(block_size=2)
    with pytest.raises(ValueError, match="block_size"):
        ClassicalIpWireExtractor(block_size=30)
    with pytest.raises(ValueError, match="block_size"):
        ClassicalIpWireExtractor(block_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="morph_kernel"):
        ClassicalIpWireExtractor(morph_kernel=0)
    with pytest.raises(ValueError, match="morph_kernel"):
        ClassicalIpWireExtractor(morph_kernel=4)
    with pytest.raises(ValueError, match="min_component_area"):
        ClassicalIpWireExtractor(min_component_area=-1)
    with pytest.raises(ValueError, match="nlm_h"):
        ClassicalIpWireExtractor(nlm_h=-0.5)
    with pytest.raises(ValueError, match="clahe_clip_limit"):
        ClassicalIpWireExtractor(clahe_clip_limit=0.0)
    with pytest.raises(ValueError, match="clahe_tile_grid_size"):
        ClassicalIpWireExtractor(clahe_tile_grid_size=(0, 8))
