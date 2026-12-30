"""Tests for Digitize-HCD Component Port Location Data + Synthetic CropPortHead converter."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from training.datasets.port_crops import (
    build_port_crops_dataset,
    resolve_digitize_port_root,
    strip_green_bbox_overlay,
)
from training.datasets.prepare_all import prepare_all
from training.datasets.synthetic_dataset import build_template_disjoint_synthetic


def _gaussian_hm_u8(size: int, peaks: list[tuple[float, float]], sigma: float = 5.0) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    hm = np.zeros((size, size), dtype=np.float32)
    for cx, cy in peaks:
        hm = np.maximum(hm, np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))))
    return np.clip(hm * 255.0, 0, 255).astype(np.uint8)


def _draw_crop_with_optional_green_box(with_green_box: bool = True) -> np.ndarray:
    img = np.full((320, 320, 3), 250, dtype=np.uint8)
    # Dark ink resistor-like leads and body
    cv2.line(img, (0, 160), (90, 160), (25, 25, 25), thickness=4)
    cv2.rectangle(img, (90, 130), (230, 190), (25, 25, 25), thickness=4)
    cv2.line(img, (230, 160), (320, 160), (25, 25, 25), thickness=4)
    if with_green_box:
        # Bright green bounding-box overlay matching Digitize-HCD Input Images.
        cv2.rectangle(img, (16, 16), (304, 304), (0, 235, 0), thickness=2)
    return img


def _build_digitize_port_fixture(root: Path) -> Path:
    port_root = root / "Digitize-HCD Dataset" / "Component Port Location Data"

    def _save_pair(
        class_name: str,
        stem: str,
        hm_specs: dict[str | None, list[tuple[float, float]]],
        *,
        with_green_box: bool = True,
    ) -> None:
        in_dir = port_root / class_name / "Input Images"
        in_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(_draw_crop_with_optional_green_box(with_green_box), mode="RGB").save(
            in_dir / f"{stem}.jpg"
        )
        for sub, peaks in hm_specs.items():
            out_dir = (
                port_root / class_name / "Output Heatmaps"
                if sub is None
                else port_root / class_name / "Output Heatmaps" / sub
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(_gaussian_hm_u8(320, peaks), mode="L").save(out_dir / f"{stem}.png")

    # Resistor: 1-heatmap 2-peak, plus an augmentation suffix sharing group ID.
    for i in range(4):
        _save_pair("Resistor", f"resistor_{i}", {None: [(300.0, 160.0), (20.0, 160.0)]})
    _save_pair("Resistor", "resistor_0_aug1", {None: [(20.0, 160.0), (300.0, 160.0)]})

    # Vertical Capacitor: 1-heatmap 2-peak (unordered input -> canonical top->bottom).
    for i in range(3):
        _save_pair("Capacitor", f"capacitor_{i}", {None: [(160.0, 296.0), (160.0, 24.0)]})

    # V-DC: polarized 2 subfolders Positive / Negative (Positive at bottom to verify no sorting!).
    for i in range(3):
        _save_pair(
            "V-DC",
            f"vdc_{i}",
            {"Positive": [(160.0, 295.0)], "Negative": [(160.0, 25.0)]},
        )

    # I-DC: polarized 2 subfolders Flowing from (tail) / Flowing to (head).
    for i in range(3):
        _save_pair(
            "I-DC",
            f"idc_{i}",
            {"Flowing from": [(160.0, 290.0)], "Flowing to": [(160.0, 30.0)]},
        )

    # I-AC: single combined heatmap (as in Digitize-HCD Fig. 9) -> MUST be refused/skipped.
    for i in range(2):
        _save_pair("I-AC", f"iac_{i}", {None: [(160.0, 30.0), (160.0, 290.0)]})

    # GND: 1-heatmap 1-peak.
    for i in range(3):
        _save_pair("GND", f"gnd_{i}", {None: [(160.0, 20.0)]})

    # Wire Overlap (CROSSOVER): 2 subfolders (Curved=vertical, Straight=horizontal) -> horiz first!
    for i in range(3):
        _save_pair(
            "Wire Overlap",
            f"wo_{i}",
            {
                "Curved Wire": [(160.0, 300.0), (160.0, 20.0)],
                "Straight Wire": [(300.0, 160.0), (20.0, 160.0)],
            },
        )

    # Unsupported active classes -> MUST be skipped cleanly.
    _save_pair(
        "MOSFET-N",
        "mos_0",
        {"Drain": [(160.0, 20.0)], "Gate": [(20.0, 160.0)], "Source": [(160.0, 300.0)]},
    )
    _save_pair("Diode", "diode_0", {"Anode": [(160.0, 20.0)], "Cathode": [(160.0, 300.0)]})

    return root


def test_strip_green_bbox_overlay_removes_green_box_and_preserves_ink_and_blue_pen() -> None:
    with_green = _draw_crop_with_optional_green_box(with_green_box=True)
    cleaned = strip_green_bbox_overlay(with_green)
    # Green rectangle pixel at (16, 100) should now match white paper background.
    assert int(cleaned[100, 16, 1]) - int(max(cleaned[100, 16, 0], cleaned[100, 16, 2])) < 15
    assert int(cleaned[100, 16, 0]) > 200
    # Dark ink wire crossing the green rectangle at (16, 160) remains dark (bridged by inpaint).
    assert int(cleaned[160, 16].mean()) < 140

    # Non-green image with dark ink + blue pen stroke must be untouched bit-for-bit.
    plain = _draw_crop_with_optional_green_box(with_green_box=False)
    cv2.line(plain, (40, 40), (280, 40), (35, 65, 210), thickness=3)
    unchanged = strip_green_bbox_overlay(plain)
    assert np.array_equal(unchanged, plain)


def test_digitize_port_crops_converter_enforces_polarity_canonical_order_and_group_splits(
    tmp_path: Path,
) -> None:
    raw_root = _build_digitize_port_fixture(tmp_path / "raw")
    resolved = resolve_digitize_port_root(raw_root)
    assert resolved == raw_root / "Digitize-HCD Dataset" / "Component Port Location Data"

    out_dir = tmp_path / "port_crops"
    manifest_path = build_port_crops_dataset(
        out_dir,
        digitize_port_dir=raw_root,
        strip_green_box=True,
        seed=42,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_recs = [rec for split_recs in payload["splits"].values() for rec in split_recs]

    assert payload["split_totals"]["train"] > 0
    assert payload["split_totals"]["val"] > 0
    assert payload["counts_by_source"] == {"digitize_hcd": len(all_recs)}

    # Unsupported classes and single-heatmap I-AC must be skipped explicitly.
    assert set(payload["stats"]["skipped_unsupported_classes"]) == {"Diode", "MOSFET-N"}
    assert payload["stats"]["skipped_unpolarized_polarized_class"] == {"I-AC": 2}
    assert "iac" not in payload["counts_by_class"]

    # Resistor: canonicalized left -> right regardless of peak extraction order.
    res_recs = [r for r in all_recs if r["component_type"] == "resistor"]
    assert len(res_recs) == 5
    for rec in res_recs:
        kpts = rec["keypoints"]
        assert kpts[0][2] == 2 and kpts[1][2] == 2 and kpts[2][2] == 0 and kpts[3][2] == 0
        assert kpts[0][0] < kpts[1][0]  # left before right
        assert abs(kpts[0][0] - 20.5) <= 2.0
        assert abs(kpts[1][0] - 300.5) <= 2.0

    # Augmentation group safety: resistor_0 and resistor_0_aug1 share group_id and split.
    r0_splits = {
        split
        for split, recs in payload["splits"].items()
        for r in recs
        if r.get("group_id") == "resistor:resistor_0"
    }
    assert len(r0_splits) == 1

    # Capacitor vertical: canonicalized top -> bottom.
    cap_rec = next(r for r in all_recs if r["component_type"] == "capacitor")
    assert cap_rec["keypoints"][0][1] < cap_rec["keypoints"][1][1]

    # V-DC: preserves strict [Positive, Negative] polarity even when Positive is below Negative.
    vdc_rec = next(r for r in all_recs if r["component_type"] == "vdc")
    assert vdc_rec["keypoints"][0][1] > 280.0  # Positive at y~295
    assert vdc_rec["keypoints"][1][1] < 40.0  # Negative at y~25

    # I-DC: preserves strict [Flowing from (tail), Flowing to (head)].
    idc_rec = next(r for r in all_recs if r["component_type"] == "idc")
    assert idc_rec["keypoints"][0][1] > 275.0  # tail at y~290
    assert idc_rec["keypoints"][1][1] < 45.0  # head at y~30

    # GND: 1 active slot + 3 masked slots.
    gnd_rec = next(r for r in all_recs if r["component_type"] == "gnd")
    assert [kp[2] for kp in gnd_rec["keypoints"]] == [2, 0, 0, 0]

    # Wire Overlap (CROSSOVER): 4 active slots ordered [horiz_l, horiz_r, vert_t, vert_b].
    xo_rec = next(r for r in all_recs if r["component_type"] == "crossover")
    kpts = xo_rec["keypoints"]
    assert [kp[2] for kp in kpts] == [2, 2, 2, 2]
    assert kpts[0][0] < 40.0 and kpts[1][0] > 280.0  # horizontal pair first
    assert kpts[2][1] < 40.0 and kpts[3][1] > 280.0  # vertical pair second

    # Green box must have been stripped from exported crop PNGs.
    with Image.open(out_dir / res_recs[0]["image"]) as saved:
        arr = np.asarray(saved.convert("RGB"), dtype=np.uint8)
    assert int(arr[100, 16, 1]) - int(max(arr[100, 16, 0], arr[100, 16, 2])) < 15

    # Per-class cap limits samples cleanly.
    capped_dir = tmp_path / "port_crops_capped"
    capped_manifest = build_port_crops_dataset(
        capped_dir,
        digitize_port_dir=raw_root,
        max_digitize_per_class=2,
        seed=42,
    )
    capped_payload = json.loads(capped_manifest.read_text(encoding="utf-8"))
    for cls_counts in capped_payload["counts_by_class"].values():
        assert sum(cls_counts.values()) <= 2


def test_port_crops_synthetic_mixing_preserves_splits_and_trains_with_augmentation(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    from training.models.port_heatmap import PortCropDataset, PortHeadTrainConfig, train_port_head

    syn_samples = build_template_disjoint_synthetic(
        tmp_path / "syn",
        n_train=6,
        n_val=2,
        n_test=2,
        seed=11,
        degraded_ratio=0.5,
    )
    raw_dhcd = _build_digitize_port_fixture(tmp_path / "dhcd")

    out_dir = tmp_path / "mixed_ports"
    manifest_path = build_port_crops_dataset(
        out_dir,
        digitize_port_dir=raw_dhcd,
        synthetic_samples=syn_samples,
        seed=42,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "digitize_hcd" in payload["counts_by_source"]
    assert "synthetic_degraded" in payload["counts_by_source"]
    # Synthetic train includes IAC crops with exact polarized keypoints!
    assert payload["counts_by_class"]["iac"]["train"] >= 1

    # Synthetic sample splits must never cross split boundaries.
    syn_split_by_id = {s.sample_id: s.split for s in syn_samples}
    for split, recs in payload["splits"].items():
        for rec in recs:
            if rec["source"] == "synthetic_degraded":
                assert syn_split_by_id[rec["sample_id"]] == split

    # PortCropDataset loads with augment=True and produces valid shapes/masks.
    ds_aug = PortCropDataset(out_dir, split="train", augment=True, seed=7)
    img_t, hm_t, mask_t = ds_aug[0]
    assert tuple(img_t.shape) == (3, 320, 320)
    assert tuple(hm_t.shape) == (4, 80, 80)
    assert tuple(mask_t.shape) == (4,)
    assert float(mask_t.sum().item()) >= 1.0

    # End-to-end 1-epoch smoke train with augment=True on CPU succeeds.
    ckpt = train_port_head(
        PortHeadTrainConfig(
            data_dir=out_dir,
            out_dir=tmp_path / "port_run",
            pretrained=False,
            epochs=1,
            batch_size=4,
            device="cpu",
            augment=True,
            smoke=False,
        )
    )
    assert ckpt.is_file()


def test_prepare_all_export_port_crops_and_cli_help(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "training.datasets.port_crops", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--digitize-port-dir" in proc.stdout
    assert "--max-digitize-per-class" in proc.stdout

    summary = prepare_all(
        tmp_path / "prep",
        synthetic_train=6,
        synthetic_val=2,
        synthetic_test=2,
        seed=42,
        export_port_crops=True,
    )
    assert "port_crops" in summary["exports"]
    assert Path(summary["exports"]["port_crops"]).is_file()


def test_tiled_stroke_dataset_applies_exif_transpose_for_rotated_pairs(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from training.datasets import HarmonizedSample, export_unet_wire_dataset
    from training.models.unet_wire import TiledStrokeDataset

    # Create EXIF-orientation=6 JPEG (stored 320x240, displayed 240x320) + matching 240x320 mask.
    raw = tmp_path / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    img_arr = np.full((240, 320, 3), 245, dtype=np.uint8)
    img_arr[100:105, 40:260] = (20, 20, 20)
    pil_img = Image.fromarray(img_arr, mode="RGB")
    exif = pil_img.getexif()
    exif[274] = 6  # 90 deg CW -> transposed shape (320, 240, 3) = (H=320, W=240)
    img_path = raw / "rot.jpg"
    pil_img.save(img_path, format="JPEG", exif=exif.tobytes())

    mask_arr = np.zeros((320, 240), dtype=np.uint8)
    mask_arr[40:260, 118:122] = 255
    mask_path = raw / "rot_mask.png"
    Image.fromarray(mask_arr, mode="L").save(mask_path)

    samples = [
        HarmonizedSample(
            sample_id="rot_1",
            dataset_name="synthetic",
            split="train",
            drafter_id="d1",
            template_id="t1",
            image_path=img_path,
            image_size=(240, 320),
            detections=[],
            texts=[],
            wire_mask_path=mask_path,
        )
    ]
    export_unet_wire_dataset(samples, tmp_path / "ds")
    ds = TiledStrokeDataset(tmp_path / "ds", split="train", tile_size=256, augment=False)
    img_t, mask_t = ds[0]
    assert tuple(img_t.shape) == (3, 256, 256)
    assert tuple(mask_t.shape) == (1, 256, 256)
