"""Tests for CGHD, Digitize-HCD, Circuit1K, synthetic harmonizers, and prepare_all CLI."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image
from training.datasets.cghd import harmonize_cghd
from training.datasets.circuit1k import CIRCUIT1K_CAVEATS, harmonize_circuit1k
from training.datasets.digitize_hcd import harmonize_digitize_hcd
from training.datasets.schema import DataLeakageError, validate_drafter_disjoint
from training.datasets.synthetic_dataset import (
    SYNTHETIC_TEMPLATE_SPLITS,
    build_template_disjoint_synthetic,
)
from training.eval.runner import FiveLevelEvalRunner
from training.synthetic.templates import RLC_TEMPLATES

from ink2sim.domain.registry import ComponentType


def _write_rgb(path: Path, width: int = 320, height: int = 240, fill: int = 248) -> Path:
    arr = np.full((height, width, 3), fill, dtype=np.uint8)
    arr[20:40, 20:100] = (25, 25, 25)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def _write_mask(path: Path, width: int = 320, height: int = 240) -> Path:
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[100:104, 40:260] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask, mode="L").save(path)
    return path


def _write_voc_xml(
    path: Path,
    filename: str,
    width: int,
    height: int,
    objects: list[tuple[str, tuple[int, int, int, int]]],
) -> Path:
    lines = [
        "<annotation>",
        f"  <filename>{filename}</filename>",
        "  <size>",
        f"    <width>{width}</width>",
        f"    <height>{height}</height>",
        "    <depth>3</depth>",
        "  </size>",
    ]
    for name, (xmin, ymin, xmax, ymax) in objects:
        lines.extend(
            [
                "  <object>",
                f"    <name>{name}</name>",
                "    <bndbox>",
                f"      <xmin>{xmin}</xmin>",
                f"      <ymin>{ymin}</ymin>",
                f"      <xmax>{xmax}</xmax>",
                f"      <ymax>{ymax}</ymax>",
                "    </bndbox>",
                "  </object>",
            ]
        )
    lines.append("</annotation>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _gaussian_2d(
    height: int, width: int, cx: float, cy: float, sigma: float = 4.0
) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    return np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)))


def _img_to_crop_px(
    gx: float,
    gy: float,
    bbox: tuple[float, float, float, float],
    crop_size: int = 320,
    pad_scale: float = 1.1,
) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = pad_scale * max(x2 - x1, y2 - y1)
    crop_x0 = cx - 0.5 * side
    crop_y0 = cy - 0.5 * side
    px = (gx - crop_x0) / side * crop_size - 0.5
    py = (gy - crop_y0) / side * crop_size - 0.5
    return px, py


def _build_cghd_fixture(root: Path) -> Path:
    images_dir = root / "images"
    ann_dir = root / "annotations"
    seg_dir = root / "segmentation"

    for fname, objs, with_mask in [
        (
            "C1_D1_P1.jpg",
            [("resistor", (40, 60, 120, 100)), ("diode", (150, 60, 210, 120))],
            True,
        ),
        (
            "C21_D1_P1.jpg",
            [("capacitor.unpolarized", (50, 80, 110, 140)), ("voltage.dc", (180, 40, 230, 150))],
            False,
        ),
        (
            "C23_D2_P1.jpg",
            [("inductor", (30, 50, 130, 90)), ("transistor.bjt", (160, 70, 240, 170))],
            True,
        ),
    ]:
        _write_rgb(images_dir / fname, width=320, height=240)
        stem = Path(fname).stem
        _write_voc_xml(ann_dir / f"{stem}.xml", fname, 320, 240, objs)
        if with_mask:
            _write_mask(seg_dir / f"{stem}.png", width=320, height=240)
    return root


def _build_digitize_hcd_fixture(root: Path) -> tuple[Path, dict[str, list[tuple[float, float]]]]:
    images_dir = root / "images"
    hm_dir = root / "heatmaps"
    hm_dir.mkdir(parents=True, exist_ok=True)

    width, height = 640, 480
    vdc_bbox = (100.0, 120.0, 180.0, 240.0)
    vdc_gt_ports = [(140.0, 120.0), (140.0, 240.0)]  # pos (top), neg (bottom)

    res_bbox = (280.0, 160.0, 380.0, 210.0)
    res_gt_ports = [(280.0, 185.0), (380.0, 185.0)]

    cross_bbox = (460.0, 140.0, 540.0, 220.0)
    cross_gt_ports = [
        (460.0, 180.0),
        (540.0, 180.0),
        (500.0, 140.0),
        (500.0, 220.0),
    ]

    # 2-channel ordered heatmap for VDC.
    vdc_hm = np.zeros((2, 320, 320), dtype=np.float32)
    for ch, (gx, gy) in enumerate(vdc_gt_ports):
        px, py = _img_to_crop_px(gx, gy, vdc_bbox)
        vdc_hm[ch] = _gaussian_2d(320, 320, px, py)
    vdc_hm_path = hm_dir / "v1_vdc.npy"
    np.save(vdc_hm_path, vdc_hm)

    # 1-channel unpolarized heatmap for resistor (2 well-separated peaks).
    res_hm = np.zeros((320, 320), dtype=np.float32)
    for gx, gy in res_gt_ports:
        px, py = _img_to_crop_px(gx, gy, res_bbox)
        res_hm = np.maximum(res_hm, _gaussian_2d(320, 320, px, py))
    res_hm_path = hm_dir / "v1_res.png"
    Image.fromarray(np.clip(res_hm * 255.0, 0, 255).astype(np.uint8), mode="L").save(res_hm_path)

    # 2-channel crossover heatmap (2 peaks per wire channel -> 4 endpoints).
    cross_hm = np.zeros((2, 320, 320), dtype=np.float32)
    channel_pairs = [
        (cross_gt_ports[0], cross_gt_ports[1]),
        (cross_gt_ports[2], cross_gt_ports[3]),
    ]
    for ch, pair in enumerate(channel_pairs):
        for gx, gy in pair:
            px, py = _img_to_crop_px(gx, gy, cross_bbox)
            cross_hm[ch] = np.maximum(cross_hm[ch], _gaussian_2d(320, 320, px, py))
    cross_hm_path = hm_dir / "v1_cross.npy"
    np.save(cross_hm_path, cross_hm)

    # Create 7 volunteers so 70/15/15 split yields non-empty train, val, and test.
    records = []
    for v_idx in range(1, 8):
        fname = f"vol_{v_idx:03d}_01.png"
        _write_rgb(images_dir / fname, width=width, height=height)
        anns = []
        texts = []
        if v_idx == 1:
            anns = [
                {
                    "label": "dc voltage source",
                    "bbox": list(vdc_bbox),
                    "heatmap_path": f"heatmaps/{vdc_hm_path.name}",
                },
                {
                    "label": "resistor",
                    "bbox": list(res_bbox),
                    "heatmap_path": f"heatmaps/{res_hm_path.name}",
                },
                {
                    "label": "wire crossover",
                    "bbox": list(cross_bbox),
                    "heatmap_path": f"heatmaps/{cross_hm_path.name}",
                },
                {
                    "label": "diode",
                    "bbox": [40.0, 300.0, 90.0, 340.0],
                },
            ]
            texts = [
                {"text": "10kΩ", "polygon": [[290, 120], [360, 120], [360, 150], [290, 150]]},
                {"text": "4.7µF", "polygon": [[100, 300], [180, 300], [180, 330], [100, 330]]},
            ]
        else:
            anns = [
                {
                    "label": "resistor",
                    "bbox": list(res_bbox),
                    "heatmap_path": f"heatmaps/{res_hm_path.name}",
                }
            ]
            texts = [{"text": "1kΩ", "polygon": [[290, 120], [350, 120], [350, 150], [290, 150]]}]

        records.append(
            {
                "image": f"images/{fname}",
                "volunteer_id": str(v_idx),
                "annotations": anns,
                "texts": texts,
            }
        )

    (root / "annotations.json").write_text(
        json.dumps({"samples": records}, indent=2), encoding="utf-8"
    )
    expected_ports = {
        "vdc": vdc_gt_ports,
        "resistor": res_gt_ports,
        "crossover": cross_gt_ports,
    }
    return root, expected_ports


def _build_circuit1k_fixture(root: Path) -> Path:
    images_dir = root / "images"
    labels_dir = root / "labels"
    netlists_dir = root / "netlists"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    netlists_dir.mkdir(parents=True, exist_ok=True)

    (root / "classes.txt").write_text(
        "resistor\ninductor\ncapacitor\nvdc\nvac\nidc\n", encoding="utf-8"
    )

    # 3 images -> deterministic train/val/test split with no drafter IDs.
    for idx, name in enumerate(["ckt_001", "ckt_002", "ckt_003"], start=1):
        _write_rgb(images_dir / f"{name}.png", width=400, height=300)
        (labels_dir / f"{name}.txt").write_text(
            "\n".join(
                [
                    "0 0.500000 0.300000 0.200000 0.120000",  # resistor
                    "3 0.200000 0.500000 0.120000 0.240000",  # vdc
                    "2 0.800000 0.500000 0.120000 0.200000",  # capacitor
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (netlists_dir / f"{name}.cir").write_text(
            f"* Circuit1K sample {idx}\n"
            "V1 in 0 5V\n"
            "R1 in out 10k\n"
            "C1 out 0 1uF\n"
            ".op\n"
            ".end\n",
            encoding="utf-8",
        )

    ocr_csv = root / "ocr.csv"
    with ocr_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "text", "xmin", "ymin", "xmax", "ymax"])
        writer.writerow(["ckt_001.png", "10kΩ", 160, 40, 240, 72])
        writer.writerow(["ckt_001.png", "5V", 40, 120, 90, 150])
        writer.writerow(["ckt_002.png", "1µF", 280, 100, 350, 132])
        writer.writerow(["ckt_003.png", "2.2mH", 150, 200, 240, 232])

    return root


def test_cghd_harmonizer_enforces_bayer_drafter_splits_and_unsupported_class(
    tmp_path: Path,
) -> None:
    cghd_dir = _build_cghd_fixture(tmp_path / "cghd")
    samples = harmonize_cghd(cghd_dir, val_drafters={21, 22}, test_drafters={23, 24})
    assert len(samples) == 3
    validate_drafter_disjoint(samples)

    by_drafter = {s.drafter_id: s for s in samples}
    assert set(by_drafter) == {"cghd:1", "cghd:21", "cghd:23"}

    train_s = by_drafter["cghd:1"]
    val_s = by_drafter["cghd:21"]
    test_s = by_drafter["cghd:23"]
    assert train_s.split == "train"
    assert val_s.split == "val"
    assert test_s.split == "test"

    assert [d.type for d in train_s.detections] == [
        ComponentType.RESISTOR,
        ComponentType.UNSUPPORTED_SYMBOL,
    ]
    assert [d.type for d in val_s.detections] == [ComponentType.CAPACITOR, ComponentType.VDC]
    assert [d.type for d in test_s.detections] == [
        ComponentType.INDUCTOR,
        ComponentType.UNSUPPORTED_SYMBOL,
    ]

    for s in samples:
        assert s.dataset_name == "cghd"
        assert s.has_keypoints is False
        assert s.has_detections is True
        assert s.has_texts is False

    assert train_s.wire_mask_path is not None and train_s.wire_mask_path.is_file()
    assert val_s.wire_mask_path is None
    assert test_s.wire_mask_path is not None and test_s.wire_mask_path.is_file()


def test_cghd_and_digitize_namespaced_drafter_ids_do_not_collide(tmp_path: Path) -> None:
    cghd_dir = _build_cghd_fixture(tmp_path / "cghd")
    dhcd_dir, _ = _build_digitize_hcd_fixture(tmp_path / "digitize")

    cghd_samples = harmonize_cghd(cghd_dir)
    dhcd_samples = harmonize_digitize_hcd(dhcd_dir, seed=42)

    # Both datasets contain numeric drafter "1" yet must not falsely collide across datasets.
    assert any(s.drafter_id == "cghd:1" for s in cghd_samples)
    assert any(s.drafter_id == "digitize_hcd:1" for s in dhcd_samples)
    validate_drafter_disjoint(cghd_samples + dhcd_samples)

    # Intra-dataset leakage must still raise DataLeakageError.
    leaked = list(cghd_samples)
    cghd_train = next(s for s in cghd_samples if s.drafter_id == "cghd:1")
    leaked.append(
        type(cghd_train)(
            **{**cghd_train.__dict__, "sample_id": "cghd_dup_leak", "split": "test"}
        )
    )
    with pytest.raises(DataLeakageError):
        validate_drafter_disjoint(leaked)


def test_digitize_hcd_harmonizer_decodes_port_heatmaps_and_volunteer_split(
    tmp_path: Path,
) -> None:
    dhcd_dir, expected_ports = _build_digitize_hcd_fixture(tmp_path / "digitize")
    samples = harmonize_digitize_hcd(dhcd_dir, seed=42)
    assert len(samples) == 7
    validate_drafter_disjoint(samples)
    assert {s.split for s in samples} == {"train", "val", "test"}

    vol1 = next(s for s in samples if s.drafter_id == "digitize_hcd:1")
    assert vol1.dataset_name == "digitize_hcd"
    assert vol1.has_keypoints is True
    assert vol1.has_detections is True
    assert vol1.has_texts is True
    assert [t.raw_text for t in vol1.texts] == ["10kΩ", "4.7µF"]

    by_type = {d.type: d for d in vol1.detections}
    assert ComponentType.UNSUPPORTED_SYMBOL in by_type

    # VDC ordered keypoints: [pos, neg] must match channel 0 and channel 1 within <= 2 px.
    vdc_kpts = by_type[ComponentType.VDC].keypoints
    assert len(vdc_kpts) == 2
    for (kx, ky, vis), (ex, ey) in zip(vdc_kpts, expected_ports["vdc"], strict=True):
        assert vis == 2
        assert np.hypot(kx - ex, ky - ey) <= 2.0

    # Resistor 1-channel heatmap: unordered [p0, p1] peaks within <= 2 px.
    res_kpts = by_type[ComponentType.RESISTOR].keypoints
    assert len(res_kpts) == 2
    assert all(vis == 2 for _, _, vis in res_kpts)
    res_dists = [
        min(np.hypot(kx - ex, ky - ey) for ex, ey in expected_ports["resistor"])
        for kx, ky, _ in res_kpts
    ]
    assert max(res_dists) <= 2.0
    assert np.hypot(res_kpts[0][0] - res_kpts[1][0], res_kpts[0][1] - res_kpts[1][1]) >= 20.0

    # Crossover 2-channel heatmap: 2 peaks per wire channel -> 4 keypoints [a0, a1, b0, b1].
    cross_kpts = by_type[ComponentType.CROSSOVER].keypoints
    assert len(cross_kpts) == 4
    assert all(vis == 2 for _, _, vis in cross_kpts)
    for pair_idx, expected_pair in enumerate(
        [(expected_ports["crossover"][0], expected_ports["crossover"][1]),
         (expected_ports["crossover"][2], expected_ports["crossover"][3])]
    ):
        pred_pair = cross_kpts[pair_idx * 2 : pair_idx * 2 + 2]
        dists_direct = max(
            np.hypot(pred_pair[i][0] - expected_pair[i][0], pred_pair[i][1] - expected_pair[i][1])
            for i in range(2)
        )
        dists_swap = max(
            np.hypot(
                pred_pair[i][0] - expected_pair[1 - i][0],
                pred_pair[i][1] - expected_pair[1 - i][1],
            )
            for i in range(2)
        )
        assert min(dists_direct, dists_swap) <= 2.0


def test_circuit1k_harmonizer_attaches_caveats_and_parses_ocr_crops(tmp_path: Path) -> None:
    c1k_dir = _build_circuit1k_fixture(tmp_path / "circuit1k")
    samples = harmonize_circuit1k(c1k_dir, seed=42)
    assert len(samples) == 3
    validate_drafter_disjoint(samples)
    assert {s.split for s in samples} == {"train", "val", "test"}

    for s in samples:
        assert s.dataset_name == "circuit1k"
        assert s.drafter_id is None
        assert s.has_keypoints is False
        assert s.has_detections is True
        assert s.has_texts is True
        for caveat in ("no_drafter_ids", "implicit_ground", "unpolarized_sources", "dc_only"):
            assert caveat in s.caveats
        assert list(s.caveats) == list(CIRCUIT1K_CAVEATS)
        assert [d.type for d in s.detections] == [
            ComponentType.RESISTOR,
            ComponentType.VDC,
            ComponentType.CAPACITOR,
        ]
        assert s.ground_truth_ir is not None
        assert len(s.ground_truth_ir.components) == 3
        assert s.ground_truth_sim is None  # never fabricate simulation results

    s1 = next(s for s in samples if "ckt_001" in s.sample_id)
    assert [t.raw_text for t in s1.texts] == ["10kΩ", "5V"]
    s2 = next(s for s in samples if "ckt_002" in s.sample_id)
    assert [t.raw_text for t in s2.texts] == ["1µF"]
    s3 = next(s for s in samples if "ckt_003" in s.sample_id)
    assert [t.raw_text for t in s3.texts] == ["2.2mH"]


def test_synthetic_template_partition_is_exact_and_disjoint() -> None:
    expected_train = (
        "dc_divider",
        "dc_multi_branch_isrc",
        "dc_rl_two_branch_crossover",
        "ac_rc_lowpass",
        "ac_rlc_bandpass",
        "ac_shunt_rl_isrc_crossover",
    )
    expected_val = ("ac_rl_highpass", "ac_rlc_notch")
    expected_test = ("dc_bridge_with_crossover", "ac_parallel_rlc_with_junction_and_crossover")
    assert SYNTHETIC_TEMPLATE_SPLITS["train"] == expected_train
    assert SYNTHETIC_TEMPLATE_SPLITS["val"] == expected_val
    assert SYNTHETIC_TEMPLATE_SPLITS["test"] == expected_test

    all_t = set(expected_train) | set(expected_val) | set(expected_test)
    assert all_t == set(RLC_TEMPLATES.keys())
    assert not (set(expected_train) & set(expected_val))
    assert not (set(expected_train) & set(expected_test))
    assert not (set(expected_val) & set(expected_test))

    # Train templates must cover vertical inductor, IAC, and crossover (closing m2-l4-v1 gaps).
    import random

    from training.synthetic.templates import build_template

    rng = random.Random(0)
    train_instances = [build_template(name, rng) for name in expected_train]
    assert any(
        comp.type is ComponentType.INDUCTOR and comp.orientation == "v"
        for inst in train_instances
        for comp in inst.components
    ), "Train split must include vertical inductor instances."
    assert any(
        comp.type is ComponentType.IAC for inst in train_instances for comp in inst.components
    ), "Train split must include IAC instances."
    assert any(
        len(inst.crossovers) > 0 for inst in train_instances
    ), "Train split must include crossover instances."


def test_template_disjoint_synthetic_builder_and_prepare_all_cli(tmp_path: Path) -> None:
    syn_out = tmp_path / "syn_direct"
    syn_samples = build_template_disjoint_synthetic(
        syn_out,
        n_train=6,
        n_val=2,
        n_test=2,
        seed=7,
        degraded_ratio=0.7,
    )
    assert len(syn_samples) == 10
    validate_drafter_disjoint(syn_samples)
    assert sum(1 for s in syn_samples if s.split == "train") == 6
    assert sum(1 for s in syn_samples if s.split == "val") == 2
    assert sum(1 for s in syn_samples if s.split == "test") == 2
    assert {s.template_id for s in syn_samples if s.split == "test"} == {
        "dc_bridge_with_crossover",
        "ac_parallel_rlc_with_junction_and_crossover",
    }

    cghd_dir = _build_cghd_fixture(tmp_path / "cghd")
    dhcd_dir, _ = _build_digitize_hcd_fixture(tmp_path / "digitize")
    c1k_dir = _build_circuit1k_fixture(tmp_path / "circuit1k")
    prep_out = tmp_path / "prepared"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "training.datasets.prepare_all",
            "--out-dir",
            str(prep_out),
            "--cghd-dir",
            str(cghd_dir),
            "--digitize-dir",
            str(dhcd_dir),
            "--circuit1k-dir",
            str(c1k_dir),
            "--synthetic-train",
            "6",
            "--synthetic-val",
            "2",
            "--synthetic-test",
            "2",
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # Verify exported training datasets.
    yolo_yaml = prep_out / "yolo_pose" / "dataset.yaml"
    unet_manifest = prep_out / "unet_wire" / "manifest.json"
    ocr_manifest = prep_out / "parseq_ocr" / "manifest.json"
    assert yolo_yaml.is_file()
    assert unet_manifest.is_file()
    assert ocr_manifest.is_file()

    yolo_cfg = yaml.safe_load(yolo_yaml.read_text(encoding="utf-8"))
    assert yolo_cfg["kpt_shape"] == [4, 3]
    assert len(yolo_cfg["names"]) == 12

    # CGHD test labels must mask all keypoints with v=0.
    cghd_lbl = prep_out / "yolo_pose" / "labels" / "test" / "cghd_C23_D2_P1.txt"
    assert cghd_lbl.is_file()
    for line in cghd_lbl.read_text(encoding="utf-8").strip().splitlines():
        tokens = line.split()
        assert len(tokens) == 17  # cls + 4 bbox + 4*3 kpts
        assert [tokens[5 + i * 3 + 2] for i in range(4)] == ["0", "0", "0", "0"]

    # Verify per-dataset and combined eval manifests.
    eval_dir = prep_out / "eval_manifests"
    for name in (
        "cghd_test.json",
        "digitize_hcd_test.json",
        "circuit1k_test.json",
        "synthetic_degraded_test.json",
        "val.json",
        "test.json",
    ):
        assert (eval_dir / name).is_file(), f"Missing eval manifest: {name}"

    cghd_test_data = json.loads((eval_dir / "cghd_test.json").read_text(encoding="utf-8"))
    assert cghd_test_data["samples"][0]["texts"] is None
    assert cghd_test_data["samples"][0]["detections"] is not None

    c1k_test_data = json.loads((eval_dir / "circuit1k_test.json").read_text(encoding="utf-8"))
    assert "no_drafter_ids" in c1k_test_data["caveats"]
    assert "dc_only" in c1k_test_data["caveats"]

    # Score synthetic test manifest cleanly with FiveLevelEvalRunner(use_oracle_perception=True).
    runner = FiveLevelEvalRunner(use_oracle_perception=True)
    report = runner.evaluate_manifest(eval_dir / "synthetic_degraded_test.json")
    assert report["n_total_samples"] == 2
    assert report["level1_perception"]["n_evaluated"] == 2
    assert report["level1_perception"]["map50"] == pytest.approx(1.0)
    assert report["level2_erc"]["n_evaluated"] == 2
    assert report["level3_topology"]["n_evaluated"] == 2
    assert report["level4_executability"]["n_evaluated"] == 2
    assert report["level5_functional"]["n_evaluated"] == 2


def test_training_datasets_has_no_torch_imports() -> None:
    datasets_dir = Path("training/datasets")
    for py_file in sorted(datasets_dir.glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        assert "import torch" not in src, f"{py_file} must not import torch"
        assert "from torch" not in src, f"{py_file} must not import torch"
        assert "import ultralytics" not in src, f"{py_file} must not import ultralytics"


def test_digitize_hcd_rgb_encoded_grayscale_heatmap_is_collapsed_to_single_channel(
    tmp_path: Path,
) -> None:
    root = tmp_path / "dhcd_rgb_gray"
    images_dir = root / "images"
    hm_dir = root / "heatmaps"
    hm_dir.mkdir(parents=True, exist_ok=True)

    width, height = 640, 480
    _write_rgb(images_dir / "vol_001_01.png", width=width, height=height)

    res_bbox = (200.0, 150.0, 300.0, 200.0)
    res_ports = [(200.0, 175.0), (300.0, 175.0)]
    gray = np.zeros((320, 320), dtype=np.float32)
    for gx, gy in res_ports:
        px, py = _img_to_crop_px(gx, gy, res_bbox)
        gray = np.maximum(gray, _gaussian_2d(320, 320, px, py))
    gray_u8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    rgb_gray = np.stack([gray_u8, gray_u8, gray_u8], axis=-1)
    Image.fromarray(rgb_gray, mode="RGB").save(hm_dir / "gray_rgb.png")

    records = [
        {
            "image": "images/vol_001_01.png",
            "volunteer_id": "1",
            "annotations": [
                {
                    "label": "resistor",
                    "bbox": list(res_bbox),
                    "heatmap_path": "heatmaps/gray_rgb.png",
                },
                {
                    "label": "dc voltage source",
                    "bbox": list(res_bbox),
                    "heatmap_path": "heatmaps/gray_rgb.png",
                },
            ],
        }
    ]
    (root / "annotations.json").write_text(
        json.dumps({"samples": records}, indent=2), encoding="utf-8"
    )

    samples = harmonize_digitize_hcd(root, seed=42)
    assert len(samples) == 1
    by_type = {d.type: d for d in samples[0].detections}

    # Resistor must treat RGB-encoded grayscale PNG as 1-channel -> 2 separated peaks.
    res_kpts = by_type[ComponentType.RESISTOR].keypoints
    assert len(res_kpts) == 2
    assert all(vis == 2 for _, _, vis in res_kpts)
    assert np.hypot(res_kpts[0][0] - res_kpts[1][0], res_kpts[0][1] - res_kpts[1][1]) >= 20.0

    # VDC must refuse polarity fabrication on collapsed 1-channel heatmap (all vis=0).
    vdc_kpts = by_type[ComponentType.VDC].keypoints
    assert vdc_kpts == [(0.0, 0.0, 0), (0.0, 0.0, 0)]


def test_digitize_hcd_csv_ocr_join_handles_prefix_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "dhcd_csv"
    images_dir = root / "images"
    _write_rgb(images_dir / "vol_001_01.png", width=640, height=480)

    with (root / "annotations.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "volunteer_id", "label", "xmin", "ymin", "xmax", "ymax"])
        writer.writerow(["images/vol_001_01.png", "1", "resistor", 100, 100, 200, 150])

    with (root / "ocr.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "text", "xmin", "ymin", "xmax", "ymax"])
        writer.writerow(["vol_001_01.png", "4.7kΩ", 110, 60, 180, 90])

    samples = harmonize_digitize_hcd(root, seed=42)
    assert len(samples) == 1
    assert samples[0].has_texts is True
    assert [t.raw_text for t in samples[0].texts] == ["4.7kΩ"]


def test_circuit1k_refuses_netlist_with_unsupported_element(tmp_path: Path) -> None:
    c1k_dir = _build_circuit1k_fixture(tmp_path / "circuit1k_unsupported")
    # Replace ckt_001 with a diode line and ckt_002 with a .model directive.
    (c1k_dir / "netlists" / "ckt_001.cir").write_text(
        "* Unsupported diode\n"
        "V1 in 0 5V\n"
        "R1 in out 10k\n"
        "D1 out 0 1N4148\n"
        ".op\n"
        ".end\n",
        encoding="utf-8",
    )
    (c1k_dir / "netlists" / "ckt_002.cir").write_text(
        "* Unsupported model directive\n"
        ".model DMOD D(IS=1e-14)\n"
        "V1 in 0 5V\n"
        "R1 in 0 10k\n"
        ".end\n",
        encoding="utf-8",
    )

    samples = harmonize_circuit1k(c1k_dir, seed=42)
    by_id = {s.sample_id: s for s in samples}
    assert by_id["c1k_ckt_001"].ground_truth_ir is None
    assert by_id["c1k_ckt_002"].ground_truth_ir is None
    assert by_id["c1k_ckt_003"].ground_truth_ir is not None


def test_synthetic_degraded_preserves_all_detections_texts_and_visible_keypoints(
    tmp_path: Path,
) -> None:
    clean = build_template_disjoint_synthetic(
        tmp_path / "clean",
        n_train=4,
        n_val=2,
        n_test=2,
        seed=42,
        degraded_ratio=0.0,
    )
    degraded = build_template_disjoint_synthetic(
        tmp_path / "degraded",
        n_train=4,
        n_val=2,
        n_test=2,
        seed=42,
        degraded_ratio=1.0,
    )
    assert len(clean) == len(degraded) == 8
    for c_sample, d_sample in zip(clean, degraded, strict=True):
        assert d_sample.template_id == c_sample.template_id
        assert len(d_sample.detections) == len(c_sample.detections)
        assert len(d_sample.texts) == len(c_sample.texts)
        for c_det, d_det in zip(c_sample.detections, d_sample.detections, strict=True):
            assert d_det.type == c_det.type
            c_vis = sum(1 for _, _, v in c_det.keypoints if v > 0)
            d_vis = sum(1 for _, _, v in d_det.keypoints if v > 0)
            assert d_vis == c_vis
        assert d_sample.ground_truth_ir is not None and c_sample.ground_truth_ir is not None
        for c_comp, d_comp in zip(
            c_sample.ground_truth_ir.components,
            d_sample.ground_truth_ir.components,
            strict=True,
        ):
            assert c_comp.sketch_geometry is not None and d_comp.sketch_geometry is not None
            assert len(d_comp.sketch_geometry.port_coords) == len(
                c_comp.sketch_geometry.port_coords
            )


def test_circuit1k_spice_value_parser_milli_vs_meg_and_title_card(tmp_path: Path) -> None:
    from training.datasets.circuit1k import _parse_dc_netlist_ir, _parse_spice_value

    expected_values = [
        ("10M", 0.01),
        ("10m", 0.01),
        ("2.2MEG", 2.2e6),
        ("2.2megohm", 2.2e6),
        ("2f", 2e-15),
        ("3pF", 3e-12),
        ("4n", 4e-9),
        ("5uF", 5e-6),
        ("6k", 6e3),
        ("7G", 7e9),
        ("8T", 8e12),
        ("10mil", 25.4e-5),
        ("1e3", 1e3),
        ("4.7e-6", 4.7e-6),
        ("100ohm", 100.0),
        ("5V", 5.0),
        ("20mA", 0.02),
        ("2.2mH", 2.2e-3),
        ("1kHz", 1e3),
    ]
    for token, expected in expected_values:
        val, raw = _parse_spice_value(token)
        assert raw == token
        assert val == pytest.approx(expected), f"{token}: got {val}, expected {expected}"

    title_cir = tmp_path / "title_card.cir"
    title_cir.write_text(
        "Simple divider\n"
        "V1 in 0 5V\n"
        "R1 in out 10M\n"
        "R2 out 0 2.2MEG\n"
        ".op\n"
        ".end\n",
        encoding="utf-8",
    )
    ir = _parse_dc_netlist_ir(title_cir, (400, 300))
    assert ir is not None
    by_ref = {c.refdes: c for c in ir.components}
    assert set(by_ref) == {"V1", "R1", "R2"}
    assert by_ref["R1"].params.value_si == pytest.approx(0.01)
    assert by_ref["R2"].params.value_si == pytest.approx(2.2e6)

    four_word_title_cir = tmp_path / "four_word_title.cir"
    four_word_title_cir.write_text(
        "Voltage Divider Test Circuit\n"
        "V1 in 0 5V\n"
        "R1 in 0 10k\n"
        ".end\n",
        encoding="utf-8",
    )
    ir_4 = _parse_dc_netlist_ir(four_word_title_cir, (400, 300))
    assert ir_4 is not None
    assert [c.refdes for c in ir_4.components] == ["V1", "R1"]

    for bad_name, bad_line in (
        ("diode_first.cir", "D1 out 0 1N4148"),
        ("bjt_first.cir", "Q1 c b e 2N2222"),
        ("mos_first.cir", "M1 d g s b NMOS"),
        ("subckt_first.cir", "X1 a b SUB"),
    ):
        bad_path = tmp_path / bad_name
        bad_path.write_text(f"{bad_line}\nV1 in 0 5V\nR1 in 0 10k\n.end\n", encoding="utf-8")
        assert _parse_dc_netlist_ir(bad_path, (400, 300)) is None

    diode_after_title = tmp_path / "diode_after_title.cir"
    diode_after_title.write_text(
        "Simple divider\nV1 in 0 5V\nD1 out 0 1N4148\n.end\n", encoding="utf-8"
    )
    assert _parse_dc_netlist_ir(diode_after_title, (400, 300)) is None


def test_digitize_hcd_coco_writer_id_and_backslash_csv_norm(tmp_path: Path) -> None:
    coco_root = tmp_path / "dhcd_coco"
    _write_rgb(coco_root / "images" / "sample_a.png", width=320, height=240)
    (coco_root / "coco.json").write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "images/sample_a.png", "writer_id": "w42"}],
                "categories": [{"id": 1, "name": "resistor"}],
                "annotations": [
                    {"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 20, 80, 40]}
                ],
            }
        ),
        encoding="utf-8",
    )
    coco_samples = harmonize_digitize_hcd(coco_root, seed=42)
    assert len(coco_samples) == 1
    assert coco_samples[0].drafter_id == "digitize_hcd:w42"

    bs_root = tmp_path / "dhcd_backslash"
    _write_rgb(bs_root / "images" / "sub" / "vol_001_01.png", width=640, height=480)
    with (bs_root / "annotations.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "volunteer_id", "label", "xmin", "ymin", "xmax", "ymax"])
        writer.writerow(["images/sub/vol_001_01.png", "1", "resistor", 100, 100, 200, 150])
    with (bs_root / "ocr.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "text", "xmin", "ymin", "xmax", "ymax"])
        writer.writerow([r"images\sub\vol_001_01.png", "2.2kΩ", 110, 60, 180, 90])
    bs_samples = harmonize_digitize_hcd(bs_root, seed=42)
    assert len(bs_samples) == 1
    assert [t.raw_text for t in bs_samples[0].texts] == ["2.2kΩ"]


def test_prepare_all_rejects_negative_synthetic_counts_unconditionally(tmp_path: Path) -> None:
    from training.datasets.prepare_all import prepare_all

    with pytest.raises(ValueError, match="synthetic_train"):
        prepare_all(
            tmp_path / "out_neg_train",
            synthetic_train=-1,
            synthetic_val=0,
            synthetic_test=0,
        )
    with pytest.raises(ValueError, match="synthetic_val"):
        prepare_all(
            tmp_path / "out_neg_val",
            synthetic_train=0,
            synthetic_val=-2,
            synthetic_test=0,
        )
    with pytest.raises(ValueError, match="synthetic_test"):
        prepare_all(
            tmp_path / "out_neg_test",
            synthetic_train=0,
            synthetic_val=0,
            synthetic_test=-3,
        )


def _save_exif_rotated_jpeg(path: Path, raw_w: int, raw_h: int, orientation: int = 6) -> Path:
    """Save a JPEG with EXIF Orientation tag (6 = 90 deg CW -> displayed (raw_h, raw_w))."""
    arr = np.full((raw_h, raw_w, 3), 245, dtype=np.uint8)
    arr[10:30, 20:80] = (20, 20, 20)
    img = Image.fromarray(arr, mode="RGB")
    exif = img.getexif()
    exif[274] = orientation
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", exif=exif.tobytes())
    return path


def test_cghd_drafter_dir_negative_id_exif_size_and_mismatched_mask_drop(tmp_path: Path) -> None:
    root = tmp_path / "cghd_real_layout"

    # 1) drafter_-1 folder with EXIF orientation=6 (stored 320x240 -> displayed 240x320)
    #    and matching mask size (240x320) -> mask kept.
    d_neg = root / "drafter_-1"
    img_neg = _save_exif_rotated_jpeg(d_neg / "images" / "sketch_001.jpg", 320, 240, orientation=6)
    _write_voc_xml(
        d_neg / "annotations" / "sketch_001.xml",
        img_neg.name,
        240,
        320,
        [("resistor", (20, 40, 120, 260))],
    )
    _write_mask(d_neg / "segmentation" / "sketch_001.png", width=240, height=320)

    # 2) drafter_21 with mismatched mask dimensions (320x240 vs image 240x320) -> dropped.
    d_val = root / "drafter_21"
    img_val = _save_exif_rotated_jpeg(d_val / "images" / "sketch_002.jpg", 320, 240, orientation=6)
    _write_voc_xml(
        d_val / "annotations" / "sketch_002.xml",
        img_val.name,
        240,
        320,
        [("capacitor", (30, 50, 110, 220))],
    )
    _write_mask(d_val / "segmentation" / "sketch_002.png", width=320, height=240)

    # 3) drafter_23 folder with C-2 filename override (folder drafter_23 takes precedence -> test).
    d_test = root / "drafter_23"
    _write_rgb(d_test / "images" / "C-2_D1_P1.jpg", width=320, height=240)
    _write_voc_xml(
        d_test / "annotations" / "C-2_D1_P1.xml",
        "C-2_D1_P1.jpg",
        320,
        240,
        [("inductor", (40, 60, 160, 110))],
    )

    samples = harmonize_cghd(root, val_drafters={21, 22}, test_drafters={23, 24})
    by_drafter = {s.drafter_id: s for s in samples}
    assert set(by_drafter) == {"cghd:-1", "cghd:21", "cghd:23"}

    s_neg = by_drafter["cghd:-1"]
    assert s_neg.split == "train"
    assert s_neg.image_size == (240, 320)
    assert s_neg.wire_mask_path is not None

    s_val = by_drafter["cghd:21"]
    assert s_val.split == "val"
    assert s_val.image_size == (240, 320)
    assert s_val.wire_mask_path is None  # mismatched mask dropped cleanly

    s_test = by_drafter["cghd:23"]
    assert s_test.split == "test"


def test_digitize_hcd_official_nested_layout_merges_texts_and_circuit_fallback(
    tmp_path: Path,
) -> None:
    root = tmp_path / "dhcd_official"
    data_root = root / "Digitize-HCD Dataset" / "Component Symbol and Text Label Data"
    img_dir = data_root / "Circuit Diagram Images"
    for idx in range(3):
        _write_rgb(img_dir / f"circuit_{idx}.jpg", width=640, height=480)

    comp_coco = {
        "categories": [
            {"id": 1, "name": "Resistor"},
            {"id": 2, "name": "V-DC"},
            {"id": 3, "name": "V-AC"},
            {"id": 4, "name": "I-DC"},
            {"id": 5, "name": "I-AC"},
            {"id": 6, "name": "V-DC (one port)"},
            {"id": 7, "name": "Wire Crossover"},
            {"id": 8, "name": "GND"},
        ],
        "images": [
            {"id": i, "file_name": f"circuit_{i}.jpg", "width": 640, "height": 480}
            for i in range(3)
        ],
        "annotations": [
            {"id": 1, "image_id": 0, "category_id": 1, "bbox": [40, 40, 80, 40]},
            {"id": 2, "image_id": 0, "category_id": 2, "bbox": [140, 40, 60, 80]},
            {"id": 3, "image_id": 0, "category_id": 3, "bbox": [220, 40, 60, 80]},
            {"id": 4, "image_id": 0, "category_id": 4, "bbox": [300, 40, 60, 80]},
            {"id": 5, "image_id": 0, "category_id": 5, "bbox": [380, 40, 60, 80]},
            {"id": 6, "image_id": 0, "category_id": 6, "bbox": [460, 40, 60, 80]},
            {"id": 7, "image_id": 0, "category_id": 7, "bbox": [40, 180, 50, 50]},
            {"id": 8, "image_id": 0, "category_id": 8, "bbox": [120, 180, 40, 40]},
            {"id": 9, "image_id": 1, "category_id": 1, "bbox": [40, 40, 80, 40]},
            {"id": 10, "image_id": 2, "category_id": 1, "bbox": [40, 40, 80, 40]},
        ],
    }
    (data_root / "component_annotations.json").write_text(
        json.dumps(comp_coco, indent=2), encoding="utf-8"
    )
    text_ann = {
        "data_list": [
            {
                "file_name": "circuit_0.jpg",
                "width": 640,
                "height": 480,
                "instances": [
                    {
                        "bbox": [50, 10, 110, 35],
                        "polygon": [50, 10, 110, 10, 110, 35, 50, 35],
                        "text": "10kΩ",
                    },
                    {
                        "bbox": [150, 10, 200, 35],
                        "polygon": [150, 10, 200, 10, 200, 35, 150, 35],
                        "text": "5V",
                    },
                ],
            }
        ]
    }
    (data_root / "text_annotations.json").write_text(
        json.dumps(text_ann, indent=2), encoding="utf-8"
    )

    samples = harmonize_digitize_hcd(root, seed=42)
    assert len(samples) == 3
    validate_drafter_disjoint(samples)
    assert all("digitize_hcd_no_public_volunteer_id" in s.caveats for s in samples)

    s0 = next(s for s in samples if s.sample_id == "dhcd_circuit_0")
    assert s0.drafter_id == "digitize_hcd:circuit_0"
    assert [t.raw_text for t in s0.texts] == ["10kΩ", "5V"]
    det_types = [d.type for d in s0.detections]
    assert det_types == [
        ComponentType.RESISTOR,
        ComponentType.VDC,
        ComponentType.VAC,
        ComponentType.IDC,
        ComponentType.IAC,
        ComponentType.UNSUPPORTED_SYMBOL,  # V-DC (one port) refused explicitly
        ComponentType.CROSSOVER,
        ComponentType.GND,
        ComponentType.TEXT,
        ComponentType.TEXT,
    ]


def test_export_unet_cghd_white_bg_inversion_and_ocr_exif_transpose(tmp_path: Path) -> None:
    from training.datasets.schema import (
        HarmonizedSample,
        export_ocr_crops_dataset,
        export_unet_wire_dataset,
    )

    from ink2sim.domain.ir import TextDetection

    # CGHD white-bg mask (black ink on white background, mean > 127) must be inverted on export.
    img_inv = _save_exif_rotated_jpeg(tmp_path / "raw" / "c1.jpg", 320, 240, orientation=6)
    white_bg_mask = np.full((320, 240), 255, dtype=np.uint8)
    white_bg_mask[100:105, 40:200] = 0
    mask_inv_path = tmp_path / "raw" / "c1_mask.png"
    Image.fromarray(white_bg_mask, mode="L").save(mask_inv_path)

    # Already black-bg CGHD mask (white ink on black, mean < 127) stays uninverted.
    img_ok = _write_rgb(tmp_path / "raw" / "c2.jpg", width=240, height=320)
    mask_ok_path = _write_mask(tmp_path / "raw" / "c2_mask.png", width=240, height=320)

    samples = [
        HarmonizedSample(
            sample_id="cghd_c1",
            dataset_name="cghd",
            split="train",
            drafter_id="cghd:1",
            template_id=None,
            image_path=img_inv,
            image_size=(240, 320),
            detections=[],
            # Box at y=[260, 300] only valid after EXIF transpose (height=320, not raw 240).
            texts=[
                TextDetection(
                    raw_text="4.7kΩ", bbox=(40.0, 260.0, 120.0, 300.0), confidence=1.0
                )
            ],
            wire_mask_path=mask_inv_path,
        ),
        HarmonizedSample(
            sample_id="cghd_c2",
            dataset_name="cghd",
            split="val",
            drafter_id="cghd:21",
            template_id=None,
            image_path=img_ok,
            image_size=(240, 320),
            detections=[],
            texts=[],
            wire_mask_path=mask_ok_path,
        ),
    ]

    unet_manifest = export_unet_wire_dataset(samples, tmp_path / "unet_out")
    unet_data = json.loads(unet_manifest.read_text(encoding="utf-8"))
    exported_inv_mask = tmp_path / "unet_out" / unet_data["splits"]["train"][0]["mask"]
    with Image.open(exported_inv_mask) as m:
        arr_inv = np.asarray(m.convert("L"), dtype=np.uint8)
    assert float(arr_inv.mean()) < 127.0
    assert arr_inv[102, 100] == 255
    assert arr_inv[0, 0] == 0

    exported_ok_mask = tmp_path / "unet_out" / unet_data["splits"]["val"][0]["mask"]
    with Image.open(exported_ok_mask) as m:
        arr_ok = np.asarray(m.convert("L"), dtype=np.uint8)
    assert float(arr_ok.mean()) < 127.0

    ocr_manifest = export_ocr_crops_dataset(samples, tmp_path / "ocr_out")
    ocr_data = json.loads(ocr_manifest.read_text(encoding="utf-8"))
    assert ocr_data["splits"]["train"]["count"] == 1
    row_txt = (tmp_path / "ocr_out" / "labels" / "train.jsonl").read_text(encoding="utf-8").strip()
    row = json.loads(row_txt)
    with Image.open(tmp_path / "ocr_out" / row["image"]) as crop_img:
        cw, ch = crop_img.size
    # Padded bbox (40..120, 260..300) -> ~96x48; would clip to 0 height without EXIF transpose.
    assert cw >= 80 and ch >= 40


