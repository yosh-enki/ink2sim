"""Tests for harmonized dataset schema, leakage guard, exporters, and camera degradation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image
from training.datasets import (
    CameraDegradationAugmenter,
    DataLeakageError,
    HarmonizedSample,
    export_eval_manifest,
    export_ocr_crops_dataset,
    export_unet_wire_dataset,
    export_yolo_pose_dataset,
    map_external_class,
    validate_drafter_disjoint,
)

from ink2sim.domain.analysis import DcOpResult, SimulationResult
from ink2sim.domain.ir import (
    CircuitIR,
    ComponentNode,
    ComponentParams,
    ErcReport,
    NetNode,
    PinBinding,
    SchematicPlacement,
    TextDetection,
)
from ink2sim.domain.registry import CLASS_ID_TO_TYPE, ComponentType
from ink2sim.ports.stages import RawDetection
from ink2sim.runtime.manifest import ENGINEERING_CHARSET


def _write_dummy_rgb(path: Path, width: int = 320, height: int = 240) -> Path:
    arr = np.full((height, width, 3), 248, dtype=np.uint8)
    arr[40:60, 60:180] = (20, 20, 20)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def _write_dummy_mask(path: Path, width: int = 320, height: int = 240) -> Path:
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[100:104, 50:250] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask, mode="L").save(path)
    return path


def _make_sample(
    sample_id: str,
    split: str,
    image_path: Path,
    *,
    dataset_name: str = "cghd",
    drafter_id: str | None = None,
    template_id: str | None = None,
    image_size: tuple[int, int] = (320, 240),
    detections: list[RawDetection] | None = None,
    texts: list[TextDetection] | None = None,
    wire_mask_path: Path | None = None,
    has_keypoints: bool = False,
    ground_truth_ir: CircuitIR | None = None,
    ground_truth_sim: SimulationResult | None = None,
    caveats: list[str] | None = None,
) -> HarmonizedSample:
    return HarmonizedSample(
        sample_id=sample_id,
        dataset_name=dataset_name,
        split=split,  # type: ignore[arg-type]
        drafter_id=drafter_id,
        template_id=template_id,
        image_path=image_path,
        image_size=image_size,
        detections=detections if detections is not None else [],
        texts=texts if texts is not None else [],
        wire_mask_path=wire_mask_path,
        has_keypoints=has_keypoints,
        ground_truth_ir=ground_truth_ir,
        ground_truth_sim=ground_truth_sim,
        caveats=list(caveats) if caveats is not None else [],
    )


def _sample_ir_and_sim() -> tuple[CircuitIR, SimulationResult]:
    ir = CircuitIR(
        image_size=(320, 240),
        components=[
            ComponentNode(
                id="V1",
                type=ComponentType.VDC,
                refdes="V1",
                schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                pins=[PinBinding(slot="pos", net_id="in"), PinBinding(slot="neg", net_id="0")],
                params=ComponentParams(dc_value_si=5.0, polarity_explicit=True),
            ),
            ComponentNode(
                id="R1",
                type=ComponentType.RESISTOR,
                refdes="R1",
                schematic_layout=SchematicPlacement(gx=2, gy=0, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="in"), PinBinding(slot="p1", net_id="0")],
                params=ComponentParams(value_si=1000.0),
            ),
            ComponentNode(
                id="G1",
                type=ComponentType.GND,
                refdes="G1",
                schematic_layout=SchematicPlacement(gx=0, gy=2, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="0")],
                params=ComponentParams(),
            ),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in")],
    )
    sim = SimulationResult(
        converged=True,
        erc_report=ErcReport(passed=True, suggested_ground_net_id="0"),
        dc_op=DcOpResult(
            node_voltages={"in": 5.0},
            branch_currents={"R1": 0.005},
            element_powers={"R1": 0.025},
        ),
        refdes_to_id={"R1": "R1", "V1": "V1"},
    )
    return ir, sim


def test_validate_drafter_disjoint_blocks_drafter_and_template_overlap(tmp_path: Path) -> None:
    img = _write_dummy_rgb(tmp_path / "img.png")

    disjoint = [
        _make_sample("s1", "train", img, drafter_id="cghd:01", template_id="tpl_a"),
        _make_sample("s2", "val", img, drafter_id="cghd:21", template_id="tpl_b"),
        _make_sample("s3", "test", img, drafter_id="cghd:23", template_id="tpl_c"),
        _make_sample("s4", "train", img, drafter_id=None, template_id=None),
        _make_sample("s5", "test", img, drafter_id=None, template_id=None),
    ]
    validate_drafter_disjoint(disjoint)

    overlapping_drafter = [
        _make_sample("s1", "train", img, drafter_id="cghd:21"),
        _make_sample("s2", "test", img, drafter_id="cghd:21"),
    ]
    with pytest.raises(DataLeakageError, match="cghd:21"):
        validate_drafter_disjoint(overlapping_drafter)

    overlapping_template = [
        _make_sample("s1", "train", img, drafter_id="syn:1", template_id="rc_lpf"),
        _make_sample("s2", "val", img, drafter_id="syn:2", template_id="rc_lpf"),
    ]
    with pytest.raises(DataLeakageError, match="rc_lpf"):
        validate_drafter_disjoint(overlapping_template)


def test_external_class_maps_preserve_rlc_and_route_active_devices_to_unsupported() -> None:
    # CGHD mappings
    assert map_external_class("cghd", "resistor") == ComponentType.RESISTOR
    assert map_external_class("cghd", "resistor.adjustable") == ComponentType.RESISTOR
    assert map_external_class("cghd", "capacitor.unpolarized") == ComponentType.CAPACITOR
    assert map_external_class("cghd", "inductor") == ComponentType.INDUCTOR
    assert map_external_class("cghd", "voltage.dc") == ComponentType.VDC
    assert map_external_class("cghd", "voltage.ac") == ComponentType.VAC
    assert map_external_class("cghd", "current.dc") == ComponentType.IDC
    assert map_external_class("cghd", "current.ac") == ComponentType.IAC
    assert map_external_class("cghd", "gnd") == ComponentType.GND
    assert map_external_class("cghd", "crossover") == ComponentType.CROSSOVER
    assert map_external_class("cghd", "junction") == ComponentType.JUNCTION
    assert map_external_class("cghd", "text") == ComponentType.TEXT

    # Digitize-HCD mappings
    assert map_external_class("digitize_hcd", "Resistor") == ComponentType.RESISTOR
    assert map_external_class("digitize_hcd", "Capacitor") == ComponentType.CAPACITOR
    assert map_external_class("digitize_hcd", "Inductor") == ComponentType.INDUCTOR
    assert map_external_class("digitize_hcd", "DC Voltage Source") == ComponentType.VDC
    assert map_external_class("digitize_hcd", "AC Voltage Source") == ComponentType.VAC
    assert map_external_class("digitize_hcd", "Ground") == ComponentType.GND
    assert map_external_class("digitize_hcd", "Wire Crossover") == ComponentType.CROSSOVER

    # Circuit1K mappings
    assert map_external_class("circuit1k", "resistor") == ComponentType.RESISTOR
    assert map_external_class("circuit1k", "capacitor") == ComponentType.CAPACITOR
    assert map_external_class("circuit1k", "inductor") == ComponentType.INDUCTOR
    assert map_external_class("circuit1k", "vdc") == ComponentType.VDC
    assert map_external_class("circuit1k", "vac") == ComponentType.VAC
    assert map_external_class("circuit1k", "idc") == ComponentType.IDC
    assert map_external_class("circuit1k", "text") == ComponentType.TEXT

    # Non-RLC active/other devices routed to UNSUPPORTED_SYMBOL across datasets
    for ds in ("cghd", "digitize_hcd", "circuit1k"):
        for unsupported in ("diode", "bjt", "mosfet", "opamp", "switch", "fuse", "mystery_part"):
            assert map_external_class(ds, unsupported) == ComponentType.UNSUPPORTED_SYMBOL


def test_export_yolo_pose_masks_keypoints_v0_when_unlabeled_and_writes_4_slots(
    tmp_path: Path,
) -> None:
    img_train = _write_dummy_rgb(tmp_path / "src" / "tr.png", width=400, height=200)
    img_val = _write_dummy_rgb(tmp_path / "src" / "va.png", width=400, height=200)

    bbox_only = _make_sample(
        "cghd:001",
        "train",
        img_train,
        dataset_name="cghd",
        drafter_id="cghd:01",
        image_size=(400, 200),
        has_keypoints=False,
        detections=[
            RawDetection(
                type=ComponentType.RESISTOR,
                bbox=(40.0, 20.0, 120.0, 60.0),
                confidence=1.0,
                keypoints=[(40.0, 40.0, 2), (120.0, 40.0, 2)],
            ),
            RawDetection(
                type=ComponentType.UNSUPPORTED_SYMBOL,
                bbox=(200.0, 100.0, 260.0, 160.0),
                confidence=1.0,
            ),
        ],
    )
    with_kpts = _make_sample(
        "dhcd_002",
        "val",
        img_val,
        dataset_name="digitize_hcd",
        drafter_id="digitize_hcd:v01",
        image_size=(400, 200),
        has_keypoints=True,
        detections=[
            RawDetection(
                type=ComponentType.VDC,
                bbox=(100.0, 40.0, 180.0, 160.0),
                confidence=1.0,
                keypoints=[(140.0, 40.0, 2), (140.0, 160.0, 2)],
            ),
        ],
    )

    out_dir = tmp_path / "yolo_out"
    yaml_path = export_yolo_pose_dataset([bbox_only, with_kpts], out_dir)
    assert yaml_path == out_dir / "dataset.yaml"
    assert yaml_path.is_file()

    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert cfg["kpt_shape"] == [4, 3]
    assert cfg["train"] == "images/train"
    assert cfg["val"] == "images/val"
    assert "test" not in cfg
    assert len(cfg["names"]) == 12
    for cid in range(12):
        assert cfg["names"][cid] == CLASS_ID_TO_TYPE[cid].value

    # Bbox-only sample: every line has 17 tokens and all 4 keypoint vis flags == 0
    tr_label = (out_dir / "labels" / "train" / "cghd_001.txt").read_text(encoding="utf-8")
    tr_lines = [line.strip() for line in tr_label.splitlines() if line.strip()]
    assert len(tr_lines) == 2
    for line in tr_lines:
        toks = line.split()
        assert len(toks) == 17
        for slot in range(4):
            kx = float(toks[5 + slot * 3])
            ky = float(toks[6 + slot * 3])
            v = int(toks[7 + slot * 3])
            assert kx == 0.0 and ky == 0.0 and v == 0
        for coord in toks[1:5]:
            assert 0.0 <= float(coord) <= 1.0
    assert int(tr_lines[1].split()[0]) == 11

    # Keypoint-labeled sample: 2 visible keypoints + 2 padded v=0 slots, normalized coords
    va_label = (out_dir / "labels" / "val" / "dhcd_002.txt").read_text(encoding="utf-8")
    va_toks = va_label.strip().split()
    assert len(va_toks) == 17
    assert int(va_toks[0]) == 3  # VDC
    assert float(va_toks[5]) == pytest.approx(140.0 / 400.0, abs=1e-5)
    assert float(va_toks[6]) == pytest.approx(40.0 / 200.0, abs=1e-5)
    assert int(va_toks[7]) == 2
    assert float(va_toks[8]) == pytest.approx(140.0 / 400.0, abs=1e-5)
    assert float(va_toks[9]) == pytest.approx(160.0 / 200.0, abs=1e-5)
    assert int(va_toks[10]) == 2
    assert int(va_toks[13]) == 0
    assert int(va_toks[16]) == 0


def test_exporters_reject_leakage(tmp_path: Path) -> None:
    img = _write_dummy_rgb(tmp_path / "img.png")
    mask = _write_dummy_mask(tmp_path / "mask.png")
    leaked = [
        _make_sample(
            "a",
            "train",
            img,
            drafter_id="d1",
            wire_mask_path=mask,
            texts=[TextDetection(raw_text="10k", bbox=(10.0, 10.0, 60.0, 30.0))],
        ),
        _make_sample("b", "test", img, drafter_id="d1", wire_mask_path=mask),
    ]
    for fn in (
        export_yolo_pose_dataset,
        export_unet_wire_dataset,
        export_ocr_crops_dataset,
        export_eval_manifest,
    ):
        with pytest.raises(DataLeakageError):
            fn(leaked, tmp_path / fn.__name__)


def test_export_unet_ocr_and_eval_manifest_layouts(tmp_path: Path) -> None:
    img = _write_dummy_rgb(tmp_path / "src" / "s1.png", width=320, height=240)
    mask = _write_dummy_mask(tmp_path / "src" / "s1_mask.png", width=320, height=240)
    ir, sim = _sample_ir_and_sim()

    s1 = _make_sample(
        "s1",
        "train",
        img,
        dataset_name="synthetic",
        drafter_id="syn:1",
        template_id="tpl_div",
        image_size=(320, 240),
        detections=[
            RawDetection(
                type=ComponentType.RESISTOR,
                bbox=(50.0, 80.0, 150.0, 120.0),
                keypoints=[(50.0, 100.0, 2), (150.0, 100.0, 2)],
            )
        ],
        texts=[
            TextDetection(raw_text="10kΩ", bbox=(60.0, 40.0, 140.0, 70.0), confidence=0.95),
            TextDetection(raw_text="", bbox=(10.0, 10.0, 50.0, 30.0)),
            TextDetection(raw_text="tiny", bbox=(10.0, 10.0, 11.0, 20.0)),
        ],
        wire_mask_path=mask,
        has_keypoints=True,
        ground_truth_ir=ir,
        ground_truth_sim=sim,
        caveats=["demo_caveat"],
    )
    s_no_mask = _make_sample("s2", "val", img, drafter_id="syn:2", template_id="tpl_rc")

    # U-Net++ exporter
    unet_manifest_path = export_unet_wire_dataset([s1, s_no_mask], tmp_path / "unet")
    assert unet_manifest_path == tmp_path / "unet" / "manifest.json"
    unet_data = json.loads(unet_manifest_path.read_text(encoding="utf-8"))
    assert len(unet_data["splits"]["train"]) == 1
    assert len(unet_data["splits"]["val"]) == 0
    rec = unet_data["splits"]["train"][0]
    assert (tmp_path / "unet" / rec["image"]).exists()
    assert (tmp_path / "unet" / rec["mask"]).exists()

    # OCR crops exporter
    ocr_manifest_path = export_ocr_crops_dataset([s1, s_no_mask], tmp_path / "ocr")
    assert ocr_manifest_path == tmp_path / "ocr" / "manifest.json"
    ocr_data = json.loads(ocr_manifest_path.read_text(encoding="utf-8"))
    assert ocr_data["charset"] == list(ENGINEERING_CHARSET)
    lines = [
        json.loads(line)
        for line in (tmp_path / "ocr" / "labels" / "train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(lines) == 1
    assert lines[0]["text"] == "10kΩ"
    assert lines[0]["sample_id"] == "s1"
    assert lines[0]["dataset_name"] == "synthetic"
    assert (tmp_path / "ocr" / lines[0]["image"]).is_file()

    # Eval manifest exporter (both directory and .json file forms)
    eval_path = export_eval_manifest([s1], tmp_path / "eval_out")
    assert eval_path == tmp_path / "eval_out" / "eval_manifest.json"
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    assert eval_data["caveats"] == ["demo_caveat"]
    assert len(eval_data["samples"]) == 1
    entry = eval_data["samples"][0]
    assert entry["sample_id"] == "s1"
    assert entry["ground_truth_ir"]["components"][0]["refdes"] == "V1"
    assert entry["ground_truth_sim"]["dc_op"]["node_voltages"]["in"] == 5.0
    assert entry["detections"][0]["type"] == "resistor"
    assert entry["texts"][0]["raw_text"] == "10kΩ"

    custom_json = tmp_path / "custom" / "my_eval.json"
    assert export_eval_manifest([s1], custom_json) == custom_json
    assert custom_json.is_file()


def test_export_ocr_crops_accepts_space_and_flags_non_charset_whitespace(tmp_path: Path) -> None:
    img = _write_dummy_rgb(tmp_path / "ocr_ws.png", width=200, height=120)
    sample = _make_sample(
        "s_ws",
        "train",
        img,
        drafter_id="syn:ws",
        template_id="tpl_ws",
        image_size=(200, 120),
        texts=[
            TextDetection(raw_text="1V AC", bbox=(10.0, 10.0, 100.0, 40.0), confidence=0.99),
            TextDetection(raw_text="5V\tDC", bbox=(10.0, 50.0, 100.0, 80.0), confidence=0.99),
        ],
    )
    ocr_manifest_path = export_ocr_crops_dataset([sample], tmp_path / "ocr_ws")
    ocr_data = json.loads(ocr_manifest_path.read_text(encoding="utf-8"))
    assert " " not in ocr_data["out_of_charset_chars"]
    assert "\t" in ocr_data["out_of_charset_chars"]


def test_camera_degradation_preserves_geometry_alignment() -> None:
    h, w = 360, 480
    image_rgb = np.full((h, w, 3), 252, dtype=np.uint8)
    wire_mask = np.zeros((h, w), dtype=np.uint8)

    # Draw a bold dark wire cross centered at (240, 180)
    cx, cy = 240, 180
    wire_mask[cy - 2 : cy + 3, 100:380] = 1
    wire_mask[80:280, cx - 2 : cx + 3] = 1
    image_rgb[wire_mask > 0] = (15, 15, 15)

    detections = [
        RawDetection(
            type=ComponentType.CROSSOVER,
            bbox=(210.0, 150.0, 270.0, 210.0),
            confidence=1.0,
            keypoints=[
                (140.0, float(cy), 2),
                (340.0, float(cy), 2),
                (float(cx), 110.0, 2),
                (float(cx), 250.0, 2),
            ],
        )
    ]
    texts = [TextDetection(raw_text="100Ω", bbox=(120.0, 120.0, 190.0, 155.0), confidence=1.0)]

    aug = CameraDegradationAugmenter(seed=42)
    result = aug.apply(image_rgb, wire_mask=wire_mask, detections=detections, texts=texts)

    assert result.image_rgb.shape == image_rgb.shape
    assert result.image_rgb.dtype == np.uint8
    assert result.wire_mask is not None
    assert result.wire_mask.shape == wire_mask.shape
    assert set(np.unique(result.wire_mask)).issubset({0, 1})
    assert result.homography.shape == (3, 3)

    # Photometric degradation must visibly modify the image
    mean_abs_diff = float(
        np.mean(np.abs(result.image_rgb.astype(np.float32) - image_rgb.astype(np.float32)))
    )
    assert mean_abs_diff > 5.0

    # Every visible transformed keypoint must lie within <= 2.5 px of the warped wire mask
    ys, xs = np.nonzero(result.wire_mask > 0)
    assert len(xs) > 0
    assert len(result.detections) == 1
    for kx, ky, vis in result.detections[0].keypoints:
        assert vis == 2
        min_dist = float(np.min(np.hypot(xs - kx, ys - ky)))
        assert min_dist <= 2.5, f"Keypoint ({kx:.2f}, {ky:.2f}) drifted {min_dist:.2f} px"

    assert len(result.texts) == 1
    assert result.texts[0].raw_text == "100Ω"
    tx1, ty1, tx2, ty2 = result.texts[0].bbox
    assert 0.0 <= tx1 < tx2 <= float(w)
    assert 0.0 <= ty1 < ty2 <= float(h)

    # Determinism check for identical seed
    result_repeat = CameraDegradationAugmenter(seed=42).apply(
        image_rgb, wire_mask=wire_mask, detections=detections, texts=texts
    )
    np.testing.assert_array_equal(result.homography, result_repeat.homography)
    np.testing.assert_array_equal(result.image_rgb, result_repeat.image_rgb)
    np.testing.assert_array_equal(result.wire_mask, result_repeat.wire_mask)


def test_camera_degradation_masks_keypoints_projected_out_of_bounds() -> None:
    h, w = 200, 200
    image_rgb = np.full((h, w, 3), 250, dtype=np.uint8)
    detections = [
        RawDetection(
            type=ComponentType.RESISTOR,
            bbox=(0.0, 0.0, 40.0, 40.0),
            keypoints=[(-30.0, -30.0, 2), (20.0, 20.0, 2), (0.0, 0.0, 0)],
        )
    ]
    aug = CameraDegradationAugmenter(seed=7)
    result = aug.apply(image_rgb, detections=detections)
    assert len(result.detections) == 1
    kpts = result.detections[0].keypoints
    assert kpts[0][2] == 0
    assert kpts[2] == (0.0, 0.0, 0)


def test_export_eval_manifest_distinguishes_unlabeled_null_from_annotated_empty(
    tmp_path: Path,
) -> None:
    img = _write_dummy_rgb(tmp_path / "img.png")

    unlabeled = HarmonizedSample(
        sample_id="wire_only",
        dataset_name="cghd",
        split="val",
        drafter_id="cghd:21",
        template_id=None,
        image_path=img,
        image_size=(320, 240),
        detections=[],
        texts=[],
    )
    explicit_empty = HarmonizedSample(
        sample_id="blank_annotated",
        dataset_name="cghd",
        split="val",
        drafter_id="cghd:22",
        template_id=None,
        image_path=img,
        image_size=(320, 240),
        detections=[],
        texts=[],
        has_detections=True,
        has_texts=True,
    )
    forced_null = HarmonizedSample(
        sample_id="forced_null",
        dataset_name="cghd",
        split="test",
        drafter_id="cghd:23",
        template_id=None,
        image_path=img,
        image_size=(320, 240),
        detections=[RawDetection(type=ComponentType.RESISTOR, bbox=(10.0, 10.0, 50.0, 30.0))],
        texts=[TextDetection(raw_text="10k", bbox=(10.0, 35.0, 45.0, 55.0))],
        has_detections=False,
        has_texts=False,
    )
    populated = HarmonizedSample(
        sample_id="populated",
        dataset_name="synthetic",
        split="test",
        drafter_id="syn:1",
        template_id="tpl_1",
        image_path=img,
        image_size=(320, 240),
        detections=[RawDetection(type=ComponentType.RESISTOR, bbox=(10.0, 10.0, 50.0, 30.0))],
        texts=[TextDetection(raw_text="10k", bbox=(10.0, 35.0, 45.0, 55.0))],
    )

    manifest_path = export_eval_manifest(
        [unlabeled, explicit_empty, forced_null, populated], tmp_path / "eval_manifest.json"
    )
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {entry["sample_id"]: entry for entry in data["samples"]}

    assert by_id["wire_only"]["detections"] is None
    assert by_id["wire_only"]["texts"] is None

    assert by_id["blank_annotated"]["detections"] == []
    assert by_id["blank_annotated"]["texts"] == []

    assert by_id["forced_null"]["detections"] is None
    assert by_id["forced_null"]["texts"] is None

    assert len(by_id["populated"]["detections"]) == 1
    assert by_id["populated"]["detections"][0]["type"] == "resistor"
    assert len(by_id["populated"]["texts"]) == 1
    assert by_id["populated"]["texts"][0]["raw_text"] == "10k"
