"""TDD tests for Track D (D0-D6) detector training, ONNX runtime, evaluator, and Colab notebook."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from ink2sim.domain.registry import CLASS_ID_TO_TYPE, REGISTRY, ComponentType


def _write_mini_cghd(raw_dir: Path) -> Path:
    img_dir = raw_dir / "images"
    ann_dir = raw_dir / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        (
            "C1_D1_P1",
            [
                ("resistor", 40, 40, 120, 90),
                ("text", 50, 10, 100, 35),
                ("diode.light_emitting", 140, 40, 200, 100),
                ("transistor.fet", 210, 40, 270, 110),
                ("operational_amplifier", 40, 140, 120, 220),
                ("switch", 140, 140, 210, 190),
                ("probe.voltage", 220, 140, 270, 200),
                ("lamp", 280, 140, 330, 200),
            ],
        ),
        (
            "C21_D1_P1",
            [
                ("capacitor.unpolarized", 50, 50, 110, 120),
                ("diode.zener", 150, 50, 220, 110),
                ("unknown_future_ic", 240, 50, 310, 120),
            ],
        ),
    ]
    for stem, objs in specs:
        Image.fromarray(np.full((360, 360, 3), 245, dtype=np.uint8), mode="RGB").save(
            img_dir / f"{stem}.png"
        )
        obj_xml = "\n".join(
            f"""  <object>
    <name>{name}</name>
    <bndbox>
      <xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax>
    </bndbox>
  </object>"""
            for name, x1, y1, x2, y2 in objs
        )
        xml_text = f"""<annotation>
  <filename>{stem}.png</filename>
  <size><width>360</width><height>360</height><depth>3</depth></size>
{obj_xml}
</annotation>
"""
        (ann_dir / f"{stem}.xml").write_text(xml_text, encoding="utf-8")
    return raw_dir


def test_d4_aux17_class_mapping_preserves_canonical_rlc_and_splits_unsupported() -> None:
    from training.datasets.schema import (
        AUX17_CLASS_NAMES,
        AUX17_TO_CANONICAL_CLASS_ID,
        AUX17_UNSUPPORTED_CLASS_IDS,
        map_external_class,
        map_external_class_aux17,
    )

    assert len(AUX17_CLASS_NAMES) == 17
    assert list(AUX17_CLASS_NAMES[:11]) == [CLASS_ID_TO_TYPE[i].value for i in range(11)]
    assert tuple(AUX17_CLASS_NAMES[11:]) == (
        "diode",
        "transistor",
        "opamp_ic",
        "switch_relay",
        "meter_probe",
        "other_unsupported",
    )
    assert AUX17_UNSUPPORTED_CLASS_IDS == (11, 12, 13, 14, 15, 16)
    for i in range(11):
        assert AUX17_TO_CANONICAL_CLASS_ID[i] == i
    for i in range(11, 17):
        assert AUX17_TO_CANONICAL_CLASS_ID[i] == REGISTRY[ComponentType.UNSUPPORTED_SYMBOL].class_id

    # Simulatable & structural classes must stay identical to canonical mapping.
    for ds, label in (
        ("cghd", "resistor"),
        ("cghd", "inductor.ferrite"),
        ("cghd", "capacitor.polarized"),
        ("cghd", "voltage.dc"),
        ("cghd", "voltage.ac"),
        ("cghd", "current.dc"),
        ("cghd", "current.ac"),
        ("cghd", "ground"),
        ("cghd", "text"),
        ("cghd", "junction"),
        ("cghd", "crossover"),
        ("digitize_hcd", "dc voltage source"),
        ("circuit1k", "resistor"),
    ):
        canon = map_external_class(ds, label)
        assert canon != ComponentType.UNSUPPORTED_SYMBOL
        assert map_external_class_aux17(ds, label) == REGISTRY[canon].class_id

    # Fine-grained unsupported buckets: 11..16
    assert map_external_class_aux17("cghd", "diode.zener") == 11
    assert map_external_class_aux17("digitize_hcd", "led") == 11
    assert map_external_class_aux17("cghd", "transistor.bjt") == 12
    assert map_external_class_aux17("digitize_hcd", "mosfet_n") == 12
    assert map_external_class_aux17("cghd", "operational_amplifier") == 13
    assert map_external_class_aux17("cghd", "integrated_circuit.ne555") == 13
    assert map_external_class_aux17("cghd", "nand") == 13
    assert map_external_class_aux17("cghd", "switch") == 14
    assert map_external_class_aux17("cghd", "relay") == 14
    assert map_external_class_aux17("cghd", "transformer") == 14
    assert map_external_class_aux17("cghd", "probe.voltage") == 15
    assert map_external_class_aux17("digitize_hcd", "voltmeter") == 15
    assert map_external_class_aux17("digitize_hcd", "dependent voltage source") == 15
    assert map_external_class_aux17("cghd", "lamp") == 16
    assert map_external_class_aux17("cghd", "completely_unknown_symbol_xyz") == 16


def test_d4_cghd_raw_labels_and_yolo_detect_exporter_12_vs_17(tmp_path: Path) -> None:
    from training.datasets.cghd import harmonize_cghd
    from training.datasets.prepare_all import prepare_all
    from training.datasets.schema import export_yolo_detect_dataset

    cghd_dir = _write_mini_cghd(tmp_path / "cghd_raw")
    samples = harmonize_cghd(cghd_dir)
    assert len(samples) == 2

    train_s = next(s for s in samples if s.split == "train")
    val_s = next(s for s in samples if s.split == "val")
    assert train_s.raw_detection_labels is not None
    assert len(train_s.raw_detection_labels) == len(train_s.detections) == 8
    assert [d.type for d in train_s.detections].count(ComponentType.UNSUPPORTED_SYMBOL) == 6
    assert val_s.raw_detection_labels == [
        "capacitor.unpolarized",
        "diode.zener",
        "unknown_future_ic",
    ]

    # Export canonical 12-class detect-only dataset (no kpt_shape, 5-column labels).
    yaml_12 = export_yolo_detect_dataset(samples, tmp_path / "det_12", taxonomy_mode="canonical_12")
    cfg_12 = yaml.safe_load(yaml_12.read_text(encoding="utf-8"))
    assert "kpt_shape" not in cfg_12
    assert len(cfg_12["names"]) == 12
    train_lbl_12 = (tmp_path / "det_12" / "labels" / "train" / "cghd_C1_D1_P1.txt").read_text(
        encoding="utf-8"
    )
    lines_12 = train_lbl_12.strip().splitlines()
    assert len(lines_12) == 8
    assert all(len(ln.split()) == 5 for ln in lines_12)
    cls_ids_12 = [int(ln.split()[0]) for ln in lines_12]
    assert cls_ids_12 == [0, 8, 11, 11, 11, 11, 11, 11]

    # Export aux-17 detect-only dataset (17 names, fine-grained unsupported IDs 11..16).
    yaml_17 = export_yolo_detect_dataset(samples, tmp_path / "det_17", taxonomy_mode="aux_17")
    cfg_17 = yaml.safe_load(yaml_17.read_text(encoding="utf-8"))
    assert "kpt_shape" not in cfg_17
    assert len(cfg_17["names"]) == 17
    train_lbl_17 = (tmp_path / "det_17" / "labels" / "train" / "cghd_C1_D1_P1.txt").read_text(
        encoding="utf-8"
    )
    lines_17 = train_lbl_17.strip().splitlines()
    assert len(lines_17) == 8
    assert all(len(ln.split()) == 5 for ln in lines_17)
    cls_ids_17 = [int(ln.split()[0]) for ln in lines_17]
    assert cls_ids_17 == [0, 8, 11, 12, 13, 14, 15, 16]

    val_lbl_17 = (tmp_path / "det_17" / "labels" / "val" / "cghd_C21_D1_P1.txt").read_text(
        encoding="utf-8"
    )
    assert [int(ln.split()[0]) for ln in val_lbl_17.strip().splitlines()] == [2, 11, 16]

    # prepare_all must emit per-dataset val manifests + optional yolo_det exports.
    prep_out = tmp_path / "prep"
    summary = prepare_all(
        prep_out,
        cghd_dir=cghd_dir,
        synthetic_train=2,
        synthetic_val=2,
        synthetic_test=0,
        seed=42,
        export_yolo_detect=True,
        export_yolo_detect_aux17=True,
    )
    assert (prep_out / "eval_manifests" / "cghd_val.json").is_file()
    assert (prep_out / "eval_manifests" / "synthetic_degraded_val.json").is_file()
    assert "cghd_val" in summary["exports"]["eval_manifests"]
    assert "synthetic_degraded_val" in summary["exports"]["eval_manifests"]
    assert Path(summary["exports"]["yolo_det"]).is_file()
    assert Path(summary["exports"]["yolo_det_aux17"]).is_file()


def _make_norm_img(rgb_u8: np.ndarray):
    from ink2sim.ports.stages import NormalizedImage

    gray = np.ascontiguousarray(np.mean(rgb_u8, axis=2).astype(np.uint8))
    return NormalizedImage(
        rgb_u8=np.ascontiguousarray(rgb_u8, dtype=np.uint8),
        gray_u8=gray,
        original_size=(int(rgb_u8.shape[0]), int(rgb_u8.shape[1])),
        scale_factor=1.0,
        exif_applied=False,
    )


def _const_onnx_bytes(output_array: np.ndarray, *, input_shape: list[int | str]) -> bytes:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    arr = np.ascontiguousarray(output_array, dtype=np.float32)
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, input_shape)
    out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(arr.shape))
    node = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["output0"],
        value=numpy_helper.from_array(arr, name="c_out"),
    )
    model = helper.make_model(
        helper.make_graph([node], "const_det", [inp], [out]),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _batched_const_heatmap_onnx_bytes(crop_size: int = 320, hm_size: int = 80) -> bytes:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    yy, xx = np.meshgrid(
        np.arange(hm_size, dtype=np.float32),
        np.arange(hm_size, dtype=np.float32),
        indexing="ij",
    )
    peaks = [(12.0, 40.0), (68.0, 40.0), (40.0, 12.0), (40.0, 68.0)]
    hm = np.stack(
        [
            0.95 * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2.0 * 2.0 * 2.0))
            for px, py in peaks
        ],
        axis=0,
    ).astype(np.float32)[None, ...]

    inp = helper.make_tensor_value_info(
        "crops", TensorProto.FLOAT, ["batch", 3, crop_size, crop_size]
    )
    out = helper.make_tensor_value_info(
        "heatmaps", TensorProto.FLOAT, ["batch", 4, hm_size, hm_size]
    )
    in_shape = helper.make_node("Shape", ["crops"], ["in_shape"])
    idx0 = numpy_helper.from_array(np.array([0], dtype=np.int64), name="idx0")
    gather = helper.make_node("Gather", ["in_shape", "idx0"], ["b_dim"], axis=0)
    chw = numpy_helper.from_array(np.array([4, hm_size, hm_size], dtype=np.int64), name="chw")
    concat = helper.make_node("Concat", ["b_dim", "chw"], ["t_shape"], axis=0)
    base_hm = numpy_helper.from_array(hm, name="base_hm")
    expand = helper.make_node("Expand", ["base_hm", "t_shape"], ["heatmaps"])
    model = helper.make_model(
        helper.make_graph(
            [in_shape, gather, concat, expand],
            "const_hm",
            [inp],
            [out],
            initializer=[idx0, chw, base_hm],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model.SerializeToString()


def test_d2_end2end_det_and_raw_det_with_crop_port_head_refiner() -> None:
    import onnxruntime as ort
    import pytest

    from ink2sim.stages.detect import CropPortHeadRefiner, YoloPoseDetector, letterbox_rgb

    rgb = np.full((600, 1024, 3), 245, dtype=np.uint8)
    _, scale, (pad_x, pad_y) = letterbox_rgb(rgb, target_size=1024)

    def to_lb(x: float, y: float) -> tuple[float, float]:
        return (x * scale + pad_x, y * scale + pad_y)

    r_cls = float(REGISTRY[ComponentType.RESISTOR].class_id)
    vdc_cls = float(REGISTRY[ComponentType.VDC].class_id)
    xo_cls = float(REGISTRY[ComponentType.CROSSOVER].class_id)
    txt_cls = float(REGISTRY[ComponentType.TEXT].class_id)
    unsup_cls = float(REGISTRY[ComponentType.UNSUPPORTED_SYMBOL].class_id)
    preds = np.array(
        [
            [*to_lb(100, 100), *to_lb(220, 160), 0.91, r_cls],
            [*to_lb(300, 120), *to_lb(380, 240), 0.87, vdc_cls],
            [*to_lb(500, 200), *to_lb(580, 280), 0.82, xo_cls],
            [*to_lb(110, 60), *to_lb(190, 90), 0.79, txt_cls],
            [*to_lb(700, 250), *to_lb(800, 350), 0.74, unsup_cls],
            [*to_lb(10, 10), *to_lb(40, 40), 0.12, r_cls],
        ],
        dtype=np.float32,
    )[None, ...]

    det_sess = ort.InferenceSession(
        _const_onnx_bytes(preds, input_shape=[1, 3, 1024, 1024]),
        providers=["CPUExecutionProvider"],
    )
    hm_sess = ort.InferenceSession(
        _batched_const_heatmap_onnx_bytes(), providers=["CPUExecutionProvider"]
    )
    refiner = CropPortHeadRefiner(
        session=hm_sess, crop_size=320, pad_scale=1.1, peak_threshold=0.25
    )

    # Without port_refiner -> boxes exact, keypoints empty.
    det_only = YoloPoseDetector(session=det_sess, imgsz=1024, output_format="end2end_det")
    raw_dets = det_only.detect(_make_norm_img(rgb))
    assert len(raw_dets) == 5
    by_t = {d.type: d for d in raw_dets}
    assert by_t[ComponentType.RESISTOR].bbox == pytest.approx((100, 100, 220, 160), abs=1e-3)
    assert all(d.keypoints == [] for d in raw_dets)

    # With CropPortHeadRefiner -> eligible components & crossovers get refined keypoints.
    det_refined = YoloPoseDetector(
        session=det_sess, imgsz=1024, output_format="end2end_det", port_refiner=refiner
    )
    refined = det_refined.detect(_make_norm_img(rgb))
    ref_by_t = {d.type: d for d in refined}
    assert len(ref_by_t[ComponentType.RESISTOR].keypoints) == 2
    assert len(ref_by_t[ComponentType.VDC].keypoints) == 2
    assert len(ref_by_t[ComponentType.CROSSOVER].keypoints) == 4
    assert ref_by_t[ComponentType.TEXT].keypoints == []
    assert ref_by_t[ComponentType.UNSUPPORTED_SYMBOL].keypoints == []

    # Raw detection format [1, 4 + 12, M] with class-aware NMS.
    sq = np.full((512, 512, 3), 245, dtype=np.uint8)
    raw = np.zeros((1, 16, 3), dtype=np.float32)
    r_id = REGISTRY[ComponentType.RESISTOR].class_id
    c_id = REGISTRY[ComponentType.CAPACITOR].class_id
    raw[0, :4, 0] = [150.0, 150.0, 100.0, 60.0]
    raw[0, 4 + r_id, 0] = 0.60
    raw[0, :4, 1] = [152.0, 151.0, 100.0, 60.0]
    raw[0, 4 + r_id, 1] = 0.90  # overlaps anchor 0 -> wins NMS
    raw[0, :4, 2] = [340.0, 300.0, 80.0, 60.0]
    raw[0, 4 + c_id, 2] = 0.85
    raw_sess = ort.InferenceSession(
        _const_onnx_bytes(raw, input_shape=[1, 3, 512, 512]),
        providers=["CPUExecutionProvider"],
    )
    raw_detector = YoloPoseDetector(session=raw_sess, imgsz=512, output_format="raw_det")
    raw_out = raw_detector.detect(_make_norm_img(sq))
    assert len(raw_out) == 2
    assert raw_out[0].type == ComponentType.RESISTOR
    assert raw_out[0].confidence == pytest.approx(0.90, abs=1e-5)
    assert raw_out[1].type == ComponentType.CAPACITOR


def test_d3_rtdetr_det_uses_stretch_resize_and_normalized_cxcywh() -> None:
    import pytest

    from ink2sim.stages.detect import YoloPoseDetector

    # Non-square image (H=600, W=1000) filled with distinct bright paper (240) so letterbox
    # gray bars (114) would be caught immediately if accidentally applied.
    rgb = np.full((600, 1000, 3), 240, dtype=np.uint8)
    seen_inputs: list[np.ndarray] = []

    class _FakeRtDetrSession:
        def get_inputs(self):
            class _Inp:
                name = "images"

            return [_Inp()]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _out_names, feed):
            tensor = feed["images"]
            seen_inputs.append(tensor.copy())
            # Normalized [cx, cy, w, h, score, cls_id]
            ind_cls = float(REGISTRY[ComponentType.INDUCTOR].class_id)
            txt_cls = float(REGISTRY[ComponentType.TEXT].class_id)
            out = np.array(
                [
                    [0.25, 0.50, 0.20, 0.20, 0.93, ind_cls],
                    [0.80, 0.25, 0.10, 0.10, 0.85, txt_cls],
                ],
                dtype=np.float32,
            )[None, ...]
            return [out]

    detector = YoloPoseDetector(
        session=_FakeRtDetrSession(),
        imgsz=640,
        output_format="rtdetr_det",
    )
    dets = detector.detect(_make_norm_img(rgb))
    assert len(seen_inputs) == 1
    assert seen_inputs[0].shape == (1, 3, 640, 640)
    # No 114/255 gray letterbox border! All pixels must stay near 240/255.
    assert float(seen_inputs[0].min()) > 0.90

    assert len(dets) == 2
    assert dets[0].type == ComponentType.INDUCTOR
    assert dets[0].bbox == pytest.approx((150.0, 240.0, 350.0, 360.0), abs=1e-2)
    assert dets[1].type == ComponentType.TEXT
    assert dets[1].bbox == pytest.approx((750.0, 120.0, 850.0, 180.0), abs=1e-2)


def test_d4_aux17_class_remap_collapses_to_unsupported_and_preserves_refusal() -> None:
    import onnxruntime as ort
    from training.datasets.schema import AUX17_TO_CANONICAL_CLASS_ID

    from ink2sim.stages.detect import YoloPoseDetector

    rgb = np.full((512, 512, 3), 245, dtype=np.uint8)
    # Overlapping resistor (cls 0, conf 0.95) and auxiliary diode (cls 11, conf 0.70)
    # plus transistor (cls 12), opamp_ic (cls 13), other_unsupported (cls 16).
    preds = np.array(
        [
            [100.0, 100.0, 200.0, 180.0, 0.95, 0.0],
            [102.0, 101.0, 198.0, 179.0, 0.70, 11.0],
            [260.0, 100.0, 340.0, 180.0, 0.85, 12.0],
            [260.0, 260.0, 360.0, 340.0, 0.82, 13.0],
            [60.0, 300.0, 140.0, 380.0, 0.76, 16.0],
        ],
        dtype=np.float32,
    )[None, ...]
    sess = ort.InferenceSession(
        _const_onnx_bytes(preds, input_shape=[1, 3, 512, 512]),
        providers=["CPUExecutionProvider"],
    )
    detector = YoloPoseDetector(
        session=sess,
        imgsz=512,
        output_format="end2end_det",
        component_nms_iou=0.55,
        class_id_remap=AUX17_TO_CANONICAL_CLASS_ID,
        num_raw_classes=17,
    )
    dets = detector.detect(_make_norm_img(rgb))
    assert len(dets) == 5
    types = [d.type for d in dets]
    assert types.count(ComponentType.RESISTOR) == 1
    # Refusal > Silent Substitution: higher-confidence resistor must NOT suppress aux diode!
    assert types.count(ComponentType.UNSUPPORTED_SYMBOL) == 4

    # Also test raw_det with 17 classes ([1, 4 + 17, M]).
    raw17 = np.zeros((1, 21, 2), dtype=np.float32)
    raw17[0, :4, 0] = [150.0, 150.0, 80.0, 60.0]
    raw17[0, 4 + 14, 0] = 0.88  # switch_relay -> unsupported_symbol
    raw17[0, :4, 1] = [320.0, 300.0, 90.0, 60.0]
    raw17[0, 4 + 2, 1] = 0.91  # capacitor
    raw_sess = ort.InferenceSession(
        _const_onnx_bytes(raw17, input_shape=[1, 3, 512, 512]),
        providers=["CPUExecutionProvider"],
    )
    raw_det = YoloPoseDetector(
        session=raw_sess,
        imgsz=512,
        output_format="raw_det",
        class_id_remap=AUX17_TO_CANONICAL_CLASS_ID,
        num_raw_classes=17,
    )
    out17 = raw_det.detect(_make_norm_img(rgb))
    assert {d.type for d in out17} == {ComponentType.CAPACITOR, ComponentType.UNSUPPORTED_SYMBOL}


def test_d6_sahi_2x2_tiling_and_wbf_fuses_small_objects_and_preserves_refusal() -> None:
    from ink2sim.stages.detect import YoloPoseDetector

    # Encode pixel coordinates in RGB channels so the stub session knows which crop it received.
    h, w = 1600, 2000
    rgb = np.full((h, w, 3), 240, dtype=np.uint8)
    # Mark distinct corner patches so stub distinguishes full image vs 4 tiles.
    rgb[0:40, 0:40] = (10, 20, 30)  # top-left marker
    rgb[h - 40 : h, w - 40 : w] = (30, 20, 10)  # bottom-right marker

    call_count = 0

    class _TilingStubSession:
        def get_inputs(self):
            class _Inp:
                name = "images"

            return [_Inp()]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _out_names, feed):
            nonlocal call_count
            call_count += 1
            x = feed["images"][0]  # (3, imgsz, imgsz)
            imgsz = x.shape[1]
            # Full image (2000x1600) letterboxed into 1024 has top/bottom gray bars;
            # tiles (~1250x1000) also have slightly different markers; use call_count:
            # call 1 = full image, calls 2..5 = TL, TR, BL, BR tiles.
            if call_count == 1:
                # Full image detects large resistor near TL (200..400, 200..300) -> scale=1024/2000
                scale = imgsz / float(w)
                pad_y = (imgsz - round(h * scale)) // 2
                rows = [
                    [
                        200 * scale,
                        200 * scale + pad_y,
                        400 * scale,
                        300 * scale + pad_y,
                        0.88,
                        float(REGISTRY[ComponentType.RESISTOR].class_id),
                    ]
                ]
            elif call_count == 2:
                # Top-left tile: recovers tiny junction at (120..150, 120..150),
                # slightly shifted resistor box, PLUS overlapping capacitor & unsupported_symbol!
                tile_w = 1250.0  # approx for 2x2 overlap=0.25 on 2000px
                tile_h = 1000.0
                scale = min(imgsz / tile_w, imgsz / tile_h)
                pad_x = (imgsz - round(tile_w * scale)) // 2
                pad_y = (imgsz - round(tile_h * scale)) // 2
                rows = [
                    [
                        120 * scale + pad_x,
                        120 * scale + pad_y,
                        150 * scale + pad_x,
                        150 * scale + pad_y,
                        0.75,
                        float(REGISTRY[ComponentType.JUNCTION].class_id),
                    ],
                    [
                        208 * scale + pad_x,
                        204 * scale + pad_y,
                        408 * scale + pad_x,
                        304 * scale + pad_y,
                        0.82,
                        float(REGISTRY[ComponentType.RESISTOR].class_id),
                    ],
                    [
                        500 * scale + pad_x,
                        400 * scale + pad_y,
                        620 * scale + pad_x,
                        480 * scale + pad_y,
                        0.92,
                        float(REGISTRY[ComponentType.CAPACITOR].class_id),
                    ],
                    [
                        502 * scale + pad_x,
                        402 * scale + pad_y,
                        618 * scale + pad_x,
                        478 * scale + pad_y,
                        0.72,
                        float(REGISTRY[ComponentType.UNSUPPORTED_SYMBOL].class_id),
                    ],
                ]
            elif call_count == 5:
                # Bottom-right tile recovers small text box near local (400..480, 400..440).
                rows = [
                    [
                        300.0,
                        300.0,
                        380.0,
                        340.0,
                        0.80,
                        float(REGISTRY[ComponentType.TEXT].class_id),
                    ]
                ]
            else:
                rows = []
            arr = (
                np.asarray(rows, dtype=np.float32)[None, ...]
                if rows
                else np.zeros((1, 0, 6), dtype=np.float32)
            )
            return [arr]

    detector = YoloPoseDetector(
        session=_TilingStubSession(),
        imgsz=1024,
        output_format="end2end_det",
        component_nms_iou=0.55,
        tiling_enabled=True,
        tiling_overlap=0.25,
        tiling_min_dim=1600,
        wbf_iou_threshold=0.55,
    )
    dets = detector.detect(_make_norm_img(rgb))
    assert call_count == 5  # 1 full + 2x2 tiles

    types = [d.type for d in dets]
    # Single WBF-fused resistor (not duplicated!), recovered tiny junction & text,
    # and BOTH capacitor + unsupported_symbol preserved (Refusal > Silent Substitution).
    assert types.count(ComponentType.RESISTOR) == 1
    assert types.count(ComponentType.JUNCTION) == 1
    assert types.count(ComponentType.TEXT) == 1
    assert types.count(ComponentType.CAPACITOR) == 1
    assert types.count(ComponentType.UNSUPPORTED_SYMBOL) == 1

    # Below tiling_min_dim (800x600 < 1600), tiling must NOT trigger (only 1 call).
    call_count = 0
    small_rgb = np.full((600, 800, 3), 240, dtype=np.uint8)
    _ = detector.detect(_make_norm_img(small_rgb))
    assert call_count == 1


def test_d2_d3_d4_bundle_manifest_and_orchestrator_wiring(tmp_path: Path) -> None:
    import pytest
    from training.datasets.schema import AUX17_TO_CANONICAL_CLASS_ID
    from training.models.bundle import build_model_manifest

    from ink2sim.pipeline.config import PipelineConfig
    from ink2sim.pipeline.orchestrator import PipelineOrchestrator
    from ink2sim.runtime.manifest import ENGINEERING_CHARSET, ModelManifest

    # Build tiny valid ONNX stubs for det (end2end_det [1, 2, 6]), wire, ocr, and port_head.
    det_arr = np.array(
        [[50.0, 50.0, 150.0, 110.0, 0.90, 12.0], [180.0, 50.0, 240.0, 110.0, 0.85, 0.0]],
        dtype=np.float32,
    )[None, ...]
    det_onnx = tmp_path / "src" / "det_aux17.onnx"
    det_onnx.parent.mkdir(parents=True, exist_ok=True)
    det_onnx.write_bytes(_const_onnx_bytes(det_arr, input_shape=[1, 3, 256, 256]))

    wire_onnx = tmp_path / "src" / "wire.onnx"
    wire_onnx.write_bytes(
        _const_onnx_bytes(
            np.zeros((1, 1, 256, 256), dtype=np.float32),
            input_shape=[1, 3, 256, 256],
        )
    )
    ocr_onnx = tmp_path / "src" / "ocr.onnx"
    ocr_onnx.write_bytes(
        _const_onnx_bytes(
            np.zeros((1, 24, len(ENGINEERING_CHARSET) + 3), dtype=np.float32),
            input_shape=["N", 3, 32, 128],
        )
    )
    ph_onnx = tmp_path / "src" / "port_head.onnx"
    ph_onnx.write_bytes(_batched_const_heatmap_onnx_bytes(crop_size=320, hm_size=80))

    bundle_dir = tmp_path / "bundle_d4"
    manifest_path = build_model_manifest(
        bundle_dir,
        detector_onnx=det_onnx,
        wire_onnx=wire_onnx,
        ocr_onnx=ocr_onnx,
        port_head_onnx=ph_onnx,
        bundle_version="m3-d4-test",
        detector_output_format="end2end_det",
        detector_license="AGPL-3.0-only",
        detector_extra_metadata={
            "exp_id": "D4",
            "num_raw_classes": 17,
            "class_id_remap": {str(k): v for k, v in AUX17_TO_CANONICAL_CLASS_ID.items()},
        },
    )
    manifest = ModelManifest.from_yaml(manifest_path)
    assert manifest.detector.task == "detector_box"
    assert manifest.detector.license == "AGPL-3.0-only"
    assert manifest.detector.metadata["output_format"] == "end2end_det"
    assert manifest.detector.metadata["num_raw_classes"] == 17

    # RT-DETR format must default license to Apache-2.0.
    rtdetr_manifest_path = build_model_manifest(
        tmp_path / "bundle_rtdetr",
        detector_onnx=det_onnx,
        wire_onnx=wire_onnx,
        ocr_onnx=ocr_onnx,
        detector_output_format="rtdetr_det",
    )
    rt_manifest = ModelManifest.from_yaml(rtdetr_manifest_path)
    assert rt_manifest.detector.license == "Apache-2.0"
    assert rt_manifest.detector.metadata["output_format"] == "rtdetr_det"

    # Shape mismatch must still be caught (end2end_pose expects width 18, not 6).
    with pytest.raises(ValueError, match="end2end_pose"):
        build_model_manifest(
            tmp_path / "bundle_bad",
            detector_onnx=det_onnx,
            wire_onnx=wire_onnx,
            ocr_onnx=ocr_onnx,
            detector_output_format="end2end_pose",
        )

    # Orchestrator loads D4 end2end_det bundle, maps raw class 12 -> unsupported_symbol,
    # and populates resistor keypoints via port_head.onnx!
    cfg = PipelineConfig(
        mode="dl_hybrid",
        wire_mode="unet",
        device="cpu",
        det_tiling_enabled=False,
    )
    orch = PipelineOrchestrator.from_models_dir(bundle_dir, config=cfg)
    assert orch.detector.output_format == "end2end_det"
    assert orch.detector.num_raw_classes == 17
    img = np.full((256, 256, 3), 245, dtype=np.uint8)
    dets = orch.detector.detect(_make_norm_img(img))
    assert {d.type for d in dets} == {ComponentType.RESISTOR, ComponentType.UNSUPPORTED_SYMBOL}
    res_det = next(d for d in dets if d.type == ComponentType.RESISTOR)
    assert len(res_det.keypoints) == 2


def test_d1_schematic_safe_aug_profile_disables_flips_and_bounds_hsv(tmp_path: Path) -> None:
    import pytest
    from training.models.yolo_pose import (
        SCHEMATIC_SAFE_AUG_KWARGS,
        YoloPoseTrainConfig,
        build_yolo_train_kwargs,
    )

    dummy_yaml = tmp_path / "dataset.yaml"
    dummy_yaml.write_text("path: .\n", encoding="utf-8")

    cfg_default = YoloPoseTrainConfig(
        data_yaml=dummy_yaml,
        out_dir=tmp_path / "out_d0",
        aug_profile="default",
        smoke=False,
    )
    kw_default = build_yolo_train_kwargs(cfg_default, resolved_device="cpu")
    assert "fliplr" not in kw_default
    assert "flipud" not in kw_default

    cfg_safe = YoloPoseTrainConfig(
        data_yaml=dummy_yaml,
        out_dir=tmp_path / "out_d1",
        aug_profile="schematic_safe",
        smoke=False,
    )
    kw_safe = build_yolo_train_kwargs(cfg_safe, resolved_device="cpu")
    assert kw_safe["fliplr"] == 0.0
    assert kw_safe["flipud"] == 0.0
    assert kw_safe["degrees"] == pytest.approx(10.0)
    assert kw_safe["scale"] == pytest.approx(0.5)
    assert kw_safe["mosaic"] == pytest.approx(0.7)
    assert kw_safe["hsv_h"] == pytest.approx(0.005)
    assert kw_safe["hsv_s"] == pytest.approx(0.25)
    assert kw_safe["hsv_v"] == pytest.approx(0.30)
    for key, expected in SCHEMATIC_SAFE_AUG_KWARGS.items():
        assert kw_safe[key] == pytest.approx(expected)

    cfg_bad = YoloPoseTrainConfig(
        data_yaml=dummy_yaml,
        out_dir=tmp_path / "out_bad",
        aug_profile="invalid_profile",  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="aug_profile"):
        build_yolo_train_kwargs(cfg_bad, resolved_device="cpu")


def test_d2_d4_yolo_detect_only_and_aux17_train_export_parity_and_runtime_load(
    tmp_path: Path,
) -> None:
    import pytest

    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from training.datasets.cghd import harmonize_cghd
    from training.datasets.schema import AUX17_TO_CANONICAL_CLASS_ID, export_yolo_detect_dataset
    from training.models.yolo_pose import (
        YoloPoseTrainConfig,
        export_detector_onnx,
        train_yolo_pose,
    )

    from ink2sim.stages.detect import YoloPoseDetector

    cghd_dir = _write_mini_cghd(tmp_path / "cghd_raw")
    samples = harmonize_cghd(cghd_dir)
    data_yaml_17 = export_yolo_detect_dataset(samples, tmp_path / "det_17", taxonomy_mode="aux_17")

    out_dir = tmp_path / "run_d2_d4"
    cfg = YoloPoseTrainConfig(
        data_yaml=data_yaml_17,
        out_dir=out_dir,
        model_spec="yolo26n.yaml",
        task_mode="detect",
        taxonomy_mode="aux_17",
        aug_profile="schematic_safe",
        imgsz=128,
        epochs=1,
        batch=1,
        seed=42,
        device="cpu",
        pretrained=False,
        smoke=True,
    )
    weights_path = train_yolo_pose(cfg)
    assert weights_path.is_file()

    # Export end2end_det [1, N, 6] + FP32 parity.
    onnx_e2e = out_dir / "yolo26n_det_aux17.onnx"
    rep_e2e = export_detector_onnx(
        weights_path,
        onnx_e2e,
        imgsz=128,
        task_mode="detect",
        taxonomy_mode="aux_17",
        end2end=True,
        tolerance=1e-3,
    )
    assert rep_e2e.passed is True
    assert rep_e2e.max_abs_diff <= 1e-3
    assert rep_e2e.output_shape[0] == 1
    assert rep_e2e.output_shape[2] == 6
    assert not Path(f"{onnx_e2e}.data").exists()

    # Export raw_det [1, 4 + 17, M] + FP32 parity.
    onnx_raw = out_dir / "yolo26n_det_aux17_raw.onnx"
    rep_raw = export_detector_onnx(
        weights_path,
        onnx_raw,
        imgsz=128,
        task_mode="detect",
        taxonomy_mode="aux_17",
        end2end=False,
        tolerance=1e-3,
    )
    assert rep_raw.passed is True
    assert rep_raw.max_abs_diff <= 1e-3
    assert rep_raw.output_shape[1] == 21
    assert not Path(f"{onnx_raw}.data").exists()

    # Runtime load with 17->12 remap.
    detector = YoloPoseDetector(
        model_path=onnx_e2e,
        device="cpu",
        imgsz=128,
        output_format="end2end_det",
        class_id_remap=AUX17_TO_CANONICAL_CLASS_ID,
        num_raw_classes=17,
        conf_threshold=0.99,
    )
    dets = detector.detect(_make_norm_img(np.full((128, 128, 3), 245, dtype=np.uint8)))
    assert isinstance(dets, list)


def test_d3_rtdetr_train_export_onnx_fp32_parity_and_runtime_load(tmp_path: Path) -> None:
    import pytest

    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from training.datasets.cghd import harmonize_cghd
    from training.datasets.schema import export_yolo_detect_dataset
    from training.models.yolo_pose import (
        YoloPoseTrainConfig,
        export_detector_onnx,
        train_yolo_pose,
    )

    from ink2sim.stages.detect import YoloPoseDetector

    cghd_dir = _write_mini_cghd(tmp_path / "cghd_raw_rt")
    samples = harmonize_cghd(cghd_dir)
    data_yaml_12 = export_yolo_detect_dataset(
        samples, tmp_path / "det_12", taxonomy_mode="canonical_12"
    )

    out_dir = tmp_path / "run_rtdetr"
    cfg = YoloPoseTrainConfig(
        data_yaml=data_yaml_12,
        out_dir=out_dir,
        model_spec="rtdetr-l.yaml",
        task_mode="detect",
        taxonomy_mode="canonical_12",
        aug_profile="schematic_safe",
        imgsz=160,
        epochs=1,
        batch=1,
        lr0=1e-4,
        seed=42,
        device="cpu",
        pretrained=False,
        smoke=True,
    )
    weights_path = train_yolo_pose(cfg)
    assert weights_path.is_file()

    onnx_rt = out_dir / "rtdetr_l.onnx"
    rep_rt = export_detector_onnx(
        weights_path,
        onnx_rt,
        imgsz=160,
        task_mode="detect",
        taxonomy_mode="canonical_12",
        end2end=True,
        tolerance=1e-3,
    )
    assert rep_rt.passed is True
    assert rep_rt.max_abs_diff <= 1e-3
    assert rep_rt.output_shape[0] == 1
    assert rep_rt.output_shape[2] == 6
    assert not Path(f"{onnx_rt}.data").exists()

    detector = YoloPoseDetector(
        model_path=onnx_rt,
        device="cpu",
        imgsz=160,
        output_format="rtdetr_det",
        conf_threshold=0.99,
    )
    dets = detector.detect(_make_norm_img(np.full((160, 200, 3), 245, dtype=np.uint8)))
    assert isinstance(dets, list)


def test_d5_realistic_synthetic_train_generator_is_template_disjoint_and_visually_diverse(
    tmp_path: Path,
) -> None:
    from training.datasets.realistic_synthetic import build_realistic_synthetic_train
    from training.datasets.schema import export_yolo_detect_dataset, validate_drafter_disjoint
    from training.datasets.synthetic_dataset import (
        SYNTHETIC_TEMPLATE_SPLITS,
        build_template_disjoint_synthetic,
    )

    real_samples = build_realistic_synthetic_train(
        tmp_path / "d5_realistic",
        n_train=12,
        seed=42,
    )
    assert len(real_samples) == 12
    train_templates = set(SYNTHETIC_TEMPLATE_SPLITS["train"])
    val_test_templates = set(SYNTHETIC_TEMPLATE_SPLITS["val"]) | set(
        SYNTHETIC_TEMPLATE_SPLITS["test"]
    )
    for sample in real_samples:
        assert sample.split == "train"
        assert sample.template_id in train_templates
        assert sample.template_id not in val_test_templates
        assert sample.image_path.is_file()
        assert sample.wire_mask_path is not None and sample.wire_mask_path.is_file()
        assert len(sample.detections) >= 5
        assert len(sample.texts) >= 2
        assert sample.has_keypoints is True

    # Must combine cleanly with base val/test synthetic splits with zero template leakage.
    base_val = build_template_disjoint_synthetic(
        tmp_path / "base_syn",
        n_train=0,
        n_val=2,
        n_test=2,
        seed=42,
    )
    combined = real_samples + base_val
    validate_drafter_disjoint(combined)

    # Check visual diversity across generated realistic images (blue pen / colored ink & varied
    # channel means, not all identical pure-black-on-pure-white renders).
    channel_spreads = []
    for sample in real_samples:
        arr = np.asarray(Image.open(sample.image_path).convert("RGB"), dtype=np.float32)
        dark_mask = arr.mean(axis=2) < 180.0
        assert int(dark_mask.sum()) > 100
        dark_pixels = arr[dark_mask]
        channel_spreads.append(float(np.abs(dark_pixels[:, 2] - dark_pixels[:, 0]).mean()))
    assert max(channel_spreads) > 10.0  # at least one blue/navy pen sample in 12 samples

    # Exportable directly into YOLO detect dataset.
    yaml_path = export_yolo_detect_dataset(combined, tmp_path / "d5_yolo_det")
    assert yaml_path.is_file()


def test_track_d_evaluator_validation_only_guard_metrics_and_summary_csv(tmp_path: Path) -> None:
    import csv
    import json

    import pytest
    from training.datasets.cghd import harmonize_cghd
    from training.datasets.schema import export_eval_manifest
    from training.eval.ofat_detector import (
        evaluate_detector_onnx_manifests,
        evaluate_existing_detector_anchor,
    )

    cghd_dir = _write_mini_cghd(tmp_path / "cghd_eval_raw")
    samples = harmonize_cghd(cghd_dir)
    val_samples = [s for s in samples if s.split == "val"]
    val_manifest = export_eval_manifest(val_samples, tmp_path / "eval" / "cghd_val.json")
    test_manifest = export_eval_manifest(val_samples, tmp_path / "eval" / "cghd_test.json")

    # Build a constant ONNX end2end_det stub that predicts 2 exact GT boxes from C21_D1_P1
    # (capacitor [50,50,110,120] and diode.zener -> unsupported_symbol [150,50,220,110])
    # and silently substitutes the 3rd GT unsupported box [240,50,310,120] with resistor!
    from ink2sim.stages.detect import letterbox_rgb

    img_arr = np.full((360, 360, 3), 245, dtype=np.uint8)
    _, scale, (pad_x, pad_y) = letterbox_rgb(img_arr, target_size=320)

    def lb(x: float, y: float) -> tuple[float, float]:
        return (x * scale + pad_x, y * scale + pad_y)

    det_arr = np.array(
        [
            [*lb(50, 50), *lb(110, 120), 0.94, float(REGISTRY[ComponentType.CAPACITOR].class_id)],
            [
                *lb(150, 50),
                *lb(220, 110),
                0.88,
                float(REGISTRY[ComponentType.UNSUPPORTED_SYMBOL].class_id),
            ],
            # Deliberate silent substitution on GT unsupported [240, 50, 310, 120]!
            [*lb(240, 50), *lb(310, 120), 0.80, float(REGISTRY[ComponentType.RESISTOR].class_id)],
        ],
        dtype=np.float32,
    )[None, ...]
    onnx_path = tmp_path / "stub_det.onnx"
    onnx_path.write_bytes(_const_onnx_bytes(det_arr, input_shape=[1, 3, 320, 320]))

    # Validation-only guard MUST block *test* manifests by default.
    with pytest.raises(ValueError, match="Validation-only guard"):
        evaluate_detector_onnx_manifests(
            onnx_path,
            {"cghd_test": test_manifest},
            imgsz=320,
            output_format="end2end_det",
            device="cpu",
        )

    # Evaluate on val manifest -> check per-dataset mAP, RLC mAP, refusal & silent substitution.
    res = evaluate_detector_onnx_manifests(
        onnx_path,
        {"cghd": val_manifest},
        imgsz=320,
        output_format="end2end_det",
        device="cpu",
    )
    cghd_stats = res["per_dataset"]["cghd"]
    assert cghd_stats["n_images"] == 1
    assert cghd_stats["per_class_ap50"]["capacitor"] == pytest.approx(1.0)
    assert cghd_stats["rlc_map50"] == pytest.approx(1.0)
    assert cghd_stats["refusal"]["tp"] == 1
    assert cghd_stats["refusal"]["fn"] == 1
    assert cghd_stats["refusal"]["precision"] == pytest.approx(1.0)
    assert cghd_stats["refusal"]["recall"] == pytest.approx(0.5)
    assert cghd_stats["refusal"]["silent_substitutions"] == 1
    assert any(
        c["gt"] == "unsupported_symbol" and c["pred"] == "resistor"
        for c in cghd_stats["top_confusions"]
    )

    # Anchor logger must write report.json and upsert summary.csv without clobbering existing rows.
    reports_dir = tmp_path / "reports_ofat"
    summary_csv = reports_dir / "summary.csv"
    from training.eval.ofat import upsert_summary_csv

    upsert_summary_csv(
        summary_csv,
        {
            "exp_id": "O5",
            "track": "O",
            "parent_anchor": "O4",
            "single_factor_changed": "existing Track O winner",
            "decision": "PROMOTE",
        },
    )

    rep = evaluate_existing_detector_anchor(
        exp_id="D0",
        onnx_path=onnx_path,
        eval_val_manifests={"cghd": val_manifest},
        reports_dir=reports_dir,
        summary_csv=summary_csv,
        imgsz=320,
        output_format="end2end_det",
        eval_device="cpu",
    )
    assert rep["exp_id"] == "D0"
    assert (reports_dir / "D0" / "report.json").is_file()
    saved = json.loads((reports_dir / "D0" / "report.json").read_text(encoding="utf-8"))
    assert saved["decision"] == "ANCHOR"

    with summary_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["exp_id"] for r in rows] == ["O5", "D0"]
    assert rows[1]["track"] == "D"
    assert "mAP50=" in rows[1]["cghd_val_key_metric"]


def test_track_d_colab_notebook_builder_valid_nbformat_and_python_syntax(tmp_path: Path) -> None:
    import ast

    import nbformat
    from training.colab.build_track_d_notebook import build_track_d_notebook

    out_nb = build_track_d_notebook(tmp_path / "train_track_d_l4.ipynb")
    assert out_nb.is_file()
    nb = nbformat.read(str(out_nb), as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 10
    combined_source = "\n".join(c.source for c in code_cells)
    for token in (
        "feat/ofat-track-d",
        "schematic_safe",
        "end2end_det",
        "yolo26m.pt",
        "rtdetr-l.pt",
        "aux_17",
        "build_realistic_synthetic_train",
        "tiling_enabled",
        "evaluate_existing_detector_anchor",
        "run_track_d_experiment",
        "ink2sim_track_d_results.tar.gz",
    ):
        assert token in combined_source, f"Missing expected Track D token {token!r} in notebook."

    # Strip Colab shell magic lines (!...) and verify every code cell parses as valid Python 3.12.
    for idx, cell in enumerate(code_cells):
        cleaned = "\n".join(
            "" if ln.lstrip().startswith("!") else ln for ln in cell.source.splitlines()
        )
        ast.parse(cleaned, filename=f"track_d_cell_{idx}.py")


def test_track_d_run_experiment_e2e_and_committed_notebook_valid(tmp_path: Path) -> None:
    import json

    import nbformat
    import pytest

    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from training.colab.build_track_d_notebook import DEFAULT_TRACK_D_NOTEBOOK_PATH
    from training.datasets.cghd import harmonize_cghd
    from training.datasets.schema import export_eval_manifest, export_yolo_detect_dataset
    from training.eval.ofat_detector import run_track_d_experiment
    from training.models.yolo_pose import YoloPoseTrainConfig

    # Verify committed Track D notebook exists and passes nbformat v4 schema validation.
    assert DEFAULT_TRACK_D_NOTEBOOK_PATH.is_file()
    nb = nbformat.read(str(DEFAULT_TRACK_D_NOTEBOOK_PATH), as_version=4)
    nbformat.validate(nb)

    cghd_dir = _write_mini_cghd(tmp_path / "cghd_e2e")
    samples = harmonize_cghd(cghd_dir)
    val_manifest = export_eval_manifest(
        [s for s in samples if s.split == "val"], tmp_path / "eval" / "cghd_val.json"
    )
    det17_yaml = export_yolo_detect_dataset(samples, tmp_path / "det17", taxonomy_mode="aux_17")

    reports_dir = tmp_path / "reports"
    summary_csv = reports_dir / "summary.csv"
    cfg = YoloPoseTrainConfig(
        data_yaml=det17_yaml,
        out_dir=tmp_path / "run_d4_e2e",
        model_spec="yolo26n.yaml",
        task_mode="detect",
        taxonomy_mode="aux_17",
        aug_profile="schematic_safe",
        imgsz=128,
        epochs=1,
        batch=1,
        seed=42,
        device="cpu",
        pretrained=False,
        smoke=True,
    )
    report = run_track_d_experiment(
        exp_id="D4_smoke",
        parent_anchor="D2",
        single_factor="aux_17 detect-only smoke",
        train_cfg=cfg,
        eval_val_manifests={"cghd": val_manifest},
        reports_dir=reports_dir,
        summary_csv=summary_csv,
        eval_device="cpu",
    )
    assert report["output_format"] == "end2end_det"
    assert report["parity"]["passed"] is True
    assert report["config"]["num_raw_classes"] == 17
    assert Path(report["onnx_path"]).is_file()
    assert (reports_dir / "D4_smoke" / "report.json").is_file()
    loaded = json.loads((reports_dir / "D4_smoke" / "report.json").read_text(encoding="utf-8"))
    assert loaded["eval"]["per_dataset"]["cghd"]["n_images"] == 1


def test_crop_port_head_refiner_microbatches_large_detection_sets() -> None:
    from ink2sim.ports.stages import RawDetection
    from ink2sim.stages.detect import CropPortHeadRefiner

    seen_batches: list[int] = []

    class _CountingHmSession:
        def get_inputs(self):
            class _Inp:
                name = "crops"

            return [_Inp()]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _out_names, feed):
            b = int(feed["crops"].shape[0])
            seen_batches.append(b)
            hms = np.zeros((b, 4, 80, 80), dtype=np.float32)
            hms[:, 0, 40, 12] = 0.95
            hms[:, 1, 40, 68] = 0.95
            return [hms]

    refiner = CropPortHeadRefiner(session=_CountingHmSession(), max_batch_size=4)
    rgb = np.full((512, 512, 3), 245, dtype=np.uint8)
    dets = [
        RawDetection(
            type=ComponentType.RESISTOR,
            bbox=(10.0 + i * 30.0, 50.0, 40.0 + i * 30.0, 100.0),
            confidence=0.9,
            keypoints=[],
        )
        for i in range(10)
    ]
    refined = refiner.refine_detections(_make_norm_img(rgb), dets)
    assert seen_batches == [4, 4, 2]
    assert len(refined) == 10
    assert all(len(d.keypoints) == 2 and all(v == 2 for _, _, v in d.keypoints) for d in refined)
