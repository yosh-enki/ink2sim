"""Tests for synthetic RLC DC/AC generator, oracle adapters, and HOG+SVM baseline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from training.baselines.hog_svm import HogSvmSymbolClassifier
from training.synthetic.generator import (
    OracleDetectorAdapter,
    OracleOcrAdapter,
    SyntheticRlcGenerator,
)
from training.synthetic.templates import RLC_TEMPLATES

from ink2sim.domain.analysis import AcSweepConfig, AnalysisMode, SimulationResult
from ink2sim.domain.ir import CircuitIR
from ink2sim.domain.registry import REGISTRY, ComponentType
from ink2sim.ports.stages import DetectorPort, NormalizedImage, OcrPort
from ink2sim.stages.association.grammar import parse_engineering_label
from ink2sim.stages.association.hungarian_associator import HungarianAssociator
from ink2sim.stages.preprocess.normalizer import ImageNormalizer
from ink2sim.stages.spice.ngspice_runner import NgspiceRunner
from ink2sim.stages.topology.wire_cc_builder import WireCcTopologyBuilder
from ink2sim.stages.wire.ip_wire_extractor import ClassicalIpWireExtractor


def test_synthetic_generator_produces_valid_gt_image_masks_and_ngspice_simulation():
    gen = SyntheticRlcGenerator(seed=123)
    for tmpl in ("dc_divider", "dc_bridge_with_crossover", "ac_rc_lowpass", "ac_rlc_bandpass"):
        sample = gen.generate_sample(tmpl, degraded=False)
        assert sample.image_rgb.ndim == 3 and sample.wire_mask.dtype == bool
        assert sample.ground_truth_sim.converged is True
        assert len(sample.detections) >= 4
        if "crossover" in tmpl:
            assert any(d.type == ComponentType.CROSSOVER for d in sample.detections)

    degraded = gen.generate_sample("ac_rc_lowpass", degraded=True)
    assert degraded.degraded is True
    assert degraded.image_rgb.shape == sample.image_rgb.shape


def test_hog_svm_baseline_separates_isolated_rlc_symbol_crops():
    gen = SyntheticRlcGenerator(seed=7)
    crops, labels = [], []
    for _ in range(30):
        for tmpl in ("dc_divider", "ac_rlc_bandpass", "ac_rl_highpass"):
            s = gen.generate_sample(tmpl, degraded=False)
            for d in s.detections:
                if d.type in (
                    ComponentType.RESISTOR,
                    ComponentType.CAPACITOR,
                    ComponentType.INDUCTOR,
                    ComponentType.VDC,
                ):
                    x1, y1, x2, y2 = [int(v) for v in d.bbox]
                    crops.append(s.image_rgb[max(0, y1) : y2, max(0, x1) : x2])
                    labels.append(REGISTRY[d.type].class_id)
    split = int(0.8 * len(crops))
    clf = HogSvmSymbolClassifier()
    clf.fit(crops[:split], labels[:split])
    metrics = clf.evaluate(crops[split:], labels[split:])
    assert metrics["accuracy"] >= 0.85


def test_all_templates_converge_in_real_ngspice_and_match_modes():
    expected_templates = {
        "dc_divider",
        "dc_bridge_with_crossover",
        "dc_multi_branch_isrc",
        "ac_rc_lowpass",
        "ac_rl_highpass",
        "ac_rlc_bandpass",
        "ac_rlc_notch",
        "ac_parallel_rlc_with_junction_and_crossover",
    }
    assert expected_templates.issubset(set(RLC_TEMPLATES.keys()))

    gen = SyntheticRlcGenerator(seed=99)
    seen_types: set[ComponentType] = set()
    for tmpl in sorted(RLC_TEMPLATES.keys()):
        sample = gen.generate_sample(tmpl, degraded=False)
        assert sample.image_rgb.shape == (768, 1024, 3)
        assert sample.image_rgb.dtype == np.uint8
        assert sample.wire_mask.shape == (768, 1024)
        assert sample.wire_mask.dtype == bool
        assert sample.ground_truth_sim.converged is True, (
            f"{tmpl} failed ngspice: {sample.ground_truth_sim.error_code} "
            f"{sample.ground_truth_sim.erc_report.diagnostics}"
        )
        seen_types.update(d.type for d in sample.detections)

        if tmpl.startswith("dc_"):
            assert sample.ground_truth_sim.dc_op is not None
            assert len(sample.ground_truth_sim.dc_op.node_voltages) >= 1
        else:
            assert sample.ground_truth_sim.dc_op is not None
            assert sample.ground_truth_sim.ac_sweep is not None
            assert math.isclose(
                sample.ground_truth_sim.ac_sweep.freq_hz[-1], 1e6, rel_tol=1e-3
            )

        if "junction" in tmpl:
            assert any(d.type == ComponentType.JUNCTION for d in sample.detections)
        if "crossover" in tmpl:
            assert any(d.type == ComponentType.CROSSOVER for d in sample.detections)

    # All simulatable v1 component/source types and structural classes are covered.
    for required_type in (
        ComponentType.RESISTOR,
        ComponentType.INDUCTOR,
        ComponentType.CAPACITOR,
        ComponentType.VDC,
        ComponentType.VAC,
        ComponentType.IDC,
        ComponentType.IAC,
        ComponentType.GND,
        ComponentType.TEXT,
        ComponentType.JUNCTION,
        ComponentType.CROSSOVER,
    ):
        assert required_type in seen_types, f"Missing {required_type} across RLC_TEMPLATES"


def _boxes_overlap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def test_clean_text_bboxes_do_not_overlap_wires_or_components_and_stay_local():
    gen = SyntheticRlcGenerator(seed=2025)
    for tmpl in sorted(RLC_TEMPLATES.keys()):
        sample = gen.generate_sample(tmpl, degraded=False)
        text_dets = [d for d in sample.detections if d.type == ComponentType.TEXT]
        comp_dets = [d for d in sample.detections if d.type != ComponentType.TEXT]
        simulatable_dets = [d for d in comp_dets if REGISTRY[d.type].spice_prefix is not None]

        assert len(text_dets) == len(sample.texts), f"{tmpl}: TEXT detection count mismatch"

        for td, text_obj in zip(text_dets, sample.texts, strict=True):
            assert td.bbox == text_obj.bbox
            x1, y1, x2, y2 = td.bbox
            ix1, iy1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
            ix2, iy2 = min(1024, int(math.ceil(x2))), min(768, int(math.ceil(y2)))
            assert not sample.wire_mask[iy1:iy2, ix1:ix2].any(), (
                f"{tmpl}: text '{text_obj.raw_text}' bbox {td.bbox} overlaps wire_mask"
            )
            for cd in comp_dets:
                assert not _boxes_overlap(td.bbox, cd.bbox), (
                    f"{tmpl}: text '{text_obj.raw_text}' overlaps {cd.type} bbox {cd.bbox}"
                )

            tw, th = x2 - x1, y2 - y1
            tcx, tcy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            min_dist = min(
                math.hypot(
                    tcx - (cd.bbox[0] + cd.bbox[2]) * 0.5,
                    tcy - (cd.bbox[1] + cd.bbox[3]) * 0.5,
                )
                for cd in simulatable_dets
            )
            max_allowed = 2.5 * max(tw, th)
            assert min_dist <= max_allowed, (
                f"{tmpl}: text '{text_obj.raw_text}' too far ({min_dist:.1f} > {max_allowed:.1f})"
            )

            parsed = parse_engineering_label(text_obj.raw_text)
            assert parsed.refdes is not None or parsed.value_si is not None, (
                f"{tmpl}: label '{text_obj.raw_text}' failed grammar parse"
            )

        for i in range(len(sample.texts)):
            for j in range(i + 1, len(sample.texts)):
                assert not _boxes_overlap(sample.texts[i].bbox, sample.texts[j].bbox), (
                    f"{tmpl}: text '{sample.texts[i].raw_text}' overlaps "
                    f"'{sample.texts[j].raw_text}'"
                )


def test_oracle_adapters_conform_to_ports_and_scale_coordinates():
    gen = SyntheticRlcGenerator(seed=11)
    sample = gen.generate_sample("dc_divider", degraded=False)
    det_adapter = OracleDetectorAdapter(sample.detections)
    ocr_adapter = OracleOcrAdapter(sample.texts)

    assert isinstance(det_adapter, DetectorPort)
    assert isinstance(ocr_adapter, OcrPort)

    norm_1x = ImageNormalizer(long_side=1024).normalize(sample.image_rgb)
    assert norm_1x.scale_factor == pytest.approx(1.0)
    dets_1x = det_adapter.detect(norm_1x)
    assert len(dets_1x) == len(sample.detections)
    text_dets_1x = [d for d in dets_1x if d.type == ComponentType.TEXT]
    ocr_1x = ocr_adapter.recognize(norm_1x, text_dets_1x)
    assert [t.raw_text for t in ocr_1x.texts] == [t.raw_text for t in sample.texts]

    # Empty text detections returns empty OCR list.
    assert ocr_adapter.recognize(norm_1x, []).texts == []

    # Half-scale NormalizedImage scales bboxes and (kx, ky) while preserving visibility ints.
    half_rgb = sample.image_rgb[::2, ::2].copy()
    norm_half = NormalizedImage(
        rgb_u8=half_rgb,
        gray_u8=half_rgb[:, :, 0].copy(),
        original_size=(1024, 768),
        scale_factor=0.5,
        exif_applied=False,
    )
    dets_half = det_adapter.detect(norm_half)
    for orig, scaled in zip(sample.detections, dets_half, strict=True):
        assert scaled.bbox == pytest.approx(tuple(v * 0.5 for v in orig.bbox))
        for (ox, oy, ovis), (sx, sy, svis) in zip(orig.keypoints, scaled.keypoints, strict=True):
            assert sx == pytest.approx(ox * 0.5)
            assert sy == pytest.approx(oy * 0.5)
            assert svis == ovis and isinstance(svis, int)

    text_dets_half = [d for d in dets_half if d.type == ComponentType.TEXT]
    ocr_half = ocr_adapter.recognize(norm_half, text_dets_half)
    assert len(ocr_half.texts) == len(sample.texts)
    for orig_t, scaled_t in zip(sample.texts, ocr_half.texts, strict=True):
        assert scaled_t.bbox == pytest.approx(tuple(v * 0.5 for v in orig_t.bbox))


def test_generate_dataset_writes_manifest_images_and_masks(tmp_path: Path):
    gen = SyntheticRlcGenerator(seed=55)
    out_dir = tmp_path / "synthetic_ds"
    manifest_path = gen.generate_dataset(
        out_dir=out_dir,
        n_samples=4,
        degraded=False,
        split_templates=["dc_divider", "ac_rc_lowpass"],
    )
    assert manifest_path == out_dir / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(data["samples"]) == 4

    for entry in data["samples"]:
        for key in (
            "sample_id",
            "template_name",
            "degraded",
            "analysis_mode",
            "image_path",
            "wire_mask_path",
            "detections",
            "texts",
            "ground_truth_ir",
            "ground_truth_sim",
        ):
            assert key in entry
        assert entry["template_name"] in {"dc_divider", "ac_rc_lowpass"}
        img_file = out_dir / entry["image_path"]
        mask_file = out_dir / entry["wire_mask_path"]
        assert img_file.exists() and mask_file.exists()
        with Image.open(img_file) as img:
            assert img.size == (1024, 768)
        with Image.open(mask_file) as mask:
            assert mask.size == (1024, 768)
        ir = CircuitIR.model_validate(entry["ground_truth_ir"])
        sim = SimulationResult.model_validate(entry["ground_truth_sim"])
        assert len(ir.components) >= 3
        assert sim.converged is True


def test_degraded_sample_has_visual_degradation_and_aligned_geometry():
    gen_clean = SyntheticRlcGenerator(seed=42)
    gen_deg = SyntheticRlcGenerator(seed=42)
    clean = gen_clean.generate_sample("dc_bridge_with_crossover", degraded=False)
    degraded = gen_deg.generate_sample("dc_bridge_with_crossover", degraded=True)

    assert degraded.degraded is True
    assert degraded.image_rgb.shape == clean.image_rgb.shape == (768, 1024, 3)
    assert not np.array_equal(degraded.image_rgb, clean.image_rgb)
    assert degraded.ground_truth_sim.converged is True
    for det in degraded.detections:
        x1, y1, x2, y2 = det.bbox
        assert 0.0 <= x1 < x2 <= 1024.0
        assert 0.0 <= y1 < y2 <= 768.0
        for kx, ky, vis in det.keypoints:
            assert 0.0 <= kx <= 1024.0
            assert 0.0 <= ky <= 768.0
            assert vis == 2


def test_end_to_end_pipeline_passes_with_oracle_adapters_and_ip_wire_extractor():
    gen = SyntheticRlcGenerator(seed=77)
    normalizer = ImageNormalizer(long_side=1024)
    wire_ext = ClassicalIpWireExtractor()
    topo_builder = WireCcTopologyBuilder(crossing_mode="180deg")
    associator = HungarianAssociator(mode="hungarian3", scale_alpha=4.0)
    runner = NgspiceRunner()

    for tmpl, mode in (
        ("dc_divider", AnalysisMode.OP),
        ("dc_bridge_with_crossover", AnalysisMode.OP),
        ("dc_multi_branch_isrc", AnalysisMode.OP),
        ("dc_rl_two_branch_crossover", AnalysisMode.OP),
        ("ac_rc_lowpass", AnalysisMode.BOTH),
        ("ac_rl_highpass", AnalysisMode.BOTH),
        ("ac_rlc_bandpass", AnalysisMode.BOTH),
        ("ac_rlc_notch", AnalysisMode.BOTH),
        ("ac_shunt_rl_isrc_crossover", AnalysisMode.BOTH),
        ("ac_parallel_rlc_with_junction_and_crossover", AnalysisMode.BOTH),
    ):
        sample = gen.generate_sample(tmpl, degraded=False)
        norm = normalizer.normalize(sample.image_rgb)
        dets = OracleDetectorAdapter(sample.detections).detect(norm)
        wire_res = wire_ext.extract_wires(norm)
        ir, _ = topo_builder.build((norm.rgb_u8.shape[1], norm.rgb_u8.shape[0]), wire_res, dets)

        text_dets = [d for d in dets if d.type == ComponentType.TEXT]
        ocr_res = OracleOcrAdapter(sample.texts).recognize(norm, text_dets)
        comp_dets = [d for d in dets if d.type not in (
            ComponentType.TEXT,
            ComponentType.JUNCTION,
            ComponentType.CROSSOVER,
        )]
        matched, unresolved = associator.associate(comp_dets, ocr_res.texts)
        assert unresolved == [], f"{tmpl}: unexpected unresolved texts {unresolved}"

        # Populate CircuitIR params from matched labels using parse_engineering_label.
        for c_idx, texts in matched.items():
            comp = ir.components[c_idx]
            for t in texts:
                parsed = parse_engineering_label(t.raw_text, component_hint=comp.type)
                if parsed.refdes is not None:
                    comp.refdes = parsed.refdes
                if comp.type in (
                    ComponentType.RESISTOR,
                    ComponentType.INDUCTOR,
                    ComponentType.CAPACITOR,
                ) and parsed.value_si is not None:
                    comp.params.value_si = parsed.value_si
                elif comp.type in (ComponentType.VDC, ComponentType.IDC):
                    if parsed.dc_value_si is not None:
                        comp.params.dc_value_si = parsed.dc_value_si
                elif comp.type in (ComponentType.VAC, ComponentType.IAC):
                    if parsed.ac_mag_si is not None:
                        comp.params.ac_mag_si = parsed.ac_mag_si
                    if parsed.dc_value_si is not None:
                        comp.params.dc_value_si = parsed.dc_value_si
                    elif comp.params.dc_value_si is None:
                        comp.params.dc_value_si = 0.0

        ac_cfg = (
            AcSweepConfig(f_start_hz=1.0, f_stop_hz=1e6, pts_per_decade=20)
            if mode != AnalysisMode.OP
            else None
        )
        sim = runner.simulate(ir, analysis_mode=mode, ac_config=ac_cfg)
        assert sim.converged is True, f"{tmpl} E2E failed: {sim.error_code} {sim.erc_report}"

        # Verify DC voltages match ground truth (no shorted crossovers or flipped polarity).
        assert sim.dc_op is not None and sample.ground_truth_sim.dc_op is not None
        gt_voltages = sorted(sample.ground_truth_sim.dc_op.node_voltages.values())
        got_voltages = sorted(sim.dc_op.node_voltages.values())
        assert len(got_voltages) == len(gt_voltages), f"{tmpl}: node count mismatch"
        for gv, rv in zip(gt_voltages, got_voltages, strict=True):
            assert rv == pytest.approx(gv, rel=1e-3, abs=1e-4), (
                f"{tmpl}: voltage mismatch got={got_voltages} gt={gt_voltages}"
            )

        # For AC templates, verify full Bode magnitude traces match GT (catches shorted crossings).
        if mode != AnalysisMode.OP:
            assert sim.ac_sweep is not None and sample.ground_truth_sim.ac_sweep is not None
            gt_mags = sorted(
                t.mag_db for t in sample.ground_truth_sim.ac_sweep.node_traces.values()
            )
            got_mags = sorted(t.mag_db for t in sim.ac_sweep.node_traces.values())
            assert len(got_mags) == len(gt_mags), f"{tmpl}: AC trace count mismatch"
            for gm, rm in zip(gt_mags, got_mags, strict=True):
                assert np.allclose(rm, gm, rtol=1e-3, atol=1e-2), (
                    f"{tmpl}: AC magnitude trace mismatch"
                )


def test_hog_svm_classifier_validation_and_channel_handling():
    clf = HogSvmSymbolClassifier()
    dummy_rgb = np.full((40, 72, 3), 255, dtype=np.uint8)
    with pytest.raises(RuntimeError):
        clf.predict([dummy_rgb])
    with pytest.raises(ValueError):
        clf.fit([], [])
    with pytest.raises(ValueError):
        clf.fit([dummy_rgb], [0, 1])

    gray_a = np.full((40, 72), 255, dtype=np.uint8)
    gray_a[15:25, 10:62] = 20
    rgba_b = np.full((72, 40, 4), 255, dtype=np.uint8)
    rgba_b[10:62, 15:25, :3] = 20
    clf.fit([gray_a, gray_a, rgba_b, rgba_b], [0, 0, 1, 1])
    assert clf.predict([gray_a, rgba_b]) == [0, 1]
    assert clf.evaluate([gray_a, rgba_b], [0, 1])["accuracy"] == pytest.approx(1.0)
