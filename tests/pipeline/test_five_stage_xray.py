"""Tests for 5-stage IPPR/DL X-Ray artifact rendering and structured overlay metadata."""

from __future__ import annotations

import numpy as np
from training.synthetic.generator import (
    OracleDetectorAdapter,
    OracleOcrAdapter,
    SyntheticRlcGenerator,
)

from ink2sim.domain.ir import TextDetection
from ink2sim.domain.registry import ComponentType
from ink2sim.pipeline.config import PipelineConfig
from ink2sim.pipeline.orchestrator import PipelineOrchestrator
from ink2sim.ports.stages import NormalizedImage, RawDetection, WireMaskResult
from ink2sim.stages.wire.ip_wire_extractor import ClassicalIpWireExtractor


class _CountingFakeUnetSegmenter:
    """Minimal WireSegmenterPort stub mimicking UnetWireSegmenter for dual-mode tests."""

    def __init__(self) -> None:
        self.calls = 0

    def extract_wires(self, image: NormalizedImage) -> WireMaskResult:
        self.calls += 1
        h, w = image.gray_u8.shape
        mask = np.zeros((h, w), dtype=bool)
        mask[h // 4 : (3 * h) // 4, w // 4 : w // 4 + 4] = True
        return WireMaskResult(
            binary_mask=mask,
            skeleton=mask.copy(),
            xray_steps={"unet_binary": mask.copy()},
        )


def test_include_xray_emits_all_five_stages_and_structured_metadata() -> None:
    sample = SyntheticRlcGenerator(seed=11).generate_sample("dc_divider", degraded=False)
    extra_text = TextDetection(
        raw_text="UNMATCHED_NOTE",
        bbox=(4.0, 4.0, 64.0, 24.0),
        confidence=0.82,
    )
    detections = list(sample.detections) + [
        RawDetection(
            type=ComponentType.TEXT,
            bbox=extra_text.bbox,
            confidence=0.82,
            keypoints=[],
        )
    ]
    texts = list(sample.texts) + [extra_text]
    orch = PipelineOrchestrator.from_ip_baseline(
        detector=OracleDetectorAdapter(detections),
        ocr=OracleOcrAdapter(texts),
    )

    no_xray = orch.parse(sample.image_rgb, include_xray=False)
    assert no_xray.xray_artifacts == []

    with_xray = orch.parse(sample.image_rgb, include_xray=True)
    assert "xray" in with_xray.timings_ms
    by_name = {art.name: art for art in with_xray.xray_artifacts}
    stages = {art.stage for art in with_xray.xray_artifacts}
    assert stages == {"preprocess", "wire", "detect", "topology", "associate"}

    # Stage 1: preprocess
    assert "normalized_rgb" in by_name
    assert "normalized_gray" in by_name
    assert by_name["normalized_rgb"].stage == "preprocess"
    assert (by_name["normalized_rgb"].width, by_name["normalized_rgb"].height) == (
        with_xray.circuit_ir.image_size
    )

    # Stage 2: wire
    wire_arts = [art for art in with_xray.xray_artifacts if art.stage == "wire"]
    assert any(
        art.metadata.get("wire_mode") == "ip" and isinstance(art.metadata.get("fg_ratio"), float)
        for art in wire_arts
    )

    # Stage 3: detect
    assert "detections_ports" in by_name
    det_art = by_name["detections_ports"]
    assert det_art.stage == "detect"
    det_meta = det_art.metadata.get("detections")
    assert isinstance(det_meta, list) and len(det_meta) >= len(with_xray.circuit_ir.components)
    assert all(
        {"type", "bbox", "ports", "confidence"}.issubset(entry.keys()) for entry in det_meta
    )

    # Stage 4: topology
    assert "topology_graph" in by_name
    topo_meta = by_name["topology_graph"].metadata
    for key in (
        "net_count",
        "component_count",
        "crossing_mode",
        "crossover_count",
        "junction_count",
    ):
        assert key in topo_meta
    assert topo_meta["component_count"] == len(with_xray.circuit_ir.components)
    assert topo_meta["net_count"] == len(with_xray.circuit_ir.nets)

    # Stage 5: associate
    assert "ocr_association" in by_name
    ocr_art = by_name["ocr_association"]
    assert ocr_art.stage == "associate"
    ocr_entries = ocr_art.metadata.get("ocr_detections")
    assert isinstance(ocr_entries, list) and len(ocr_entries) == len(texts)
    matched = [e for e in ocr_entries if e["matched_component_id"] is not None]
    unresolved = [e for e in ocr_entries if e["matched_component_id"] is None]
    assert len(matched) >= 1
    assert any(e["matched_refdes"] is not None for e in matched)
    assert any(e["raw_text"] == "UNMATCHED_NOTE" for e in unresolved)
    for entry in ocr_entries:
        assert {
            "raw_text",
            "bbox",
            "confidence",
            "matched_component_id",
            "matched_refdes",
        }.issubset(entry.keys())


def test_include_xray_emits_side_by_side_comparison_mask_when_dual_wire_segmenters_loaded() -> None:
    sample = SyntheticRlcGenerator(seed=13).generate_sample("dc_divider", degraded=False)
    fake_unet = _CountingFakeUnetSegmenter()
    ip_seg = ClassicalIpWireExtractor()
    base = PipelineOrchestrator.from_ip_baseline(
        detector=OracleDetectorAdapter(sample.detections),
        ocr=OracleOcrAdapter(sample.texts),
        config=PipelineConfig(mode="dl_hybrid", wire_mode="unet"),
    )
    orch_unet = PipelineOrchestrator(
        preprocessor=base.preprocessor,
        detector=base.detector,
        wire_segmenter=fake_unet,
        topology_builder=base.topology_builder,
        ocr=base.ocr,
        associator=base.associator,
        refiner=base.refiner,
        erc_validator=base.erc_validator,
        simulator=base.simulator,
        config=base.config,
        _alt_wire_segmenters={"unet": fake_unet, "ip": ip_seg},
    )

    # Normal parse without X-Ray must not invoke the alternate segmenter.
    orch_ip = orch_unet.with_overrides(wire_mode="ip")
    fake_unet.calls = 0
    res_no_xray = orch_ip.parse(sample.image_rgb, include_xray=False)
    assert res_no_xray.xray_artifacts == []
    assert fake_unet.calls == 0

    # Active wire_mode="unet" emits ip_comparison_binary alongside unet_binary.
    res_unet = orch_unet.parse(sample.image_rgb, include_xray=True)
    by_name_unet = {art.name: art for art in res_unet.xray_artifacts}
    assert "unet_binary" in by_name_unet
    assert by_name_unet["unet_binary"].metadata["wire_mode"] == "unet"
    assert isinstance(by_name_unet["unet_binary"].metadata["fg_ratio"], float)
    assert "ip_comparison_binary" in by_name_unet
    ip_cmp = by_name_unet["ip_comparison_binary"]
    assert ip_cmp.stage == "wire"
    assert (ip_cmp.width, ip_cmp.height) == res_unet.circuit_ir.image_size
    assert ip_cmp.metadata["wire_mode"] == "ip"
    assert isinstance(ip_cmp.metadata["fg_ratio"], float)

    # Switching to wire_mode="ip" emits unet_comparison_binary.
    res_ip = orch_ip.parse(sample.image_rgb, include_xray=True)
    by_name_ip = {art.name: art for art in res_ip.xray_artifacts}
    assert "unet_comparison_binary" in by_name_ip
    unet_cmp = by_name_ip["unet_comparison_binary"]
    assert unet_cmp.stage == "wire"
    assert (unet_cmp.width, unet_cmp.height) == res_ip.circuit_ir.image_size
    assert unet_cmp.metadata["wire_mode"] == "unet"
    assert isinstance(unet_cmp.metadata["fg_ratio"], float)
