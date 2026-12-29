"""Milestone 1 Exit-Gate E2E tests for PipelineOrchestrator and PipelineConfig."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from training.synthetic.generator import (
    OracleDetectorAdapter,
    OracleOcrAdapter,
    SyntheticRlcGenerator,
)

from ink2sim.domain.analysis import AcSweepConfig, AnalysisMode
from ink2sim.domain.ir import (
    CircuitIR,
    ComponentNode,
    ComponentParams,
    NetNode,
    PinBinding,
    SchematicPlacement,
)
from ink2sim.domain.registry import ComponentType
from ink2sim.pipeline.config import PipelineConfig
from ink2sim.pipeline.orchestrator import PipelineOrchestrator
from ink2sim.ports.stages import AssociatorPort, TopologyBuilderPort
from ink2sim.stages.association.hungarian_associator import HungarianAssociator
from ink2sim.stages.topology.wire_cc_builder import WireCcTopologyBuilder

_CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


@pytest.mark.parametrize(
    "tmpl,mode",
    [
        ("dc_divider", AnalysisMode.OP),
        ("dc_bridge_with_crossover", AnalysisMode.OP),
        ("ac_rc_lowpass", AnalysisMode.AC),
        ("ac_rlc_bandpass", AnalysisMode.AC),
    ],
)
def test_m1_exit_gate_ip_wire_topology_and_ngspice_match_within_half_percent(tmpl, mode):
    sample = SyntheticRlcGenerator(seed=42).generate_sample(tmpl, degraded=False)
    orch = PipelineOrchestrator.from_ip_baseline(
        detector=OracleDetectorAdapter(sample.detections),
        ocr=OracleOcrAdapter(sample.texts),
    )
    parse_res, sim_res = orch.parse_and_simulate(
        sample.image_rgb,
        analysis=mode,
        ac_config=AcSweepConfig(f_start_hz=1.0, f_stop_hz=1e6, pts_per_decade=20),
        include_xray=True,
    )
    assert parse_res.erc_report.passed is True
    assert sim_res.converged is True
    assert len(parse_res.xray_artifacts) >= 4
    if mode == AnalysisMode.OP:
        gt_vals = sorted(sample.ground_truth_sim.dc_op.node_voltages.values())
        pred_vals = sorted(sim_res.dc_op.node_voltages.values())
        assert len(gt_vals) == len(pred_vals)
        assert all(
            math.isclose(g, p, rel_tol=0.005, abs_tol=1e-4) for g, p in zip(gt_vals, pred_vals)
        )
    else:
        gt_mags = sorted(
            t.mag_db[-1] for t in sample.ground_truth_sim.ac_sweep.node_traces.values()
        )
        pred_mags = sorted(t.mag_db[-1] for t in sim_res.ac_sweep.node_traces.values())
        assert len(gt_mags) == len(pred_mags)
        assert all(math.isclose(g, p, abs_tol=0.05) for g, p in zip(gt_mags, pred_mags))


def test_reconciled_port_protocols_match_concrete_stage_adapters():
    assert isinstance(WireCcTopologyBuilder(), TopologyBuilderPort)
    assert isinstance(HungarianAssociator(), AssociatorPort)


def test_pipeline_config_loads_yaml_presets():
    ip_cfg = PipelineConfig.from_yaml(_CONFIGS_DIR / "ip_baseline.yaml")
    assert ip_cfg.mode == "ip_baseline"
    assert ip_cfg.wire_mode == "ip"
    assert ip_cfg.crossing_mode == "180deg"
    assert ip_cfg.assoc_mode == "hungarian3"
    assert ip_cfg.long_side == 1024
    assert ip_cfg.bleed_floating_ac is False
    assert ip_cfg.ngspice_timeout_s == 10.0

    dl_cfg = PipelineConfig.from_yaml(_CONFIGS_DIR / "dl_hybrid.yaml")
    assert dl_cfg.mode == "dl_hybrid"
    assert dl_cfg.wire_mode == "unet"
    assert dl_cfg.crossing_mode == "180deg"
    assert dl_cfg.assoc_mode == "hungarian3"


def test_orchestrator_records_timings_and_xray_stages():
    sample = SyntheticRlcGenerator(seed=7).generate_sample("dc_divider", degraded=False)
    orch = PipelineOrchestrator.from_ip_baseline(
        detector=OracleDetectorAdapter(sample.detections),
        ocr=OracleOcrAdapter(sample.texts),
    )
    parse_res = orch.parse(sample.image_rgb, include_xray=True)
    expected_timings = {
        "preprocess",
        "detect",
        "wire",
        "topology",
        "ocr",
        "associate",
        "refine",
        "layout",
        "erc",
    }
    assert expected_timings.issubset(parse_res.timings_ms.keys())
    assert all(val >= 0.0 for val in parse_res.timings_ms.values())
    xray_names = {art.name for art in parse_res.xray_artifacts}
    assert {
        "denoised",
        "clahe",
        "thresholded",
        "morphed",
        "skeleton",
        "suppressed_wire_mask",
        "wire_cc_color",
        "topology_graph",
    }.issubset(xray_names)
    assert all(
        art.image_b64 and art.width > 0 and art.height > 0 for art in parse_res.xray_artifacts
    )
    assert any(net.schematic_polylines for net in parse_res.circuit_ir.nets)


def test_orchestrator_bleed_floating_ac_capacitive_divider():
    ir = CircuitIR(
        image_size=(640, 480),
        components=[
            ComponentNode(
                id="V1",
                type=ComponentType.VAC,
                refdes="V1",
                schematic_layout=SchematicPlacement(gx=1, gy=2),
                pins=[PinBinding(slot="p0", net_id="in"), PinBinding(slot="p1", net_id="0")],
                params=ComponentParams(ac_mag_si=2.0),
            ),
            ComponentNode(
                id="C1",
                type=ComponentType.CAPACITOR,
                refdes="C1",
                schematic_layout=SchematicPlacement(gx=3, gy=1),
                pins=[PinBinding(slot="p0", net_id="in"), PinBinding(slot="p1", net_id="mid")],
                params=ComponentParams(value_si=1e-6),
            ),
            ComponentNode(
                id="C2",
                type=ComponentType.CAPACITOR,
                refdes="C2",
                schematic_layout=SchematicPlacement(gx=5, gy=2),
                pins=[PinBinding(slot="p0", net_id="mid"), PinBinding(slot="p1", net_id="0")],
                params=ComponentParams(value_si=1e-6),
            ),
            ComponentNode(
                id="G1",
                type=ComponentType.GND,
                refdes="G1",
                schematic_layout=SchematicPlacement(gx=1, gy=4),
                pins=[PinBinding(slot="p0", net_id="0")],
            ),
        ],
        nets=[
            NetNode(id="0", is_ground=True),
            NetNode(id="in"),
            NetNode(id="mid"),
        ],
    )
    orch = PipelineOrchestrator.from_ip_baseline(
        detector=OracleDetectorAdapter([]),
        ocr=OracleOcrAdapter([]),
    )
    ac_cfg = AcSweepConfig(f_start_hz=100.0, f_stop_hz=1000.0, pts_per_decade=5)

    blocked = orch.simulate(ir, AnalysisMode.AC, ac_config=ac_cfg, bleed_floating_ac=False)
    assert blocked.converged is False
    assert any(
        d.code == "NO_DC_PATH_TO_GROUND" and "mid" in d.net_ids
        for d in blocked.erc_report.diagnostics
    )

    bled = orch.simulate(ir, AnalysisMode.AC, ac_config=ac_cfg, bleed_floating_ac=True)
    assert bled.converged is True
    assert bled.injected_bleed_nodes == ["mid"]
    # Equal series capacitors split 2.0 V AC in half -> 1.0 V (0 dB).
    assert math.isclose(bled.ac_sweep.node_traces["mid"].mag_db[0], 0.0, abs_tol=0.05)


def test_parse_and_simulate_passes_analysis_mode_into_erc():
    sample = SyntheticRlcGenerator(seed=11).generate_sample("ac_rc_lowpass", degraded=False)
    orch = PipelineOrchestrator.from_ip_baseline(
        detector=OracleDetectorAdapter(sample.detections),
        ocr=OracleOcrAdapter(sample.texts),
    )
    parse_res, sim_res = orch.parse_and_simulate(
        sample.image_rgb,
        analysis=AnalysisMode.AC,
        ac_config=AcSweepConfig(f_start_hz=1.0, f_stop_hz=1e6, pts_per_decade=10),
    )
    assert parse_res.erc_report.passed == sim_res.erc_report.passed
    assert sim_res.converged is True


def test_with_overrides_preserves_concrete_adapter_kwargs():
    base = PipelineOrchestrator.from_ip_baseline(
        detector=OracleDetectorAdapter([]),
        ocr=OracleOcrAdapter([]),
    )
    topo = WireCcTopologyBuilder(
        crossing_mode="180deg",
        snap_radius_px=37.5,
        bridge_radius_px=19.0,
    )
    assoc = HungarianAssociator(mode="hungarian3", scale_alpha=6.5)
    custom = PipelineOrchestrator(
        preprocessor=base.preprocessor,
        detector=base.detector,
        wire_segmenter=base.wire_segmenter,
        topology_builder=topo,
        ocr=base.ocr,
        associator=assoc,
        refiner=base.refiner,
        erc_validator=base.erc_validator,
        simulator=base.simulator,
        config=base.config,
    )

    assert custom.with_overrides() is custom
    overridden = custom.with_overrides(crossing_mode="twopass", assoc_mode="nearest")

    assert overridden.config.crossing_mode == "twopass"
    assert overridden.config.assoc_mode == "nearest"
    assert isinstance(overridden.topology_builder, WireCcTopologyBuilder)
    assert overridden.topology_builder.crossing_mode == "twopass"
    assert overridden.topology_builder.snap_radius_px == 37.5
    assert overridden.topology_builder.bridge_radius_px == 19.0
    assert isinstance(overridden.associator, HungarianAssociator)
    assert overridden.associator.mode == "nearest"
    assert overridden.associator.scale_alpha == 6.5

    # Original orchestrator and adapters remain untouched.
    assert custom.config.crossing_mode == "180deg"
    assert custom.config.assoc_mode == "hungarian3"
    assert custom.topology_builder.crossing_mode == "180deg"
    assert custom.associator.mode == "hungarian3"


def test_with_overrides_refuses_silent_replacement_of_custom_adapters():
    class _CustomTopology:
        def build(self, image_size, wire_mask, detections):
            raise NotImplementedError

    class _CustomAssociator:
        def associate(self, components, texts):
            raise NotImplementedError

    base = PipelineOrchestrator.from_ip_baseline(
        detector=OracleDetectorAdapter([]),
        ocr=OracleOcrAdapter([]),
    )
    custom = PipelineOrchestrator(
        preprocessor=base.preprocessor,
        detector=base.detector,
        wire_segmenter=base.wire_segmenter,
        topology_builder=_CustomTopology(),
        ocr=base.ocr,
        associator=_CustomAssociator(),
        refiner=base.refiner,
        erc_validator=base.erc_validator,
        simulator=base.simulator,
        config=base.config,
    )

    with pytest.raises(ValueError, match="_CustomTopology"):
        custom.with_overrides(crossing_mode="twopass")
    with pytest.raises(ValueError, match="_CustomAssociator"):
        custom.with_overrides(assoc_mode="nearest")
