"""Tests for the partial-GT 5-level non-nested evaluation harness and `ink2sim eval` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from training.eval.metrics import (
    compare_ac_sweep,
    compare_dc_op,
    compute_box_map,
    compute_cer_wer,
    compute_terminal_pair_prf1,
    compute_wire_iou,
    find_bipartite_net_mapping,
    is_bipartite_isomorphic,
)
from training.eval.runner import FiveLevelEvalRunner
from training.synthetic.generator import SyntheticRlcGenerator
from typer.testing import CliRunner

from ink2sim.cli.main import app
from ink2sim.domain.analysis import AcSweepResult, AcTrace, AnalysisMode, DcOpResult
from ink2sim.domain.ir import (
    CircuitIR,
    ComponentNode,
    ComponentParams,
    NetNode,
    PinBinding,
    SchematicPlacement,
    SketchGeometry,
)
from ink2sim.domain.registry import ComponentType
from ink2sim.ports.stages import RawDetection
from ink2sim.stages.spice.ngspice_runner import NgspiceRunner


def _rc_lpf(vac_flipped: bool = False, net_out_name: str = "out"):
    v_pins = [("p0", "0"), ("p1", "in")] if vac_flipped else [("p0", "in"), ("p1", "0")]
    return CircuitIR(
        image_size=(1024, 1024),
        components=[
            ComponentNode(
                id="V1",
                type=ComponentType.VAC,
                refdes="V1",
                schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                pins=[PinBinding(slot=s, net_id=n) for s, n in v_pins],
                params=ComponentParams(ac_mag_si=1.0),
            ),
            ComponentNode(
                id="R1",
                type=ComponentType.RESISTOR,
                refdes="R1",
                schematic_layout=SchematicPlacement(gx=2, gy=0, orientation_deg=0),
                pins=[
                    PinBinding(slot="p0", net_id="in"),
                    PinBinding(slot="p1", net_id=net_out_name),
                ],
                params=ComponentParams(value_si=10_000.0),
            ),
            ComponentNode(
                id="C1",
                type=ComponentType.CAPACITOR,
                refdes="C1",
                schematic_layout=SchematicPlacement(gx=4, gy=0, orientation_deg=0),
                pins=[
                    PinBinding(slot="p0", net_id=net_out_name),
                    PinBinding(slot="p1", net_id="0"),
                ],
                params=ComponentParams(value_si=0.1e-6),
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
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in"), NetNode(id=net_out_name)],
    )


def _dc_divider_ir(
    vdc_flipped: bool = False,
    r1_flipped: bool = False,
    r1_refdes: str = "R1",
    r1_bbox: tuple[float, float, float, float] | None = None,
    net_out_name: str = "out",
) -> CircuitIR:
    v_pins = [("pos", "0"), ("neg", "in")] if vdc_flipped else [("pos", "in"), ("neg", "0")]
    r1_pins = (
        [("p0", net_out_name), ("p1", "in")]
        if r1_flipped
        else [("p0", "in"), ("p1", net_out_name)]
    )
    r1_geom = SketchGeometry(bbox=r1_bbox) if r1_bbox is not None else None
    return CircuitIR(
        image_size=(1024, 1024),
        components=[
            ComponentNode(
                id="V1",
                type=ComponentType.VDC,
                refdes="V1",
                schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                pins=[PinBinding(slot=s, net_id=n) for s, n in v_pins],
                params=ComponentParams(dc_value_si=10.0, polarity_explicit=True),
            ),
            ComponentNode(
                id="R1",
                type=ComponentType.RESISTOR,
                refdes=r1_refdes,
                sketch_geometry=r1_geom,
                schematic_layout=SchematicPlacement(gx=2, gy=0, orientation_deg=0),
                pins=[PinBinding(slot=s, net_id=n) for s, n in r1_pins],
                params=ComponentParams(value_si=1000.0),
            ),
            ComponentNode(
                id="R2",
                type=ComponentType.RESISTOR,
                refdes="R2",
                schematic_layout=SchematicPlacement(gx=4, gy=0, orientation_deg=0),
                pins=[
                    PinBinding(slot="p0", net_id=net_out_name),
                    PinBinding(slot="p1", net_id="0"),
                ],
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
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in"), NetNode(id=net_out_name)],
    )


def test_bipartite_isomorphism_and_terminal_pair_f1_invariant_to_net_naming():
    gt = _rc_lpf(vac_flipped=False, net_out_name="out")
    pred = _rc_lpf(vac_flipped=False, net_out_name="N_arbitrary_7")
    assert is_bipartite_isomorphic(pred, gt) is True
    tp = compute_terminal_pair_prf1(pred, gt)
    assert tp["f1"] == 1.0 and tp["edit_count"] == 0


def test_ac_level5_handles_unmarked_vac_180_phase_flip_rule():
    runner = NgspiceRunner()
    gt_sim = runner.simulate(_rc_lpf(vac_flipped=False), AnalysisMode.AC)
    flipped_sim = runner.simulate(_rc_lpf(vac_flipped=True), AnalysisMode.AC)
    assert (
        compare_ac_sweep(
            flipped_sim.ac_sweep, gt_sim.ac_sweep, rel_tol=0.01, allow_180_phase_flip=True
        )
        is True
    )
    assert (
        compare_ac_sweep(
            flipped_sim.ac_sweep, gt_sim.ac_sweep, rel_tol=0.01, allow_180_phase_flip=False
        )
        is False
    )


def test_five_level_eval_runner_executes_on_synthetic_manifest(tmp_path: Path):
    gen = SyntheticRlcGenerator(seed=99)
    manifest = gen.generate_dataset(
        tmp_path / "syn",
        n_samples=4,
        degraded=False,
        split_templates=["dc_divider", "ac_rc_lowpass"],
    )
    report = FiveLevelEvalRunner(use_oracle_perception=True).evaluate_manifest(manifest)
    assert report["level2_erc"]["pass_rate"] == 1.0
    assert report["level3_topology"]["bipartite_isomorphism_rate"] == 1.0
    assert report["level4_executability"]["overall_rate"] == 1.0
    assert report["level5_functional"]["tol_1pct_rate"] == 1.0
    assert report["level5_functional"]["tol_5pct_rate"] == 1.0


def test_level1_box_map_wire_iou_and_cer_wer():
    gt = [
        RawDetection(type=ComponentType.RESISTOR, bbox=(0.0, 0.0, 10.0, 10.0), confidence=1.0),
        RawDetection(type=ComponentType.CAPACITOR, bbox=(20.0, 20.0, 30.0, 30.0), confidence=1.0),
    ]
    exact = compute_box_map([gt], [gt])
    assert exact["map50"] == pytest.approx(1.0)
    assert exact["map50_95"] == pytest.approx(1.0)

    # Shifted box [0,0,10,10] vs [2.5,0,12.5,10] -> inter=75, union=125 -> IoU=0.60.
    # Passes 0.50, 0.55, 0.60 (3/10 thresholds -> map50_95 = 0.30).
    shifted_pred = [
        RawDetection(type=ComponentType.RESISTOR, bbox=(2.5, 0.0, 12.5, 10.0), confidence=0.9),
    ]
    shifted_gt = [
        RawDetection(type=ComponentType.RESISTOR, bbox=(0.0, 0.0, 10.0, 10.0), confidence=1.0),
    ]
    shifted = compute_box_map([shifted_pred], [shifted_gt])
    assert shifted["map50"] == pytest.approx(1.0)
    assert shifted["map50_95"] == pytest.approx(0.3)

    gt_mask = np.zeros((10, 10), dtype=bool)
    gt_mask[2:6, 2:6] = True
    pred_mask = np.zeros((10, 10), dtype=bool)
    pred_mask[2:6, 4:8] = True
    assert compute_wire_iou(gt_mask, gt_mask) == pytest.approx(1.0)
    assert compute_wire_iou(pred_mask, gt_mask) == pytest.approx(8.0 / 24.0)
    assert compute_wire_iou(np.zeros((4, 4), dtype=bool), np.zeros((4, 4), dtype=bool)) == 1.0

    cer0, wer0 = compute_cer_wer(["10kΩ", "5V DC"], ["10kΩ", "5V DC"])
    assert cer0 == 0.0 and wer0 == 0.0
    cer, wer = compute_cer_wer(["10kO", "5V AC"], ["10kΩ", "5V DC"])
    # Char edits: 1 ("O"->"Ω") + 1 ("A"->"D") = 2 over 4 + 5 = 9 chars.
    # Word edits: 1 ("10kO"->"10kΩ") + 1 ("AC"->"DC") = 2 over 1 + 2 = 3 words.
    assert cer == pytest.approx(2.0 / 9.0)
    assert wer == pytest.approx(2.0 / 3.0)


def test_level3_rejects_polarized_vdc_flip_and_allows_unpolarized_swaps():
    gt = _dc_divider_ir(vdc_flipped=False)
    flipped_vdc = _dc_divider_ir(vdc_flipped=True)
    assert is_bipartite_isomorphic(flipped_vdc, gt) is False
    tp_flip = compute_terminal_pair_prf1(flipped_vdc, gt)
    assert tp_flip["f1"] < 1.0
    assert tp_flip["edit_count"] > 0

    flipped_r = _dc_divider_ir(r1_flipped=True, net_out_name="N9")
    assert is_bipartite_isomorphic(flipped_r, gt) is True
    assert find_bipartite_net_mapping(flipped_r, gt) == {
        "0": "0",
        "in": "in",
        "N9": "out",
    }
    tp_r = compute_terminal_pair_prf1(flipped_r, gt)
    assert tp_r["f1"] == 1.0 and tp_r["edit_count"] == 0 and tp_r["ned"] == 0.0

    # RefDes mismatch with matching bbox IoU falls back to bbox-IoU component pairing.
    gt_box = _dc_divider_ir(r1_refdes="R1", r1_bbox=(100.0, 100.0, 200.0, 140.0))
    pred_box = _dc_divider_ir(r1_refdes="R_ocr", r1_bbox=(105.0, 100.0, 205.0, 140.0))
    tp_box = compute_terminal_pair_prf1(pred_box, gt_box)
    assert tp_box["f1"] == 1.0 and tp_box["edit_count"] == 0

    # Self-shorted resistor (multi-edge in bipartite graph) is not isomorphic.
    shorted = gt.model_copy(deep=True)
    shorted.components[1].pins = [
        PinBinding(slot="p0", net_id="in"),
        PinBinding(slot="p1", net_id="in"),
    ]
    assert is_bipartite_isomorphic(shorted, gt) is False


def test_level5_dc_op_and_ac_relative_phase_checks():
    gt_dc = DcOpResult(
        node_voltages={"in": 10.0, "out": 5.0},
        branch_currents={"V1": -0.005, "R1": 0.005, "R2": 0.005},
    )
    pred_dc = DcOpResult(
        node_voltages={"N1": 10.0, "N2": 5.1},
        branch_currents={"V1": -0.005, "R1": 0.005, "R2": 0.005},
    )
    assert (
        compare_dc_op(pred_dc, gt_dc, rel_tol=0.01, net_mapping={"N1": "in", "N2": "out"})
        is False
    )
    assert (
        compare_dc_op(pred_dc, gt_dc, rel_tol=0.05, net_mapping={"N1": "in", "N2": "out"})
        is True
    )
    assert (
        compare_dc_op(pred_dc, gt_dc, rel_tol=0.05, net_mapping={"N1": "in", "N2": "in"})
        is False
    )

    # Reject inconsistent inter-node relative phase even when allow_180_phase_flip=True.
    gt_ac = AcSweepResult(
        freq_hz=[100.0, 1000.0],
        node_traces={
            "in": AcTrace(mag_db=[0.0, 0.0], phase_deg=[0.0, 0.0]),
            "out": AcTrace(mag_db=[-3.0, -20.0], phase_deg=[-45.0, -85.0]),
        },
    )
    bad_rel_ac = AcSweepResult(
        freq_hz=[100.0, 1000.0],
        node_traces={
            "N_in": AcTrace(mag_db=[0.0, 0.0], phase_deg=[180.0, 180.0]),
            "N_out": AcTrace(mag_db=[-3.0, -20.0], phase_deg=[-45.0, -85.0]),
        },
    )
    assert (
        compare_ac_sweep(
            bad_rel_ac,
            gt_ac,
            rel_tol=0.01,
            allow_180_phase_flip=True,
            net_mapping={"N_in": "in", "N_out": "out"},
        )
        is False
    )


def test_partial_gt_manifest_skips_missing_levels_without_error(tmp_path: Path):
    gen = SyntheticRlcGenerator(seed=17)
    full_manifest = gen.generate_dataset(
        tmp_path / "full",
        n_samples=1,
        degraded=False,
        split_templates=["dc_divider"],
    )
    data = json.loads(full_manifest.read_text(encoding="utf-8"))
    sample = data["samples"][0]

    # Strip Level 3 and Level 5 GT fields (e.g., CGHD / Digitize-HCD style partial GT).
    sample.pop("ground_truth_ir")
    sample.pop("ground_truth_sim")
    img_path = full_manifest.parent / sample["image_path"]
    assert img_path.exists()
    Image.open(img_path).verify()

    partial_path = full_manifest.parent / "partial_manifest.json"
    partial_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    report = FiveLevelEvalRunner(use_oracle_perception=True).evaluate_manifest(partial_path)
    assert report["level1_perception"]["n_evaluated"] == 1
    assert report["level1_perception"]["map50"] == pytest.approx(1.0)
    assert report["level1_perception"]["cer"] == 0.0
    assert report["level1_perception"]["wer"] == 0.0
    assert report["level1_perception"]["mean_wire_iou"] is not None
    assert report["level2_erc"]["n_evaluated"] == 1
    assert report["level3_topology"]["n_evaluated"] == 0
    assert report["level3_topology"]["bipartite_isomorphism_rate"] is None
    assert report["level4_executability"]["n_evaluated"] == 1
    assert report["level5_functional"]["n_evaluated"] == 0
    assert report["level5_functional"]["tol_1pct_rate"] is None

    subset_report = FiveLevelEvalRunner(use_oracle_perception=True).evaluate_manifest(
        full_manifest, levels={3}
    )
    assert subset_report["level1_perception"]["n_evaluated"] == 0
    assert subset_report["level2_erc"]["n_evaluated"] == 0
    assert subset_report["level3_topology"]["n_evaluated"] == 1
    assert subset_report["level4_executability"]["n_evaluated"] == 0
    assert subset_report["level5_functional"]["n_evaluated"] == 0

    with pytest.raises(RuntimeError, match="orchestrator"):
        FiveLevelEvalRunner(use_oracle_perception=False).evaluate_manifest(partial_path)


def test_cli_eval_command_runs_with_oracle_and_refuses_without_weights(tmp_path: Path):
    gen = SyntheticRlcGenerator(seed=23)
    manifest = gen.generate_dataset(
        tmp_path / "cli_syn",
        n_samples=2,
        degraded=False,
        split_templates=["dc_divider", "ac_rc_lowpass"],
    )
    report_path = tmp_path / "report.json"
    cli = CliRunner()

    ok = cli.invoke(
        app,
        [
            "eval",
            "--dataset",
            str(manifest),
            "--mode",
            "ip_baseline",
            "--oracle",
            "--report",
            str(report_path),
        ],
    )
    assert ok.exit_code == 0, ok.output
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["level2_erc"]["pass_rate"] == 1.0
    assert payload["level3_topology"]["bipartite_isomorphism_rate"] == 1.0
    assert payload["level4_executability"]["overall_rate"] == 1.0
    assert payload["level5_functional"]["tol_1pct_rate"] == 1.0

    no_oracle = cli.invoke(
        app,
        ["eval", "--dataset", str(manifest), "--mode", "ip_baseline", "--no-oracle"],
    )
    assert no_oracle.exit_code == 1

    missing = cli.invoke(
        app,
        ["eval", "--dataset", str(tmp_path / "missing.json"), "--oracle"],
    )
    assert missing.exit_code == 2
