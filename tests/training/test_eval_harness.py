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
    find_bipartite_isomorphism,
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
from ink2sim.pipeline.config import PipelineConfig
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


def test_dl_hybrid_mode_refused_in_oracle_runner_and_cli(tmp_path: Path):
    gen = SyntheticRlcGenerator(seed=31)
    manifest = gen.generate_dataset(
        tmp_path / "dl_syn",
        n_samples=1,
        degraded=False,
        split_templates=["dc_divider"],
    )
    with pytest.raises(RuntimeError, match="dl_hybrid"):
        FiveLevelEvalRunner(
            use_oracle_perception=True,
            config=PipelineConfig(mode="dl_hybrid"),
        ).evaluate_manifest(manifest)

    cli = CliRunner()
    res = cli.invoke(
        app,
        ["eval", "--dataset", str(manifest), "--mode", "dl_hybrid", "--oracle"],
    )
    assert res.exit_code == 1
    assert "dl_hybrid" in res.output

    dl_yaml = Path(__file__).resolve().parents[2] / "configs" / "dl_hybrid.yaml"
    res_yaml = cli.invoke(
        app,
        ["eval", "--dataset", str(manifest), "--config", str(dl_yaml), "--oracle"],
    )
    assert res_yaml.exit_code == 1
    assert "dl_hybrid" in res_yaml.output


def _parallel_dividers_ir(
    *,
    swap_branch_order: bool = False,
    net_in: str = "in",
    net_a: str = "mid_a",
    net_b: str = "mid_b",
    r_names: tuple[str, str, str, str] = ("R1", "R2", "R3", "R4"),
) -> CircuitIR:
    branch_a = [
        ComponentNode(
            id="ra_top",
            type=ComponentType.RESISTOR,
            refdes=r_names[0],
            schematic_layout=SchematicPlacement(gx=2, gy=0),
            pins=[PinBinding(slot="p0", net_id=net_in), PinBinding(slot="p1", net_id=net_a)],
            params=ComponentParams(value_si=1000.0),
        ),
        ComponentNode(
            id="ra_bot",
            type=ComponentType.RESISTOR,
            refdes=r_names[1],
            schematic_layout=SchematicPlacement(gx=2, gy=2),
            pins=[PinBinding(slot="p0", net_id=net_a), PinBinding(slot="p1", net_id="0")],
            params=ComponentParams(value_si=9000.0),
        ),
    ]
    branch_b = [
        ComponentNode(
            id="rb_top",
            type=ComponentType.RESISTOR,
            refdes=r_names[2],
            schematic_layout=SchematicPlacement(gx=4, gy=0),
            pins=[PinBinding(slot="p0", net_id=net_in), PinBinding(slot="p1", net_id=net_b)],
            params=ComponentParams(value_si=9000.0),
        ),
        ComponentNode(
            id="rb_bot",
            type=ComponentType.RESISTOR,
            refdes=r_names[3],
            schematic_layout=SchematicPlacement(gx=4, gy=2),
            pins=[PinBinding(slot="p0", net_id=net_b), PinBinding(slot="p1", net_id="0")],
            params=ComponentParams(value_si=1000.0),
        ),
    ]
    resistors = [*branch_b, *branch_a] if swap_branch_order else [*branch_a, *branch_b]
    return CircuitIR(
        image_size=(1024, 1024),
        components=[
            ComponentNode(
                id="V1",
                type=ComponentType.VDC,
                refdes="V1",
                schematic_layout=SchematicPlacement(gx=0, gy=1),
                pins=[PinBinding(slot="pos", net_id=net_in), PinBinding(slot="neg", net_id="0")],
                params=ComponentParams(dc_value_si=10.0, polarity_explicit=True),
            ),
            *resistors,
            ComponentNode(
                id="G1",
                type=ComponentType.GND,
                refdes="G1",
                schematic_layout=SchematicPlacement(gx=0, gy=3),
                pins=[PinBinding(slot="p0", net_id="0")],
            ),
        ],
        nets=[
            NetNode(id="0", is_ground=True),
            NetNode(id=net_in),
            NetNode(id=net_a),
            NetNode(id=net_b),
        ],
    )


def test_find_bipartite_net_mapping_aligns_symmetric_parallel_dividers_by_value():
    gt = _parallel_dividers_ir()
    # Reverse branch insertion order AND rename all non-ground nets & resistor RefDes.
    pred = _parallel_dividers_ir(
        swap_branch_order=True,
        net_in="N_in",
        net_a="N_y",
        net_b="N_x",
        r_names=("Ra", "Rb", "Rc", "Rd"),
    )
    iso = find_bipartite_isomorphism(pred, gt)
    assert iso is not None
    net_map, comp_map, unpol = iso
    assert net_map == {"0": "0", "N_in": "in", "N_y": "mid_a", "N_x": "mid_b"}
    assert comp_map == {"V1": "V1", "Ra": "R1", "Rb": "R2", "Rc": "R3", "Rd": "R4"}
    assert unpol == {"R1", "R2", "R3", "R4"}

    runner = NgspiceRunner()
    gt_sim = runner.simulate(gt, AnalysisMode.OP)
    pred_sim = runner.simulate(pred, AnalysisMode.OP)
    assert gt_sim.converged and pred_sim.converged
    assert gt_sim.dc_op.node_voltages["mid_a"] == pytest.approx(9.0, rel=1e-4)
    assert gt_sim.dc_op.node_voltages["mid_b"] == pytest.approx(1.0, rel=1e-4)
    assert (
        compare_dc_op(
            pred_sim.dc_op,
            gt_sim.dc_op,
            rel_tol=0.01,
            net_mapping=net_map,
            component_mapping=comp_map,
            unpolarized_refdes=unpol,
        )
        is True
    )


def test_compare_dc_op_allows_renamed_and_pin_swapped_resistor_but_rejects_flipped_vdc():
    runner = NgspiceRunner()
    gt = _dc_divider_ir(vdc_flipped=False, r1_flipped=False, r1_refdes="R1", net_out_name="out")
    swapped = _dc_divider_ir(
        vdc_flipped=False, r1_flipped=True, r1_refdes="R_renamed", net_out_name="N_out"
    )
    flipped_vdc = _dc_divider_ir(vdc_flipped=True)

    gt_sim = runner.simulate(gt, AnalysisMode.OP)
    swapped_sim = runner.simulate(swapped, AnalysisMode.OP)
    flipped_sim = runner.simulate(flipped_vdc, AnalysisMode.OP)
    assert gt_sim.converged and swapped_sim.converged and flipped_sim.converged

    # Confirm ngspice really negated R1's branch current when its pins were swapped.
    assert swapped_sim.dc_op.branch_currents["R_renamed"] == pytest.approx(
        -gt_sim.dc_op.branch_currents["R1"], rel=1e-4
    )

    iso = find_bipartite_isomorphism(swapped, gt)
    assert iso is not None
    net_map, comp_map, unpol = iso
    assert "R1" in unpol and "R2" in unpol and "V1" not in unpol
    assert (
        compare_dc_op(
            swapped_sim.dc_op,
            gt_sim.dc_op,
            rel_tol=0.01,
            net_mapping=net_map,
            component_mapping=comp_map,
            unpolarized_refdes=unpol,
        )
        is True
    )
    # Backward compatibility: without optional mappings, renamed keys still mismatch.
    assert compare_dc_op(swapped_sim.dc_op, gt_sim.dc_op, rel_tol=0.01) is False

    # Polarized VDC flip fails both isomorphism and DC comparison (even with passive unpol set).
    assert find_bipartite_isomorphism(flipped_vdc, gt) is None
    assert (
        compare_dc_op(
            flipped_sim.dc_op,
            gt_sim.dc_op,
            rel_tol=0.01,
            unpolarized_refdes={"R1", "R2"},
        )
        is False
    )

    # Polarized source current remains strictly signed even when node voltages match.
    bad_v_sign = gt_sim.dc_op.model_copy(deep=True)
    bad_v_sign.branch_currents["V1"] = -gt_sim.dc_op.branch_currents["V1"]
    assert (
        compare_dc_op(
            bad_v_sign,
            gt_sim.dc_op,
            rel_tol=0.01,
            unpolarized_refdes={"R1", "R2"},
        )
        is False
    )


def test_compare_dc_op_rejects_empty_gt_and_ac_guards_overflow():
    assert compare_dc_op(DcOpResult(), DcOpResult(), rel_tol=0.01) is False
    assert (
        compare_dc_op(DcOpResult(node_voltages={"out": 5.0}), DcOpResult(), rel_tol=0.01) is False
    )

    overflow_ac = AcSweepResult(
        freq_hz=[100.0],
        node_traces={"out": AcTrace(mag_db=[10_000.0], phase_deg=[0.0])},
    )
    assert (
        compare_ac_sweep(
            overflow_ac,
            overflow_ac,
            rel_tol=0.01,
            allow_180_phase_flip=False,
        )
        is False
    )
