"""Unit tests for CIR canonicalization, Static Physics ERC, and 3-section SPICE compiler."""

from __future__ import annotations

import pytest

from ink2sim.domain.analysis import AcSweepConfig, AnalysisMode
from ink2sim.domain.ir import (
    CircuitIR,
    ComponentNode,
    ComponentParams,
    ErcDiagnostic,
    NetNode,
    PinBinding,
    SchematicPlacement,
)
from ink2sim.domain.registry import ComponentType
from ink2sim.ports.stages import ErcValidatorPort
from ink2sim.stages.spice.compiler import SpiceNetlistCompiler, validate_netlist_closure
from ink2sim.stages.spice.erc import StaticPhysicsErcValidator


def _part(pid, ctype, pins, **params):
    return ComponentNode(
        id=pid,
        type=ctype,
        refdes=pid,
        schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
        pins=[PinBinding(slot=s, net_id=n, confidence=1.0) for s, n in pins],
        params=ComponentParams(**params),
    )


def test_erc_catches_dangling_pin_silent_failure_class():
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "in"), ("neg", "0")], dc_value_si=5.0),
            _part("R1", ComponentType.RESISTOR, [("p0", "in"), ("p1", "a")], value_si=1000.0),
            _part("R2", ComponentType.RESISTOR, [("p0", "a"), ("p1", "b")], value_si=1000.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in"), NetNode(id="a"), NetNode(id="b")],
    )
    _, report = StaticPhysicsErcValidator().validate(ir, AnalysisMode.OP)
    assert report.passed is False
    assert any(d.code == "DANGLING_PIN" and "b" in d.net_ids for d in report.diagnostics)


def test_erc_catches_floating_capacitor_dc_path_and_allows_explicit_ac_bleed():
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VAC, [("p0", "in"), ("p1", "0")], ac_mag_si=1.0),
            _part("C1", ComponentType.CAPACITOR, [("p0", "in"), ("p1", "mid")], value_si=1e-6),
            _part("C2", ComponentType.CAPACITOR, [("p0", "mid"), ("p1", "0")], value_si=1e-6),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in"), NetNode(id="mid")],
    )
    _, rep_op = StaticPhysicsErcValidator().validate(ir, AnalysisMode.OP)
    assert rep_op.passed is False
    assert any(d.code == "NO_DC_PATH_TO_GROUND" and "mid" in d.net_ids for d in rep_op.diagnostics)

    _, rep_ac_strict = StaticPhysicsErcValidator().validate(
        ir, AnalysisMode.AC, bleed_floating_ac=False
    )
    assert rep_ac_strict.passed is False

    canon, rep_ac_bleed = StaticPhysicsErcValidator().validate(
        ir, AnalysisMode.AC, bleed_floating_ac=True
    )
    assert rep_ac_bleed.passed is True
    assert any(
        d.code == "NO_DC_PATH_TO_GROUND" and d.severity == "warning"
        for d in rep_ac_bleed.diagnostics
    )
    compiled = SpiceNetlistCompiler().compile(
        canon, AnalysisMode.AC, AcSweepConfig(), bleed_floating_ac=True
    )
    assert "mid" in compiled.injected_bleed_nodes
    assert "1G" in compiled.netlist_text


def test_erc_rejects_missing_ground_unsupported_symbol_zero_values_and_vsource_loop():
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "n1"), ("neg", "n2")], dc_value_si=5.0),
            _part("V2", ComponentType.VDC, [("pos", "n1"), ("neg", "n2")], dc_value_si=3.0),
            _part("R1", ComponentType.RESISTOR, [("p0", "n1"), ("p1", "n2")], value_si=0.0),
            _part("R2", ComponentType.RESISTOR, [("p0", "n1"), ("p1", "n2")], value_si=-10.0),
            _part(
                "C1", ComponentType.CAPACITOR, [("p0", "n1"), ("p1", "n2")], value_si=float("nan")
            ),
            _part("U1", ComponentType.UNSUPPORTED_SYMBOL, []),
        ],
        nets=[NetNode(id="n1"), NetNode(id="n2")],
    )
    _, report = StaticPhysicsErcValidator().validate(ir, AnalysisMode.OP)
    codes = {d.code for d in report.diagnostics}
    assert {
        "MISSING_GROUND",
        "VOLTAGE_SOURCE_LOOP",
        "INVALID_VALUE",
        "UNSUPPORTED_COMPONENT_TYPE",
    } <= codes
    assert sum(1 for d in report.diagnostics if d.code == "INVALID_VALUE") == 3
    assert report.suggested_ground_net_id in {"n1", "n2"}

    # Non-ground net literally named "0" without is_ground=True must fail ERC
    bad_gnd = CircuitIR(
        image_size=(1024, 1024),
        components=[_part("V1", ComponentType.VDC, [("pos", "0"), ("neg", "n1")], dc_value_si=5.0)],
        nets=[NetNode(id="0", is_ground=False), NetNode(id="n1", is_ground=False)],
    )
    _, bad_rep = StaticPhysicsErcValidator().validate(bad_gnd, AnalysisMode.OP)
    assert any(d.code == "RESERVED_GROUND_NET_COLLISION" for d in bad_rep.diagnostics)


def test_compiler_sanitizes_net_names_disambiguates_refdes_and_emits_clean_save():
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part(
                "V1",
                ComponentType.VDC,
                [("pos", "IN 1"), ("neg", "0")],
                dc_value_si=5.0,
                ac_mag_si=1.0,
            ),
            _part(
                "R1a", ComponentType.RESISTOR, [("p0", "IN 1"), ("p1", "OUT-node")], value_si=1000.0
            ),
            _part(
                "R1b", ComponentType.RESISTOR, [("p0", "OUT-node"), ("p1", "0")], value_si=1000.0
            ),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="IN 1"), NetNode(id="OUT-node")],
    )
    ir.components[1].refdes = "R1"
    ir.components[2].refdes = "R1"
    canon, rep = StaticPhysicsErcValidator().validate(ir, AnalysisMode.BOTH)
    assert rep.passed is True
    op_net = SpiceNetlistCompiler().compile(canon, AnalysisMode.OP)
    ac_net = SpiceNetlistCompiler().compile(canon, AnalysisMode.AC, AcSweepConfig())
    assert ".save all" in op_net.netlist_text and "@r1[i]" in op_net.netlist_text
    assert "@r1[i]" not in ac_net.netlist_text
    assert ".save all\n" in ac_net.netlist_text
    assert len(op_net.refdes_to_id) == 3  # V1 + two distinct R refdes
    assert op_net.spice_to_net_id[op_net.net_id_to_spice["IN 1"]] == "IN 1"


def test_validator_conforms_to_erc_port():
    validator = StaticPhysicsErcValidator()
    assert isinstance(validator, ErcValidatorPort)


def test_erc_catches_self_shorted_components():
    # Passives and current sources emit warnings and do not block ERC when no errors exist.
    warn_ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "in"), ("neg", "0")], dc_value_si=5.0),
            _part("R1", ComponentType.RESISTOR, [("p0", "in"), ("p1", "in")], value_si=100.0),
            _part("L1", ComponentType.INDUCTOR, [("p0", "in"), ("p1", "in")], value_si=1e-3),
            _part("C1", ComponentType.CAPACITOR, [("p0", "in"), ("p1", "in")], value_si=1e-6),
            _part("I1", ComponentType.IDC, [("tail", "in"), ("head", "in")], dc_value_si=1e-3),
            _part("R2", ComponentType.RESISTOR, [("p0", "in"), ("p1", "0")], value_si=100.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in")],
    )
    _, warn_report = StaticPhysicsErcValidator().validate(warn_ir, AnalysisMode.OP)
    assert warn_report.passed is True
    warn_shorted = [d for d in warn_report.diagnostics if d.code == "SELF_SHORTED_COMPONENT"]
    assert len(warn_shorted) == 4
    assert {cid for d in warn_shorted for cid in d.component_ids} == {"R1", "L1", "C1", "I1"}
    assert all(d.severity == "warning" for d in warn_shorted)

    # Voltage sources (VDC, VAC) emit errors and fail ERC.
    err_ir = warn_ir.model_copy(deep=True)
    err_ir.components.extend(
        [
            _part("V2", ComponentType.VDC, [("pos", "in"), ("neg", "in")], dc_value_si=1.0),
            _part("V3", ComponentType.VAC, [("p0", "in"), ("p1", "in")], ac_mag_si=1.0),
        ]
    )
    _, err_report = StaticPhysicsErcValidator().validate(err_ir, AnalysisMode.OP)
    assert err_report.passed is False
    shorted = {
        d.component_ids[0]: d.severity
        for d in err_report.diagnostics
        if d.code == "SELF_SHORTED_COMPONENT"
    }
    assert shorted == {
        "R1": "warning",
        "L1": "warning",
        "C1": "warning",
        "I1": "warning",
        "V2": "error",
        "V3": "error",
    }


def test_erc_catches_missing_value_and_invalid_source_values():
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "in"), ("neg", "0")]),
            _part("R1", ComponentType.RESISTOR, [("p0", "in"), ("p1", "0")]),
            _part("R2", ComponentType.RESISTOR, [("p0", "in"), ("p1", "0")], value_si=float("inf")),
            _part(
                "V2",
                ComponentType.VAC,
                [("p0", "in2"), ("p1", "0")],
                ac_mag_si=-1.0,
                dc_value_si=float("inf"),
            ),
            _part("R3", ComponentType.RESISTOR, [("p0", "in2"), ("p1", "0")], value_si=100.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in"), NetNode(id="in2")],
    )
    _, report = StaticPhysicsErcValidator().validate(ir, AnalysisMode.OP)
    assert report.passed is False
    missing_ids = {
        cid for d in report.diagnostics if d.code == "MISSING_VALUE" for cid in d.component_ids
    }
    invalid_ids = {
        cid for d in report.diagnostics if d.code == "INVALID_VALUE" for cid in d.component_ids
    }
    assert {"V1", "R1"} <= missing_ids
    assert {"R2", "V2"} <= invalid_ids


def test_erc_catches_missing_ac_stimulus_and_accepts_any_source_with_ac_mag():
    base_ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "in"), ("neg", "0")], dc_value_si=5.0),
            _part("R1", ComponentType.RESISTOR, [("p0", "in"), ("p1", "0")], value_si=1000.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in")],
    )
    _, rep_ac = StaticPhysicsErcValidator().validate(base_ir, AnalysisMode.AC)
    assert rep_ac.passed is False
    assert any(d.code == "MISSING_AC_STIMULUS" for d in rep_ac.diagnostics)

    _, rep_both = StaticPhysicsErcValidator().validate(base_ir, AnalysisMode.BOTH)
    assert rep_both.passed is False
    assert any(d.code == "MISSING_AC_STIMULUS" for d in rep_both.diagnostics)

    # Zero ac_mag_si is not a non-zero AC stimulus
    zero_ac = base_ir.model_copy(deep=True)
    zero_ac.components[0].params.ac_mag_si = 0.0
    _, rep_zero = StaticPhysicsErcValidator().validate(zero_ac, AnalysisMode.AC)
    assert any(d.code == "MISSING_AC_STIMULUS" for d in rep_zero.diagnostics)

    # Current source with non-zero ac_mag_si satisfies AC stimulus
    iac_ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("I1", ComponentType.IAC, [("tail", "0"), ("head", "in")], ac_mag_si=1e-3),
            _part("R1", ComponentType.RESISTOR, [("p0", "in"), ("p1", "0")], value_si=1000.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in")],
    )
    _, rep_iac = StaticPhysicsErcValidator().validate(iac_ir, AnalysisMode.AC)
    assert rep_iac.passed is True


def test_erc_catches_inductor_dc_loops():
    # 3-edge cycle V1 - L1 - L2
    cycle_ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "a"), ("neg", "0")], dc_value_si=5.0),
            _part("L1", ComponentType.INDUCTOR, [("p0", "a"), ("p1", "b")], value_si=1e-3),
            _part("L2", ComponentType.INDUCTOR, [("p0", "b"), ("p1", "0")], value_si=1e-3),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="a"), NetNode(id="b")],
    )
    _, rep_cycle = StaticPhysicsErcValidator().validate(cycle_ir, AnalysisMode.OP)
    assert rep_cycle.passed is False
    assert any(d.code == "VOLTAGE_SOURCE_LOOP" for d in rep_cycle.diagnostics)

    # Parallel inductors L1 || L2
    parallel_ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("I1", ComponentType.IDC, [("tail", "0"), ("head", "a")], dc_value_si=1e-3),
            _part("L1", ComponentType.INDUCTOR, [("p0", "a"), ("p1", "0")], value_si=1e-3),
            _part("L2", ComponentType.INDUCTOR, [("p0", "a"), ("p1", "0")], value_si=2e-3),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="a")],
    )
    _, rep_par = StaticPhysicsErcValidator().validate(parallel_ir, AnalysisMode.OP)
    assert rep_par.passed is False
    assert any(d.code == "VOLTAGE_SOURCE_LOOP" for d in rep_par.diagnostics)


def test_erc_catches_floating_node_with_current_source_and_capacitor():
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("I1", ComponentType.IAC, [("tail", "0"), ("head", "n1")], ac_mag_si=1e-3),
            _part("C1", ComponentType.CAPACITOR, [("p0", "n1"), ("p1", "0")], value_si=1e-6),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="n1")],
    )
    _, rep_ac = StaticPhysicsErcValidator().validate(ir, AnalysisMode.AC, bleed_floating_ac=False)
    assert rep_ac.passed is False
    assert any(d.code == "NO_DC_PATH_TO_GROUND" and "n1" in d.net_ids for d in rep_ac.diagnostics)

    # In AnalysisMode.BOTH, bleed_floating_ac=True must NOT downgrade floating DC island
    _, rep_both = StaticPhysicsErcValidator().validate(
        ir, AnalysisMode.BOTH, bleed_floating_ac=True
    )
    assert rep_both.passed is False
    assert any(
        d.code == "NO_DC_PATH_TO_GROUND" and d.severity == "error" for d in rep_both.diagnostics
    )


def test_canonicalization_merges_gnd_nets_and_preserves_reserved_zero_collision():
    merge_ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "in"), ("neg", "gnd_a")], dc_value_si=5.0),
            _part("R1", ComponentType.RESISTOR, [("p0", "in"), ("p1", "gnd_b")], value_si=1000.0),
            _part("G1", ComponentType.GND, [("p0", "gnd_a")]),
            _part("G2", ComponentType.GND, [("p0", "gnd_b")]),
        ],
        nets=[NetNode(id="in"), NetNode(id="gnd_a"), NetNode(id="gnd_b")],
    )
    canon, rep = StaticPhysicsErcValidator().validate(merge_ir, AnalysisMode.OP)
    assert rep.passed is True
    assert {n.id for n in canon.nets if n.is_ground} == {"0"}
    assert canon.components[0].pins[1].net_id == "0"
    assert canon.components[1].pins[1].net_id == "0"

    # Non-ground net "0" with a separate GND component on "gnd_a" still triggers collision
    collision_ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "0"), ("neg", "gnd_a")], dc_value_si=5.0),
            _part("R1", ComponentType.RESISTOR, [("p0", "0"), ("p1", "gnd_a")], value_si=1000.0),
            _part("G1", ComponentType.GND, [("p0", "gnd_a")]),
        ],
        nets=[NetNode(id="0", is_ground=False), NetNode(id="gnd_a")],
    )
    _, col_rep = StaticPhysicsErcValidator().validate(collision_ir, AnalysisMode.OP)
    assert col_rep.passed is False
    assert any(d.code == "RESERVED_GROUND_NET_COLLISION" for d in col_rep.diagnostics)


def test_canonicalization_refdes_disambiguation_and_prefix_guarantee():
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "in"), ("neg", "0")], dc_value_si=5.0),
            _part("r_a", ComponentType.RESISTOR, [("p0", "in"), ("p1", "n1")], value_si=100.0),
            _part("r_b", ComponentType.RESISTOR, [("p0", "n1"), ("p1", "n2")], value_si=200.0),
            _part("r_c", ComponentType.RESISTOR, [("p0", "n2"), ("p1", "n3")], value_si=300.0),
            _part("r_d", ComponentType.RESISTOR, [("p0", "n3"), ("p1", "0")], value_si=400.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[
            NetNode(id="0", is_ground=True),
            NetNode(id="in"),
            NetNode(id="n1"),
            NetNode(id="n2"),
            NetNode(id="n3"),
        ],
    )
    ir.components[1].refdes = "R1"
    ir.components[2].refdes = "R1"
    ir.components[3].refdes = "R1_2"  # pre-existing candidate suffix must not be stolen
    ir.components[4].refdes = "X4"  # wrong prefix for RESISTOR

    canon, rep = StaticPhysicsErcValidator().validate(ir, AnalysisMode.OP)
    assert rep.passed is True
    refdes_list = [c.refdes for c in canon.components if c.type == ComponentType.RESISTOR]
    assert refdes_list[0] == "R1"
    assert refdes_list[2] == "R1_2"
    assert len({r.lower() for r in refdes_list}) == 4
    assert all(r.upper().startswith("R") for r in refdes_list)


def test_compiler_op_save_all_devices_and_ac_only_source_and_sanitization_collisions():
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part(
                "V1",
                ComponentType.VAC,
                [("p0", "A B"), ("p1", "0")],
                ac_mag_si=2.0,
                ac_phase_deg=90.0,
            ),
            _part("R1", ComponentType.RESISTOR, [("p0", "A B"), ("p1", "A-B")], value_si=100.0),
            _part("L1", ComponentType.INDUCTOR, [("p0", "A-B"), ("p1", "a_b")], value_si=1e-3),
            _part("C1", ComponentType.CAPACITOR, [("p0", "a_b"), ("p1", "0")], value_si=1e-6),
            _part("I1", ComponentType.IDC, [("tail", "0"), ("head", "a_b")], dc_value_si=1e-3),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[
            NetNode(id="0", is_ground=True),
            NetNode(id="A B"),
            NetNode(id="A-B"),
            NetNode(id="a_b"),
        ],
    )
    canon, rep = StaticPhysicsErcValidator().validate(ir, AnalysisMode.BOTH)
    assert rep.passed is True

    op_net = SpiceNetlistCompiler().compile(canon, AnalysisMode.OP)
    assert "* Circuit Spec" in op_net.netlist_text
    assert "* Analysis Spec" in op_net.netlist_text
    assert "* Output Spec" in op_net.netlist_text
    assert "DC 0 AC 2 90" in op_net.netlist_text
    assert (
        ".save all @r1[i] @r1[p] @l1[i] @l1[p] @c1[i] @c1[p] @v1[p] @i1[p]" in op_net.netlist_text
    )
    assert (
        "*"
        not in [line for line in op_net.netlist_text.splitlines() if line.startswith(".save")][0]
    )
    spice_names = [
        op_net.net_id_to_spice["A B"],
        op_net.net_id_to_spice["A-B"],
        op_net.net_id_to_spice["a_b"],
    ]
    assert len({s.lower() for s in spice_names}) == 3
    for orig in ("A B", "A-B", "a_b"):
        assert op_net.spice_to_net_id[op_net.net_id_to_spice[orig]] == orig

    ac_net = SpiceNetlistCompiler().compile(
        canon, AnalysisMode.AC, AcSweepConfig(f_start_hz=10.0, f_stop_hz=1e5, pts_per_decade=20)
    )
    assert ".ac dec 20 10 100000" in ac_net.netlist_text
    assert ".save all\n" in ac_net.netlist_text
    assert "@r1[i]" not in ac_net.netlist_text


def test_compiler_validates_ac_config_and_closure_invariant_and_guards():
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VAC, [("p0", "in"), ("p1", "0")], ac_mag_si=1.0),
            _part("R1", ComponentType.RESISTOR, [("p0", "in"), ("p1", "0")], value_si=100.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in")],
    )
    canon, _ = StaticPhysicsErcValidator().validate(ir, AnalysisMode.AC)
    compiler = SpiceNetlistCompiler()

    with pytest.raises(ValueError, match="f_start_hz"):
        compiler.compile(canon, AnalysisMode.AC, AcSweepConfig(f_start_hz=0.0))
    with pytest.raises(ValueError, match="f_stop_hz"):
        compiler.compile(canon, AnalysisMode.AC, AcSweepConfig(f_start_hz=100.0, f_stop_hz=100.0))
    with pytest.raises(ValueError, match="pts_per_decade"):
        compiler.compile(canon, AnalysisMode.AC, AcSweepConfig(pts_per_decade=0))
    with pytest.raises(ValueError, match="AnalysisMode"):
        compiler.compile(canon, AnalysisMode.BOTH)

    # Closure invariant checks undefined .model and .subckt references
    errors = validate_netlist_closure(
        ["D1 in 0 1N4148", "X1 in mid out OPAMP"], defined_models=set()
    )
    assert len(errors) == 2
    assert (
        validate_netlist_closure(
            ["D1 in 0 1N4148", "X1 in mid out OPAMP"], defined_models={"1N4148", "OPAMP"}
        )
        == []
    )

    # Compiler refuses UNSUPPORTED_SYMBOL and reserved non-ground net "0"
    bad_ir = canon.model_copy(deep=True)
    bad_ir.components.append(_part("U1", ComponentType.UNSUPPORTED_SYMBOL, []))
    with pytest.raises(ValueError, match="UNSUPPORTED"):
        compiler.compile(bad_ir, AnalysisMode.AC)

    bad_zero = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "0"), ("neg", "n1")], dc_value_si=5.0),
            _part("R1", ComponentType.RESISTOR, [("p0", "0"), ("p1", "n1")], value_si=100.0),
        ],
        nets=[NetNode(id="0", is_ground=False), NetNode(id="n1", is_ground=False)],
    )
    with pytest.raises(ValueError, match="RESERVED_GROUND_NET_COLLISION"):
        compiler.compile(bad_zero, AnalysisMode.OP)


def test_erc_is_non_mutating_and_idempotent_preserving_non_erc_warnings():
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "in"), ("neg", "gnd")], dc_value_si=5.0),
            _part("R1", ComponentType.RESISTOR, [("p0", "in"), ("p1", "gnd")], value_si=100.0),
            _part("G1", ComponentType.GND, [("p0", "gnd")]),
        ],
        nets=[NetNode(id="in"), NetNode(id="gnd")],
        diagnostics=[
            ErcDiagnostic(
                code="AMBIGUOUS_CROSSING",
                severity="warning",
                message="Unmarked crossing",
                bbox=(10.0, 10.0, 20.0, 20.0),
            )
        ],
    )
    snapshot = ir.model_dump()
    canon1, rep1 = StaticPhysicsErcValidator().validate(ir, AnalysisMode.OP)
    assert ir.model_dump() == snapshot
    assert rep1.passed is True
    assert any(d.code == "AMBIGUOUS_CROSSING" for d in canon1.diagnostics)

    canon2, rep2 = StaticPhysicsErcValidator().validate(canon1, AnalysisMode.OP)
    assert rep2.passed is True
    assert sum(1 for d in canon2.diagnostics if d.code == "AMBIGUOUS_CROSSING") == 1


def test_compiler_escapes_ngspice_gnd_alias_on_non_ground_nets():
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "in"), ("neg", "0")], dc_value_si=5.0),
            _part("R1", ComponentType.RESISTOR, [("p0", "in"), ("p1", "gnd")], value_si=1000.0),
            _part("R2", ComponentType.RESISTOR, [("p0", "gnd"), ("p1", "GND")], value_si=1000.0),
            _part("R3", ComponentType.RESISTOR, [("p0", "GND"), ("p1", "n_gnd")], value_si=1000.0),
            _part("R4", ComponentType.RESISTOR, [("p0", "n_gnd"), ("p1", "0")], value_si=1000.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[
            NetNode(id="0", is_ground=True),
            NetNode(id="in"),
            NetNode(id="gnd", is_ground=False),
            NetNode(id="GND", is_ground=False),
            NetNode(id="n_gnd", is_ground=False),
        ],
    )
    canon, rep = StaticPhysicsErcValidator().validate(ir, AnalysisMode.OP)
    assert rep.passed is True

    op_net = SpiceNetlistCompiler().compile(canon, AnalysisMode.OP)
    spice_names = [
        op_net.net_id_to_spice["gnd"],
        op_net.net_id_to_spice["GND"],
        op_net.net_id_to_spice["n_gnd"],
    ]
    assert all(name.lower() not in {"0", "gnd"} for name in spice_names)
    assert len({name.lower() for name in spice_names}) == 3
    for orig in ("gnd", "GND", "n_gnd"):
        assert op_net.spice_to_net_id[op_net.net_id_to_spice[orig]] == orig

    circuit_lines = [
        line
        for line in op_net.netlist_text.splitlines()
        if line.startswith(("R1 ", "R2 ", "R3 ", "R4 "))
    ]
    for line in circuit_lines:
        tokens = line.split()
        assert tokens[1].lower() != "gnd"
        assert tokens[2].lower() != "gnd"


@pytest.mark.parametrize("bad_refdes", ["R1\nV9 in 0 DC 99", "R1 bad", "R1-a", "R1;x"])
def test_compiler_rejects_invalid_refdes_characters(bad_refdes: str):
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "in"), ("neg", "0")], dc_value_si=5.0),
            _part("R1", ComponentType.RESISTOR, [("p0", "in"), ("p1", "0")], value_si=1000.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in")],
    )
    ir.components[1].refdes = bad_refdes
    with pytest.raises(ValueError, match="invalid characters"):
        SpiceNetlistCompiler().compile(ir, AnalysisMode.OP)
