"""Integration and unit tests for binary .raw parsing and direct ngspice 45.2 CLI runner."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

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
from ink2sim.ports.stages import SimulatorPort
from ink2sim.stages.spice.ngspice_runner import NgspiceRunner
from ink2sim.stages.spice.raw_parser import (
    compute_cutoff_frequencies_hz,
    parse_ngspice_raw,
)


def _part(pid: str, ctype: ComponentType, pins: list[tuple[str, str]], **params: object):
    return ComponentNode(
        id=pid,
        type=ctype,
        refdes=pid,
        schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
        pins=[PinBinding(slot=s, net_id=n, confidence=1.0) for s, n in pins],
        params=ComponentParams(**params),
    )


def _make_raw_plot_bytes(
    plotname: str,
    flags: str,
    variables: list[tuple[str, str]],
    rows: np.ndarray,
) -> bytes:
    header_lines = [
        "Title: * synthetic test",
        "Date: Tue Dec 29 12:00:00 2026",
        f"Plotname: {plotname}",
        f"Flags: {flags}",
        f"No. Variables: {len(variables)}",
        f"No. Points: {rows.shape[0]}       ",
        "Variables:",
    ]
    for idx, (name, var_type) in enumerate(variables):
        suffix = "\tgrid=3" if name == "frequency" else ""
        header_lines.append(f"\t{idx}\t{name}\t{var_type}{suffix}")
    header_lines.append("Binary:")
    dtype = np.dtype("<c16") if "complex" in flags.lower() else np.dtype("<f8")
    payload = np.asarray(rows, dtype=dtype).tobytes()
    return ("\n".join(header_lines) + "\n").encode("utf-8") + payload


def test_ngspice_runner_conforms_to_simulator_port():
    runner = NgspiceRunner()
    assert isinstance(runner, SimulatorPort)


def test_ngspice_get_version_returns_ngspice_45():
    version = NgspiceRunner().get_version()
    assert "ngspice" in version.lower()
    assert "45" in version


def test_ngspice_dc_divider_returns_exact_voltages_currents_and_power():
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "in"), ("neg", "0")], dc_value_si=10.0),
            _part("R1", ComponentType.RESISTOR, [("p0", "in"), ("p1", "out")], value_si=1000.0),
            _part("R2", ComponentType.RESISTOR, [("p0", "out"), ("p1", "0")], value_si=3000.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in"), NetNode(id="out")],
    )
    res = NgspiceRunner().simulate(ir, AnalysisMode.OP)
    assert res.converged is True
    assert res.dc_op is not None
    assert math.isclose(res.dc_op.node_voltages["out"], 7.5, rel_tol=1e-4)
    assert math.isclose(abs(res.dc_op.branch_currents["R1"]), 0.0025, rel_tol=1e-4)
    assert math.isclose(res.dc_op.element_powers["R1"], 0.00625, rel_tol=1e-4)


def test_ngspice_rc_lowpass_ac_bode_and_cutoff_and_capacitor_current():
    # R = 10k, C = 0.1u -> fc = 1 / (2*pi*10e3*0.1e-6) = 159.155 Hz
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part(
                "V1",
                ComponentType.VAC,
                [("p0", "in"), ("p1", "0")],
                dc_value_si=5.0,
                ac_mag_si=1.0,
            ),
            _part("R1", ComponentType.RESISTOR, [("p0", "in"), ("p1", "out")], value_si=10_000.0),
            _part("C1", ComponentType.CAPACITOR, [("p0", "out"), ("p1", "0")], value_si=0.1e-6),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in"), NetNode(id="out")],
    )
    res = NgspiceRunner().simulate(
        ir,
        AnalysisMode.BOTH,
        AcSweepConfig(f_start_hz=1.0, f_stop_hz=1e6, pts_per_decade=50),
    )
    assert res.converged is True
    assert res.dc_op is not None and math.isclose(res.dc_op.node_voltages["out"], 5.0, rel_tol=1e-4)
    assert res.ac_sweep is not None
    v_out = res.ac_sweep.node_traces["out"]
    assert any(math.isclose(fc, 159.155, rel_tol=0.03) for fc in v_out.cutoff_hz)
    # Derived AC branch current I(C1) == I(R1) in magnitude and phase at every frequency
    i_r1 = res.ac_sweep.branch_traces["R1"]
    i_c1 = res.ac_sweep.branch_traces["C1"]
    assert all(math.isclose(a, b, abs_tol=1e-3) for a, b in zip(i_r1.mag_db, i_c1.mag_db))
    assert all(
        abs(((a - b + 180.0) % 360.0) - 180.0) <= 1.0
        for a, b in zip(i_r1.phase_deg, i_c1.phase_deg)
    )


def test_ngspice_capacitive_divider_converges_with_explicit_ac_bleed():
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
    res = NgspiceRunner().simulate(
        ir,
        AnalysisMode.AC,
        AcSweepConfig(f_start_hz=10.0, f_stop_hz=1e5, pts_per_decade=10),
        bleed_floating_ac=True,
    )
    assert res.converged is True
    assert res.ac_sweep is not None
    assert res.injected_bleed_nodes == ["mid"]
    mid_trace = res.ac_sweep.node_traces["mid"]
    mid_db = mid_trace.mag_db[-1]  # 0.5 -> -6.0206 dB
    assert math.isclose(mid_db, -6.0206, abs_tol=0.05)
    assert all(
        abs(((ph + 180.0) % 360.0) - 180.0) <= 1.0 for ph in mid_trace.phase_deg
    )


def test_ngspice_rlc_bandpass_reads_il_iv_and_derives_ic_ir():
    # Series RLC with output across R1:
    # L = 10 mH, C = 1 uF, R = 100 ohm -> f0 = 1591.55 Hz, BW = R/(2*pi*L) = 1591.55 Hz
    # f_low = f0*(sqrt(1 + (1/(2Q))^2) - 1/(2Q)) with Q = 1 -> 983.63 Hz, f_high = 2575.18 Hz
    l_val = 10e-3
    c_val = 1e-6
    r_val = 100.0
    f0 = 1.0 / (2.0 * math.pi * math.sqrt(l_val * c_val))
    bw = r_val / (2.0 * math.pi * l_val)
    half_bw = bw / 2.0
    f_low_exact = math.sqrt(f0**2 + half_bw**2) - half_bw
    f_high_exact = math.sqrt(f0**2 + half_bw**2) + half_bw

    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VAC, [("p0", "in"), ("p1", "0")], ac_mag_si=1.0),
            _part("L1", ComponentType.INDUCTOR, [("p0", "in"), ("p1", "n1")], value_si=l_val),
            _part("C1", ComponentType.CAPACITOR, [("p0", "n1"), ("p1", "out")], value_si=c_val),
            _part("R1", ComponentType.RESISTOR, [("p0", "out"), ("p1", "0")], value_si=r_val),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[
            NetNode(id="0", is_ground=True),
            NetNode(id="in"),
            NetNode(id="n1"),
            NetNode(id="out"),
        ],
    )
    res = NgspiceRunner().simulate(
        ir,
        AnalysisMode.AC,
        AcSweepConfig(f_start_hz=100.0, f_stop_hz=20_000.0, pts_per_decade=80),
    )
    assert res.converged is True
    assert res.ac_sweep is not None
    v_out = res.ac_sweep.node_traces["out"]
    assert math.isclose(max(v_out.mag_db), 0.0, abs_tol=0.05)
    assert len(v_out.cutoff_hz) == 2
    assert math.isclose(v_out.cutoff_hz[0], f_low_exact, rel_tol=0.03)
    assert math.isclose(v_out.cutoff_hz[1], f_high_exact, rel_tol=0.03)

    i_v1 = res.ac_sweep.branch_traces["V1"]
    i_l1 = res.ac_sweep.branch_traces["L1"]
    i_c1 = res.ac_sweep.branch_traces["C1"]
    i_r1 = res.ac_sweep.branch_traces["R1"]
    for a, b, c, d in zip(i_v1.mag_db, i_l1.mag_db, i_c1.mag_db, i_r1.mag_db):
        assert math.isclose(a, b, abs_tol=1e-3)
        assert math.isclose(b, c, abs_tol=1e-3)
        assert math.isclose(c, d, abs_tol=1e-3)


def test_ngspice_iac_source_phasor_and_idc_op_current_power():
    ir_dc = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("I1", ComponentType.IDC, [("tail", "0"), ("head", "out")], dc_value_si=0.002),
            _part("R1", ComponentType.RESISTOR, [("p0", "out"), ("p1", "0")], value_si=1000.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="out")],
    )
    res_dc = NgspiceRunner().simulate(ir_dc, AnalysisMode.OP)
    assert res_dc.converged is True
    assert res_dc.dc_op is not None
    assert math.isclose(res_dc.dc_op.node_voltages["out"], 2.0, rel_tol=1e-4)
    assert math.isclose(res_dc.dc_op.branch_currents["I1"], 0.002, rel_tol=1e-4)
    assert math.isclose(res_dc.dc_op.element_powers["I1"], -0.004, rel_tol=1e-4)
    assert math.isclose(res_dc.dc_op.element_powers["R1"], 0.004, rel_tol=1e-4)

    ir_ac = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part(
                "I1",
                ComponentType.IAC,
                [("tail", "0"), ("head", "out")],
                ac_mag_si=0.002,
                ac_phase_deg=90.0,
            ),
            _part("R1", ComponentType.RESISTOR, [("p0", "out"), ("p1", "0")], value_si=1000.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="out")],
    )
    res_ac = NgspiceRunner().simulate(
        ir_ac,
        AnalysisMode.AC,
        AcSweepConfig(f_start_hz=10.0, f_stop_hz=1000.0, pts_per_decade=5),
    )
    assert res_ac.converged is True
    assert res_ac.ac_sweep is not None
    expected_v_db = 20.0 * math.log10(2.0)
    expected_i_db = 20.0 * math.log10(0.002)
    v_out = res_ac.ac_sweep.node_traces["out"]
    i_src = res_ac.ac_sweep.branch_traces["I1"]
    i_r1 = res_ac.ac_sweep.branch_traces["R1"]
    assert all(math.isclose(v, expected_v_db, abs_tol=1e-3) for v in v_out.mag_db)
    assert all(math.isclose(p, 90.0, abs_tol=1e-2) for p in v_out.phase_deg)
    assert all(math.isclose(v, expected_i_db, abs_tol=1e-3) for v in i_src.mag_db)
    assert all(math.isclose(p, 90.0, abs_tol=1e-2) for p in i_src.phase_deg)
    assert all(math.isclose(v, expected_i_db, abs_tol=1e-3) for v in i_r1.mag_db)
    assert all(math.isclose(p, 90.0, abs_tol=1e-2) for p in i_r1.phase_deg)


def test_ngspice_sanitized_net_names_map_back_to_original_ids():
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part(
                "V1",
                ComponentType.VAC,
                [("p0", "gnd"), ("p1", "0")],
                dc_value_si=10.0,
                ac_mag_si=1.0,
            ),
            _part("R1", ComponentType.RESISTOR, [("p0", "gnd"), ("p1", "OUT 1")], value_si=1000.0),
            _part("R2", ComponentType.RESISTOR, [("p0", "OUT 1"), ("p1", "0")], value_si=1000.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[
            NetNode(id="0", is_ground=True),
            NetNode(id="gnd", is_ground=False),
            NetNode(id="OUT 1", is_ground=False),
        ],
    )
    res = NgspiceRunner().simulate(
        ir,
        AnalysisMode.BOTH,
        AcSweepConfig(f_start_hz=10.0, f_stop_hz=100.0, pts_per_decade=4),
    )
    assert res.converged is True
    assert res.dc_op is not None
    assert math.isclose(res.dc_op.node_voltages["gnd"], 10.0, rel_tol=1e-4)
    assert math.isclose(res.dc_op.node_voltages["OUT 1"], 5.0, rel_tol=1e-4)
    assert res.ac_sweep is not None
    assert "OUT 1" in res.ac_sweep.node_traces
    assert "gnd" in res.ac_sweep.node_traces
    assert math.isclose(res.ac_sweep.node_traces["OUT 1"].mag_db[0], -6.0206, abs_tol=0.05)


def test_ngspice_erc_refusal_and_both_mode_with_ac_bleed():
    floating_ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VAC, [("p0", "in"), ("p1", "0")], ac_mag_si=1.0),
            _part("C1", ComponentType.CAPACITOR, [("p0", "in"), ("p1", "mid")], value_si=1e-6),
            _part("C2", ComponentType.CAPACITOR, [("p0", "mid"), ("p1", "0")], value_si=1e-6),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in"), NetNode(id="mid")],
    )
    runner = NgspiceRunner()

    res_op = runner.simulate(floating_ir, AnalysisMode.OP)
    assert res_op.converged is False
    assert res_op.error_code == "ERC_FAILED"
    assert res_op.dc_op is None and res_op.ac_sweep is None
    assert any(d.code == "NO_DC_PATH_TO_GROUND" for d in res_op.erc_report.diagnostics)

    res_ac_no_bleed = runner.simulate(floating_ir, AnalysisMode.AC, bleed_floating_ac=False)
    assert res_ac_no_bleed.converged is False
    assert res_ac_no_bleed.error_code == "ERC_FAILED"

    res_both_bleed = runner.simulate(
        floating_ir,
        AnalysisMode.BOTH,
        AcSweepConfig(f_start_hz=10.0, f_stop_hz=1e4, pts_per_decade=5),
        bleed_floating_ac=True,
    )
    assert res_both_bleed.converged is True
    assert res_both_bleed.dc_op is None
    assert res_both_bleed.ac_sweep is not None
    assert res_both_bleed.injected_bleed_nodes == ["mid"]
    assert "skipping .op" in res_both_bleed.ngspice_log.lower()
    assert math.isclose(
        res_both_bleed.ac_sweep.node_traces["mid"].mag_db[-1], -6.0206, abs_tol=0.05
    )


def test_parse_ngspice_raw_multi_plot_and_errors():
    op_bytes = _make_raw_plot_bytes(
        plotname="Operating Point",
        flags="real",
        variables=[("v(out)", "voltage"), ("i(v1)", "current")],
        rows=np.array([[7.5, -0.0025]], dtype="<f8"),
    )
    ac_rows = np.array(
        [
            [10.0 + 0j, 1.0 + 0j, 0.5 - 0.5j],
            [100.0 + 0j, 1.0 + 0j, 0.1 - 0.2j],
        ],
        dtype="<c16",
    )
    ac_bytes = _make_raw_plot_bytes(
        plotname="AC Analysis",
        flags="complex",
        variables=[("frequency", "frequency"), ("v(in)", "voltage"), ("v(out)", "voltage")],
        rows=ac_rows,
    )
    plots = parse_ngspice_raw(op_bytes + ac_bytes)
    assert len(plots) == 2
    assert plots[0].plotname == "Operating Point"
    assert plots[0].flags == "real"
    assert np.allclose(plots[0].data["v(out)"], [7.5])
    assert plots[1].plotname == "AC Analysis"
    assert plots[1].flags == "complex"
    assert plots[1].data["v(out)"].dtype == np.dtype("<c16")
    assert np.allclose(plots[1].data["frequency"], [10.0, 100.0])
    assert np.allclose(plots[1].data["v(out)"], [0.5 - 0.5j, 0.1 - 0.2j])

    with pytest.raises(ValueError):
        parse_ngspice_raw(b"")
    with pytest.raises(ValueError, match="binary"):
        parse_ngspice_raw(b"Plotname: OP\nFlags: real\nNo. Variables: 1\nNo. Points: 1\nValues:\n")
    with pytest.raises(ValueError, match="Truncated"):
        parse_ngspice_raw(op_bytes[:-4])
    zero_pt_bytes = _make_raw_plot_bytes(
        plotname="Operating Point",
        flags="real",
        variables=[("v(out)", "voltage")],
        rows=np.empty((0, 1), dtype="<f8"),
    )
    with pytest.raises(ValueError, match="0 points"):
        parse_ngspice_raw(zero_pt_bytes)


def test_compute_cutoff_frequencies_edge_cases():
    assert compute_cutoff_frequencies_hz(np.array([10.0, 100.0]), np.array([0.0, 0.0])) == []
    assert compute_cutoff_frequencies_hz(np.array([10.0]), np.array([0.0])) == []
    exact = compute_cutoff_frequencies_hz(
        np.array([10.0, 100.0, 1000.0]), np.array([0.0, -3.0, -20.0])
    )
    assert exact == [100.0]

    # Log-frequency interpolation midpoint between 10 Hz (0 dB) and 100 Hz (-6 dB) -> sqrt(10*100)
    interp = compute_cutoff_frequencies_hz(np.array([100.0, 10.0]), np.array([-6.0, 0.0]))
    assert len(interp) == 1
    assert math.isclose(interp[0], math.sqrt(1000.0), rel_tol=1e-6)

    bandpass = compute_cutoff_frequencies_hz(
        np.array([10.0, 100.0, 1000.0, 10000.0, 100000.0]),
        np.array([-20.0, -6.0, 0.0, -6.0, -20.0]),
    )
    assert len(bandpass) == 2
    assert bandpass[0] < 1000.0 < bandpass[1]


@pytest.mark.parametrize(
    ("stderr_msg", "expected_code"),
    [
        ("Warning: singular matrix: check node mid", "SINGULAR_MATRIX"),
        ("DC solution failed - iteration limit reached", "CONVERGENCE_FAILED"),
        ("Error on line 2: unknown parameter (foo)\nError: circuit not parsed.", "SYNTAX_ERROR"),
        ("unexpected internal error", "UNKNOWN"),
    ],
)
def test_ngspice_error_taxonomy(
    monkeypatch: pytest.MonkeyPatch, stderr_msg: str, expected_code: str
):
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "in"), ("neg", "0")], dc_value_si=5.0),
            _part("R1", ComponentType.RESISTOR, [("p0", "in"), ("p1", "0")], value_si=1000.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in")],
    )

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], returncode=1, stdout="", stderr=stderr_msg)

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = NgspiceRunner().simulate(ir, AnalysisMode.OP)
    assert res.converged is False
    assert res.error_code == expected_code


def test_ngspice_timeout_and_missing_binary(monkeypatch: pytest.MonkeyPatch):
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "in"), ("neg", "0")], dc_value_si=5.0),
            _part("R1", ComponentType.RESISTOR, [("p0", "in"), ("p1", "0")], value_si=1000.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in")],
    )

    def fake_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=0.01, output=b"partial")

    monkeypatch.setattr(subprocess, "run", fake_timeout)
    res_timeout = NgspiceRunner(timeout_s=0.01).simulate(ir, AnalysisMode.OP)
    assert res_timeout.converged is False
    assert res_timeout.error_code == "TIMEOUT"

    monkeypatch.undo()
    res_missing = NgspiceRunner(ngspice_bin="nonexistent_ngspice_binary_xyz").simulate(
        ir, AnalysisMode.OP
    )
    assert res_missing.converged is False
    assert res_missing.error_code == "UNKNOWN"


def test_ngspice_rejects_zero_point_raw_and_logs_non_finite_values(
    monkeypatch: pytest.MonkeyPatch,
):
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part("V1", ComponentType.VDC, [("pos", "in"), ("neg", "0")], dc_value_si=5.0),
            _part("R1", ComponentType.RESISTOR, [("p0", "in"), ("p1", "0")], value_si=1000.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in")],
    )

    zero_pt = _make_raw_plot_bytes(
        plotname="Operating Point",
        flags="real",
        variables=[("v(in)", "voltage")],
        rows=np.empty((0, 1), dtype="<f8"),
    )

    def fake_zero_pt(cmd, **kwargs):
        raw_path = Path(cmd[cmd.index("-r") + 1])
        raw_path.write_bytes(zero_pt)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_zero_pt)
    res_zero = NgspiceRunner().simulate(ir, AnalysisMode.OP)
    assert res_zero.converged is False
    assert res_zero.dc_op is None
    assert "0 points" in res_zero.ngspice_log

    nan_raw = _make_raw_plot_bytes(
        plotname="Operating Point",
        flags="real",
        variables=[("v(in)", "voltage")],
        rows=np.array([[float("nan")]], dtype="<f8"),
    )

    def fake_nan(cmd, **kwargs):
        raw_path = Path(cmd[cmd.index("-r") + 1])
        raw_path.write_bytes(nan_raw)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_nan)
    res_nan = NgspiceRunner().simulate(ir, AnalysisMode.OP)
    assert res_nan.converged is False
    assert res_nan.error_code == "CONVERGENCE_FAILED"
    assert "non-finite" in res_nan.ngspice_log.lower()


def test_ngspice_refdes_to_id_maps_disambiguated_refdes():
    ir = CircuitIR(
        image_size=(1024, 1024),
        components=[
            _part(
                "V1",
                ComponentType.VDC,
                [("pos", "in"), ("neg", "0")],
                dc_value_si=10.0,
                ac_mag_si=1.0,
            ),
            _part("R1a", ComponentType.RESISTOR, [("p0", "in"), ("p1", "out")], value_si=1000.0),
            _part("R1b", ComponentType.RESISTOR, [("p0", "out"), ("p1", "0")], value_si=1000.0),
            _part("G1", ComponentType.GND, [("p0", "0")]),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in"), NetNode(id="out")],
    )
    ir.components[1].refdes = "R1"
    ir.components[2].refdes = "R1"

    res = NgspiceRunner().simulate(
        ir,
        AnalysisMode.BOTH,
        AcSweepConfig(f_start_hz=10.0, f_stop_hz=100.0, pts_per_decade=4),
    )
    assert res.converged is True
    assert len(res.refdes_to_id) == 3
    assert set(res.refdes_to_id.values()) == {"V1", "R1a", "R1b"}
    assert res.refdes_to_id["R1"] == "R1a"
    assert res.dc_op is not None
    assert set(res.dc_op.branch_currents.keys()) == set(res.refdes_to_id.keys())
    assert set(res.dc_op.element_powers.keys()) == set(res.refdes_to_id.keys())
    assert res.ac_sweep is not None
    assert set(res.ac_sweep.branch_traces.keys()) == set(res.refdes_to_id.keys())
