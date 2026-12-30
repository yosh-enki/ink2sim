"""Direct ``ngspice 45.2`` CLI runner with Static ERC gate, timeout, and AC current derivation."""

from __future__ import annotations

import cmath
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from ink2sim.domain.analysis import (
    AcSweepConfig,
    AcSweepResult,
    AcTrace,
    AnalysisMode,
    DcOpResult,
    SimulationResult,
)
from ink2sim.domain.ir import CircuitIR, ErcReport
from ink2sim.domain.registry import ComponentType
from ink2sim.ports.stages import ErcValidatorPort
from ink2sim.stages.spice.compiler import CompiledNetlist, SpiceNetlistCompiler
from ink2sim.stages.spice.erc import ANNOTATION_TYPES, StaticPhysicsErcValidator
from ink2sim.stages.spice.raw_parser import (
    RawPlot,
    compute_cutoff_frequencies_hz,
    parse_ngspice_raw,
)


def validate_with_ac_bleed_policy(
    erc_validator: ErcValidatorPort,
    circuit_ir: CircuitIR,
    *,
    analysis_mode: AnalysisMode,
    bleed_floating_ac: bool,
) -> tuple[CircuitIR, ErcReport, bool, list[str]]:
    """Validate ``circuit_ir`` with the shared ``BOTH`` + ``bleed_floating_ac`` fallback.

    Returns ``(canon_ir, erc_report, skip_op_for_floating_ac, floating_ac_nodes)``.
    """
    canon_ir, erc_report = erc_validator.validate(
        circuit_ir,
        analysis_mode=analysis_mode,
        bleed_floating_ac=bleed_floating_ac,
    )
    if erc_report.passed:
        return canon_ir, erc_report, False, []

    blocking = [d for d in erc_report.diagnostics if d.severity == "error"]
    only_floating_dc = bool(blocking) and all(
        d.code == "NO_DC_PATH_TO_GROUND" for d in blocking
    )
    if analysis_mode == AnalysisMode.BOTH and bleed_floating_ac and only_floating_dc:
        floating_ac_nodes = sorted({nid for d in blocking for nid in d.net_ids})
        ac_ir, ac_report = erc_validator.validate(
            circuit_ir,
            analysis_mode=AnalysisMode.AC,
            bleed_floating_ac=True,
        )
        return ac_ir, ac_report, ac_report.passed, floating_ac_nodes

    return canon_ir, erc_report, False, []

_CONVERGENCE_MARKERS: tuple[str, ...] = (
    "no convergence",
    "convergence failed",
    "dc solution failed",
    "timestep too small",
    "gmin stepping failed",
    "source stepping failed",
    "iteration limit reached",
)
_SYNTAX_MARKERS: tuple[str, ...] = (
    "circuit not parsed",
    "error on line",
    "unknown parameter",
    "unknown model",
    "syntax error",
    "no such device",
    "undefined parameter",
    "unrecognized variable",
    "missing node",
)
_FATAL_LOG_MARKERS: tuple[str, ...] = (
    "simulation interrupted due to error",
    "run simulation(s) aborted",
    "dc solution failed",
    "no convergence",
    "circuit not parsed",
)
_DIRECT_AC_CURRENT_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.VDC, ComponentType.VAC, ComponentType.INDUCTOR}
)
_CURRENT_SOURCE_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.IDC, ComponentType.IAC}
)
_MIN_MAG_FLOOR = 1e-18


def _decode_stream(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace").strip()
    return data.strip()


def _classify_ngspice_error(log: str) -> str:
    lower = log.lower()
    if "singular matrix" in lower:
        return "SINGULAR_MATRIX"
    if any(marker in lower for marker in _CONVERGENCE_MARKERS):
        return "CONVERGENCE_FAILED"
    if any(marker in lower for marker in _SYNTAX_MARKERS):
        return "SYNTAX_ERROR"
    return "UNKNOWN"


def _to_ac_trace(vec: np.ndarray, freq_hz: np.ndarray) -> AcTrace:
    mag = np.abs(vec)
    mag_db = 20.0 * np.log10(np.maximum(mag, _MIN_MAG_FLOOR))
    phase_deg = np.degrees(np.angle(vec))
    return AcTrace(
        mag_db=[float(x) for x in mag_db],
        phase_deg=[float(x) for x in phase_deg],
        cutoff_hz=compute_cutoff_frequencies_hz(freq_hz, mag_db),
    )


def _extract_dc_op(ir: CircuitIR, compiled: CompiledNetlist, plot: RawPlot) -> DcOpResult:
    raw_vars = {name.lower(): arr for name, arr in plot.data.items()}
    node_voltages: dict[str, float] = {}
    for spice_name, orig_net_id in compiled.spice_to_net_id.items():
        if orig_net_id == "0":
            continue
        arr = raw_vars.get(f"v({spice_name.lower()})")
        if arr is not None and arr.size > 0:
            node_voltages[orig_net_id] = float(np.real(arr[0]))

    branch_currents: dict[str, float] = {}
    element_powers: dict[str, float] = {}
    for comp in ir.components:
        if comp.type in ANNOTATION_TYPES or comp.type == ComponentType.GND:
            continue
        dev_lower = comp.refdes.lower()
        curr_arr = raw_vars.get(f"i(@{dev_lower}[i])")
        if curr_arr is None:
            curr_arr = raw_vars.get(f"i({dev_lower})")

        if curr_arr is not None and curr_arr.size > 0:
            branch_currents[comp.refdes] = float(np.real(curr_arr[0]))
        elif comp.type == ComponentType.IDC and comp.params.dc_value_si is not None:
            branch_currents[comp.refdes] = float(comp.params.dc_value_si)
        elif comp.type == ComponentType.IAC:
            branch_currents[comp.refdes] = (
                float(comp.params.dc_value_si) if comp.params.dc_value_si is not None else 0.0
            )

        pwr_arr = raw_vars.get(f"@{dev_lower}[p]")
        if pwr_arr is not None and pwr_arr.size > 0:
            element_powers[comp.refdes] = float(np.real(pwr_arr[0]))

    return DcOpResult(
        node_voltages=node_voltages,
        branch_currents=branch_currents,
        element_powers=element_powers,
    )


def _extract_ac_sweep(
    ir: CircuitIR, compiled: CompiledNetlist, plot: RawPlot
) -> tuple[AcSweepResult | None, str | None]:
    raw_vars = {name.lower(): arr for name, arr in plot.data.items()}
    freq_raw = raw_vars.get("frequency")
    if freq_raw is None or freq_raw.size == 0:
        return None, "AC .raw plot is missing the 'frequency' vector."

    freq_hz = np.real(freq_raw).astype(np.float64)
    node_complex: dict[str, np.ndarray] = {"0": np.zeros(freq_hz.shape, dtype=np.complex128)}
    node_traces: dict[str, AcTrace] = {}

    for spice_name, orig_net_id in compiled.spice_to_net_id.items():
        if orig_net_id == "0":
            continue
        arr = raw_vars.get(f"v({spice_name.lower()})")
        if arr is not None and arr.size == freq_hz.size:
            vec = arr.astype(np.complex128)
            node_complex[orig_net_id] = vec
            node_traces[orig_net_id] = _to_ac_trace(vec, freq_hz)

    branch_traces: dict[str, AcTrace] = {}
    for comp in ir.components:
        if comp.type in ANNOTATION_TYPES or comp.type == ComponentType.GND:
            continue
        dev_lower = comp.refdes.lower()
        pins = {
            p.slot: p.net_id for p in comp.pins if p.net_id is not None and p.net_id.strip() != ""
        }

        if comp.type in _DIRECT_AC_CURRENT_TYPES:
            arr = raw_vars.get(f"i({dev_lower})")
            if arr is not None and arr.size == freq_hz.size:
                branch_traces[comp.refdes] = _to_ac_trace(arr.astype(np.complex128), freq_hz)
        elif comp.type == ComponentType.RESISTOR:
            v0 = node_complex.get(pins.get("p0", ""))
            v1 = node_complex.get(pins.get("p1", ""))
            r_val = comp.params.value_si
            if v0 is not None and v1 is not None and r_val is not None:
                i_r = (v0 - v1) / r_val
                branch_traces[comp.refdes] = _to_ac_trace(i_r, freq_hz)
        elif comp.type == ComponentType.CAPACITOR:
            v0 = node_complex.get(pins.get("p0", ""))
            v1 = node_complex.get(pins.get("p1", ""))
            c_val = comp.params.value_si
            if v0 is not None and v1 is not None and c_val is not None:
                i_c = 1j * 2.0 * math.pi * freq_hz * c_val * (v0 - v1)
                branch_traces[comp.refdes] = _to_ac_trace(i_c, freq_hz)
        elif comp.type in _CURRENT_SOURCE_TYPES:
            if comp.params.ac_mag_si is not None:
                phase_rad = math.radians(comp.params.ac_phase_deg)
                phasor = comp.params.ac_mag_si * cmath.exp(1j * phase_rad)
                i_src = np.full(freq_hz.shape, phasor, dtype=np.complex128)
            else:
                i_src = np.zeros(freq_hz.shape, dtype=np.complex128)
            branch_traces[comp.refdes] = _to_ac_trace(i_src, freq_hz)

    return (
        AcSweepResult(
            freq_hz=[float(f) for f in freq_hz],
            node_traces=node_traces,
            branch_traces=branch_traces,
        ),
        None,
    )


class NgspiceRunner:
    """Executes real ``ngspice`` CLI simulations in isolated temporary directories."""

    def __init__(
        self,
        ngspice_bin: str = "ngspice",
        timeout_s: float = 10.0,
        erc_validator: StaticPhysicsErcValidator | None = None,
        compiler: SpiceNetlistCompiler | None = None,
    ) -> None:
        self.ngspice_bin = ngspice_bin
        self.timeout_s = timeout_s
        self.erc_validator = erc_validator or StaticPhysicsErcValidator()
        self.compiler = compiler or SpiceNetlistCompiler()

    def get_version(self) -> str:
        """Query the configured ``ngspice`` binary version string."""
        proc = subprocess.run(
            [self.ngspice_bin, "--version"],
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )
        combined = "\n".join(
            part for part in (proc.stdout.strip(), proc.stderr.strip()) if part
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to query ngspice version (rc={proc.returncode}): {combined}"
            )
        for line in combined.splitlines():
            cleaned = line.lstrip("*").strip()
            if "ngspice-" in cleaned.lower():
                return cleaned
        return combined.splitlines()[0].strip() if combined else ""

    def _run_deck(self, netlist_text: str) -> tuple[list[RawPlot] | None, str, str | None]:
        with tempfile.TemporaryDirectory(prefix="ink2sim_ngspice_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            cir_path = tmp_path / "circuit.cir"
            raw_path = tmp_path / "output.raw"
            cir_path.write_text(netlist_text, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [self.ngspice_bin, "-b", "-r", str(raw_path), str(cir_path)],
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                parts = [_decode_stream(exc.stdout), _decode_stream(exc.stderr)]
                parts.append(f"ngspice timed out after {self.timeout_s}s.")
                return None, "\n".join(p for p in parts if p), "TIMEOUT"
            except OSError as exc:
                return None, f"Failed to execute '{self.ngspice_bin}': {exc}", "UNKNOWN"

            log = "\n".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
            if proc.returncode != 0:
                return None, log, _classify_ngspice_error(log)

            log_lower = log.lower()
            if any(marker in log_lower for marker in _FATAL_LOG_MARKERS):
                return None, log, _classify_ngspice_error(log)

            if not raw_path.exists() or raw_path.stat().st_size == 0:
                msg = log or "ngspice produced no .raw output file."
                return None, msg, _classify_ngspice_error(log)

            try:
                plots = parse_ngspice_raw(raw_path.read_bytes())
            except ValueError as exc:
                msg = f"{log}\nRaw parse error: {exc}".strip()
                return None, msg, _classify_ngspice_error(log)

            for plot in plots:
                for arr in plot.data.values():
                    if not np.all(np.isfinite(arr)):
                        code = _classify_ngspice_error(log)
                        note = "ngspice produced non-finite .raw values."
                        diag_log = (
                            log
                            if "non-finite" in log.lower()
                            else (f"{log}\n{note}" if log else note)
                        )
                        return None, diag_log, ("CONVERGENCE_FAILED" if code == "UNKNOWN" else code)

            return plots, log, None

    def _elapsed_ms(self, start_time: float) -> float:
        return (time.perf_counter() - start_time) * 1000.0

    def simulate(
        self,
        circuit_ir: CircuitIR,
        analysis_mode: AnalysisMode = AnalysisMode.OP,
        ac_config: AcSweepConfig | None = None,
        bleed_floating_ac: bool = False,
    ) -> SimulationResult:
        """Validate ``circuit_ir`` with Static ERC and execute ``ngspice``."""
        t0 = time.perf_counter()
        canon_ir, erc_report, skip_op_for_floating_ac, floating_ac_nodes = (
            validate_with_ac_bleed_policy(
                self.erc_validator,
                circuit_ir,
                analysis_mode=analysis_mode,
                bleed_floating_ac=bleed_floating_ac,
            )
        )
        if not erc_report.passed:
            return SimulationResult(
                converged=False,
                erc_report=erc_report,
                error_code="ERC_FAILED",
                elapsed_ms=self._elapsed_ms(t0),
            )

        run_op = (
            analysis_mode in {AnalysisMode.OP, AnalysisMode.BOTH}
            and not skip_op_for_floating_ac
        )
        run_ac = analysis_mode in {AnalysisMode.AC, AnalysisMode.BOTH}

        netlist_sections: list[str] = []
        log_sections: list[str] = []
        dc_op: DcOpResult | None = None
        ac_sweep: AcSweepResult | None = None
        injected_bleed_nodes: list[str] = []

        if skip_op_for_floating_ac:
            nodes_str = ", ".join(floating_ac_nodes) or "unknown"
            log_sections.append(
                f"[ink2sim] Skipping .op for floating AC-only node(s) ({nodes_str}); "
                "running .ac with explicit 1G bleed resistor(s)."
            )

        try:
            op_compiled = (
                self.compiler.compile(
                    canon_ir,
                    AnalysisMode.OP,
                    bleed_floating_ac=False,
                )
                if run_op
                else None
            )
            ac_compiled = (
                self.compiler.compile(
                    canon_ir,
                    AnalysisMode.AC,
                    ac_config=ac_config,
                    bleed_floating_ac=bleed_floating_ac,
                )
                if run_ac
                else None
            )
        except ValueError as exc:
            return SimulationResult(
                converged=False,
                erc_report=erc_report,
                ngspice_log=str(exc),
                error_code="INVALID_CONFIG",
                elapsed_ms=self._elapsed_ms(t0),
            )

        refdes_to_id: dict[str, str] = {}
        if op_compiled is not None:
            refdes_to_id = dict(op_compiled.refdes_to_id)
        elif ac_compiled is not None:
            refdes_to_id = dict(ac_compiled.refdes_to_id)

        if op_compiled is not None:
            netlist_sections.append(
                f"* === OP ANALYSIS ===\n{op_compiled.netlist_text}"
                if run_ac
                else op_compiled.netlist_text
            )
            plots, op_log, err_code = self._run_deck(op_compiled.netlist_text)
            if op_log:
                log_sections.append(f"=== .op ===\n{op_log}" if run_ac else op_log)
            if err_code is not None or plots is None:
                return SimulationResult(
                    converged=False,
                    erc_report=erc_report,
                    netlist="\n".join(netlist_sections),
                    ngspice_log="\n\n".join(log_sections),
                    error_code=err_code or "UNKNOWN",
                    refdes_to_id=refdes_to_id,
                    elapsed_ms=self._elapsed_ms(t0),
                )
            dc_op = _extract_dc_op(canon_ir, op_compiled, plots[0])

        if ac_compiled is not None:
            injected_bleed_nodes = list(ac_compiled.injected_bleed_nodes)
            netlist_sections.append(
                f"* === AC ANALYSIS ===\n{ac_compiled.netlist_text}"
                if run_op
                else ac_compiled.netlist_text
            )
            plots, ac_log, err_code = self._run_deck(ac_compiled.netlist_text)
            if ac_log:
                log_sections.append(f"=== .ac ===\n{ac_log}" if run_op else ac_log)
            if err_code is not None or plots is None:
                return SimulationResult(
                    converged=False,
                    erc_report=erc_report,
                    netlist="\n".join(netlist_sections),
                    dc_op=dc_op,
                    ngspice_log="\n\n".join(log_sections),
                    error_code=err_code or "UNKNOWN",
                    injected_bleed_nodes=injected_bleed_nodes,
                    refdes_to_id=refdes_to_id,
                    elapsed_ms=self._elapsed_ms(t0),
                )
            ac_sweep, parse_err = _extract_ac_sweep(canon_ir, ac_compiled, plots[0])
            if parse_err is not None or ac_sweep is None:
                if parse_err:
                    log_sections.append(parse_err)
                return SimulationResult(
                    converged=False,
                    erc_report=erc_report,
                    netlist="\n".join(netlist_sections),
                    dc_op=dc_op,
                    ngspice_log="\n\n".join(log_sections),
                    error_code="UNKNOWN",
                    injected_bleed_nodes=injected_bleed_nodes,
                    refdes_to_id=refdes_to_id,
                    elapsed_ms=self._elapsed_ms(t0),
                )

        return SimulationResult(
            converged=True,
            erc_report=erc_report,
            netlist="\n".join(netlist_sections),
            dc_op=dc_op,
            ac_sweep=ac_sweep,
            ngspice_log="\n\n".join(log_sections),
            injected_bleed_nodes=injected_bleed_nodes,
            refdes_to_id=refdes_to_id,
            elapsed_ms=self._elapsed_ms(t0),
        )
