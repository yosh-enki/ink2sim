"""3-section SPICE netlist compiler for ``ngspice 45.2`` with model/subckt closure checks."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from ink2sim.domain.analysis import AcSweepConfig, AnalysisMode
from ink2sim.domain.ir import CircuitIR, ComponentNode
from ink2sim.domain.registry import REGISTRY, ComponentType
from ink2sim.stages.spice.erc import (
    ANNOTATION_TYPES,
    PASSIVE_TYPES,
    SOURCE_TYPES,
    find_floating_dc_nets,
)

_MODEL_PIN_COUNTS: dict[str, int] = {
    "D": 2,
    "Q": 3,
    "J": 3,
    "Z": 3,
    "M": 4,
}
_RLC_SAVE_TYPES: frozenset[ComponentType] = PASSIVE_TYPES
_VI_SAVE_TYPES: frozenset[ComponentType] = SOURCE_TYPES


@dataclass(frozen=True)
class CompiledNetlist:
    """Compiled SPICE deck and bidirectional mappings back to canonical IR identifiers."""

    netlist_text: str
    net_id_to_spice: dict[str, str]
    spice_to_net_id: dict[str, str]
    refdes_to_id: dict[str, str]
    injected_bleed_nodes: list[str]


def _fmt_num(value: float) -> str:
    return f"{value:.12g}"


def _sanitize_net_names(ir: CircuitIR) -> tuple[dict[str, str], dict[str, str]]:
    zero_nodes = [n for n in ir.nets if n.id == "0"]
    if any(not n.is_ground for n in zero_nodes):
        raise ValueError(
            "RESERVED_GROUND_NET_COLLISION: net '0' is marked is_ground=False "
            "and cannot be compiled."
        )
    if not any(n.id == "0" and n.is_ground for n in ir.nets):
        raise ValueError("MISSING_GROUND: canonical ground net '0' (is_ground=True) is required.")

    net_id_to_spice: dict[str, str] = {"0": "0"}
    spice_to_net_id: dict[str, str] = {"0": "0"}
    used_lower: set[str] = {"0"}

    all_net_ids: set[str] = {n.id for n in ir.nets}
    for comp in ir.components:
        if not REGISTRY[comp.type].v1_simulatable:
            continue
        for pin in comp.pins:
            if pin.net_id is not None and pin.net_id.strip() != "":
                all_net_ids.add(pin.net_id)

    for net_id in sorted(nid for nid in all_net_ids if nid != "0"):
        base = re.sub(r"[^a-zA-Z0-9_]", "_", net_id) or "net"
        if base.lower() in {"0", "gnd"}:
            base = f"n_{base}"
        candidate = base
        suffix = 2
        while candidate.lower() in used_lower:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_lower.add(candidate.lower())
        net_id_to_spice[net_id] = candidate
        spice_to_net_id[candidate] = net_id

    return net_id_to_spice, spice_to_net_id


def _validate_ac_config(ac_config: AcSweepConfig) -> None:
    if not math.isfinite(ac_config.f_start_hz) or ac_config.f_start_hz <= 0.0:
        raise ValueError(
            f"Invalid AcSweepConfig.f_start_hz={ac_config.f_start_hz!r}; must be finite and > 0."
        )
    if not math.isfinite(ac_config.f_stop_hz) or ac_config.f_stop_hz <= ac_config.f_start_hz:
        raise ValueError(
            f"Invalid AcSweepConfig.f_stop_hz={ac_config.f_stop_hz!r}; "
            f"must be finite and > f_start_hz ({ac_config.f_start_hz!r})."
        )
    if (
        isinstance(ac_config.pts_per_decade, bool)
        or not isinstance(ac_config.pts_per_decade, int)
        or ac_config.pts_per_decade < 1
    ):
        raise ValueError(
            f"Invalid AcSweepConfig.pts_per_decade={ac_config.pts_per_decade!r}; must be int >= 1."
        )


def validate_netlist_closure(
    circuit_lines: list[str], defined_models: set[str] | None = None
) -> list[str]:
    """Verify every ``.model`` or ``.subckt`` referenced in ``circuit_lines`` is defined."""
    available: set[str] = {m.lower() for m in (defined_models or set())}
    for raw in circuit_lines:
        stripped = raw.strip()
        lower = stripped.lower()
        if lower.startswith(".model ") or lower.startswith(".subckt "):
            tokens = stripped.split()
            if len(tokens) >= 2:
                available.add(tokens[1].lower())

    errors: list[str] = []
    for raw in circuit_lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("*") or stripped.startswith("."):
            continue
        tokens = stripped.split()
        lead = tokens[0][0].upper()
        if lead in _MODEL_PIN_COUNTS:
            model_idx = 1 + _MODEL_PIN_COUNTS[lead]
            if len(tokens) <= model_idx:
                errors.append(f"Element '{tokens[0]}' is missing required .model reference.")
                continue
            model_name = tokens[model_idx]
            if model_name.lower() not in available:
                errors.append(f"Element '{tokens[0]}' references undefined .model '{model_name}'.")
        elif lead == "X":
            subckt_name: str | None = None
            for tok in reversed(tokens[1:]):
                if "=" not in tok:
                    subckt_name = tok
                    break
            if subckt_name is None:
                errors.append(f"Subcircuit '{tokens[0]}' is missing required .subckt name.")
            elif subckt_name.lower() not in available:
                errors.append(
                    f"Subcircuit '{tokens[0]}' references undefined .subckt '{subckt_name}'."
                )
    return errors


def _format_source_spec(comp: ComponentNode) -> str:
    params = comp.params
    parts: list[str] = []
    if params.dc_value_si is not None:
        if not math.isfinite(params.dc_value_si):
            raise ValueError(f"INVALID_VALUE: source {comp.refdes} dc_value_si is non-finite.")
        parts.extend(["DC", _fmt_num(params.dc_value_si)])
    elif params.ac_mag_si is not None:
        parts.extend(["DC", "0"])

    if params.ac_mag_si is not None:
        if not math.isfinite(params.ac_mag_si) or params.ac_mag_si < 0.0:
            raise ValueError(f"INVALID_VALUE: source {comp.refdes} ac_mag_si is invalid.")
        if not math.isfinite(params.ac_phase_deg):
            raise ValueError(f"INVALID_VALUE: source {comp.refdes} ac_phase_deg is non-finite.")
        parts.extend(["AC", _fmt_num(params.ac_mag_si), _fmt_num(params.ac_phase_deg)])

    if not parts:
        raise ValueError(f"MISSING_VALUE: source {comp.refdes} has neither DC nor AC value.")
    return " ".join(parts)


class SpiceNetlistCompiler:
    """Compiles a canonicalized ``CircuitIR`` into a 3-section ``ngspice 45.2`` deck."""

    def compile(
        self,
        ir: CircuitIR,
        analysis: AnalysisMode,
        ac_config: AcSweepConfig | None = None,
        bleed_floating_ac: bool = False,
        defined_models: set[str] | None = None,
    ) -> CompiledNetlist:
        """Emit a 3-section SPICE netlist for ``AnalysisMode.OP`` or ``AnalysisMode.AC``."""
        if analysis == AnalysisMode.BOTH:
            raise ValueError(
                "AnalysisMode.BOTH cannot be compiled into a single netlist; "
                "compile AnalysisMode.OP and AnalysisMode.AC separately."
            )

        ac_cfg = ac_config or AcSweepConfig()
        if analysis == AnalysisMode.AC:
            _validate_ac_config(ac_cfg)

        net_id_to_spice, spice_to_net_id = _sanitize_net_names(ir)
        circuit_lines: list[str] = []
        refdes_to_id: dict[str, str] = {}
        used_refdes_lower: set[str] = set()
        rlc_save_vars: list[str] = []
        vi_save_vars: list[str] = []

        for comp in ir.components:
            if comp.type in ANNOTATION_TYPES:
                continue
            spec = REGISTRY[comp.type]
            if not spec.v1_simulatable:
                raise ValueError(
                    f"UNSUPPORTED_COMPONENT_TYPE: '{comp.type.value}' ({comp.refdes}) "
                    "cannot be compiled."
                )
            if comp.type == ComponentType.GND:
                continue

            prefix = spec.spice_prefix
            if not re.fullmatch(r"[A-Za-z0-9_]+", comp.refdes):
                raise ValueError(
                    f"Component {comp.id} refdes {comp.refdes!r} contains invalid characters; "
                    "only ASCII letters, digits, and '_' are allowed."
                )
            if prefix is None or not comp.refdes.upper().startswith(prefix.upper()):
                raise ValueError(
                    f"Component {comp.id} refdes '{comp.refdes}' must start with "
                    f"SPICE prefix '{prefix}'."
                )
            if comp.refdes.lower() in used_refdes_lower:
                raise ValueError(
                    f"Duplicate RefDes '{comp.refdes}' (case-insensitive); "
                    "run ERC canonicalization first."
                )
            used_refdes_lower.add(comp.refdes.lower())
            refdes_to_id[comp.refdes] = comp.id

            pins = {
                p.slot: p.net_id for p in comp.pins if p.net_id is not None and p.net_id.strip()
            }
            spice_nodes: list[str] = []
            for slot in spec.pin_slots:
                net_id = pins.get(slot)
                if net_id is None:
                    raise ValueError(
                        f"DANGLING_PIN: component {comp.refdes} pin '{slot}' is unbound."
                    )
                spice_nodes.append(net_id_to_spice[net_id])

            node_str = " ".join(spice_nodes)
            if comp.type in PASSIVE_TYPES:
                val = comp.params.value_si
                if val is None:
                    raise ValueError(f"MISSING_VALUE: component {comp.refdes} is missing value_si.")
                if not math.isfinite(val) or val <= 0.0:
                    raise ValueError(
                        f"INVALID_VALUE: component {comp.refdes} has invalid value_si={val!r}."
                    )
                circuit_lines.append(f"{comp.refdes} {node_str} {_fmt_num(val)}")
            elif comp.type in SOURCE_TYPES:
                circuit_lines.append(f"{comp.refdes} {node_str} {_format_source_spec(comp)}")

            dev_lower = comp.refdes.lower()
            if comp.type in _RLC_SAVE_TYPES:
                rlc_save_vars.append(f"@{dev_lower}[i]")
                rlc_save_vars.append(f"@{dev_lower}[p]")
            elif comp.type in _VI_SAVE_TYPES:
                vi_save_vars.append(f"@{dev_lower}[p]")

        injected_bleed_nodes: list[str] = []
        if analysis == AnalysisMode.AC and bleed_floating_ac:
            for net_id in find_floating_dc_nets(ir, ground_net_id="0"):
                spice_net = net_id_to_spice[net_id]
                base_bleed = f"R_BLEED_{spice_net}"
                bleed_refdes = base_bleed
                suffix = 2
                while bleed_refdes.lower() in used_refdes_lower:
                    bleed_refdes = f"{base_bleed}_{suffix}"
                    suffix += 1
                used_refdes_lower.add(bleed_refdes.lower())
                circuit_lines.append(f"{bleed_refdes} {spice_net} 0 1G")
                injected_bleed_nodes.append(net_id)

        closure_errors = validate_netlist_closure(circuit_lines, defined_models=defined_models)
        if closure_errors:
            raise ValueError(f"CLOSURE_INVARIANT: {'; '.join(closure_errors)}")

        if analysis == AnalysisMode.OP:
            analysis_line = ".op"
            save_vars = [*rlc_save_vars, *vi_save_vars]
            output_line = ".save all " + " ".join(save_vars) if save_vars else ".save all"
        else:
            analysis_line = (
                f".ac dec {ac_cfg.pts_per_decade} "
                f"{_fmt_num(ac_cfg.f_start_hz)} {_fmt_num(ac_cfg.f_stop_hz)}"
            )
            output_line = ".save all"

        deck_lines = [
            "* ink2sim generated SPICE netlist",
            "* Circuit Spec",
            *circuit_lines,
            "",
            "* Analysis Spec",
            analysis_line,
            "",
            "* Output Spec",
            output_line,
            ".end",
        ]
        return CompiledNetlist(
            netlist_text="\n".join(deck_lines) + "\n",
            net_id_to_spice=net_id_to_spice,
            spice_to_net_id=spice_to_net_id,
            refdes_to_id=refdes_to_id,
            injected_bleed_nodes=injected_bleed_nodes,
        )
