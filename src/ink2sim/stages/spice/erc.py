"""CIR canonicalization ladder and Static Physics ERC validator.

Enforces physics and schema invariants before invoking ``ngspice``:
- Ground reference canonicalization (merging ``gnd``-connected nets into ``"0"``)
  and rejection of reserved ``"0"`` collisions on non-ground nets.
- Deterministic RefDes disambiguation and SPICE-prefix guarantees.
- Dangling pin detection (prevents silent simulator failures).
- Self-shorted elements and zero-impedance DC loops (V-sources + ideal inductors).
- DC-path-to-ground reachability (catches floating capacitive islands).
- Missing/invalid (``<= 0``, ``NaN``, ``Inf``) values, AC stimulus, and model closure.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict, deque

import networkx as nx

from ink2sim.domain.analysis import AnalysisMode
from ink2sim.domain.ir import CircuitIR, ComponentNode, ErcDiagnostic, ErcReport, NetNode
from ink2sim.domain.registry import REGISTRY, ComponentType

ANNOTATION_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.TEXT, ComponentType.JUNCTION, ComponentType.CROSSOVER}
)
PASSIVE_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.RESISTOR, ComponentType.INDUCTOR, ComponentType.CAPACITOR}
)
DC_SOURCE_TYPES: frozenset[ComponentType] = frozenset({ComponentType.VDC, ComponentType.IDC})
AC_SOURCE_TYPES: frozenset[ComponentType] = frozenset({ComponentType.VAC, ComponentType.IAC})
SOURCE_TYPES: frozenset[ComponentType] = DC_SOURCE_TYPES | AC_SOURCE_TYPES
DC_CONDUCTIVE_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.RESISTOR, ComponentType.INDUCTOR, ComponentType.VDC, ComponentType.VAC}
)
ZERO_IMPEDANCE_DC_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.VDC, ComponentType.VAC, ComponentType.INDUCTOR}
)
ALLOWED_V1_SPICE_PREFIXES: frozenset[str] = frozenset({"R", "L", "C", "V", "I"})
ERC_DIAGNOSTIC_CODES: frozenset[str] = frozenset(
    {
        "UNSUPPORTED_COMPONENT_TYPE",
        "RESERVED_GROUND_NET_COLLISION",
        "MISSING_GROUND",
        "INVALID_PIN_SLOT",
        "MISSING_VALUE",
        "INVALID_VALUE",
        "DANGLING_PIN",
        "SELF_SHORTED_COMPONENT",
        "VOLTAGE_SOURCE_LOOP",
        "NO_DC_PATH_TO_GROUND",
        "MISSING_AC_STIMULUS",
        "CLOSURE_INVARIANT",
    }
)


def _bbox_of(comp: ComponentNode) -> tuple[float, float, float, float] | None:
    return comp.sketch_geometry.bbox if comp.sketch_geometry is not None else None


def _is_bound_net(net_id: str | None) -> bool:
    return net_id is not None and net_id.strip() != ""


def _base_refdes(comp: ComponentNode, prefix: str) -> str:
    raw = re.sub(r"[^a-zA-Z0-9_]", "_", comp.refdes.strip())
    if not raw:
        return f"{prefix}1"
    if not raw.upper().startswith(prefix.upper()):
        return f"{prefix}_{raw}"
    return raw


def _canonicalize_refdes(components: list[ComponentNode]) -> None:
    """Disambiguate duplicate RefDes (case-insensitive) while guaranteeing SPICE prefixes."""
    entries: list[tuple[int, str]] = []
    for idx, comp in enumerate(components):
        prefix = REGISTRY[comp.type].spice_prefix
        if prefix is not None:
            entries.append((idx, _base_refdes(comp, prefix)))

    reserved_first: dict[str, int] = {}
    for idx, base in entries:
        key = base.lower()
        if key not in reserved_first:
            reserved_first[key] = idx

    used_lower: set[str] = set(reserved_first.keys())
    for idx, base in entries:
        key = base.lower()
        if reserved_first[key] == idx:
            components[idx].refdes = base
            continue
        suffix = 2
        while f"{base}_{suffix}".lower() in used_lower:
            suffix += 1
        assigned = f"{base}_{suffix}"
        components[idx].refdes = assigned
        used_lower.add(assigned.lower())


def _ensure_referenced_nets(ir: CircuitIR) -> None:
    known = {n.id for n in ir.nets}
    for comp in ir.components:
        if not REGISTRY[comp.type].v1_simulatable:
            continue
        for pin in comp.pins:
            if _is_bound_net(pin.net_id) and pin.net_id not in known:
                ir.nets.append(NetNode(id=pin.net_id, is_ground=False))
                known.add(pin.net_id)


def _canonicalize_ground(
    ir: CircuitIR,
) -> tuple[bool, bool]:
    """Merge GND-connected nets into canonical ``"0"`` unless non-ground ``"0"`` collides.

    Returns ``(has_ground, reserved_zero_collision)``.
    """
    gnd_component_nets: set[str] = set()
    for comp in ir.components:
        if comp.type == ComponentType.GND:
            for pin in comp.pins:
                if _is_bound_net(pin.net_id):
                    assert pin.net_id is not None
                    gnd_component_nets.add(pin.net_id)

    zero_node = next((n for n in ir.nets if n.id == "0"), None)
    existing_true_ground_nets = {n.id for n in ir.nets if n.is_ground}
    reserved_zero_collision = (
        zero_node is not None and not zero_node.is_ground and "0" not in gnd_component_nets
    )
    if reserved_zero_collision:
        has_ground = bool(gnd_component_nets or existing_true_ground_nets)
        return has_ground, True

    merge_set = gnd_component_nets | existing_true_ground_nets
    if not merge_set:
        return False, False

    for comp in ir.components:
        for pin in comp.pins:
            if pin.net_id in merge_set:
                pin.net_id = "0"

    merged_nodes = [n for n in ir.nets if n.id in merge_set]
    label = zero_node.label if zero_node is not None and zero_node.label else None
    wire_ref = (
        zero_node.sketch_wire_pixels_ref
        if zero_node is not None and zero_node.sketch_wire_pixels_ref
        else None
    )
    polylines = list(zero_node.schematic_polylines) if zero_node is not None else []
    for node in sorted(merged_nodes, key=lambda n: n.id):
        if label is None and node.label:
            label = node.label
        if wire_ref is None and node.sketch_wire_pixels_ref:
            wire_ref = node.sketch_wire_pixels_ref
        if not polylines and node.schematic_polylines:
            polylines = list(node.schematic_polylines)

    canonical_ground = NetNode(
        id="0",
        label=label,
        is_ground=True,
        sketch_wire_pixels_ref=wire_ref,
        schematic_polylines=polylines,
    )

    new_nets: list[NetNode] = []
    inserted = False
    for node in ir.nets:
        if node.id in merge_set:
            if not inserted:
                new_nets.append(canonical_ground)
                inserted = True
            continue
        new_nets.append(node)
    if not inserted:
        new_nets.insert(0, canonical_ground)
    ir.nets = new_nets
    return True, False


def find_floating_dc_nets(ir: CircuitIR, ground_net_id: str = "0") -> list[str]:
    """Return sorted non-ground referenced nets with no DC path to ``ground_net_id``.

    At DC, resistors, inductors, and voltage sources are conductive; capacitors and
    current sources are open circuits.
    """
    adj: dict[str, set[str]] = defaultdict(set)
    referenced_nets: set[str] = set()

    for comp in ir.components:
        spec = REGISTRY[comp.type]
        if not spec.v1_simulatable:
            continue
        bound_by_slot = {p.slot: p.net_id for p in comp.pins if _is_bound_net(p.net_id)}
        for net_id in bound_by_slot.values():
            if net_id is not None:
                referenced_nets.add(net_id)
        if comp.type in DC_CONDUCTIVE_TYPES and len(spec.pin_slots) == 2:
            n0 = bound_by_slot.get(spec.pin_slots[0])
            n1 = bound_by_slot.get(spec.pin_slots[1])
            if n0 is not None and n1 is not None and n0 != n1:
                adj[n0].add(n1)
                adj[n1].add(n0)

    reachable: set[str] = {ground_net_id}
    queue: deque[str] = deque([ground_net_id])
    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, ()):
            if nxt not in reachable:
                reachable.add(nxt)
                queue.append(nxt)

    return sorted(nid for nid in referenced_nets if nid != ground_net_id and nid not in reachable)


def _suggest_ground_net(ir: CircuitIR) -> str | None:
    if not ir.nets:
        return None
    degree: dict[str, int] = {n.id: 0 for n in ir.nets}
    for comp in ir.components:
        spec = REGISTRY[comp.type]
        if not spec.v1_simulatable or comp.type == ComponentType.GND:
            continue
        for pin in comp.pins:
            if pin.net_id is not None and pin.net_id in degree:
                degree[pin.net_id] += 1
    return min(degree.keys(), key=lambda nid: (-degree[nid], nid))


def _check_values(
    comp: ComponentNode, analysis_mode: AnalysisMode, diagnostics: list[ErcDiagnostic]
) -> None:
    params = comp.params
    bbox = _bbox_of(comp)

    if comp.type in PASSIVE_TYPES:
        val = params.value_si
        if val is None:
            diagnostics.append(
                ErcDiagnostic(
                    code="MISSING_VALUE",
                    severity="error",
                    message=f"Component {comp.refdes} ({comp.type.value}) is missing a value.",
                    component_ids=[comp.id],
                    bbox=bbox,
                )
            )
        elif not math.isfinite(val) or val <= 0.0:
            diagnostics.append(
                ErcDiagnostic(
                    code="INVALID_VALUE",
                    severity="error",
                    message=(
                        f"Component {comp.refdes} ({comp.type.value}) has invalid value {val!r}; "
                        "must be finite and > 0."
                    ),
                    component_ids=[comp.id],
                    bbox=bbox,
                )
            )
        return

    if comp.type in SOURCE_TYPES:
        if comp.type in DC_SOURCE_TYPES:
            needs_dc = analysis_mode in {AnalysisMode.OP, AnalysisMode.BOTH}
            if needs_dc and params.dc_value_si is None:
                diagnostics.append(
                    ErcDiagnostic(
                        code="MISSING_VALUE",
                        severity="error",
                        message=f"Source {comp.refdes} ({comp.type.value}) is missing DC value.",
                        component_ids=[comp.id],
                        bbox=bbox,
                    )
                )
            elif not needs_dc and params.dc_value_si is None and params.ac_mag_si is None:
                diagnostics.append(
                    ErcDiagnostic(
                        code="MISSING_VALUE",
                        severity="error",
                        message=(
                            f"Source {comp.refdes} ({comp.type.value}) has neither DC nor AC value."
                        ),
                        component_ids=[comp.id],
                        bbox=bbox,
                    )
                )
        elif params.dc_value_si is None and params.ac_mag_si is None:
            diagnostics.append(
                ErcDiagnostic(
                    code="MISSING_VALUE",
                    severity="error",
                    message=(
                        f"Source {comp.refdes} ({comp.type.value}) has neither DC nor AC value."
                    ),
                    component_ids=[comp.id],
                    bbox=bbox,
                )
            )

        invalid_reasons: list[str] = []
        if params.dc_value_si is not None and not math.isfinite(params.dc_value_si):
            invalid_reasons.append(f"dc_value_si={params.dc_value_si!r}")
        if params.ac_mag_si is not None and (
            not math.isfinite(params.ac_mag_si) or params.ac_mag_si < 0.0
        ):
            invalid_reasons.append(f"ac_mag_si={params.ac_mag_si!r}")
        if not math.isfinite(params.ac_phase_deg):
            invalid_reasons.append(f"ac_phase_deg={params.ac_phase_deg!r}")
        if params.freq_hz is not None and (
            not math.isfinite(params.freq_hz) or params.freq_hz <= 0
        ):
            invalid_reasons.append(f"freq_hz={params.freq_hz!r}")
        if invalid_reasons:
            diagnostics.append(
                ErcDiagnostic(
                    code="INVALID_VALUE",
                    severity="error",
                    message=(
                        f"Source {comp.refdes} ({comp.type.value}) has invalid parameter(s): "
                        + ", ".join(invalid_reasons)
                    ),
                    component_ids=[comp.id],
                    bbox=bbox,
                )
            )


def _check_voltage_source_loops(ir: CircuitIR, diagnostics: list[ErcDiagnostic]) -> None:
    edge_map: dict[tuple[str, str], list[ComponentNode]] = defaultdict(list)
    for comp in ir.components:
        if comp.type not in ZERO_IMPEDANCE_DC_TYPES:
            continue
        spec = REGISTRY[comp.type]
        pins = {p.slot: p.net_id for p in comp.pins if _is_bound_net(p.net_id)}
        n0 = pins.get(spec.pin_slots[0])
        n1 = pins.get(spec.pin_slots[1])
        if n0 is None or n1 is None or n0 == n1:
            continue
        edge_key = (n0, n1) if n0 < n1 else (n1, n0)
        edge_map[edge_key].append(comp)

    for (u, v), comps in sorted(edge_map.items()):
        if len(comps) >= 2:
            diagnostics.append(
                ErcDiagnostic(
                    code="VOLTAGE_SOURCE_LOOP",
                    severity="error",
                    message=(
                        "Parallel zero-impedance DC loop detected between nets "
                        f"'{u}' and '{v}': {', '.join(c.refdes for c in comps)}."
                    ),
                    component_ids=[c.id for c in comps],
                    net_ids=[u, v],
                    bbox=_bbox_of(comps[0]),
                )
            )

    graph = nx.Graph()
    for u, v in sorted(edge_map.keys()):
        graph.add_edge(u, v)

    for cycle in nx.cycle_basis(graph):
        if len(cycle) < 3:
            continue
        cycle_comp_ids: list[str] = []
        for idx, u in enumerate(cycle):
            v = cycle[(idx + 1) % len(cycle)]
            edge_key = (u, v) if u < v else (v, u)
            cycle_comp_ids.extend(c.id for c in edge_map[edge_key])
        diagnostics.append(
            ErcDiagnostic(
                code="VOLTAGE_SOURCE_LOOP",
                severity="error",
                message=(
                    "Zero-impedance DC loop (voltage sources / inductors) detected across nets "
                    f"{', '.join(sorted(cycle))}."
                ),
                component_ids=sorted(set(cycle_comp_ids)),
                net_ids=sorted(cycle),
            )
        )


class StaticPhysicsErcValidator:
    """Canonicalizes a ``CircuitIR`` and executes static physics ERC checks."""

    def validate(
        self,
        circuit_ir: CircuitIR,
        analysis_mode: AnalysisMode = AnalysisMode.OP,
        bleed_floating_ac: bool = False,
    ) -> tuple[CircuitIR, ErcReport]:
        """Return a canonicalized deep copy of ``circuit_ir`` and its ``ErcReport``."""
        ir = circuit_ir.model_copy(deep=True)
        diagnostics: list[ErcDiagnostic] = []

        # Step 1: Canonicalize referenced nets, ground, and RefDes.
        _ensure_referenced_nets(ir)
        has_ground, reserved_zero_collision = _canonicalize_ground(ir)
        _canonicalize_refdes(ir.components)

        # Step 2: Ground & reserved "0" collision checks.
        if reserved_zero_collision:
            diagnostics.append(
                ErcDiagnostic(
                    code="RESERVED_GROUND_NET_COLLISION",
                    severity="error",
                    message=(
                        "Net '0' is reserved for SPICE ground reference but is marked "
                        "is_ground=False with no GND symbol attached."
                    ),
                    net_ids=["0"],
                )
            )

        suggested_ground: str | None = None
        if not has_ground:
            suggested_ground = _suggest_ground_net(ir)
            diagnostics.append(
                ErcDiagnostic(
                    code="MISSING_GROUND",
                    severity="error",
                    message="Circuit has no ground reference net ('0').",
                    net_ids=[suggested_ground] if suggested_ground is not None else [],
                )
            )

        # Step 3: Component taxonomy, closure, pin-slot, value, and self-short checks.
        net_pin_attachments: dict[str, list[ComponentNode]] = defaultdict(list)
        has_ac_stimulus = False

        for comp in ir.components:
            if comp.type in ANNOTATION_TYPES:
                continue
            spec = REGISTRY[comp.type]
            bbox = _bbox_of(comp)

            if not spec.v1_simulatable:
                diagnostics.append(
                    ErcDiagnostic(
                        code="UNSUPPORTED_COMPONENT_TYPE",
                        severity="error",
                        message=(
                            f"Component {comp.refdes} has unsupported v1 type '{comp.type.value}'."
                        ),
                        component_ids=[comp.id],
                        bbox=bbox,
                    )
                )
                continue

            if (
                comp.type != ComponentType.GND
                and spec.spice_prefix not in ALLOWED_V1_SPICE_PREFIXES
            ):
                diagnostics.append(
                    ErcDiagnostic(
                        code="CLOSURE_INVARIANT",
                        severity="error",
                        message=(
                            f"Component {comp.refdes} ({comp.type.value}) requires an external "
                            "model/subcircuit not allowed by v1 primitive closure."
                        ),
                        component_ids=[comp.id],
                        bbox=bbox,
                    )
                )

            _check_values(comp, analysis_mode, diagnostics)

            if (
                comp.type in SOURCE_TYPES
                and comp.params.ac_mag_si is not None
                and math.isfinite(comp.params.ac_mag_si)
                and comp.params.ac_mag_si > 0.0
            ):
                has_ac_stimulus = True

            expected_slots = set(spec.pin_slots)
            seen_slots: set[str] = set()
            bound_by_slot: dict[str, str] = {}
            for pin in comp.pins:
                if pin.slot not in expected_slots or pin.slot in seen_slots:
                    diagnostics.append(
                        ErcDiagnostic(
                            code="INVALID_PIN_SLOT",
                            severity="error",
                            message=(
                                f"Component {comp.refdes} ({comp.type.value}) has invalid or "
                                f"duplicate pin slot '{pin.slot}'."
                            ),
                            component_ids=[comp.id],
                            bbox=bbox,
                        )
                    )
                    continue
                seen_slots.add(pin.slot)
                if _is_bound_net(pin.net_id):
                    assert pin.net_id is not None
                    bound_by_slot[pin.slot] = pin.net_id
                    net_pin_attachments[pin.net_id].append(comp)

            for slot in spec.pin_slots:
                if slot not in bound_by_slot:
                    diagnostics.append(
                        ErcDiagnostic(
                            code="DANGLING_PIN",
                            severity="error",
                            message=f"Component {comp.refdes} pin '{slot}' is unconnected.",
                            component_ids=[comp.id],
                            bbox=bbox,
                        )
                    )

            if len(spec.pin_slots) == 2:
                n0 = bound_by_slot.get(spec.pin_slots[0])
                n1 = bound_by_slot.get(spec.pin_slots[1])
                if n0 is not None and n1 is not None and n0 == n1:
                    severity = (
                        "error"
                        if comp.type in {ComponentType.VDC, ComponentType.VAC}
                        else "warning"
                    )
                    diagnostics.append(
                        ErcDiagnostic(
                            code="SELF_SHORTED_COMPONENT",
                            severity=severity,
                            message=(
                                f"Component {comp.refdes} ({comp.type.value}) has both pins "
                                f"shorted to net '{n0}'."
                            ),
                            component_ids=[comp.id],
                            net_ids=[n0],
                            bbox=bbox,
                        )
                    )

        # Step 4: Degree-1 net dangling pin checks.
        for net_id, comps in sorted(net_pin_attachments.items()):
            if len(comps) < 2:
                comp = comps[0]
                diagnostics.append(
                    ErcDiagnostic(
                        code="DANGLING_PIN",
                        severity="error",
                        message=(
                            f"Net '{net_id}' has degree {len(comps)} (connected only to "
                            f"{comp.refdes}); dangling node prevents valid simulation."
                        ),
                        component_ids=[comp.id],
                        net_ids=[net_id],
                        bbox=_bbox_of(comp),
                    )
                )

        # Step 5: Zero-impedance DC loop detection (voltage sources + ideal inductors).
        _check_voltage_source_loops(ir, diagnostics)

        # Step 6: DC-path-to-ground reachability.
        if has_ground and not reserved_zero_collision:
            floating_nets = find_floating_dc_nets(ir, ground_net_id="0")
            allow_bleed = analysis_mode == AnalysisMode.AC and bleed_floating_ac
            severity = "warning" if allow_bleed else "error"
            for net_id in floating_nets:
                attached_ids = sorted({c.id for c in net_pin_attachments.get(net_id, [])})
                suffix = (
                    " An explicit 1G bleed resistor will be injected for AC analysis."
                    if allow_bleed
                    else ""
                )
                diagnostics.append(
                    ErcDiagnostic(
                        code="NO_DC_PATH_TO_GROUND",
                        severity=severity,
                        message=(
                            f"Net '{net_id}' has no DC path to ground ('0'); "
                            f"ngspice may fail with singular matrix.{suffix}"
                        ),
                        component_ids=attached_ids,
                        net_ids=[net_id],
                    )
                )

        # Step 7: AC stimulus presence for AC / BOTH modes.
        if analysis_mode in {AnalysisMode.AC, AnalysisMode.BOTH} and not has_ac_stimulus:
            diagnostics.append(
                ErcDiagnostic(
                    code="MISSING_AC_STIMULUS",
                    severity="error",
                    message=(
                        "AC analysis requires at least one source (vdc/vac/idc/iac) with a "
                        "finite non-zero ac_mag_si."
                    ),
                )
            )

        preserved = [d for d in ir.diagnostics if d.code not in ERC_DIAGNOSTIC_CODES]
        ir.diagnostics = [*preserved, *diagnostics]
        passed = not any(d.severity == "error" for d in diagnostics)
        report = ErcReport(
            passed=passed,
            suggested_ground_net_id=suggested_ground,
            diagnostics=diagnostics,
        )
        return ir, report
