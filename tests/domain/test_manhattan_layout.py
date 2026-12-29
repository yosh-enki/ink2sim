from __future__ import annotations

import math

import pytest

from ink2sim.domain.ir import (
    CircuitIR,
    ComponentNode,
    ComponentParams,
    NetNode,
    PinBinding,
    SchematicPlacement,
    SketchGeometry,
)
from ink2sim.domain.layout import (
    autoroute_manhattan_nets,
    pin_grid_anchor,
    snap_sketch_to_schematic_grid,
)
from ink2sim.domain.registry import ComponentType


def _assert_orthogonal_and_nondegenerate(polylines: list[list[tuple[int, int]]]) -> None:
    for poly in polylines:
        assert len(poly) >= 2
        for (x1, y1), (x2, y2) in zip(poly, poly[1:]):
            assert (x1, y1) != (x2, y2)
            assert x1 == x2 or y1 == y2


def _polyline_cells(polylines: list[list[tuple[int, int]]]) -> set[tuple[int, int]]:
    cells: set[tuple[int, int]] = set()
    for poly in polylines:
        for (x1, y1), (x2, y2) in zip(poly, poly[1:]):
            if x1 == x2:
                step = 1 if y2 >= y1 else -1
                for y in range(y1, y2 + step, step):
                    cells.add((x1, y))
            else:
                step = 1 if x2 >= x1 else -1
                for x in range(x1, x2 + step, step):
                    cells.add((x, y1))
    return cells


def test_snap_and_autoroute_preserves_sketch_geometry_and_emits_orthogonal_segments():
    ir = CircuitIR(
        image_size=(1024, 768),
        components=[
            ComponentNode(
                id="V1",
                type=ComponentType.VDC,
                refdes="V1",
                sketch_geometry=SketchGeometry(
                    bbox=(80, 200, 160, 320),
                    port_coords=[(120, 200), (120, 320)],
                    confidence=0.98,
                ),
                schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                pins=[PinBinding(slot="pos", net_id="N1"), PinBinding(slot="neg", net_id="0")],
                params=ComponentParams(dc_value_si=5.0),
            ),
            ComponentNode(
                id="R1",
                type=ComponentType.RESISTOR,
                refdes="R1",
                sketch_geometry=SketchGeometry(
                    bbox=(260, 120, 380, 180),
                    port_coords=[(260, 150), (380, 150)],
                    confidence=0.97,
                ),
                schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="N1"), PinBinding(slot="p1", net_id="0")],
                params=ComponentParams(value_si=1000.0),
            ),
            ComponentNode(
                id="G1",
                type=ComponentType.GND,
                refdes="G1",
                sketch_geometry=SketchGeometry(
                    bbox=(100, 380, 140, 420),
                    port_coords=[(120, 380)],
                    confidence=0.99,
                ),
                schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="0")],
                params=ComponentParams(),
            ),
        ],
        nets=[NetNode(id="N1"), NetNode(id="0", is_ground=True)],
    )
    snapped = snap_sketch_to_schematic_grid(ir)
    routed = autoroute_manhattan_nets(snapped)
    assert routed.components[0].sketch_geometry.bbox == (80, 200, 160, 320)
    assert routed.components[0].schematic_layout.orientation_deg in (90, 270)
    assert routed.components[1].schematic_layout.orientation_deg in (0, 180)
    n1 = next(n for n in routed.nets if n.id == "N1")
    assert len(n1.schematic_polylines) >= 1
    for poly in n1.schematic_polylines:
        for (x1, y1), (x2, y2) in zip(poly, poly[1:]):
            assert x1 == x2 or y1 == y2  # strictly orthogonal Manhattan segments
    _assert_orthogonal_and_nondegenerate(n1.schematic_polylines)


def test_immutability_and_determinism():
    ir = CircuitIR(
        image_size=(800, 600),
        components=[
            ComponentNode(
                id="R1",
                type=ComponentType.RESISTOR,
                refdes="R1",
                sketch_geometry=SketchGeometry(
                    bbox=(100, 100, 200, 140),
                    port_coords=[(100, 120), (200, 120)],
                ),
                schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="A"), PinBinding(slot="p1", net_id="B")],
            ),
            ComponentNode(
                id="R2",
                type=ComponentType.RESISTOR,
                refdes="R2",
                sketch_geometry=SketchGeometry(
                    bbox=(300, 100, 400, 140),
                    port_coords=[(300, 120), (400, 120)],
                ),
                schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="A"), PinBinding(slot="p1", net_id="B")],
            ),
        ],
        nets=[NetNode(id="A"), NetNode(id="B")],
    )
    original_snapshot = ir.model_dump()

    snapped_1 = snap_sketch_to_schematic_grid(ir)
    routed_1 = autoroute_manhattan_nets(snapped_1)
    snapped_snapshot = snapped_1.model_dump()
    routed_2 = autoroute_manhattan_nets(snap_sketch_to_schematic_grid(ir))

    assert ir.model_dump() == original_snapshot
    assert snapped_1.model_dump() == snapped_snapshot
    assert routed_1.model_dump() == routed_2.model_dump()


def test_collision_nudging_keeps_bodies_and_pins_disjoint_and_order_independent():
    comps = [
        ComponentNode(
            id=f"R{i}",
            type=ComponentType.RESISTOR,
            refdes=f"R{i}",
            sketch_geometry=SketchGeometry(
                bbox=(100, 100, 180, 140),
                port_coords=[(100, 120), (180, 120)],
            ),
            schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
            pins=[PinBinding(slot="p0", net_id="N1"), PinBinding(slot="p1", net_id="0")],
        )
        for i in range(1, 5)
    ]
    ir_forward = CircuitIR(
        image_size=(640, 480),
        components=comps,
        nets=[NetNode(id="N1"), NetNode(id="0", is_ground=True)],
    )
    ir_reversed = CircuitIR(
        image_size=(640, 480),
        components=list(reversed(comps)),
        nets=[NetNode(id="N1"), NetNode(id="0", is_ground=True)],
    )

    snapped_fwd = snap_sketch_to_schematic_grid(ir_forward)
    snapped_rev = snap_sketch_to_schematic_grid(ir_reversed)

    bodies = {(c.schematic_layout.gx, c.schematic_layout.gy) for c in snapped_fwd.components}
    assert len(bodies) == 4

    all_pins: set[tuple[int, int]] = set()
    for c in snapped_fwd.components:
        assert c.schematic_layout.gx >= 0
        assert c.schematic_layout.gy >= 0
        for pin in c.pins:
            pt = pin_grid_anchor(c, pin.slot)
            assert pt not in bodies
            assert pt not in all_pins
            all_pins.add(pt)

    fwd_map = {c.id: c.schematic_layout for c in snapped_fwd.components}
    rev_map = {c.id: c.schematic_layout for c in snapped_rev.components}
    assert fwd_map == rev_map


def test_user_added_part_without_sketch_geometry_keeps_exact_placement():
    ir = CircuitIR(
        image_size=(640, 480),
        components=[
            ComponentNode(
                id="R_user",
                type=ComponentType.RESISTOR,
                refdes="R1",
                sketch_geometry=None,
                schematic_layout=SchematicPlacement(gx=2, gy=2, orientation_deg=90),
                pins=[PinBinding(slot="p0", net_id="N1"), PinBinding(slot="p1", net_id="0")],
                provenance="user_added",
            ),
            ComponentNode(
                id="R_det",
                type=ComponentType.RESISTOR,
                refdes="R2",
                sketch_geometry=SketchGeometry(
                    bbox=(72, 72, 120, 120),
                    port_coords=[(72, 96), (120, 96)],
                ),
                schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="N1"), PinBinding(slot="p1", net_id="0")],
            ),
        ],
        nets=[NetNode(id="N1"), NetNode(id="0", is_ground=True)],
    )

    snapped = snap_sketch_to_schematic_grid(ir, grid_step_px=48.0)
    user_comp = next(c for c in snapped.components if c.id == "R_user")
    det_comp = next(c for c in snapped.components if c.id == "R_det")

    assert user_comp.schematic_layout == SchematicPlacement(gx=2, gy=2, orientation_deg=90)
    assert (det_comp.schematic_layout.gx, det_comp.schematic_layout.gy) != (2, 2)
    det_pins = {pin_grid_anchor(det_comp, p.slot) for p in det_comp.pins}
    user_pins = {pin_grid_anchor(user_comp, p.slot) for p in user_comp.pins}
    assert (2, 2) not in det_pins
    assert (det_comp.schematic_layout.gx, det_comp.schematic_layout.gy) not in user_pins
    assert det_pins.isdisjoint(user_pins)


def test_orientation_from_ports_and_bbox_aspect_ratio_fallback():
    ir = CircuitIR(
        image_size=(640, 480),
        components=[
            ComponentNode(
                id="R_rev_h",
                type=ComponentType.RESISTOR,
                refdes="R1",
                sketch_geometry=SketchGeometry(
                    bbox=(10, 10, 110, 50),
                    port_coords=[(110, 30), (10, 30)],
                ),
                schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="A"), PinBinding(slot="p1", net_id="B")],
            ),
            ComponentNode(
                id="V_rev_v",
                type=ComponentType.VDC,
                refdes="V1",
                sketch_geometry=SketchGeometry(
                    bbox=(200, 10, 240, 110),
                    port_coords=[(220, 110), (220, 10)],
                ),
                schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                pins=[PinBinding(slot="pos", net_id="A"), PinBinding(slot="neg", net_id="B")],
            ),
            ComponentNode(
                id="C_tall_no_ports",
                type=ComponentType.CAPACITOR,
                refdes="C1",
                sketch_geometry=SketchGeometry(bbox=(400, 10, 440, 130), port_coords=[]),
                schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="A"), PinBinding(slot="p1", net_id="B")],
            ),
            ComponentNode(
                id="L_wide_no_ports",
                type=ComponentType.INDUCTOR,
                refdes="L1",
                sketch_geometry=SketchGeometry(bbox=(10, 300, 150, 340), port_coords=[]),
                schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="A"), PinBinding(slot="p1", net_id="B")],
            ),
        ],
        nets=[NetNode(id="A"), NetNode(id="B")],
    )
    snapped = snap_sketch_to_schematic_grid(ir)
    by_id = {c.id: c.schematic_layout.orientation_deg for c in snapped.components}
    assert by_id["R_rev_h"] == 180
    assert by_id["V_rev_v"] == 270
    assert by_id["C_tall_no_ports"] == 90
    assert by_id["L_wide_no_ports"] == 0


def test_multi_gnd_routes_each_pin_to_nearest_gnd_without_bus():
    ir = CircuitIR(
        image_size=(1000, 600),
        components=[
            ComponentNode(
                id="R1",
                type=ComponentType.RESISTOR,
                refdes="R1",
                schematic_layout=SchematicPlacement(gx=1, gy=2, orientation_deg=90),
                pins=[PinBinding(slot="p0", net_id="N1"), PinBinding(slot="p1", net_id="0")],
            ),
            ComponentNode(
                id="G1",
                type=ComponentType.GND,
                refdes="G1",
                schematic_layout=SchematicPlacement(gx=1, gy=5, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="0")],
            ),
            ComponentNode(
                id="R2",
                type=ComponentType.RESISTOR,
                refdes="R2",
                schematic_layout=SchematicPlacement(gx=20, gy=2, orientation_deg=90),
                pins=[PinBinding(slot="p0", net_id="N1"), PinBinding(slot="p1", net_id="0")],
            ),
            ComponentNode(
                id="G2",
                type=ComponentType.GND,
                refdes="G2",
                schematic_layout=SchematicPlacement(gx=20, gy=5, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="0")],
            ),
        ],
        nets=[NetNode(id="N1"), NetNode(id="0", is_ground=True)],
    )
    routed = autoroute_manhattan_nets(ir)
    gnd_net = next(n for n in routed.nets if n.id == "0")
    assert len(gnd_net.schematic_polylines) == 2
    _assert_orthogonal_and_nondegenerate(gnd_net.schematic_polylines)

    endpoints = {(poly[0], poly[-1]) for poly in gnd_net.schematic_polylines}
    assert ((1, 3), (1, 4)) in endpoints or ((1, 4), (1, 3)) in endpoints
    assert ((20, 3), (20, 4)) in endpoints or ((20, 4), (20, 3)) in endpoints
    cells = _polyline_cells(gnd_net.schematic_polylines)
    assert all(x in (1, 20) for x, _ in cells)


def test_multi_pin_net_mst_connects_all_pins():
    ir = CircuitIR(
        image_size=(800, 600),
        components=[
            ComponentNode(
                id=f"R{i}",
                type=ComponentType.RESISTOR,
                refdes=f"R{i}",
                schematic_layout=SchematicPlacement(gx=gx, gy=gy, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="BUS"), PinBinding(slot="p1", net_id=f"X{i}")],
            )
            for i, (gx, gy) in enumerate([(2, 2), (6, 2), (2, 6), (6, 6)], start=1)
        ],
        nets=[NetNode(id="BUS")] + [NetNode(id=f"X{i}") for i in range(1, 5)],
    )
    routed = autoroute_manhattan_nets(ir)
    bus = next(n for n in routed.nets if n.id == "BUS")
    _assert_orthogonal_and_nondegenerate(bus.schematic_polylines)
    assert len(bus.schematic_polylines) == 3

    expected_pins = {pin_grid_anchor(c, "p0") for c in routed.components}
    adj: dict[tuple[int, int], set[tuple[int, int]]] = {p: set() for p in expected_pins}
    for poly in bus.schematic_polylines:
        a, b = poly[0], poly[-1]
        adj[a].add(b)
        adj[b].add(a)

    start = next(iter(expected_pins))
    visited = {start}
    stack = [start]
    while stack:
        node = stack.pop()
        for nxt in adj[node]:
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    assert visited == expected_pins


def test_detours_around_component_body_and_unrelated_pin():
    ir = CircuitIR(
        image_size=(800, 600),
        components=[
            ComponentNode(
                id="R1",
                type=ComponentType.RESISTOR,
                refdes="R1",
                schematic_layout=SchematicPlacement(gx=1, gy=4, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="OTHER"), PinBinding(slot="p1", net_id="SIG")],
            ),
            ComponentNode(
                id="BLOCKER",
                type=ComponentType.CAPACITOR,
                refdes="C1",
                schematic_layout=SchematicPlacement(gx=5, gy=4, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="X1"), PinBinding(slot="p1", net_id="X2")],
            ),
            ComponentNode(
                id="R2",
                type=ComponentType.RESISTOR,
                refdes="R2",
                schematic_layout=SchematicPlacement(gx=9, gy=4, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="SIG"), PinBinding(slot="p1", net_id="OTHER2")],
            ),
        ],
        nets=[
            NetNode(id="SIG"),
            NetNode(id="OTHER"),
            NetNode(id="OTHER2"),
            NetNode(id="X1"),
            NetNode(id="X2"),
        ],
    )
    routed = autoroute_manhattan_nets(ir)
    sig = next(n for n in routed.nets if n.id == "SIG")
    assert len(sig.schematic_polylines) == 1
    _assert_orthogonal_and_nondegenerate(sig.schematic_polylines)

    cells = _polyline_cells(sig.schematic_polylines)
    assert (5, 4) not in cells  # blocker body
    assert (4, 4) not in cells  # blocker p0 (net X1)
    assert (6, 4) not in cells  # blocker p1 (net X2)


def test_single_pin_and_multi_gnd_only_nets_emit_no_polylines():
    ir = CircuitIR(
        image_size=(640, 480),
        components=[
            ComponentNode(
                id="G1",
                type=ComponentType.GND,
                refdes="G1",
                schematic_layout=SchematicPlacement(gx=2, gy=4, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="0")],
            ),
            ComponentNode(
                id="G2",
                type=ComponentType.GND,
                refdes="G2",
                schematic_layout=SchematicPlacement(gx=8, gy=4, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="0")],
            ),
            ComponentNode(
                id="R1",
                type=ComponentType.RESISTOR,
                refdes="R1",
                schematic_layout=SchematicPlacement(gx=5, gy=2, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="FLOAT"), PinBinding(slot="p1", net_id=None)],
            ),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="FLOAT")],
    )
    routed = autoroute_manhattan_nets(ir)
    assert next(n for n in routed.nets if n.id == "0").schematic_polylines == []
    assert next(n for n in routed.nets if n.id == "FLOAT").schematic_polylines == []


@pytest.mark.parametrize("bad_step", [0.0, -48.0, math.nan, math.inf])
def test_snap_rejects_invalid_grid_step(bad_step: float):
    ir = CircuitIR(image_size=(640, 480))
    with pytest.raises(ValueError, match="grid_step_px"):
        snap_sketch_to_schematic_grid(ir, grid_step_px=bad_step)
