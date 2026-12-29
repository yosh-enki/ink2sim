"""Deterministic Manhattan grid snapper and netlist-first orthogonal wire auto-router.

Separates immutable photo-space ``sketch_geometry`` from editable integer
``schematic_layout`` while keeping ``pin.net_id`` authoritative for all routed
``net.schematic_polylines``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from ink2sim.domain.ir import CircuitIR, ComponentNode, SchematicPlacement
from ink2sim.domain.registry import REGISTRY, ComponentType

Orientation = Literal[0, 90, 180, 270]
GridPoint = tuple[int, int]

__all__ = [
    "autoroute_manhattan_nets",
    "pin_grid_anchor",
    "snap_sketch_to_schematic_grid",
]


@dataclass(frozen=True)
class _PinAnchor:
    comp_id: str
    comp_type: ComponentType
    slot: str
    point: GridPoint


def _manhattan(a: GridPoint, b: GridPoint) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _rotate_offset(dx: int, dy: int, orientation_deg: Orientation) -> GridPoint:
    """Rotate a local pin offset clockwise in screen/grid coords (+x right, +y down)."""
    if orientation_deg == 0:
        return (dx, dy)
    if orientation_deg == 90:
        return (-dy, dx)
    if orientation_deg == 180:
        return (-dx, -dy)
    if orientation_deg == 270:
        return (dy, -dx)
    raise ValueError(f"Unsupported orientation_deg: {orientation_deg}")


def _base_pin_offset(pin_count: int, slot_index: int) -> GridPoint:
    if pin_count == 1:
        return (0, -1)
    if pin_count == 2:
        return (-1, 0) if slot_index == 0 else (1, 0)
    raise ValueError(f"Unsupported pin count {pin_count} for schematic grid layout")


def pin_grid_anchor(comp: ComponentNode, slot: str) -> GridPoint:
    """Return the integer schematic grid coordinate for a component's named pin slot."""
    spec = REGISTRY[comp.type]
    if slot not in spec.pin_slots:
        raise ValueError(f"Pin slot {slot!r} is not valid for component type {comp.type.value!r}")
    slot_index = spec.pin_slots.index(slot)
    dx, dy = _base_pin_offset(len(spec.pin_slots), slot_index)
    rx, ry = _rotate_offset(dx, dy, comp.schematic_layout.orientation_deg)
    return (comp.schematic_layout.gx + rx, comp.schematic_layout.gy + ry)


def _component_pin_cells(
    comp_type: ComponentType, gx: int, gy: int, orientation_deg: Orientation
) -> set[GridPoint]:
    spec = REGISTRY[comp_type]
    pin_count = len(spec.pin_slots)
    if pin_count == 0:
        return set()
    cells: set[GridPoint] = set()
    for slot_index in range(pin_count):
        dx, dy = _base_pin_offset(pin_count, slot_index)
        rx, ry = _rotate_offset(dx, dy, orientation_deg)
        cells.add((gx + rx, gy + ry))
    return cells


def _infer_orientation(comp: ComponentNode) -> Orientation:
    """Infer nearest orthogonal orientation (0/90/180/270) from sketch geometry."""
    spec = REGISTRY[comp.type]
    sg = comp.sketch_geometry
    assert sg is not None

    if len(spec.pin_slots) == 0:
        return 0

    if len(spec.pin_slots) == 1:
        if len(sg.port_coords) >= 1:
            x1, y1, x2, y2 = sg.bbox
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            px, py = sg.port_coords[0]
            dx, dy = px - cx, py - cy
            if math.hypot(dx, dy) > 1e-6:
                if abs(dy) >= abs(dx):
                    return 0 if dy <= 0 else 180
                return 90 if dx >= 0 else 270
        return 0

    if len(sg.port_coords) >= 2:
        dx = sg.port_coords[1][0] - sg.port_coords[0][0]
        dy = sg.port_coords[1][1] - sg.port_coords[0][1]
        if math.hypot(dx, dy) > 1e-6:
            if abs(dx) >= abs(dy):
                return 0 if dx >= 0 else 180
            return 90 if dy >= 0 else 270

    x1, y1, x2, y2 = sg.bbox
    return 90 if abs(y2 - y1) > abs(x2 - x1) else 0


def _spiral_offsets_for_radius(radius: int) -> list[tuple[int, int]]:
    if radius == 0:
        return [(0, 0)]
    offsets: list[tuple[int, int]] = []
    for dx in range(-radius, radius + 1):
        rem = radius - abs(dx)
        if rem == 0:
            offsets.append((dx, 0))
        else:
            offsets.append((dx, -rem))
            offsets.append((dx, rem))
    offsets.sort(key=lambda pair: (pair[0] * pair[0] + pair[1] * pair[1], pair[1], pair[0]))
    return offsets


def _find_free_grid_slot(
    comp_type: ComponentType,
    target_gx: int,
    target_gy: int,
    orientation_deg: Orientation,
    occupied_bodies: set[GridPoint],
    occupied_pins: set[GridPoint],
) -> tuple[GridPoint, set[GridPoint]]:
    radius = 0
    while True:
        for dx, dy in _spiral_offsets_for_radius(radius):
            gx = target_gx + dx
            gy = target_gy + dy
            if gx < 0 or gy < 0:
                continue
            body = (gx, gy)
            if body in occupied_bodies or body in occupied_pins:
                continue
            pin_cells = _component_pin_cells(comp_type, gx, gy, orientation_deg)
            if pin_cells.isdisjoint(occupied_bodies) and pin_cells.isdisjoint(occupied_pins):
                return body, pin_cells
        radius += 1


def snap_sketch_to_schematic_grid(ir: CircuitIR, grid_step_px: float = 48.0) -> CircuitIR:
    """Snap detected components onto collision-free integer grid slots.

    Never mutates the input ``CircuitIR`` or any ``sketch_geometry``. Components with
    ``sketch_geometry is None`` (user-added parts) retain their existing placement and
    reserve their cells before detected components are placed.
    """
    if not math.isfinite(grid_step_px) or grid_step_px <= 0:
        raise ValueError(f"grid_step_px must be a finite positive number, got {grid_step_px!r}")

    updated = ir.model_copy(deep=True)
    occupied_bodies: set[GridPoint] = set()
    occupied_pins: set[GridPoint] = set()

    # Reserve user-added placements first so they stay anchored in place.
    to_place: list[tuple[int, int, str, Orientation, ComponentNode]] = []
    for comp in updated.components:
        if comp.sketch_geometry is None:
            body = (comp.schematic_layout.gx, comp.schematic_layout.gy)
            occupied_bodies.add(body)
            occupied_pins.update(
                _component_pin_cells(
                    comp.type,
                    comp.schematic_layout.gx,
                    comp.schematic_layout.gy,
                    comp.schematic_layout.orientation_deg,
                )
            )
            continue
        x1, y1, x2, y2 = comp.sketch_geometry.bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        target_gx = max(0, int(round(cx / grid_step_px)))
        target_gy = max(0, int(round(cy / grid_step_px)))
        orientation_deg = _infer_orientation(comp)
        to_place.append((target_gy, target_gx, comp.id, orientation_deg, comp))

    to_place.sort(key=lambda item: (item[0], item[1], item[2]))
    for target_gy, target_gx, _, orientation_deg, comp in to_place:
        (gx, gy), pin_cells = _find_free_grid_slot(
            comp.type, target_gx, target_gy, orientation_deg, occupied_bodies, occupied_pins
        )
        comp.schematic_layout = SchematicPlacement(
            gx=gx, gy=gy, orientation_deg=orientation_deg
        )
        occupied_bodies.add((gx, gy))
        occupied_pins.update(pin_cells)

    return updated


def _clean_polyline(points: list[GridPoint]) -> list[GridPoint]:
    deduped: list[GridPoint] = []
    for pt in points:
        if not deduped or deduped[-1] != pt:
            deduped.append(pt)
    if len(deduped) <= 2:
        return deduped

    cleaned: list[GridPoint] = [deduped[0]]
    for pt in deduped[1:]:
        while len(cleaned) >= 2:
            a, b = cleaned[-2], cleaned[-1]
            if (a[0] == b[0] == pt[0]) or (a[1] == b[1] == pt[1]):
                cleaned.pop()
            else:
                break
        cleaned.append(pt)
    return cleaned


def _segment_blocked(
    p1: GridPoint, p2: GridPoint, blocked: set[GridPoint], allowed: set[GridPoint]
) -> bool:
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        step = 1 if y2 >= y1 else -1
        for y in range(y1, y2 + step, step):
            pt = (x1, y)
            if pt not in allowed and pt in blocked:
                return True
        return False
    if y1 == y2:
        step = 1 if x2 >= x1 else -1
        for x in range(x1, x2 + step, step):
            pt = (x, y1)
            if pt not in allowed and pt in blocked:
                return True
        return False
    raise ValueError(f"Non-orthogonal segment from {p1} to {p2}")


def _polyline_blocked(
    poly: list[GridPoint], blocked: set[GridPoint], allowed: set[GridPoint]
) -> bool:
    return any(
        _segment_blocked(p1, p2, blocked, allowed) for p1, p2 in zip(poly, poly[1:])
    )


def _polyline_length(poly: list[GridPoint]) -> int:
    return sum(_manhattan(p1, p2) for p1, p2 in zip(poly, poly[1:]))


def _pick_best_route(
    candidates: list[list[GridPoint]], blocked: set[GridPoint], allowed: set[GridPoint]
) -> list[GridPoint] | None:
    valid: list[tuple[int, int, tuple[GridPoint, ...], list[GridPoint]]] = []
    for raw in candidates:
        poly = _clean_polyline(raw)
        if len(poly) >= 2 and not _polyline_blocked(poly, blocked, allowed):
            valid.append((_polyline_length(poly), len(poly) - 2, tuple(poly), poly))
    if not valid:
        return None
    valid.sort(key=lambda item: (item[0], item[1], item[2]))
    return valid[0][3]


def _try_route_avoiding(
    start: GridPoint, end: GridPoint, blocked: set[GridPoint]
) -> list[GridPoint] | None:
    x1, y1 = start
    x2, y2 = end
    allowed = {start, end}

    # 0-bend straight route
    if x1 == x2 or y1 == y2:
        straight = [start, end]
        if not _polyline_blocked(straight, blocked, allowed):
            return straight

    # 1-bend L-routes (horizontal-first preferred on tie via coordinate order / order)
    l_candidates = [
        _clean_polyline([start, (x2, y1), end]),
        _clean_polyline([start, (x1, y2), end]),
    ]
    for poly in l_candidates:
        if len(poly) >= 2 and not _polyline_blocked(poly, blocked, allowed):
            return poly

    min_x, max_x = min(x1, x2), max(x1, x2)
    min_y, max_y = min(y1, y2), max(y1, y2)

    # 2-bend interior Z-routes
    interior: list[list[GridPoint]] = []
    for xm in range(min_x + 1, max_x):
        interior.append([start, (xm, y1), (xm, y2), end])
    for ym in range(min_y + 1, max_y):
        interior.append([start, (x1, ym), (x2, ym), end])
    best = _pick_best_route(interior, blocked, allowed)
    if best is not None:
        return best

    # 2-bend expanding U-detours outside the endpoint bounding box
    max_obs_dist = max(
        [abs(bx - x1) for bx, _ in blocked]
        + [abs(by - y1) for _, by in blocked]
        + [abs(bx - x2) for bx, _ in blocked]
        + [abs(by - y2) for _, by in blocked],
        default=0,
    )
    max_offset = max(2, min(max_obs_dist + 2, 64))
    for offset in range(1, max_offset + 1):
        outward = [
            [start, (x1, min_y - offset), (x2, min_y - offset), end],
            [start, (x1, max_y + offset), (x2, max_y + offset), end],
            [start, (min_x - offset, y1), (min_x - offset, y2), end],
            [start, (max_x + offset, y1), (max_x + offset, y2), end],
        ]
        best = _pick_best_route(outward, blocked, allowed)
        if best is not None:
            return best

    return None


def _route_orthogonal(
    start: GridPoint,
    end: GridPoint,
    obstacle_bodies: set[GridPoint],
    other_pins: set[GridPoint],
) -> list[GridPoint]:
    if start == end:
        return []
    route = _try_route_avoiding(start, end, obstacle_bodies | other_pins)
    if route is not None:
        return route
    route = _try_route_avoiding(start, end, obstacle_bodies)
    if route is not None:
        return route
    return _clean_polyline([start, (end[0], start[1]), end])


def autoroute_manhattan_nets(ir: CircuitIR) -> CircuitIR:
    """Route deterministic orthogonal Manhattan polylines strictly from ``pin.net_id``.

    Never mutates the input ``CircuitIR``. Uses a deterministic Prim MST per net with
    0/1/2-bend obstacle-avoiding orthogonal routing. On ground nets with multiple ``gnd``
    symbols, each non-ground pin routes to its nearest ``gnd`` symbol instead of drawing
    a bus between ground symbols.
    """
    updated = ir.model_copy(deep=True)
    for net in updated.nets:
        net.schematic_polylines = []

    obstacle_bodies: set[GridPoint] = set()
    anchors_by_net: dict[str, list[_PinAnchor]] = {}
    pin_cells_by_net: dict[str, set[GridPoint]] = {}

    for comp in sorted(updated.components, key=lambda c: c.id):
        spec = REGISTRY[comp.type]
        if not spec.pin_slots:
            continue
        obstacle_bodies.add((comp.schematic_layout.gx, comp.schematic_layout.gy))
        for pin in comp.pins:
            if pin.net_id is None or pin.slot not in spec.pin_slots:
                continue
            pt = pin_grid_anchor(comp, pin.slot)
            anchors_by_net.setdefault(pin.net_id, []).append(
                _PinAnchor(
                    comp_id=comp.id,
                    comp_type=comp.type,
                    slot=pin.slot,
                    point=pt,
                )
            )
            pin_cells_by_net.setdefault(pin.net_id, set()).add(pt)

    for net in updated.nets:
        anchors = anchors_by_net.get(net.id, [])
        if len(anchors) < 2:
            continue

        other_pins: set[GridPoint] = set()
        for other_net_id, cells in pin_cells_by_net.items():
            if other_net_id != net.id:
                other_pins.update(cells)

        gnd_anchors = [a for a in anchors if a.comp_type == ComponentType.GND]
        if net.is_ground and len(gnd_anchors) > 1:
            non_gnd = sorted(
                (a for a in anchors if a.comp_type != ComponentType.GND),
                key=lambda a: (a.point[1], a.point[0], a.comp_id, a.slot),
            )
            for anchor in non_gnd:
                nearest_gnd = min(
                    gnd_anchors,
                    key=lambda g: (
                        _manhattan(anchor.point, g.point),
                        g.point[1],
                        g.point[0],
                        g.comp_id,
                    ),
                )
                poly = _route_orthogonal(
                    anchor.point, nearest_gnd.point, obstacle_bodies, other_pins
                )
                if poly:
                    net.schematic_polylines.append(poly)
            continue

        points = sorted({a.point for a in anchors}, key=lambda p: (p[1], p[0]))
        if len(points) < 2:
            continue

        visited: set[GridPoint] = {points[0]}
        remaining: set[GridPoint] = set(points[1:])
        while remaining:
            src, dst = min(
                ((u, v) for u in visited for v in remaining),
                key=lambda pair: (
                    _manhattan(pair[0], pair[1]),
                    pair[0][1],
                    pair[0][0],
                    pair[1][1],
                    pair[1][0],
                ),
            )
            visited.add(dst)
            remaining.remove(dst)
            poly = _route_orthogonal(src, dst, obstacle_bodies, other_pins)
            if poly:
                net.schematic_polylines.append(poly)

    return updated
