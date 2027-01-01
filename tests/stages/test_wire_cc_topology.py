"""Unit tests for Occlusion-First Wire CC-Guided Topology Builder."""

from __future__ import annotations

import numpy as np
import pytest
from skimage.morphology import skeletonize

from ink2sim.domain.registry import ComponentType
from ink2sim.ports.stages import RawDetection, WireMaskResult
from ink2sim.stages.topology.wire_cc_builder import WireCcTopologyBuilder


def _mask_result(mask: np.ndarray) -> WireMaskResult:
    b = mask.astype(bool)
    return WireMaskResult(binary_mask=b, skeleton=skeletonize(b), xray_steps={})


def _make_crossing_scene(with_junction_dot: bool, with_crossover_box: bool):
    # Horizontal wire connecting R1 (left) to R2 (right) at y=200
    # Vertical wire connecting R3 (top) to R4 (bottom) at x=200
    # Wires cross at (200, 200)!
    m = np.zeros((400, 400), dtype=np.uint8)
    m[198:202, 80:320] = 1  # horizontal wire
    m[80:320, 198:202] = 1  # vertical wire
    dets = [
        RawDetection(
            ComponentType.RESISTOR, (40, 185, 82, 215), 0.99, [(40, 200, 2), (82, 200, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (318, 185, 360, 215), 0.99, [(318, 200, 2), (360, 200, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (185, 40, 215, 82), 0.99, [(200, 40, 2), (200, 82, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (185, 318, 215, 360), 0.99, [(200, 318, 2), (200, 360, 2)]
        ),
    ]
    if with_junction_dot:
        dets.append(RawDetection(ComponentType.JUNCTION, (192, 192, 208, 208), 0.98, []))
    elif with_crossover_box:
        dets.append(RawDetection(ComponentType.CROSSOVER, (188, 188, 212, 212), 0.98, []))
    return _mask_result(m), dets


def test_explicit_crossover_separates_perpendicular_nets_in_180deg_and_twopass():
    wm, dets = _make_crossing_scene(with_junction_dot=False, with_crossover_box=True)
    for mode in ("180deg", "twopass"):
        ir, _ = WireCcTopologyBuilder(crossing_mode=mode).build((400, 400), wm, dets)
        n_r1 = ir.components[0].pins[1].net_id
        n_r2 = ir.components[1].pins[0].net_id
        n_r3 = ir.components[2].pins[1].net_id
        n_r4 = ir.components[3].pins[0].net_id
        assert n_r1 == n_r2 and n_r3 == n_r4
        assert n_r1 != n_r3  # perpendicular wires MUST NOT short!


def test_explicit_junction_dot_merges_all_four_branches():
    wm, dets = _make_crossing_scene(with_junction_dot=True, with_crossover_box=False)
    ir, _ = WireCcTopologyBuilder(crossing_mode="180deg").build((400, 400), wm, dets)
    nets = {
        ir.components[0].pins[1].net_id,
        ir.components[1].pins[0].net_id,
        ir.components[2].pins[1].net_id,
        ir.components[3].pins[0].net_id,
    }
    assert len(nets) == 1
    assert not any(d.code == "AMBIGUOUS_CROSSING" for d in ir.diagnostics)


def test_unmarked_degree4_defaults_to_non_connected_crossover_with_warning():
    wm, dets = _make_crossing_scene(with_junction_dot=False, with_crossover_box=False)
    ir, _ = WireCcTopologyBuilder(crossing_mode="180deg").build((400, 400), wm, dets)
    assert ir.components[0].pins[1].net_id == ir.components[1].pins[0].net_id
    assert ir.components[2].pins[1].net_id == ir.components[3].pins[0].net_id
    assert ir.components[0].pins[1].net_id != ir.components[2].pins[1].net_id
    warnings = [
        d for d in ir.diagnostics if d.code == "AMBIGUOUS_CROSSING" and d.severity == "warning"
    ]
    assert len(warnings) == 1
    assert warnings[0].bbox is not None
    x1, y1, x2, y2 = warnings[0].bbox
    assert x1 <= 200.0 <= x2 and y1 <= 200.0 <= y2


def test_inter_cc_short_bridge_heals_small_broken_wire_gap():
    m = np.zeros((300, 400), dtype=np.uint8)
    m[148:152, 80:194] = 1
    m[148:152, 206:320] = 1  # 12px gap simulating faint stroke break
    dets = [
        RawDetection(
            ComponentType.RESISTOR, (40, 135, 82, 165), 0.99, [(40, 150, 2), (82, 150, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (318, 135, 360, 165), 0.99, [(318, 150, 2), (360, 150, 2)]
        ),
    ]
    ir, _ = WireCcTopologyBuilder(crossing_mode="180deg", bridge_radius_px=25.0).build(
        (400, 300), _mask_result(m), dets
    )
    assert ir.components[0].pins[1].net_id is not None
    assert ir.components[0].pins[1].net_id == ir.components[1].pins[0].net_id


def test_crossing_mode_off_merges_perpendicular_nets_for_ablation():
    wm, dets = _make_crossing_scene(with_junction_dot=False, with_crossover_box=True)
    ir, _ = WireCcTopologyBuilder(crossing_mode="off").build((400, 400), wm, dets)
    nets = {
        ir.components[0].pins[1].net_id,
        ir.components[1].pins[0].net_id,
        ir.components[2].pins[1].net_id,
        ir.components[3].pins[0].net_id,
    }
    assert len(nets) == 1


def test_unmarked_degree4_twopass_separates_perpendicular_nets_with_warning():
    wm, dets = _make_crossing_scene(with_junction_dot=False, with_crossover_box=False)
    ir, _ = WireCcTopologyBuilder(crossing_mode="twopass").build((400, 400), wm, dets)
    assert ir.components[0].pins[1].net_id == ir.components[1].pins[0].net_id
    assert ir.components[2].pins[1].net_id == ir.components[3].pins[0].net_id
    assert ir.components[0].pins[1].net_id != ir.components[2].pins[1].net_id
    assert any(d.code == "AMBIGUOUS_CROSSING" and d.severity == "warning" for d in ir.diagnostics)


def test_degree3_t_junction_stays_connected_without_warning():
    m = np.zeros((400, 400), dtype=np.uint8)
    m[198:202, 80:320] = 1  # horizontal wire
    m[200:320, 198:202] = 1  # downward T branch
    dets = [
        RawDetection(
            ComponentType.RESISTOR, (40, 185, 82, 215), 0.99, [(40, 200, 2), (82, 200, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (318, 185, 360, 215), 0.99, [(318, 200, 2), (360, 200, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (185, 318, 215, 360), 0.99, [(200, 318, 2), (200, 360, 2)]
        ),
    ]
    ir, _ = WireCcTopologyBuilder(crossing_mode="180deg").build((400, 400), _mask_result(m), dets)
    nets = {
        ir.components[0].pins[1].net_id,
        ir.components[1].pins[0].net_id,
        ir.components[2].pins[0].net_id,
    }
    assert len(nets) == 1
    assert None not in nets
    assert not any(d.code == "AMBIGUOUS_CROSSING" for d in ir.diagnostics)


def test_parallel_wires_within_bridge_radius_do_not_falsely_merge():
    # Two parallel horizontal wires 14px apart vertically (well within bridge_radius_px=28.0)
    # including a slight stagger so cross-endpoint distance is also < 28px.
    m = np.zeros((300, 400), dtype=np.uint8)
    m[138:142, 80:190] = 1
    m[152:156, 80:205] = 1
    dets = [
        RawDetection(
            ComponentType.RESISTOR, (40, 125, 82, 150), 0.99, [(40, 140, 2), (82, 140, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (40, 149, 82, 175), 0.99, [(40, 154, 2), (82, 154, 2)]
        ),
    ]
    ir, _ = WireCcTopologyBuilder(crossing_mode="180deg", bridge_radius_px=28.0).build(
        (400, 300), _mask_result(m), dets
    )
    n1 = ir.components[0].pins[1].net_id
    n2 = ir.components[1].pins[1].net_id
    assert n1 is not None and n2 is not None
    assert n1 != n2


def test_parallel_broken_wires_heal_along_axis_without_cross_merging():
    m = np.zeros((300, 400), dtype=np.uint8)
    m[138:142, 80:194] = 1
    m[138:142, 206:320] = 1
    m[152:156, 80:194] = 1
    m[152:156, 206:320] = 1
    dets = [
        RawDetection(
            ComponentType.RESISTOR, (40, 125, 82, 148), 0.99, [(40, 140, 2), (82, 140, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (318, 125, 360, 148), 0.99, [(318, 140, 2), (360, 140, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (40, 149, 82, 172), 0.99, [(40, 154, 2), (82, 154, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (318, 149, 360, 172), 0.99, [(318, 154, 2), (360, 154, 2)]
        ),
    ]
    ir, _ = WireCcTopologyBuilder(crossing_mode="180deg", bridge_radius_px=28.0).build(
        (400, 300), _mask_result(m), dets
    )
    n_top_l = ir.components[0].pins[1].net_id
    n_top_r = ir.components[1].pins[0].net_id
    n_bot_l = ir.components[2].pins[1].net_id
    n_bot_r = ir.components[3].pins[0].net_id
    assert n_top_l == n_top_r
    assert n_bot_l == n_bot_r
    assert n_top_l != n_bot_l


def test_unsupported_symbol_interior_suppressed_and_included_in_ir():
    m = np.zeros((300, 300), dtype=np.uint8)
    # Ink strokes inside an unsupported symbol box (e.g., diode triangle) and a wire outside
    m[148:152, 60:110] = 1
    m[120:180, 130:170] = 1  # interior symbol ink
    dets = [
        RawDetection(
            ComponentType.RESISTOR, (20, 135, 62, 165), 0.99, [(20, 150, 2), (62, 150, 2)]
        ),
        RawDetection(ComponentType.UNSUPPORTED_SYMBOL, (110, 110, 190, 190), 0.91, []),
    ]
    ir, xray = WireCcTopologyBuilder().build((300, 300), _mask_result(m), dets)
    assert [c.type for c in ir.components] == [
        ComponentType.RESISTOR,
        ComponentType.UNSUPPORTED_SYMBOL,
    ]
    assert ir.components[1].refdes == "U1"
    assert ir.components[1].pins == []
    # Inset interior (10% of 80px -> 118..182) must be cleared completely
    assert xray["suppressed_wire_mask"][130:170, 130:170].sum() == 0


def test_text_box_is_completely_suppressed():
    m = np.zeros((300, 300), dtype=np.uint8)
    m[50:90, 100:180] = 1  # text ink inside text bbox
    m[148:152, 80:220] = 1  # clean wire away from text box
    dets = [
        RawDetection(ComponentType.TEXT, (95, 45, 185, 95), 0.97, []),
    ]
    _, xray = WireCcTopologyBuilder().build((300, 300), _mask_result(m), dets)
    assert xray["suppressed_wire_mask"][45:95, 95:185].sum() == 0
    assert xray["suppressed_wire_mask"][148:152, 80:220].sum() > 0


def test_multiple_gnd_pins_merge_into_canonical_zero_net():
    m = np.zeros((300, 400), dtype=np.uint8)
    m[148:152, 80:160] = 1  # left wire touching R1.p0 and GND1
    m[148:152, 240:320] = 1  # right wire touching R2.p0 and GND2
    dets = [
        RawDetection(
            ComponentType.RESISTOR, (40, 135, 82, 165), 0.99, [(40, 150, 2), (82, 150, 2)]
        ),
        RawDetection(ComponentType.GND, (145, 152, 175, 185), 0.99, [(160, 152, 2)]),
        RawDetection(
            ComponentType.RESISTOR, (318, 135, 360, 165), 0.99, [(318, 150, 2), (360, 150, 2)]
        ),
        RawDetection(ComponentType.GND, (225, 152, 255, 185), 0.99, [(240, 152, 2)]),
    ]
    ir, _ = WireCcTopologyBuilder().build((400, 300), _mask_result(m), dets)
    assert ir.components[0].pins[1].net_id == "0"
    assert ir.components[1].pins[0].net_id == "0"
    assert ir.components[2].pins[0].net_id == "0"
    assert ir.components[3].pins[0].net_id == "0"
    ground_nets = [n for n in ir.nets if n.id == "0"]
    assert len(ground_nets) == 1
    assert ground_nets[0].is_ground is True
    assert len(ir.nets) == 1


def test_dangling_unsnapped_pin_remains_none():
    m = np.zeros((300, 300), dtype=np.uint8)
    m[148:152, 80:160] = 1  # wire far from R1's right pin at x=250
    dets = [
        RawDetection(
            ComponentType.RESISTOR, (208, 135, 250, 165), 0.99, [(208, 150, 2), (250, 150, 2)]
        ),
    ]
    ir, _ = WireCcTopologyBuilder(snap_radius_px=22.0).build((300, 300), _mask_result(m), dets)
    assert ir.components[0].pins[0].net_id is None
    assert ir.components[0].pins[1].net_id is None
    assert ir.nets == []


def test_fallback_ports_inferred_when_keypoints_absent():
    m = np.zeros((300, 300), dtype=np.uint8)
    m[148:152, 80:220] = 1
    dets = [
        RawDetection(ComponentType.RESISTOR, (40, 135, 82, 165), 0.95, []),
        RawDetection(ComponentType.RESISTOR, (218, 135, 260, 165), 0.95, []),
    ]
    ir, _ = WireCcTopologyBuilder().build((300, 300), _mask_result(m), dets)
    assert ir.components[0].pins[1].net_id is not None
    assert ir.components[0].pins[1].net_id == ir.components[1].pins[0].net_id


def test_xray_debug_maps_have_expected_keys_shapes_and_dtypes():
    wm, dets = _make_crossing_scene(with_junction_dot=False, with_crossover_box=True)
    ir, xray = WireCcTopologyBuilder(crossing_mode="180deg").build((400, 400), wm, dets)
    assert ir.image_size == (400, 400)
    assert set(xray.keys()) == {"suppressed_wire_mask", "wire_cc_color", "topology_graph"}
    assert xray["suppressed_wire_mask"].shape == (400, 400)
    assert xray["suppressed_wire_mask"].dtype == np.uint8
    assert xray["wire_cc_color"].shape == (400, 400, 3)
    assert xray["wire_cc_color"].dtype == np.uint8
    assert xray["topology_graph"].shape == (400, 400, 3)
    assert xray["topology_graph"].dtype == np.uint8
    assert xray["wire_cc_color"].sum() > 0
    assert xray["topology_graph"].sum() > 0


def test_invalid_configuration_and_mask_shape_raise_value_error():
    with pytest.raises(ValueError, match="crossing_mode"):
        WireCcTopologyBuilder(crossing_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="snap_radius_px"):
        WireCcTopologyBuilder(snap_radius_px=-1.0)
    with pytest.raises(ValueError, match="bridge_radius_px"):
        WireCcTopologyBuilder(bridge_radius_px=float("nan"))

    m = np.zeros((100, 200), dtype=np.uint8)
    with pytest.raises(ValueError, match="shape"):
        WireCcTopologyBuilder().build((100, 200), _mask_result(m), [])


def test_diagonal_x_unmarked_crossing_separates_branches_with_warning():
    import cv2

    m = np.zeros((400, 400), dtype=np.uint8)
    cv2.line(m, (80, 80), (320, 320), 1, thickness=4)
    cv2.line(m, (80, 320), (320, 80), 1, thickness=4)
    dets = [
        RawDetection(ComponentType.RESISTOR, (40, 65, 82, 95), 0.99, [(40, 80, 2), (82, 80, 2)]),
        RawDetection(
            ComponentType.RESISTOR, (318, 305, 360, 335), 0.99, [(318, 320, 2), (360, 320, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (40, 305, 82, 335), 0.99, [(40, 320, 2), (82, 320, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (318, 65, 360, 95), 0.99, [(318, 80, 2), (360, 80, 2)]
        ),
    ]
    for mode in ("180deg", "twopass"):
        ir, _ = WireCcTopologyBuilder(crossing_mode=mode).build((400, 400), _mask_result(m), dets)
        assert ir.components[0].pins[1].net_id == ir.components[1].pins[0].net_id
        assert ir.components[2].pins[1].net_id == ir.components[3].pins[0].net_id
        assert ir.components[0].pins[1].net_id != ir.components[2].pins[1].net_id
        assert any(d.code == "AMBIGUOUS_CROSSING" for d in ir.diagnostics)


def test_multi_crossing_grid_keeps_all_four_rails_disjoint():
    # Two horizontal rails (y=150, y=250) crossing two vertical rails (x=150, x=250) -> 4 crossings
    m = np.zeros((400, 400), dtype=np.uint8)
    m[148:152, 80:320] = 1
    m[248:252, 80:320] = 1
    m[80:320, 148:152] = 1
    m[80:320, 248:252] = 1
    dets = [
        RawDetection(
            ComponentType.RESISTOR, (40, 135, 82, 165), 0.99, [(40, 150, 2), (82, 150, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (318, 135, 360, 165), 0.99, [(318, 150, 2), (360, 150, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (40, 235, 82, 265), 0.99, [(40, 250, 2), (82, 250, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (318, 235, 360, 265), 0.99, [(318, 250, 2), (360, 250, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (135, 40, 165, 82), 0.99, [(150, 40, 2), (150, 82, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (135, 318, 165, 360), 0.99, [(150, 318, 2), (150, 360, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (235, 40, 265, 82), 0.99, [(250, 40, 2), (250, 82, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (235, 318, 265, 360), 0.99, [(250, 318, 2), (250, 360, 2)]
        ),
        RawDetection(ComponentType.CROSSOVER, (138, 138, 162, 162), 0.98, []),
        RawDetection(ComponentType.CROSSOVER, (238, 138, 262, 162), 0.98, []),
        RawDetection(ComponentType.CROSSOVER, (138, 238, 162, 262), 0.98, []),
        RawDetection(ComponentType.CROSSOVER, (238, 238, 262, 262), 0.98, []),
    ]
    for mode in ("180deg", "twopass"):
        ir, _ = WireCcTopologyBuilder(crossing_mode=mode).build((400, 400), _mask_result(m), dets)
        h1_l, h1_r = ir.components[0].pins[1].net_id, ir.components[1].pins[0].net_id
        h2_l, h2_r = ir.components[2].pins[1].net_id, ir.components[3].pins[0].net_id
        v1_t, v1_b = ir.components[4].pins[1].net_id, ir.components[5].pins[0].net_id
        v2_t, v2_b = ir.components[6].pins[1].net_id, ir.components[7].pins[0].net_id
        assert h1_l == h1_r and h2_l == h2_r and v1_t == v1_b and v2_t == v2_b
        assert len({h1_l, h2_l, v1_t, v2_t}) == 4
        assert not any(d.code == "AMBIGUOUS_CROSSING" for d in ir.diagnostics)


def test_component_keypoint_visibility_preserves_pin_slot_alignment():
    m = np.zeros((300, 300), dtype=np.uint8)
    m[148:152, 82:200] = 1
    dets = [
        # Pin 0 occluded (vis=0), Pin 1 visible (vis=2) touching the wire
        RawDetection(
            ComponentType.RESISTOR, (40, 135, 82, 165), 0.99, [(40, 150, 0), (82, 150, 2)]
        ),
    ]
    ir, _ = WireCcTopologyBuilder().build((300, 300), _mask_result(m), dets)
    assert ir.components[0].pins[0].slot == "p0"
    assert ir.components[0].pins[0].net_id is None
    assert ir.components[0].pins[1].slot == "p1"
    assert ir.components[0].pins[1].net_id == "N1"


def test_bridge_healing_does_not_short_across_compact_2pin_component():
    # Compact 30px-wide resistor/capacitor with lead stubs extending through the port-preserved
    # circles leaves an ~18px gap — well under default bridge_radius_px=28.0.
    m = np.zeros((300, 300), dtype=np.uint8)
    m[148:152, 60:142] = 1  # left wire + stub inside box
    m[148:152, 158:240] = 1  # right stub + wire
    dets = [
        RawDetection(
            ComponentType.CAPACITOR, (135, 135, 165, 165), 0.99, [(135, 150, 2), (165, 150, 2)]
        ),
    ]
    ir, _ = WireCcTopologyBuilder(crossing_mode="180deg", bridge_radius_px=28.0).build(
        (300, 300), _mask_result(m), dets
    )
    p0_net = ir.components[0].pins[0].net_id
    p1_net = ir.components[0].pins[1].net_id
    assert p0_net is not None and p1_net is not None
    assert p0_net != p1_net


def test_bridge_healing_does_not_short_across_compact_unsupported_symbol():
    # Continuous horizontal wire spanned by a 30px UNSUPPORTED_SYMBOL: 10% inset clears 24px,
    # well under default bridge_radius_px=28.0, yet bridge healing must refuse to bridge it.
    m = np.zeros((300, 300), dtype=np.uint8)
    m[148:152, 80:220] = 1
    dets = [
        RawDetection(
            ComponentType.RESISTOR, (40, 135, 82, 165), 0.99, [(40, 150, 2), (82, 150, 2)]
        ),
        RawDetection(ComponentType.UNSUPPORTED_SYMBOL, (135, 135, 165, 165), 0.95, []),
        RawDetection(
            ComponentType.RESISTOR, (218, 135, 260, 165), 0.99, [(218, 150, 2), (260, 150, 2)]
        ),
    ]
    ir, _ = WireCcTopologyBuilder(crossing_mode="180deg", bridge_radius_px=28.0).build(
        (300, 300), _mask_result(m), dets
    )
    left_net = ir.components[0].pins[1].net_id
    right_net = ir.components[2].pins[0].net_id
    assert left_net is not None and right_net is not None
    assert left_net != right_net


def test_unmarked_degree4_in_off_mode_merges_without_warning_or_overlay():
    wm, dets = _make_crossing_scene(with_junction_dot=False, with_crossover_box=False)
    ir, xray = WireCcTopologyBuilder(crossing_mode="off").build((400, 400), wm, dets)
    nets = {
        ir.components[0].pins[1].net_id,
        ir.components[1].pins[0].net_id,
        ir.components[2].pins[1].net_id,
        ir.components[3].pins[0].net_id,
    }
    assert len(nets) == 1
    assert not any(d.code == "AMBIGUOUS_CROSSING" for d in ir.diagnostics)
    # No orange implicit crossover rectangle (255, 165, 0) should be drawn on topology_graph.
    orange_mask = (
        (xray["topology_graph"][:, :, 0] == 255)
        & (xray["topology_graph"][:, :, 1] == 165)
        & (xray["topology_graph"][:, :, 2] == 0)
    )
    assert not np.any(orange_mask)


def test_bridge_healing_segment_guard_blocks_small_crossover_box():
    # A small 10px-wide crossover box on a horizontal wire with no vertical wire; even if the
    # skeleton endpoint pulls back 6px from the cleared box (outside the 5px endpoint margin),
    # the segment-box intersection guard prevents bridge healing across the crossover box.
    from ink2sim.stages.topology.wire_cc_builder import _heal_inter_cc_bridges, _UnionFind

    m = np.zeros((100, 100), dtype=np.uint8)
    m[50, 20:38] = 1
    m[50, 62:80] = 1
    skel = m.astype(bool)
    nbrs = np.zeros_like(m)
    nbrs[50, 20:38] = 2
    nbrs[50, 62:80] = 2
    nbrs[50, 20] = 1
    nbrs[50, 37] = 1
    nbrs[50, 62] = 1
    nbrs[50, 79] = 1
    cc_labels = np.zeros_like(m, dtype=np.int32)
    cc_labels[50, 20:38] = 1
    cc_labels[50, 62:80] = 2
    uf = _UnionFind(3)
    healed = _heal_inter_cc_bridges(
        cc_skel=skel,
        nbrs=nbrs,
        cc_labels=cc_labels,
        component_boxes=[],
        crossover_boxes=[(45.0, 45.0, 55.0, 55.0)],
        skip_crossover_filter=False,
        bridge_radius_px=28.0,
        uf=uf,
    )
    assert healed == []
    assert uf.find(1) != uf.find(2)


def test_scale_adaptive_radii_connects_larger_scale_components_and_bridges():
    """S7: when components are drawn ~2x larger (144px vs 72px reference), fixed 22px snap
    misses a 32px port-to-wire gap, while scale_adaptive=True scales snap/bridge radii."""
    m = np.zeros((400, 600), dtype=np.uint8)
    # Large 144x80 resistor at x=200..344, y=160..240; left wire ends 32px away at x=168.
    m[198:202, 40:168] = 1
    m[198:202, 376:520] = 1
    dets = [
        RawDetection(
            ComponentType.RESISTOR,
            (200.0, 160.0, 344.0, 240.0),
            0.99,
            [(200.0, 200.0, 2), (344.0, 200.0, 2)],
        ),
    ]

    ir_fixed, _ = WireCcTopologyBuilder(
        crossing_mode="180deg", snap_radius_px=22.0, scale_adaptive=False
    ).build((600, 400), _mask_result(m), dets)
    assert ir_fixed.components[0].pins[0].net_id is None
    assert ir_fixed.components[0].pins[1].net_id is None

    ir_adapt, _ = WireCcTopologyBuilder(
        crossing_mode="180deg", snap_radius_px=22.0, scale_adaptive=True
    ).build((600, 400), _mask_result(m), dets)
    n0 = ir_adapt.components[0].pins[0].net_id
    n1 = ir_adapt.components[0].pins[1].net_id
    assert n0 is not None and n1 is not None and n0 != n1


def test_anti_self_short_snapping_prefers_distinct_net_when_reachable_and_keeps_true_short():
    """S7: when a 2-pin component's pins would both snap to the same net, anti-self-short
    prefers a distinct reachable net within snap_radius; genuine single-net shorts stay shorted."""
    # Wire A (top/left net) connects to pin0 (100, 150) and passes outside the box at y=135..138
    # (12px above pin1 (172, 150)). Wire B (right net) sits 16px right of pin1 (x=188..280).
    m = np.zeros((300, 320), dtype=np.uint8)
    m[148:152, 20:96] = 1  # left approach to pin0
    m[135:152, 86:90] = 1  # connects left wire up to stray top wire A
    m[135:138, 86:176] = 1  # stray wire A running outside top of box, 12px from pin1
    m[148:152, 188:280] = 1  # true right wire B (16px from pin1)
    dets = [
        RawDetection(
            ComponentType.RESISTOR,
            (100.0, 140.0, 172.0, 160.0),
            0.99,
            [(100.0, 150.0, 2), (172.0, 150.0, 2)],
        )
    ]

    ir_off, _ = WireCcTopologyBuilder(
        crossing_mode="180deg", snap_radius_px=22.0, scale_adaptive=False
    ).build((320, 300), _mask_result(m), dets)
    assert ir_off.components[0].pins[0].net_id == ir_off.components[0].pins[1].net_id

    ir_on, _ = WireCcTopologyBuilder(
        crossing_mode="180deg", snap_radius_px=22.0, scale_adaptive=True
    ).build((320, 300), _mask_result(m), dets)
    assert ir_on.components[0].pins[0].net_id is not None
    assert ir_on.components[0].pins[1].net_id is not None
    assert ir_on.components[0].pins[0].net_id != ir_on.components[0].pins[1].net_id

    # Genuine single-net short (no wire B exists): must remain shorted (no silent fabrication).
    m_true_short = m.copy()
    m_true_short[148:152, 188:280] = 0
    ir_short, _ = WireCcTopologyBuilder(
        crossing_mode="180deg", snap_radius_px=22.0, scale_adaptive=True
    ).build((320, 300), _mask_result(m_true_short), dets)
    assert ir_short.components[0].pins[0].net_id is not None
    assert ir_short.components[0].pins[0].net_id == ir_short.components[0].pins[1].net_id


def test_crossover_keypoint_guided_pairing_connects_curved_crossing_without_shorting():
    """S8: fusing [a0, a1, b0, b1] crossover keypoints pairs a curved wire whose exit angle
    fails the strict 180deg (-0.7) cosine threshold, while keeping perpendicular nets separate."""
    import cv2

    m = np.zeros((400, 400), dtype=np.uint8)
    # Wire 1: straight horizontal from R1 (left) to R2 (right) at y=200.
    cv2.line(m, (80, 200), (320, 200), 1, thickness=4)
    # Wire 2: enters from top (200, 80) to (200, 200) and bends diagonally (~53 deg) to (290, 270).
    cv2.line(m, (200, 80), (200, 200), 1, thickness=4)
    cv2.line(m, (200, 200), (296, 272), 1, thickness=4)

    dets = [
        RawDetection(
            ComponentType.RESISTOR, (40, 185, 82, 215), 0.99, [(40, 200, 2), (82, 200, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (318, 185, 360, 215), 0.99, [(318, 200, 2), (360, 200, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (185, 40, 215, 82), 0.99, [(200, 40, 2), (200, 82, 2)]
        ),
        RawDetection(
            ComponentType.RESISTOR, (295, 260, 335, 290), 0.99, [(296, 272, 2), (335, 272, 2)]
        ),
        RawDetection(
            ComponentType.CROSSOVER,
            (186.0, 186.0, 214.0, 214.0),
            0.98,
            [
                (185.0, 200.0, 2),  # a0 (left)
                (215.0, 200.0, 2),  # a1 (right)
                (200.0, 185.0, 2),  # b0 (top)
                (215.0, 211.0, 2),  # b1 (bent bottom-right exit)
            ],
        ),
    ]

    # Without crossover keypoints (baseline 180deg): horizontal pairs, bent vertical stays broken.
    ir_off, _ = WireCcTopologyBuilder(
        crossing_mode="180deg", use_crossover_keypoints=False
    ).build((400, 400), _mask_result(m), dets)
    assert ir_off.components[0].pins[1].net_id == ir_off.components[1].pins[0].net_id
    assert ir_off.components[2].pins[1].net_id != ir_off.components[3].pins[0].net_id

    # With crossover keypoints (S8): both straight and bent wires pair without shorting each other.
    ir_on, _ = WireCcTopologyBuilder(
        crossing_mode="180deg", use_crossover_keypoints=True
    ).build((400, 400), _mask_result(m), dets)
    n_h1 = ir_on.components[0].pins[1].net_id
    n_h2 = ir_on.components[1].pins[0].net_id
    n_v1 = ir_on.components[2].pins[1].net_id
    n_v2 = ir_on.components[3].pins[0].net_id
    assert n_h1 is not None and n_h1 == n_h2
    assert n_v1 is not None and n_v1 == n_v2
    assert n_h1 != n_v1




