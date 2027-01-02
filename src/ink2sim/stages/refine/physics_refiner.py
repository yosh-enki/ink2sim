"""Physics-Guided Neuro-Symbolic Refiner (ERC-in-the-Loop, Track R).

Uses Static Physics ERC diagnostics as a symbolic verifier to trigger targeted,
evidence-bounded local probabilistic re-decoding with zero hallucination:
- R1: Dangling-Pin Local Prob-Map Tracing (local Dijkstra on ``unet_prob`` for
  unconnected pins and degree-1 wire stubs; accepts only paths whose mean bridged-gap
  probability meets ``r1_tau_path``, never self-shorts, and never crosses blocked
  component/crossover barriers).
- R2: Component-Conditioned OCR Re-Decoding (triggered by ``MISSING_VALUE`` or
  ``MISSING_AC_STIMULUS``; re-decodes saved PARSeq logits for nearby unresolved text
  crops under component-type unit/AC grammar).
- R3: ERC-Aware Duplicate Hypothesis Pruning (triggered when two simulatable
  components overlap above ``r3_overlap_iou`` and at least one is implicated in
  ``MISSING_VALUE``, ``SELF_SHORTED_COMPONENT``, or ``VOLTAGE_SOURCE_LOOP``; never
  prunes ``unsupported_symbol`` and never prunes both boxes).
- R4: Ambiguous Crossing Evidence Re-Check (triggered when ``AMBIGUOUS_CROSSING``
  co-occurs with ``NO_DC_PATH_TO_GROUND`` or ``VOLTAGE_SOURCE_LOOP``; requires strong
  localized circular solder-dot blob evidence distinct from thin/thick ``+`` wires
  AND speculative ERC verification confirming the merge improves ERC without creating
  a ``VOLTAGE_SOURCE_LOOP`` or ``SELF_SHORTED_COMPONENT``).
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict

import cv2
import numpy as np

from ink2sim.domain.ir import CircuitIR, ComponentNode, ErcReport, NetNode
from ink2sim.domain.registry import REGISTRY, ComponentType
from ink2sim.ports.stages import RefinementContext
from ink2sim.stages.association.grammar import (
    parse_engineering_label,
    score_component_conditioned_grammar,
)
from ink2sim.stages.ocr.parseq_ocr import decode_parseq_logits_grammar_beam

_EPS_PROB = 1e-3
_SQRT2 = math.sqrt(2.0)
_NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, _SQRT2),
    (-1, 1, _SQRT2),
    (1, -1, _SQRT2),
    (1, 1, _SQRT2),
)
_PORT_UNBLOCK_RADIUS = 6
_STRUCTURAL_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.TEXT, ComponentType.JUNCTION, ComponentType.CROSSOVER}
)
_R3_TRIGGER_CODES: frozenset[str] = frozenset(
    {"MISSING_VALUE", "SELF_SHORTED_COMPONENT", "VOLTAGE_SOURCE_LOOP"}
)
_R4_TRIGGER_CODES: frozenset[str] = frozenset({"NO_DC_PATH_TO_GROUND", "VOLTAGE_SOURCE_LOOP"})
_R4_COLLAR_PX = 6
_R4_BULGE_RATIO = 1.60
_R4_MIN_DOT_INSCRIBED_R = 3.5


def _is_finite_prob(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and 0.0 <= float(value) <= 1.0
    )


def _is_pos_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _net_pin_degrees(ir: CircuitIR) -> dict[str, list[ComponentNode]]:
    """Map each bound net_id to all simulatable components attached to it."""
    attachments: dict[str, list[ComponentNode]] = defaultdict(list)
    for comp in ir.components:
        if not REGISTRY[comp.type].v1_simulatable:
            continue
        for pin in comp.pins:
            if pin.net_id is not None and pin.net_id.strip() != "":
                attachments[pin.net_id].append(comp)
    return attachments


def _merge_nets_in_ir(
    ir: CircuitIR,
    src_net_id: str,
    target_net_id: str,
    cc_id_to_net_id: dict[int, str],
) -> str:
    """Merge ``src_net_id`` and ``target_net_id`` in place, preserving ground net ``'0'``."""
    if src_net_id == target_net_id:
        return target_net_id
    if src_net_id == "0":
        keep_id, drop_id = "0", target_net_id
    elif target_net_id == "0":
        keep_id, drop_id = "0", src_net_id
    else:
        keep_id, drop_id = target_net_id, src_net_id

    for comp in ir.components:
        for pin in comp.pins:
            if pin.net_id == drop_id:
                pin.net_id = keep_id

    for cc_id, nid in list(cc_id_to_net_id.items()):
        if nid == drop_id:
            cc_id_to_net_id[cc_id] = keep_id

    has_keep = any(n.id == keep_id for n in ir.nets)
    new_nets: list[NetNode] = []
    for net in ir.nets:
        if net.id == drop_id:
            continue
        if net.id == keep_id and keep_id == "0":
            net.is_ground = True
        new_nets.append(net)
    if not has_keep:
        new_nets.append(NetNode(id=keep_id, is_ground=(keep_id == "0")))
    ir.nets = new_nets
    return keep_id


def _run_local_prob_dijkstra(
    *,
    prob_map: np.ndarray,
    cc_labels: np.ndarray,
    cc_id_to_net_id: dict[int, str],
    blocked_mask: np.ndarray | None,
    seed_yx: list[tuple[int, int]],
    forbidden_nets: set[str],
    tau_path: float,
    max_radius_px: int,
    unblock_seed_bbox: tuple[float, float, float, float] | None = None,
    unblock_center: tuple[float, float] | None = None,
) -> tuple[str, float] | None:
    """Run bounded 8-connected Dijkstra on ``-log(prob)`` from ``seed_yx`` to any valid target net.

    Returns ``(target_net_id, mean_gap_prob)`` only if a path of length ``<= max_radius_px``
    reaches a non-forbidden net with mean probability over bridged non-CC gap pixels
    ``>= tau_path``. Returns ``None`` otherwise (refusal over hallucination).
    """
    if not seed_yx:
        return None
    h, w = prob_map.shape
    ys_s = [y for y, _ in seed_yx]
    xs_s = [x for _, x in seed_yx]
    y0 = max(0, min(ys_s) - max_radius_px - 1)
    y1 = min(h, max(ys_s) + max_radius_px + 2)
    x0 = max(0, min(xs_s) - max_radius_px - 1)
    x1 = min(w, max(xs_s) + max_radius_px + 2)
    roi_h = y1 - y0
    roi_w = x1 - x0
    if roi_h <= 0 or roi_w <= 0:
        return None

    roi_prob = np.ascontiguousarray(prob_map[y0:y1, x0:x1], dtype=np.float32)
    roi_cc = np.ascontiguousarray(cc_labels[y0:y1, x0:x1], dtype=np.int32)
    if blocked_mask is not None:
        roi_blocked = np.array(blocked_mask[y0:y1, x0:x1], dtype=bool, copy=True)
    else:
        roi_blocked = np.zeros((roi_h, roi_w), dtype=bool)

    # Allow an unconnected pin slightly inside its own component's inset bbox to exit cleanly
    # within _PORT_UNBLOCK_RADIUS without unblocking anything outside its own bbox.
    if unblock_seed_bbox is not None and unblock_center is not None:
        bx1 = max(x0, int(math.floor(min(unblock_seed_bbox[0], unblock_seed_bbox[2]))))
        by1 = max(y0, int(math.floor(min(unblock_seed_bbox[1], unblock_seed_bbox[3]))))
        bx2 = min(x1, int(math.ceil(max(unblock_seed_bbox[0], unblock_seed_bbox[2]))))
        by2 = min(y1, int(math.ceil(max(unblock_seed_bbox[1], unblock_seed_bbox[3]))))
        if bx2 > bx1 and by2 > by1:
            ucx, ucy = unblock_center
            yy, xx = np.ogrid[by1:by2, bx1:bx2]
            in_circle = (xx - ucx) ** 2 + (yy - ucy) ** 2 <= (_PORT_UNBLOCK_RADIUS**2)
            roi_blocked[by1 - y0 : by2 - y0, bx1 - x0 : bx2 - x0] &= ~in_circle

    # Build fast integer net-status LUT for CC IDs present in this ROI:
    #  0 = unassigned / non-CC (traversable)
    # -1 = forbidden net (blocked)
    # >0 = valid target net index into target_net_ids (1-based)
    max_cc = int(roi_cc.max())
    cc_status = [0] * (max_cc + 1)
    target_net_ids: list[str] = []
    net_to_tid: dict[str, int] = {}
    if max_cc > 0:
        for cc_id in np.unique(roi_cc):
            cid = int(cc_id)
            if cid <= 0:
                continue
            nid = cc_id_to_net_id.get(cid)
            if nid is None:
                continue
            if nid in forbidden_nets:
                cc_status[cid] = -1
            else:
                tid = net_to_tid.get(nid)
                if tid is None:
                    target_net_ids.append(nid)
                    tid = len(target_net_ids)
                    net_to_tid[nid] = tid
                cc_status[cid] = tid

    if not target_net_ids:
        return None

    # Precompute pixel step weights: -log(max(p, eps)) strongly prefers faint ink over blank paper.
    roi_weight = -np.log(np.clip(roi_prob, _EPS_PROB, 1.0)).astype(np.float64)
    prob_flat = roi_prob.ravel().tolist()
    weight_flat = roi_weight.ravel().tolist()
    cc_flat = roi_cc.ravel().tolist()
    blocked_flat = roi_blocked.ravel().tolist()

    n_cells = roi_h * roi_w
    best_cost = [math.inf] * n_cells
    # Heap item: (cum_cost, path_len, gap_steps, gap_prob_sum, flat_idx)
    heap: list[tuple[float, float, int, float, int]] = []

    for gy, gx in seed_yx:
        ly, lx = gy - y0, gx - x0
        if not (0 <= ly < roi_h and 0 <= lx < roi_w):
            continue
        idx = ly * roi_w + lx
        # Direct hit for an unconnected pin landing directly on a valid target wire CC.
        cid = cc_flat[idx]
        status = cc_status[cid] if cid > 0 else 0
        if status > 0:
            p_here = prob_flat[idx]
            if p_here >= tau_path:
                return target_net_ids[status - 1], float(p_here)
            continue
        if best_cost[idx] > 0.0:
            best_cost[idx] = 0.0
            heapq.heappush(heap, (0.0, 0.0, 0, 0.0, idx))

    max_len = float(max_radius_px)
    while heap:
        cost, plen, g_steps, g_psum, idx = heapq.heappop(heap)
        if cost > best_cost[idx]:
            continue
        cy, cx = divmod(idx, roi_w)

        for dy, dx, ds in _NEIGHBORS_8:
            ny = cy + dy
            nx = cx + dx
            if not (0 <= ny < roi_h and 0 <= nx < roi_w):
                continue
            nlen = plen + ds
            if nlen > max_len:
                continue
            nidx = ny * roi_w + nx
            if blocked_flat[nidx]:
                continue
            ncid = cc_flat[nidx]
            nstatus = cc_status[ncid] if ncid > 0 else 0
            if nstatus == -1:
                continue
            if nstatus > 0:
                # Reached a valid target wire CC! Evaluate mean_gap_prob strictly over bridged
                # non-CC gap pixels (never inflated by riding unassigned wire CCs).
                if g_steps > 0:
                    mean_gap_p = g_psum / float(g_steps)
                else:
                    mean_gap_p = prob_flat[nidx]
                if mean_gap_p >= tau_path:
                    return target_net_ids[nstatus - 1], float(mean_gap_p)
                # Do not tunnel through a target wire CC into other nets.
                continue

            ncost = cost + ds * weight_flat[nidx]
            if ncost < best_cost[nidx]:
                best_cost[nidx] = ncost
                if ncid == 0:
                    ng_steps = g_steps + 1
                    ng_psum = g_psum + prob_flat[nidx]
                else:
                    # Passing through an unassigned wire fragment: costs real prob weight,
                    # but does NOT count as a bridged gap pixel to avoid inflating mean_gap_prob.
                    ng_steps = g_steps
                    ng_psum = g_psum
                heapq.heappush(heap, (ncost, nlen, ng_steps, ng_psum, nidx))

    return None


def _stub_boundary_seeds(
    cc_labels: np.ndarray,
    src_cc_ids: set[int],
) -> list[tuple[int, int]]:
    """Return boundary pixel coordinates ``(y, x)`` of all wire CCs in ``src_cc_ids``."""
    if not src_cc_ids:
        return []
    mask = np.isin(cc_labels, list(src_cc_ids))
    if not np.any(mask):
        return []
    # Keep pixels that touch at least one non-mask 4-neighbor (fast interior pruning).
    interior = np.zeros_like(mask)
    if mask.shape[0] > 2 and mask.shape[1] > 2:
        interior[1:-1, 1:-1] = (
            mask[1:-1, 1:-1]
            & mask[:-2, 1:-1]
            & mask[2:, 1:-1]
            & mask[1:-1, :-2]
            & mask[1:-1, 2:]
        )
    boundary = mask & ~interior
    ys, xs = np.nonzero(boundary)
    return list(zip(ys.tolist(), xs.tolist(), strict=True))


def _is_finite_nonneg(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


def _bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5


def _bbox_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1 = min(box_a[0], box_a[2]), min(box_a[1], box_a[3])
    ax2, ay2 = max(box_a[0], box_a[2]), max(box_a[1], box_a[3])
    bx1, by1 = min(box_b[0], box_b[2]), min(box_b[1], box_b[3])
    bx2, by2 = max(box_b[0], box_b[2]), max(box_b[1], box_b[3])
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _r3_joint_support(
    comp: ComponentNode,
    diag_codes_by_comp: dict[str, set[str]],
) -> float:
    """Compute evidence-based joint support combining params, clean pins, and det conf."""
    codes = diag_codes_by_comp.get(comp.id, set())
    has_valid_param = (
        1.0
        if (
            comp.type == ComponentType.GND
            or ("MISSING_VALUE" not in codes and "INVALID_VALUE" not in codes)
        )
        else 0.0
    )
    expected_slots = REGISTRY[comp.type].pin_slots
    if "SELF_SHORTED_COMPONENT" in codes:
        clean_pins = 0.0
    elif expected_slots:
        bound_count = sum(
            1 for pin in comp.pins if pin.net_id is not None and pin.net_id.strip() != ""
        )
        clean_pins = min(1.0, bound_count / float(len(expected_slots)))
    else:
        clean_pins = 1.0
    no_dangling = 0.0 if "DANGLING_PIN" in codes else 1.0
    raw_conf = comp.sketch_geometry.confidence if comp.sketch_geometry is not None else 0.0
    det_conf = max(0.0, min(1.0, float(raw_conf))) if math.isfinite(raw_conf) else 0.0
    return 2.0 * has_valid_param + 1.0 * clean_pins + 0.5 * no_dangling + 1.0 * det_conf


def _has_solder_dot_evidence(
    bbox: tuple[float, float, float, float],
    *,
    unet_prob: np.ndarray | None,
    gray_u8: np.ndarray | None,
    dot_prob_threshold: float,
    dot_fill_ratio: float,
) -> bool:
    """Return True iff localized ink inside ``bbox`` shows a filled circular solder dot.

    Combines central disk fill ratio with a rotation-invariant Euclidean distance-transform
    bulge test (``center_r >= max(3.5, 1.60 * wire_r)``) so pure ``+`` / ``x`` intersections
    of arbitrary stroke width (whose theoretical center/wire ratio is ``sqrt(2) ~= 1.414``)
    never trigger false merges.
    """
    src = unet_prob if (unet_prob is not None and unet_prob.ndim == 2) else None
    use_gray = src is None and gray_u8 is not None and gray_u8.ndim == 2
    if src is None and not use_gray:
        return False

    ref_arr = src if src is not None else gray_u8
    assert ref_arr is not None
    h, w = ref_arr.shape
    bx1 = max(0, min(w, int(math.floor(min(bbox[0], bbox[2])))))
    by1 = max(0, min(h, int(math.floor(min(bbox[1], bbox[3])))))
    bx2 = max(0, min(w, int(math.ceil(max(bbox[0], bbox[2])))))
    by2 = max(0, min(h, int(math.ceil(max(bbox[1], bbox[3])))))
    bw = bx2 - bx1
    bh = by2 - by1
    if bw < 6 or bh < 6:
        return False

    pad = 4
    py1, py2 = max(0, by1 - pad), min(h, by2 + pad)
    px1, px2 = max(0, bx1 - pad), min(w, bx2 + pad)
    if src is not None:
        roi_ink = np.ascontiguousarray(src[py1:py2, px1:px2] >= dot_prob_threshold, dtype=bool)
    else:
        assert gray_u8 is not None
        gray_patch = gray_u8[py1:py2, px1:px2].astype(np.float32)
        bg_level = float(np.percentile(gray_patch, 80))
        ink_min = float(gray_patch.min())
        if bg_level - ink_min < 25.0:
            return False
        ink_thr = bg_level - max(25.0, 0.45 * (bg_level - ink_min))
        roi_ink = np.ascontiguousarray(gray_patch <= ink_thr, dtype=bool)

    if not np.any(roi_ink):
        return False

    cx = (bx1 + bx2) * 0.5 - float(px1)
    cy = (by1 + by2) * 0.5 - float(py1)
    r_dot = max(4, min(8, int(round(0.30 * float(min(bw, bh))))))

    ph, pw = roi_ink.shape
    yy, xx = np.ogrid[:ph, :pw]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    core_mask = dist2 <= float(r_dot * r_dot)
    if not np.any(core_mask):
        return False

    fill_ratio = float(roi_ink[core_mask].mean())
    if fill_ratio < dot_fill_ratio:
        return False

    dist_map = cv2.distanceTransform(roi_ink.astype(np.uint8), cv2.DIST_L2, 5)
    center_max_r = float(dist_map[core_mask].max())

    outer_r = float(r_dot + 2)
    outer_ink = roi_ink & (dist2 > outer_r * outer_r)
    collar_wire_r = float(np.percentile(dist_map[outer_ink], 90)) if np.any(outer_ink) else 1.5
    return center_max_r >= max(_R4_MIN_DOT_INSCRIBED_R, _R4_BULGE_RATIO * collar_wire_r)


def _extract_crossing_exit_nets(
    cc_labels: np.ndarray,
    cc_id_to_net_id: dict[int, str],
    bbox: tuple[float, float, float, float],
    collar_px: int = _R4_COLLAR_PX,
) -> list[str]:
    """Return sorted distinct net IDs exiting the collar band around ``bbox`` (``'0'`` first)."""
    h, w = cc_labels.shape
    bx1 = max(0, min(w, int(math.floor(min(bbox[0], bbox[2])))))
    by1 = max(0, min(h, int(math.floor(min(bbox[1], bbox[3])))))
    bx2 = max(0, min(w, int(math.ceil(max(bbox[0], bbox[2])))))
    by2 = max(0, min(h, int(math.ceil(max(bbox[1], bbox[3])))))
    if bx2 <= bx1 or by2 <= by1:
        return []

    cx1 = max(0, bx1 - collar_px)
    cy1 = max(0, by1 - collar_px)
    cx2 = min(w, bx2 + collar_px)
    cy2 = min(h, by2 + collar_px)
    patch = np.array(cc_labels[cy1:cy2, cx1:cx2], copy=True)
    patch[by1 - cy1 : by2 - cy1, bx1 - cx1 : bx2 - cx1] = 0

    found: set[str] = set()
    for cid in np.unique(patch):
        ic = int(cid)
        if ic <= 0:
            continue
        nid = cc_id_to_net_id.get(ic)
        if nid is not None and nid.strip() != "":
            found.add(nid)
    return sorted(found, key=lambda nid: (0 if nid == "0" else 1, nid))


def _erc_r4_counts(report: ErcReport) -> tuple[int, int, int, int]:
    """Return ``(vloop_count, self_short_count, trigger_err_count, total_err_count)``."""
    vloop = sum(1 for d in report.diagnostics if d.code == "VOLTAGE_SOURCE_LOOP")
    self_short = sum(1 for d in report.diagnostics if d.code == "SELF_SHORTED_COMPONENT")
    trigger_err = sum(
        1 for d in report.diagnostics if d.severity == "error" and d.code in _R4_TRIGGER_CODES
    )
    total_err = sum(1 for d in report.diagnostics if d.severity == "error")
    return vloop, self_short, trigger_err, total_err


def _r2_within_proximity(
    comp_bbox: tuple[float, float, float, float],
    text_bbox: tuple[float, float, float, float],
) -> tuple[bool, float]:
    cx, cy = _bbox_center(comp_bbox)
    tx, ty = _bbox_center(text_bbox)
    dist = math.hypot(tx - cx, ty - cy)
    tw = max(0.0, text_bbox[2] - text_bbox[0])
    th = max(0.0, text_bbox[3] - text_bbox[1])
    max_dist = max(4.0 * max(tw, th), 120.0)
    return dist <= max_dist, dist


class PhysicsGuidedRefiner:
    """ERC-in-the-loop neuro-symbolic refiner implementing modular Track R rules."""

    def __init__(
        self,
        *,
        enable_r1_dangling_trace: bool = False,
        r1_tau_path: float = 0.10,
        r1_max_radius_px: int = 80,
        enable_r2_conditioned_ocr: bool = False,
        r2_beam_width: int = 15,
        r2_grammar_bonus: float = 2.0,
        enable_r3_duplicate_prune: bool = False,
        r3_overlap_iou: float = 0.45,
        enable_r4_crossing_recheck: bool = False,
        r4_dot_prob_threshold: float = 0.70,
        r4_dot_fill_ratio: float = 0.55,
    ) -> None:
        if not isinstance(enable_r1_dangling_trace, bool):
            raise ValueError(
                f"enable_r1_dangling_trace must be a bool, got {enable_r1_dangling_trace!r}."
            )
        if not _is_finite_prob(r1_tau_path):
            raise ValueError(
                f"r1_tau_path must be a finite number in [0, 1], got {r1_tau_path!r}."
            )
        if not _is_pos_int(r1_max_radius_px):
            raise ValueError(
                f"r1_max_radius_px must be a positive int, got {r1_max_radius_px!r}."
            )
        if not isinstance(enable_r2_conditioned_ocr, bool):
            raise ValueError(
                f"enable_r2_conditioned_ocr must be a bool, got {enable_r2_conditioned_ocr!r}."
            )
        if not _is_pos_int(r2_beam_width):
            raise ValueError(f"r2_beam_width must be a positive int, got {r2_beam_width!r}.")
        if not _is_finite_nonneg(r2_grammar_bonus):
            raise ValueError(
                f"r2_grammar_bonus must be a finite non-negative number, got {r2_grammar_bonus!r}."
            )
        if not isinstance(enable_r3_duplicate_prune, bool):
            raise ValueError(
                f"enable_r3_duplicate_prune must be a bool, got {enable_r3_duplicate_prune!r}."
            )
        if not _is_finite_prob(r3_overlap_iou):
            raise ValueError(
                f"r3_overlap_iou must be a finite number in [0, 1], got {r3_overlap_iou!r}."
            )
        if not isinstance(enable_r4_crossing_recheck, bool):
            raise ValueError(
                f"enable_r4_crossing_recheck must be a bool, got {enable_r4_crossing_recheck!r}."
            )
        if not _is_finite_prob(r4_dot_prob_threshold):
            raise ValueError(
                "r4_dot_prob_threshold must be a finite number in [0, 1], "
                f"got {r4_dot_prob_threshold!r}."
            )
        if not _is_finite_prob(r4_dot_fill_ratio):
            raise ValueError(
                f"r4_dot_fill_ratio must be a finite number in [0, 1], got {r4_dot_fill_ratio!r}."
            )
        self.enable_r1_dangling_trace = enable_r1_dangling_trace
        self.r1_tau_path = float(r1_tau_path)
        self.r1_max_radius_px = int(r1_max_radius_px)
        self.enable_r2_conditioned_ocr = enable_r2_conditioned_ocr
        self.r2_beam_width = int(r2_beam_width)
        self.r2_grammar_bonus = float(r2_grammar_bonus)
        self.enable_r3_duplicate_prune = enable_r3_duplicate_prune
        self.r3_overlap_iou = float(r3_overlap_iou)
        self.enable_r4_crossing_recheck = enable_r4_crossing_recheck
        self.r4_dot_prob_threshold = float(r4_dot_prob_threshold)
        self.r4_dot_fill_ratio = float(r4_dot_fill_ratio)

    def refine(
        self,
        circuit_ir: CircuitIR,
        context: RefinementContext | None = None,
    ) -> CircuitIR:
        """Run enabled ERC-triggered refinements using read-only perception evidence."""
        if not (
            self.enable_r1_dangling_trace
            or self.enable_r2_conditioned_ocr
            or self.enable_r3_duplicate_prune
            or self.enable_r4_crossing_recheck
        ):
            return circuit_ir
        if context is None or context.erc_validator is None:
            return circuit_ir

        _, current_erc = context.erc_validator.validate(
            circuit_ir,
            analysis_mode=context.analysis_mode,
            bleed_floating_ac=context.bleed_floating_ac,
        )
        r3_triggered = self.enable_r3_duplicate_prune and any(
            (d.severity == "error" or d.code == "SELF_SHORTED_COMPONENT")
            and d.code in _R3_TRIGGER_CODES
            for d in current_erc.diagnostics
        )
        if current_erc.passed and not r3_triggered:
            return circuit_ir

        ir = circuit_ir.model_copy(deep=True)
        cc_id_to_net_id = dict(context.cc_id_to_net_id)

        if r3_triggered and self._apply_r3_duplicate_prune(ir, current_erc):
            _, current_erc = context.erc_validator.validate(
                ir,
                analysis_mode=context.analysis_mode,
                bleed_floating_ac=context.bleed_floating_ac,
            )
            if current_erc.passed:
                return ir

        if self.enable_r1_dangling_trace and any(
            d.severity == "error" and d.code == "DANGLING_PIN" for d in current_erc.diagnostics
        ):
            self._apply_r1_dangling_trace(ir, current_erc, context, cc_id_to_net_id)

        if self.enable_r4_crossing_recheck and any(
            d.code == "AMBIGUOUS_CROSSING" and d.bbox is not None for d in ir.diagnostics
        ):
            if self.enable_r1_dangling_trace:
                _, current_erc = context.erc_validator.validate(
                    ir,
                    analysis_mode=context.analysis_mode,
                    bleed_floating_ac=context.bleed_floating_ac,
                )
            if any(
                d.severity == "error" and d.code in _R4_TRIGGER_CODES
                for d in current_erc.diagnostics
            ):
                self._apply_r4_crossing_recheck(ir, current_erc, context, cc_id_to_net_id)

        if self.enable_r2_conditioned_ocr and any(
            d.severity == "error" and d.code in ("MISSING_VALUE", "MISSING_AC_STIMULUS")
            for d in current_erc.diagnostics
        ):
            self._apply_r2_conditioned_ocr(ir, current_erc, context)

        return ir

    def _apply_r1_dangling_trace(
        self,
        ir: CircuitIR,
        erc_report: ErcReport,
        context: RefinementContext,
        cc_id_to_net_id: dict[int, str],
    ) -> None:
        prob_map = context.unet_prob
        cc_labels = context.wire_cc_labels
        if prob_map is None or cc_labels is None:
            return
        if prob_map.shape != cc_labels.shape or prob_map.ndim != 2:
            return

        h, w = prob_map.shape
        comp_by_id = {c.id: c for c in ir.components}

        # Pass 1: Unconnected pins (pin.net_id is None) first so they can attach to
        # degree-1 stubs before we attempt stub-to-net merges.
        unconn_comp_ids = {
            cid
            for d in erc_report.diagnostics
            if d.severity == "error" and d.code == "DANGLING_PIN" and not d.net_ids
            for cid in d.component_ids
        }
        for comp in ir.components:
            if comp.id not in unconn_comp_ids:
                continue
            spec = REGISTRY[comp.type]
            if not spec.v1_simulatable:
                continue
            comp_bbox = comp.sketch_geometry.bbox if comp.sketch_geometry is not None else None
            for pin in comp.pins:
                if pin.net_id is not None and pin.net_id.strip() != "":
                    continue
                coord = context.pin_coords.get((comp.id, pin.slot))
                if coord is None:
                    continue
                px = max(0, min(w - 1, int(round(coord[0]))))
                py = max(0, min(h - 1, int(round(coord[1]))))
                forbidden = {
                    other.net_id
                    for other in comp.pins
                    if other.slot != pin.slot
                    and other.net_id is not None
                    and other.net_id.strip() != ""
                }
                hit = _run_local_prob_dijkstra(
                    prob_map=prob_map,
                    cc_labels=cc_labels,
                    cc_id_to_net_id=cc_id_to_net_id,
                    blocked_mask=context.blocked_mask,
                    seed_yx=[(py, px)],
                    forbidden_nets=forbidden,
                    tau_path=self.r1_tau_path,
                    max_radius_px=self.r1_max_radius_px,
                    unblock_seed_bbox=comp_bbox,
                    unblock_center=coord,
                )
                if hit is not None:
                    target_net_id, _ = hit
                    pin.net_id = target_net_id

        # Pass 2: Degree-1 nets (wire stubs broken midway). Recompute live degrees before
        # each stub so nets already healed by Pass 1 or an earlier merge are skipped cleanly.
        deg1_candidates = sorted(
            {
                nid
                for d in erc_report.diagnostics
                if d.severity == "error" and d.code == "DANGLING_PIN" and d.net_ids
                for nid in d.net_ids
            }
        )
        for src_net_id in deg1_candidates:
            attachments = _net_pin_degrees(ir)
            attached_comps = attachments.get(src_net_id, [])
            if len(attached_comps) != 1:
                continue
            sole_comp = comp_by_id.get(attached_comps[0].id)
            if sole_comp is None:
                continue
            forbidden = {src_net_id}
            for pin in sole_comp.pins:
                if pin.net_id is not None and pin.net_id.strip() != "":
                    forbidden.add(pin.net_id)

            src_cc_ids = {cid for cid, nid in cc_id_to_net_id.items() if nid == src_net_id}
            seeds = _stub_boundary_seeds(cc_labels, src_cc_ids)
            if not seeds:
                continue

            hit = _run_local_prob_dijkstra(
                prob_map=prob_map,
                cc_labels=cc_labels,
                cc_id_to_net_id=cc_id_to_net_id,
                blocked_mask=context.blocked_mask,
                seed_yx=seeds,
                forbidden_nets=forbidden,
                tau_path=self.r1_tau_path,
                max_radius_px=self.r1_max_radius_px,
            )
            if hit is not None:
                target_net_id, _ = hit
                _merge_nets_in_ir(ir, src_net_id, target_net_id, cc_id_to_net_id)

    def _apply_r2_conditioned_ocr(
        self,
        ir: CircuitIR,
        erc_report: ErcReport,
        context: RefinementContext,
    ) -> None:
        if not ir.unresolved_texts or not context.ocr_logits_by_bbox or not context.ocr_charset:
            return

        comp_by_id = {c.id: c for c in ir.components}
        targets: list[tuple[ComponentNode, bool]] = []
        seen_ids: set[str] = set()

        has_missing_ac = any(
            d.severity == "error" and d.code == "MISSING_AC_STIMULUS"
            for d in erc_report.diagnostics
        )
        for d in erc_report.diagnostics:
            if d.severity == "error" and d.code == "MISSING_VALUE":
                for cid in d.component_ids:
                    if cid in seen_ids:
                        continue
                    comp = comp_by_id.get(cid)
                    if comp is not None and comp.sketch_geometry is not None:
                        req_ac = comp.type in (ComponentType.VAC, ComponentType.IAC)
                        targets.append((comp, req_ac))
                        seen_ids.add(cid)

        if has_missing_ac:
            for comp in ir.components:
                if comp.id in seen_ids or comp.sketch_geometry is None:
                    continue
                if comp.type in (ComponentType.VAC, ComponentType.IAC) and (
                    comp.params.ac_mag_si is None or comp.params.ac_mag_si <= 0.0
                ):
                    targets.append((comp, True))
                    seen_ids.add(comp.id)

        if not targets:
            return

        consumed_ut: set[int] = set()
        for comp, require_ac in targets:
            assert comp.sketch_geometry is not None
            nearby: list[tuple[float, int]] = []
            for ut_idx, ut in enumerate(ir.unresolved_texts):
                if ut_idx in consumed_ut:
                    continue
                if ut.bbox not in context.ocr_logits_by_bbox:
                    continue
                ok, dist = _r2_within_proximity(comp.sketch_geometry.bbox, ut.bbox)
                if ok:
                    nearby.append((dist, ut_idx))
            nearby.sort(key=lambda item: item[0])

            for _, ut_idx in nearby:
                ut = ir.unresolved_texts[ut_idx]
                logit_list = context.ocr_logits_by_bbox[ut.bbox]
                if not logit_list:
                    continue
                batch = np.ascontiguousarray(np.stack(logit_list, axis=0), dtype=np.float32)
                decoded = decode_parseq_logits_grammar_beam(
                    batch,
                    context.ocr_charset,
                    eos_id=0,
                    beam_width=self.r2_beam_width,
                    grammar_bonus=self.r2_grammar_bonus,
                    component_hint=comp.type,
                    require_ac=require_ac,
                )
                best_cand: tuple[str, float, float] | None = None
                for cand_text, cand_conf in decoded:
                    cleaned = cand_text.strip()
                    if not cleaned:
                        continue
                    g_score = score_component_conditioned_grammar(
                        cleaned, comp.type, require_ac=require_ac
                    )
                    if g_score <= 0.0:
                        continue
                    if best_cand is None or (g_score, cand_conf) > (best_cand[2], best_cand[1]):
                        best_cand = (cleaned, float(cand_conf), float(g_score))

                if best_cand is None:
                    continue

                cand_text, cand_conf, _ = best_cand
                parsed = parse_engineering_label(cand_text, component_hint=comp.type)
                if parsed.refdes is not None:
                    comp.refdes = parsed.refdes
                if parsed.value_si is not None:
                    comp.params.value_si = parsed.value_si
                if parsed.dc_value_si is not None:
                    comp.params.dc_value_si = parsed.dc_value_si
                if parsed.ac_mag_si is not None:
                    comp.params.ac_mag_si = parsed.ac_mag_si
                if parsed.freq_hz is not None:
                    comp.params.freq_hz = parsed.freq_hz
                if parsed.display_value is not None:
                    comp.params.display_value = parsed.display_value
                comp.params.raw_ocr = cand_text
                comp.params.ocr_confidence = max(
                    0.0, min(1.0, cand_conf - parsed.confidence_penalty)
                )
                consumed_ut.add(ut_idx)
                break

        if consumed_ut:
            ir.unresolved_texts = [
                ut for idx, ut in enumerate(ir.unresolved_texts) if idx not in consumed_ut
            ]

    def _apply_r3_duplicate_prune(
        self,
        ir: CircuitIR,
        erc_report: ErcReport,
    ) -> bool:
        """Prune lower-support overlapping ghost boxes implicated in R3 ERC triggers."""
        trigger_comp_ids: set[str] = set()
        diag_codes_by_comp: dict[str, set[str]] = defaultdict(set)
        for diag in erc_report.diagnostics:
            for cid in diag.component_ids:
                diag_codes_by_comp[cid].add(diag.code)
                if (
                    diag.severity == "error" or diag.code == "SELF_SHORTED_COMPONENT"
                ) and diag.code in _R3_TRIGGER_CODES:
                    trigger_comp_ids.add(cid)

        if not trigger_comp_ids:
            return False

        # Eligible simulatable components only; NEVER include unsupported_symbol (Refusal-Safe).
        eligible: list[int] = [
            idx
            for idx, comp in enumerate(ir.components)
            if comp.sketch_geometry is not None
            and comp.type not in _STRUCTURAL_TYPES
            and comp.type != ComponentType.UNSUPPORTED_SYMBOL
        ]
        if len(eligible) < 2:
            return False

        candidate_pairs: list[tuple[float, int, int]] = []
        for pos_a in range(len(eligible)):
            idx_a = eligible[pos_a]
            comp_a = ir.components[idx_a]
            assert comp_a.sketch_geometry is not None
            for pos_b in range(pos_a + 1, len(eligible)):
                idx_b = eligible[pos_b]
                comp_b = ir.components[idx_b]
                assert comp_b.sketch_geometry is not None
                if comp_a.id not in trigger_comp_ids and comp_b.id not in trigger_comp_ids:
                    continue
                iou = _bbox_iou(comp_a.sketch_geometry.bbox, comp_b.sketch_geometry.bbox)
                if iou >= self.r3_overlap_iou:
                    candidate_pairs.append((iou, idx_a, idx_b))

        if not candidate_pairs:
            return False

        candidate_pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
        pruned_indices: set[int] = set()
        for _, idx_a, idx_b in candidate_pairs:
            if idx_a in pruned_indices or idx_b in pruned_indices:
                continue
            comp_a = ir.components[idx_a]
            comp_b = ir.components[idx_b]
            score_a = _r3_joint_support(comp_a, diag_codes_by_comp)
            score_b = _r3_joint_support(comp_b, diag_codes_by_comp)
            if (score_a, -idx_a) < (score_b, -idx_b):
                pruned_indices.add(idx_a)
            else:
                pruned_indices.add(idx_b)

        if not pruned_indices:
            return False

        pruned_net_refs: set[str] = {
            pin.net_id
            for idx in pruned_indices
            for pin in ir.components[idx].pins
            if pin.net_id is not None and pin.net_id.strip() != ""
        }
        ir.components = [
            comp for idx, comp in enumerate(ir.components) if idx not in pruned_indices
        ]
        surviving_net_refs: set[str] = {
            pin.net_id
            for comp in ir.components
            for pin in comp.pins
            if pin.net_id is not None and pin.net_id.strip() != ""
        }
        orphaned_nets = pruned_net_refs - surviving_net_refs
        if orphaned_nets:
            ir.nets = [n for n in ir.nets if n.id not in orphaned_nets or n.is_ground]
        return True

    def _apply_r4_crossing_recheck(
        self,
        ir: CircuitIR,
        erc_report: ErcReport,
        context: RefinementContext,
        cc_id_to_net_id: dict[int, str],
    ) -> None:
        """Promote AMBIGUOUS_CROSSING -> junction only with solder-dot evidence + safe ERC gain."""
        cc_labels = context.wire_cc_labels
        if cc_labels is None or cc_labels.ndim != 2 or context.erc_validator is None:
            return

        current_erc = erc_report
        resolved_bboxes: set[tuple[float, float, float, float]] = set()
        for diag in list(ir.diagnostics):
            if diag.code != "AMBIGUOUS_CROSSING" or diag.bbox is None:
                continue
            cur_vloop, cur_self_short, cur_trigger_err, cur_total_err = _erc_r4_counts(current_erc)
            if cur_trigger_err == 0:
                break
            if not _has_solder_dot_evidence(
                diag.bbox,
                unet_prob=context.unet_prob,
                gray_u8=context.gray_u8,
                dot_prob_threshold=self.r4_dot_prob_threshold,
                dot_fill_ratio=self.r4_dot_fill_ratio,
            ):
                continue

            exit_nets = _extract_crossing_exit_nets(cc_labels, cc_id_to_net_id, diag.bbox)
            if len(exit_nets) < 2:
                continue

            # Speculative trial merge + ERC safety verification before committing.
            trial_ir = ir.model_copy(deep=True)
            trial_cc_map = dict(cc_id_to_net_id)
            target_net = exit_nets[0]
            for other_net in exit_nets[1:]:
                target_net = _merge_nets_in_ir(trial_ir, other_net, target_net, trial_cc_map)

            _, trial_erc = context.erc_validator.validate(
                trial_ir,
                analysis_mode=context.analysis_mode,
                bleed_floating_ac=context.bleed_floating_ac,
            )
            trial_vloop, trial_self_short, trial_trigger_err, trial_total_err = _erc_r4_counts(
                trial_erc
            )
            if (
                trial_vloop <= cur_vloop
                and trial_self_short <= cur_self_short
                and trial_trigger_err < cur_trigger_err
                and trial_total_err < cur_total_err
            ):
                live_target = exit_nets[0]
                for other_net in exit_nets[1:]:
                    live_target = _merge_nets_in_ir(ir, other_net, live_target, cc_id_to_net_id)
                resolved_bboxes.add(diag.bbox)
                current_erc = trial_erc

        if resolved_bboxes:
            ir.diagnostics = [
                d
                for d in ir.diagnostics
                if not (d.code == "AMBIGUOUS_CROSSING" and d.bbox in resolved_bboxes)
            ]
