"""Level 1, Level 3, and Level 5 evaluation metrics for ink2sim."""

from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

import networkx as nx
import numpy as np
from networkx.algorithms.isomorphism import MultiGraphMatcher, categorical_multiedge_match

from ink2sim.domain.analysis import AcSweepResult, DcOpResult
from ink2sim.domain.ir import CircuitIR, ComponentNode
from ink2sim.domain.registry import REGISTRY, ComponentType
from ink2sim.ports.stages import RawDetection
from ink2sim.stages.spice.erc import ANNOTATION_TYPES

BBox = tuple[float, float, float, float]
_DEFAULT_IOU_THRESHOLDS: tuple[float, ...] = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
_DC_ABS_TOL = 1e-4
_AC_MAG_ABS_TOL = 1e-6
_AC_PHASE_ZERO_MAG_FLOOR = 1e-9
_FREQ_REL_TOL = 1e-4
_FREQ_ABS_TOL = 1e-9
_BBOX_FALLBACK_IOU_THRESH = 0.3
_MAX_VF2_CANDIDATES = 128
_VAL_EXACT_REL_TOL = 1e-3
_VAL_CLOSE_REL_TOL = 0.05
_VAL_LOG_ERR_CAP = 10.0
_UNPOLARIZED_TWO_PIN_PERMS: tuple[tuple[int, ...], ...] = ((0, 1), (1, 0))
_CROSSOVER_PAIR_PERMS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3),
    (1, 0, 2, 3),
    (0, 1, 3, 2),
    (1, 0, 3, 2),
    (2, 3, 0, 1),
    (3, 2, 0, 1),
    (2, 3, 1, 0),
    (3, 2, 1, 0),
)


def bbox_iou(a: BBox, b: BBox) -> float:
    """Compute axis-aligned bounding-box IoU in ``[0.0, 1.0]``."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _average_precision_for_class(
    cls_type: ComponentType,
    preds_per_image: Sequence[Sequence[RawDetection]],
    gts_per_image: Sequence[Sequence[RawDetection]],
    iou_threshold: float,
) -> float:
    gt_by_image: list[list[BBox]] = []
    total_gt = 0
    for img_gts in gts_per_image:
        boxes = [d.bbox for d in img_gts if d.type == cls_type]
        gt_by_image.append(boxes)
        total_gt += len(boxes)

    if total_gt == 0:
        return 0.0

    preds: list[tuple[float, int, BBox]] = []
    for img_idx, img_preds in enumerate(preds_per_image):
        for det in img_preds:
            if det.type == cls_type:
                preds.append((float(det.confidence), img_idx, det.bbox))
    preds.sort(key=lambda item: item[0], reverse=True)

    if not preds:
        return 0.0

    matched: list[list[bool]] = [[False] * len(boxes) for boxes in gt_by_image]
    tp = np.zeros(len(preds), dtype=np.float64)
    fp = np.zeros(len(preds), dtype=np.float64)

    for pred_idx, (_, img_idx, pbox) in enumerate(preds):
        img_gt_boxes = gt_by_image[img_idx]
        best_iou = 0.0
        best_gt_idx: int | None = None
        for gt_idx, gbox in enumerate(img_gt_boxes):
            if matched[img_idx][gt_idx]:
                continue
            iou = bbox_iou(pbox, gbox)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        if best_gt_idx is not None and best_iou >= iou_threshold:
            matched[img_idx][best_gt_idx] = True
            tp[pred_idx] = 1.0
        else:
            fp[pred_idx] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / float(total_gt)
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    change_idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[change_idx + 1] - mrec[change_idx]) * mpre[change_idx + 1]))


def compute_box_map(
    preds_per_image: Sequence[Sequence[RawDetection]],
    gts_per_image: Sequence[Sequence[RawDetection]],
    iou_thresholds: Sequence[float] | None = None,
) -> dict[str, float]:
    """Compute per-class all-point interpolated ``map50`` and ``map50_95``."""
    if len(preds_per_image) != len(gts_per_image):
        raise ValueError(
            f"Prediction/GT image count mismatch: {len(preds_per_image)} != {len(gts_per_image)}."
        )

    thresholds = tuple(float(t) for t in (iou_thresholds or _DEFAULT_IOU_THRESHOLDS))
    if not thresholds:
        raise ValueError("iou_thresholds must not be empty.")

    gt_classes = sorted(
        {det.type for img_gts in gts_per_image for det in img_gts},
        key=lambda t: t.value,
    )
    if not gt_classes:
        has_preds = any(len(img_preds) > 0 for img_preds in preds_per_image)
        score = 0.0 if has_preds else 1.0
        return {"map50": score, "map50_95": score}

    ap_50 = [
        _average_precision_for_class(cls_type, preds_per_image, gts_per_image, 0.50)
        for cls_type in gt_classes
    ]
    all_threshold_aps: list[float] = []
    for thr in thresholds:
        cls_aps = [
            _average_precision_for_class(cls_type, preds_per_image, gts_per_image, thr)
            for cls_type in gt_classes
        ]
        all_threshold_aps.append(float(np.mean(cls_aps)))

    return {
        "map50": float(np.mean(ap_50)),
        "map50_95": float(np.mean(all_threshold_aps)),
    }


def _port_permutations(cls_type: ComponentType, slot_count: int) -> tuple[tuple[int, ...], ...]:
    if cls_type == ComponentType.CROSSOVER:
        return _CROSSOVER_PAIR_PERMS
    spec = REGISTRY[cls_type]
    if not spec.polarized and len(spec.pin_slots) == 2:
        return _UNPOLARIZED_TWO_PIN_PERMS
    return (tuple(range(slot_count)),)


def compute_port_oks_l2(
    preds_per_image: Sequence[Sequence[RawDetection]],
    gts_per_image: Sequence[Sequence[RawDetection]],
    iou_threshold: float = 0.5,
    kappa: float = 0.05,
) -> dict[str, float | None]:
    """Compute polarity-aware port keypoint OKS and mean L2 pixel error.

    Unpolarized 2-pin symbols (``R/L/C/VAC``) are invariant to ``[p0, p1]`` swaps,
    ``CROSSOVER`` uses the 8 wire-pair-preserving permutations, and polarized
    sources (``VDC/IDC/IAC``) plus 1-pin ``GND`` enforce strict slot order.
    """
    if len(preds_per_image) != len(gts_per_image):
        raise ValueError(
            f"Prediction/GT image count mismatch: {len(preds_per_image)} != {len(gts_per_image)}."
        )
    if not math.isfinite(iou_threshold) or not (0.0 <= iou_threshold <= 1.0):
        raise ValueError(f"iou_threshold must be in [0.0, 1.0], got {iou_threshold!r}.")
    if not math.isfinite(kappa) or kappa <= 0.0:
        raise ValueError(f"kappa must be finite and > 0, got {kappa!r}.")

    obj_oks_scores: list[float] = []
    all_l2_dists: list[float] = []
    two_kappa_sq = 2.0 * kappa * kappa

    for img_preds, img_gts in zip(preds_per_image, gts_per_image, strict=True):
        if not img_preds or not img_gts:
            continue
        sorted_preds = sorted(img_preds, key=lambda det: float(det.confidence), reverse=True)
        matched_gt: list[bool] = [False] * len(img_gts)

        for pred in sorted_preds:
            best_iou = 0.0
            best_gt_idx: int | None = None
            for gt_idx, gt in enumerate(img_gts):
                if matched_gt[gt_idx] or gt.type != pred.type:
                    continue
                iou = bbox_iou(pred.bbox, gt.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            if best_gt_idx is None or best_iou < iou_threshold:
                continue

            matched_gt[best_gt_idx] = True
            gt = img_gts[best_gt_idx]
            spec = REGISTRY[gt.type]
            if gt.type == ComponentType.CROSSOVER:
                slot_count = 4
            elif spec.pin_slots:
                slot_count = len(spec.pin_slots)
            else:
                slot_count = len(gt.keypoints)

            visible_gt_slots = [
                idx for idx in range(min(slot_count, len(gt.keypoints))) if gt.keypoints[idx][2] > 0
            ]
            if not visible_gt_slots:
                continue

            bw = max(0.0, float(gt.bbox[2]) - float(gt.bbox[0]))
            bh = max(0.0, float(gt.bbox[3]) - float(gt.bbox[1]))
            area_s2 = max(bw * bh, 1.0)
            denom = area_s2 * two_kappa_sq
            missing_penalty = max(math.hypot(bw, bh) * 10.0, 1e6)

            perms = _port_permutations(gt.type, slot_count)
            best_perm = perms[0]
            best_cost: float | None = None
            for perm in perms:
                cost = 0.0
                for g_idx in visible_gt_slots:
                    p_idx = perm[g_idx]
                    gx, gy, _ = gt.keypoints[g_idx]
                    if p_idx < len(pred.keypoints):
                        px, py, _ = pred.keypoints[p_idx]
                        if (
                            math.isfinite(px)
                            and math.isfinite(py)
                            and math.isfinite(gx)
                            and math.isfinite(gy)
                        ):
                            cost += math.hypot(float(px) - float(gx), float(py) - float(gy))
                            continue
                    cost += missing_penalty
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_perm = perm

            oks_sum = 0.0
            pair_l2_dists: list[float] = []
            for g_idx in visible_gt_slots:
                p_idx = best_perm[g_idx]
                gx, gy, _ = gt.keypoints[g_idx]
                if p_idx < len(pred.keypoints):
                    px, py, _ = pred.keypoints[p_idx]
                    if (
                        math.isfinite(px)
                        and math.isfinite(py)
                        and math.isfinite(gx)
                        and math.isfinite(gy)
                    ):
                        dist = math.hypot(float(px) - float(gx), float(py) - float(gy))
                        oks_sum += math.exp(-(dist * dist) / denom)
                        pair_l2_dists.append(dist)
                        continue
                oks_sum += 0.0

            if pair_l2_dists:
                obj_oks_scores.append(oks_sum / float(len(visible_gt_slots)))
                all_l2_dists.extend(pair_l2_dists)

    if not all_l2_dists:
        return {"mean_oks": None, "mean_l2_px": None, "n_matched_ports": 0}

    return {
        "mean_oks": float(np.mean(obj_oks_scores)),
        "mean_l2_px": float(np.mean(all_l2_dists)),
        "n_matched_ports": len(all_l2_dists),
    }


def compute_wire_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute binary wire segmentation Intersection-over-Union."""
    pred_bool = np.asarray(pred_mask) > 0
    gt_bool = np.asarray(gt_mask) > 0
    if pred_bool.shape != gt_bool.shape:
        raise ValueError(f"Wire mask shape mismatch: {pred_bool.shape} != {gt_bool.shape}.")
    union = int(np.logical_or(pred_bool, gt_bool).sum())
    if union == 0:
        return 1.0
    inter = int(np.logical_and(pred_bool, gt_bool).sum())
    return float(inter / union)


def _levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, tok_a in enumerate(seq_a, start=1):
        curr = [i] + [0] * len(seq_b)
        for j, tok_b in enumerate(seq_b, start=1):
            cost = 0 if tok_a == tok_b else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_cer_wer(preds: Sequence[str], gts: Sequence[str]) -> tuple[float, float]:
    """Compute corpus micro-averaged Character Error Rate and Word Error Rate."""
    if len(preds) != len(gts):
        raise ValueError(f"OCR prediction/GT count mismatch: {len(preds)} != {len(gts)}.")

    total_char_edits = 0
    total_gt_chars = 0
    total_word_edits = 0
    total_gt_words = 0

    for pred, gt in zip(preds, gts, strict=True):
        total_char_edits += _levenshtein_distance(pred, gt)
        total_gt_chars += len(gt)
        pred_words = pred.split()
        gt_words = gt.split()
        total_word_edits += _levenshtein_distance(pred_words, gt_words)
        total_gt_words += len(gt_words)

    if total_gt_chars == 0:
        cer = 0.0 if all(p == "" for p in preds) else 1.0
    else:
        cer = total_char_edits / float(total_gt_chars)

    if total_gt_words == 0:
        wer = 0.0 if all(not p.split() for p in preds) else 1.0
    else:
        wer = total_word_edits / float(total_gt_words)

    return float(cer), float(wer)


def _is_bound_net(net_id: str | None) -> bool:
    return net_id is not None and net_id.strip() != ""


def _build_bipartite_graph(ir: CircuitIR) -> tuple[nx.MultiGraph, list[ComponentNode]]:
    """Build a ``(Component, Net)`` bipartite MultiGraph preserving polarized pin slots."""
    graph = nx.MultiGraph()
    net_ground_map = {n.id: bool(n.is_ground) for n in ir.nets}
    referenced_nets: set[str] = set()

    non_structural = [c for c in ir.components if c.type not in ANNOTATION_TYPES]
    for idx, comp in enumerate(non_structural):
        spec = REGISTRY[comp.type]
        comp_node = ("c", idx)
        graph.add_node(comp_node, bipartite="component", comp_type=comp.type.value)
        for pin in comp.pins:
            if not _is_bound_net(pin.net_id):
                continue
            assert pin.net_id is not None
            net_node = ("n", pin.net_id)
            if pin.net_id not in referenced_nets:
                referenced_nets.add(pin.net_id)
                graph.add_node(
                    net_node,
                    bipartite="net",
                    is_ground=net_ground_map.get(pin.net_id, False),
                )
            slot_label = pin.slot if spec.polarized else None
            graph.add_edge(comp_node, net_node, slot=slot_label)

    return graph, non_structural


def _bipartite_node_match(attrs_a: dict[str, Any], attrs_b: dict[str, Any]) -> bool:
    if attrs_a.get("bipartite") != attrs_b.get("bipartite"):
        return False
    if attrs_a.get("bipartite") == "component":
        return attrs_a.get("comp_type") == attrs_b.get("comp_type")
    return attrs_a.get("is_ground") == attrs_b.get("is_ground")


def _component_param_alignment(
    p_comp: ComponentNode, g_comp: ComponentNode
) -> tuple[int, int, float]:
    """Return ``(exact_match, close_match, log_error)`` for numeric electrical parameters."""
    pairs = (
        (p_comp.params.value_si, g_comp.params.value_si),
        (p_comp.params.dc_value_si, g_comp.params.dc_value_si),
        (p_comp.params.ac_mag_si, g_comp.params.ac_mag_si),
        (p_comp.params.freq_hz, g_comp.params.freq_hz),
    )
    has_any = False
    all_exact = True
    all_close = True
    total_err = 0.0
    for pv, gv in pairs:
        if pv is None and gv is None:
            continue
        has_any = True
        if pv is None or gv is None or not (math.isfinite(pv) and math.isfinite(gv)):
            all_exact = False
            all_close = False
            total_err += _VAL_LOG_ERR_CAP
            continue
        if not math.isclose(pv, gv, rel_tol=_VAL_EXACT_REL_TOL, abs_tol=1e-12):
            all_exact = False
        if not math.isclose(pv, gv, rel_tol=_VAL_CLOSE_REL_TOL, abs_tol=1e-12):
            all_close = False
        if pv == gv:
            continue
        if pv > 0.0 and gv > 0.0:
            total_err += min(_VAL_LOG_ERR_CAP, abs(math.log(pv / gv)))
        else:
            total_err += _VAL_LOG_ERR_CAP
    if not has_any:
        return (1, 1, 0.0)
    return (1 if all_exact else 0, 1 if all_close else 0, total_err)


def _score_bipartite_mapping(
    mapping: dict[tuple[str, Any], tuple[str, Any]],
    pred_comps: Sequence[ComponentNode],
    gt_comps: Sequence[ComponentNode],
) -> tuple[int, int, int, int, float]:
    exact_vals = 0
    close_vals = 0
    refdes_matches = 0
    net_matches = 0
    total_err = 0.0
    for pred_node, gt_node in mapping.items():
        if pred_node[0] == "n":
            if pred_node[1] == gt_node[1]:
                net_matches += 1
            continue
        p_comp = pred_comps[pred_node[1]]
        g_comp = gt_comps[gt_node[1]]
        exact_m, close_m, err = _component_param_alignment(p_comp, g_comp)
        exact_vals += exact_m
        close_vals += close_m
        total_err += err
        if p_comp.refdes.strip().lower() == g_comp.refdes.strip().lower():
            refdes_matches += 1
    return (exact_vals, close_vals, refdes_matches, net_matches, -total_err)


def find_bipartite_isomorphism(
    pred_ir: CircuitIR,
    gt_ir: CircuitIR,
    max_candidates: int = _MAX_VF2_CANDIDATES,
) -> tuple[dict[str, str], dict[str, str], set[str]] | None:
    """Return ``(net_mapping, component_mapping, unpolarized_gt_refdes)`` for the best VF2 match.

    Scores up to ``max_candidates`` VF2 automorphisms preferring matching component values,
    matching RefDes, and matching net names so symmetric circuits align physically.
    """
    g_pred, pred_comps = _build_bipartite_graph(pred_ir)
    g_gt, gt_comps = _build_bipartite_graph(gt_ir)
    if g_pred.number_of_nodes() != g_gt.number_of_nodes():
        return None
    if g_pred.number_of_edges() != g_gt.number_of_edges():
        return None

    matcher = MultiGraphMatcher(
        g_pred,
        g_gt,
        node_match=_bipartite_node_match,
        edge_match=categorical_multiedge_match("slot", None),
    )
    n_comps = len(pred_comps)
    n_nets = g_pred.number_of_nodes() - n_comps
    best_mapping: dict[tuple[str, Any], tuple[str, Any]] | None = None
    best_score: tuple[int, int, int, int, float] | None = None
    for candidate in itertools.islice(matcher.isomorphisms_iter(), max(1, max_candidates)):
        score = _score_bipartite_mapping(candidate, pred_comps, gt_comps)
        if best_score is None or score > best_score:
            best_score = score
            best_mapping = candidate
            if score[0] == n_comps and score[2] == n_comps and score[3] == n_nets:
                break

    if best_mapping is None:
        return None

    net_mapping: dict[str, str] = {}
    component_mapping: dict[str, str] = {}
    unpolarized_gt_refdes: set[str] = set()
    for pred_node, gt_node in best_mapping.items():
        if pred_node[0] == "n":
            net_mapping[pred_node[1]] = gt_node[1]
            continue
        p_comp = pred_comps[pred_node[1]]
        g_comp = gt_comps[gt_node[1]]
        if p_comp.type != ComponentType.GND:
            component_mapping[p_comp.refdes] = g_comp.refdes
            if not REGISTRY[g_comp.type].polarized:
                unpolarized_gt_refdes.add(g_comp.refdes)
    return net_mapping, component_mapping, unpolarized_gt_refdes


def find_bipartite_net_mapping(pred_ir: CircuitIR, gt_ir: CircuitIR) -> dict[str, str] | None:
    """Find the best-aligned VF2 net-ID mapping ``pred_net_id -> gt_net_id`` if isomorphic."""
    iso = find_bipartite_isomorphism(pred_ir, gt_ir)
    return iso[0] if iso is not None else None


def is_bipartite_isomorphic(pred_ir: CircuitIR, gt_ir: CircuitIR) -> bool:
    """Return True iff ``pred_ir`` and ``gt_ir`` are bipartite-isomorphic (polarity-aware)."""
    g_pred, _ = _build_bipartite_graph(pred_ir)
    g_gt, _ = _build_bipartite_graph(gt_ir)
    if g_pred.number_of_nodes() != g_gt.number_of_nodes():
        return False
    if g_pred.number_of_edges() != g_gt.number_of_edges():
        return False
    matcher = MultiGraphMatcher(
        g_pred,
        g_gt,
        node_match=_bipartite_node_match,
        edge_match=categorical_multiedge_match("slot", None),
    )
    return bool(matcher.is_isomorphic())


def _component_sort_key(comp: ComponentNode) -> tuple[float, float, str]:
    if comp.sketch_geometry is not None:
        x1, y1, x2, y2 = comp.sketch_geometry.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5, comp.refdes.lower())
    return (float(comp.schematic_layout.gx), float(comp.schematic_layout.gy), comp.refdes.lower())


def _match_components(
    pred_comps: Sequence[ComponentNode], gt_comps: Sequence[ComponentNode]
) -> tuple[dict[int, str], dict[int, str]]:
    """Pair components by exact RefDes, then bbox IoU, then type-consistent fallback."""
    pred_ids: dict[int, str] = {}
    gt_ids: dict[int, str] = {}
    used_pred: set[int] = set()
    used_gt: set[int] = set()
    next_match = 0

    # Pass 1: exact case-insensitive RefDes with matching ComponentType.
    gt_by_ref_type: dict[tuple[str, ComponentType], list[int]] = defaultdict(list)
    for g_idx, g_comp in enumerate(gt_comps):
        gt_by_ref_type[(g_comp.refdes.strip().lower(), g_comp.type)].append(g_idx)

    for p_idx, p_comp in enumerate(pred_comps):
        key = (p_comp.refdes.strip().lower(), p_comp.type)
        candidates = [g_idx for g_idx in gt_by_ref_type.get(key, ()) if g_idx not in used_gt]
        if candidates:
            g_idx = candidates[0]
            cid = f"m{next_match}"
            next_match += 1
            pred_ids[p_idx] = cid
            gt_ids[g_idx] = cid
            used_pred.add(p_idx)
            used_gt.add(g_idx)

    # Pass 2: bbox IoU fallback (same ComponentType, IoU >= 0.3).
    iou_candidates: list[tuple[float, int, int]] = []
    for p_idx, p_comp in enumerate(pred_comps):
        if p_idx in used_pred or p_comp.sketch_geometry is None:
            continue
        for g_idx, g_comp in enumerate(gt_comps):
            if g_idx in used_gt or g_comp.sketch_geometry is None or p_comp.type != g_comp.type:
                continue
            iou = bbox_iou(p_comp.sketch_geometry.bbox, g_comp.sketch_geometry.bbox)
            if iou >= _BBOX_FALLBACK_IOU_THRESH:
                iou_candidates.append((iou, p_idx, g_idx))
    iou_candidates.sort(key=lambda item: item[0], reverse=True)
    for _, p_idx, g_idx in iou_candidates:
        if p_idx in used_pred or g_idx in used_gt:
            continue
        cid = f"m{next_match}"
        next_match += 1
        pred_ids[p_idx] = cid
        gt_ids[g_idx] = cid
        used_pred.add(p_idx)
        used_gt.add(g_idx)

    # Pass 3: deterministic type-consistent fallback for remaining unmatched components.
    rem_pred_by_type: dict[ComponentType, list[int]] = defaultdict(list)
    rem_gt_by_type: dict[ComponentType, list[int]] = defaultdict(list)
    for p_idx, p_comp in enumerate(pred_comps):
        if p_idx not in used_pred:
            rem_pred_by_type[p_comp.type].append(p_idx)
    for g_idx, g_comp in enumerate(gt_comps):
        if g_idx not in used_gt:
            rem_gt_by_type[g_comp.type].append(g_idx)

    for comp_type, p_list in rem_pred_by_type.items():
        g_list = rem_gt_by_type.get(comp_type, [])
        if not g_list:
            continue
        p_sorted = sorted(p_list, key=lambda idx: _component_sort_key(pred_comps[idx]))
        g_sorted = sorted(g_list, key=lambda idx: _component_sort_key(gt_comps[idx]))
        for p_idx, g_idx in zip(p_sorted, g_sorted, strict=False):
            cid = f"m{next_match}"
            next_match += 1
            pred_ids[p_idx] = cid
            gt_ids[g_idx] = cid
            used_pred.add(p_idx)
            used_gt.add(g_idx)

    for p_idx in range(len(pred_comps)):
        if p_idx not in pred_ids:
            pred_ids[p_idx] = f"pred_only_{p_idx}"
    for g_idx in range(len(gt_comps)):
        if g_idx not in gt_ids:
            gt_ids[g_idx] = f"gt_only_{g_idx}"

    return pred_ids, gt_ids


def _build_terminal_pairs(
    comps: Sequence[ComponentNode], comp_ids: dict[int, str]
) -> Counter[tuple[tuple[str, str], tuple[str, str]]]:
    net_terminals: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for idx, comp in enumerate(comps):
        cid = comp_ids[idx]
        polarized = REGISTRY[comp.type].polarized
        for pin in comp.pins:
            if not _is_bound_net(pin.net_id):
                continue
            assert pin.net_id is not None
            term = (cid, pin.slot if polarized else "pin")
            net_terminals[pin.net_id].append(term)

    pairs: Counter[tuple[tuple[str, str], tuple[str, str]]] = Counter()
    for terms in net_terminals.values():
        n = len(terms)
        for i in range(n):
            for j in range(i + 1, n):
                pair = (terms[i], terms[j]) if terms[i] <= terms[j] else (terms[j], terms[i])
                pairs[pair] += 1
    return pairs


def compute_terminal_pair_prf1(pred_ir: CircuitIR, gt_ir: CircuitIR) -> dict[str, float]:
    """Compute Wang (2026) unordered terminal-pair P/R/F1, edit count, and NED."""
    pred_comps = [c for c in pred_ir.components if c.type not in ANNOTATION_TYPES]
    gt_comps = [c for c in gt_ir.components if c.type not in ANNOTATION_TYPES]
    pred_ids, gt_ids = _match_components(pred_comps, gt_comps)

    pred_pairs = _build_terminal_pairs(pred_comps, pred_ids)
    gt_pairs = _build_terminal_pairs(gt_comps, gt_ids)

    tp = sum((pred_pairs & gt_pairs).values())
    fp = sum((pred_pairs - gt_pairs).values())
    fn = sum((gt_pairs - pred_pairs).values())
    total_pred = tp + fp
    total_gt = tp + fn

    if total_pred == 0 and total_gt == 0:
        precision = 1.0
        recall = 1.0
        f1 = 1.0
        ned = 0.0
    else:
        precision = tp / float(total_pred) if total_pred > 0 else 0.0
        recall = tp / float(total_gt) if total_gt > 0 else 0.0
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0.0
            else 0.0
        )
        ned = (fp + fn) / float(total_pred + total_gt)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "edit_count": float(fp + fn),
        "ned": float(ned),
    }


def _remap_dict_keys(
    data: dict[str, Any], net_mapping: dict[str, str] | None
) -> dict[str, Any] | None:
    if net_mapping is None:
        return dict(data)
    remapped: dict[str, Any] = {}
    for key, value in data.items():
        mapped_key = net_mapping.get(key, key)
        if mapped_key in remapped:
            return None
        remapped[mapped_key] = value
    return remapped


def compare_dc_op(
    pred: DcOpResult,
    gt: DcOpResult,
    rel_tol: float,
    net_mapping: dict[str, str] | None = None,
    component_mapping: dict[str, str] | None = None,
    unpolarized_refdes: set[str] | frozenset[str] | None = None,
) -> bool:
    """Compare mapped DC operating-point node voltages and branch currents."""
    if not math.isfinite(rel_tol) or rel_tol < 0.0:
        raise ValueError(f"rel_tol must be finite and >= 0, got {rel_tol!r}.")
    if not gt.node_voltages and not gt.branch_currents:
        return False

    pred_voltages = _remap_dict_keys(pred.node_voltages, net_mapping)
    if pred_voltages is None:
        return False
    if set(pred_voltages.keys()) != set(gt.node_voltages.keys()):
        return False

    for net_id, gt_v in gt.node_voltages.items():
        pred_v = pred_voltages[net_id]
        if not (math.isfinite(pred_v) and math.isfinite(gt_v)):
            return False
        if not math.isclose(pred_v, gt_v, rel_tol=rel_tol, abs_tol=_DC_ABS_TOL):
            return False

    pred_currents = _remap_dict_keys(pred.branch_currents, component_mapping)
    if pred_currents is None:
        return False
    if set(pred_currents.keys()) != set(gt.branch_currents.keys()):
        return False
    for refdes, gt_i in gt.branch_currents.items():
        pred_i = pred_currents[refdes]
        if not (math.isfinite(pred_i) and math.isfinite(gt_i)):
            return False
        cmp_pred = abs(pred_i) if (unpolarized_refdes and refdes in unpolarized_refdes) else pred_i
        cmp_gt = abs(gt_i) if (unpolarized_refdes and refdes in unpolarized_refdes) else gt_i
        if not math.isclose(cmp_pred, cmp_gt, rel_tol=rel_tol, abs_tol=_DC_ABS_TOL):
            return False

    return True


def _wrap_phase_diff_deg(a_deg: float, b_deg: float) -> float:
    return (a_deg - b_deg + 180.0) % 360.0 - 180.0


def compare_ac_sweep(
    pred: AcSweepResult,
    gt: AcSweepResult,
    rel_tol: float,
    allow_180_phase_flip: bool,
    net_mapping: dict[str, str] | None = None,
) -> bool:
    """Compare mapped AC node magnitudes (linear) and global-shift-checked wrapped phases."""
    if not math.isfinite(rel_tol) or rel_tol < 0.0:
        raise ValueError(f"rel_tol must be finite and >= 0, got {rel_tol!r}.")

    if not gt.freq_hz or len(pred.freq_hz) != len(gt.freq_hz):
        return False
    for pf, gf in zip(pred.freq_hz, gt.freq_hz, strict=True):
        if not (math.isfinite(pf) and math.isfinite(gf)):
            return False
        if not math.isclose(pf, gf, rel_tol=_FREQ_REL_TOL, abs_tol=_FREQ_ABS_TOL):
            return False

    pred_traces = _remap_dict_keys(pred.node_traces, net_mapping)
    if pred_traces is None:
        return False
    if not gt.node_traces or set(pred_traces.keys()) != set(gt.node_traces.keys()):
        return False

    n_freq = len(gt.freq_hz)
    phase_pairs: list[tuple[float, float]] = []
    for net_id, gt_trace in gt.node_traces.items():
        pred_trace = pred_traces[net_id]
        if (
            len(pred_trace.mag_db) != n_freq
            or len(gt_trace.mag_db) != n_freq
            or len(pred_trace.phase_deg) != n_freq
            or len(gt_trace.phase_deg) != n_freq
        ):
            return False
        for p_db, g_db, p_ph, g_ph in zip(
            pred_trace.mag_db,
            gt_trace.mag_db,
            pred_trace.phase_deg,
            gt_trace.phase_deg,
            strict=True,
        ):
            if not (
                math.isfinite(p_db)
                and math.isfinite(g_db)
                and math.isfinite(p_ph)
                and math.isfinite(g_ph)
            ):
                return False
            try:
                p_mag = 10.0 ** (p_db / 20.0)
                g_mag = 10.0 ** (g_db / 20.0)
            except OverflowError:
                return False
            if not (math.isfinite(p_mag) and math.isfinite(g_mag)):
                return False
            if not math.isclose(p_mag, g_mag, rel_tol=rel_tol, abs_tol=_AC_MAG_ABS_TOL):
                return False
            if max(p_mag, g_mag) >= _AC_PHASE_ZERO_MAG_FLOOR:
                phase_pairs.append((p_ph, g_ph))

    phase_tol_deg = max(1.0, 2.0 * math.degrees(rel_tol))
    candidate_shifts = (0.0, 180.0) if allow_180_phase_flip else (0.0,)
    for shift in candidate_shifts:
        if all(
            abs(_wrap_phase_diff_deg(p_ph - shift, g_ph)) <= phase_tol_deg
            for p_ph, g_ph in phase_pairs
        ):
            return True
    return False
