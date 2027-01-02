"""Occlusion-First Wire CC-Guided Topology Builder & Crossing Disambiguation.

Implements Wang et al. (2026) Algorithm 4 combined with the IEEE / LTspice
Dot-Required wire-crossing convention:
- Plain 4-way ``+`` crossings without a solder dot (and explicit ``crossover``
  detections) are treated as non-connected crossings paired via 180-degree
  straight-through alignment (``"180deg"``) or SINA 2026 two-pass modified CCL
  (``"twopass"``). ``"off"`` skips crossover clearing for controlled ablation.
- Explicit ``junction`` detections keep intersecting branches electrically merged.
- Unmarked degree-4 skeleton branch clusters synthesize implicit crossover boxes
  and emit non-blocking ``AMBIGUOUS_CROSSING`` warnings with bounding boxes.
"""

from __future__ import annotations

import colorsys
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from sklearn.cluster import DBSCAN

from ink2sim.domain.ir import (
    CircuitIR,
    ComponentNode,
    ErcDiagnostic,
    NetNode,
    PinBinding,
    SchematicPlacement,
    SketchGeometry,
)
from ink2sim.domain.layout import snap_sketch_to_schematic_grid
from ink2sim.domain.registry import REGISTRY, ComponentType
from ink2sim.ports.stages import RawDetection, WireMaskResult

CrossingMode = Literal["180deg", "twopass", "off"]
BBox = tuple[float, float, float, float]

_VALID_CROSSING_MODES: frozenset[str] = frozenset({"180deg", "twopass", "off"})
_STRUCTURAL_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.TEXT, ComponentType.JUNCTION, ComponentType.CROSSOVER}
)
_NBR_KERNEL = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
_ONES_3X3 = np.ones((3, 3), dtype=np.uint8)
_ELLIPSE_3X3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_PORT_PRESERVE_RADIUS = 6
_REF_COMPONENT_SIZE_PX = 72.0
_SCALE_RATIO_MIN = 0.5
_SCALE_RATIO_MAX = 2.5
_SELF_SHORT_PENALTY_FACTOR = 1.5
_BOX_INSET_RATIO = 0.10
_CROSSOVER_COLLAR_PX = 8
_CROSSOVER_COS_THRESHOLD = -0.7
_CROSSOVER_KPT_COS_THRESHOLD = -0.25
_BRIDGE_ENDPOINT_COS_THRESHOLD = 0.85
_BRIDGE_OPPOSING_TANGENT_COS_THRESHOLD = 0.7
_BRIDGE_CROSSOVER_EXCLUDE_MARGIN_PX = 5.0
_BRANCH_CLUSTER_EPS_PX = 8.0
_EXPLICIT_BOX_OVERLAP_MARGIN_PX = 4.0
_DBSCAN_NODE_EPS_PX = 6.0
_TANGENT_WALK_STEPS = 8


class _UnionFind:
    """Disjoint-set union with path compression and union by rank."""

    def __init__(self, n: int) -> None:
        self._parent = list(range(n))
        self._rank = [0] * n

    def find(self, x: int) -> int:
        parent = self._parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1
        return True


@dataclass(frozen=True)
class _BranchExit:
    """Single wire branch exiting a cleared crossover box collar."""

    cc_id: int
    unit_dir: tuple[float, float]
    inner_anchor: tuple[int, int]


@dataclass(frozen=True)
class _SkeletonEndpoint:
    """Degree-1 skeleton endpoint with outward unit tangent pointing into free space."""

    x: int
    y: int
    cc_id: int
    unit_tangent: tuple[float, float]


@dataclass(frozen=True)
class _PinRef:
    """Tracks a pin's component index, slot index, coordinate, and snapped raw CC ID."""

    comp_idx: int
    pin_idx: int
    coord: tuple[float, float] | None
    snapped_cc_id: int | None = None
    snapped_xy: tuple[int, int] | None = None


def _is_valid_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_nonneg(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and float(value) >= 0.0
    )


def _clip_box(bbox: BBox, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    ix1 = max(0, min(width, int(math.floor(min(x1, x2)))))
    iy1 = max(0, min(height, int(math.floor(min(y1, y2)))))
    ix2 = max(0, min(width, int(math.ceil(max(x1, x2)))))
    iy2 = max(0, min(height, int(math.ceil(max(y1, y2)))))
    return ix1, iy1, ix2, iy2


def _boxes_overlap(a: BBox, b: BBox, margin: float = 0.0) -> bool:
    ax1, ay1, ax2, ay2 = min(a[0], a[2]), min(a[1], a[3]), max(a[0], a[2]), max(a[1], a[3])
    bx1 = min(b[0], b[2]) - margin
    by1 = min(b[1], b[3]) - margin
    bx2 = max(b[0], b[2]) + margin
    by2 = max(b[1], b[3]) + margin
    return ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1


def _point_in_box(x: float, y: float, box: BBox, margin: float = 0.0) -> bool:
    bx1 = min(box[0], box[2]) - margin
    by1 = min(box[1], box[3]) - margin
    bx2 = max(box[0], box[2]) + margin
    by2 = max(box[1], box[3]) + margin
    return bx1 <= x <= bx2 and by1 <= y <= by2


def _segment_intersects_box(
    p1: tuple[float, float], p2: tuple[float, float], box: BBox
) -> bool:
    """Return True if closed segment ``p1-p2`` intersects axis-aligned ``box`` (Liang-Barsky)."""
    bx1 = min(box[0], box[2])
    by1 = min(box[1], box[3])
    bx2 = max(box[0], box[2])
    by2 = max(box[1], box[3])
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1 - bx1), (dx, bx2 - x1), (-dy, y1 - by1), (dy, by2 - y1)):
        if p == 0.0:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _refdes_prefix(comp_type: ComponentType) -> str:
    spice_prefix = REGISTRY[comp_type].spice_prefix
    if spice_prefix is not None:
        return spice_prefix
    if comp_type == ComponentType.GND:
        return "G"
    return "U"


def _infer_fallback_ports(bbox: BBox, pin_count: int) -> list[tuple[float, float]]:
    if pin_count <= 0:
        return []
    x1, y1, x2, y2 = min(bbox[0], bbox[2]), min(bbox[1], bbox[3]), max(bbox[0], bbox[2]), max(
        bbox[1], bbox[3]
    )
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    if pin_count == 1:
        return [(cx, y1)]
    if pin_count == 2:
        if (x2 - x1) >= (y2 - y1):
            return [(x1, cy), (x2, cy)]
        return [(cx, y1), (cx, y2)]
    return [(cx, cy)] * pin_count


def _extract_ports_for_detection(
    det: RawDetection, pin_count: int
) -> tuple[list[tuple[float, float]], list[tuple[float, float] | None]]:
    """Return ``(sketch_port_coords, per_slot_coords)`` preserving slot order."""
    if not det.keypoints:
        inferred = _infer_fallback_ports(det.bbox, pin_count)
        return list(inferred), list(inferred)

    visible_ports = [(float(kx), float(ky)) for kx, ky, vis in det.keypoints if vis > 0]
    per_slot: list[tuple[float, float] | None] = []
    for idx in range(pin_count):
        if idx < len(det.keypoints) and det.keypoints[idx][2] > 0:
            kx, ky, _ = det.keypoints[idx]
            per_slot.append((float(kx), float(ky)))
        else:
            per_slot.append(None)
    return visible_ports, per_slot


def _compute_component_scale_ratio(component_dets: list[RawDetection]) -> float:
    """Estimate drawing scale relative to the 72px reference component length."""
    sizes = [
        max(abs(det.bbox[2] - det.bbox[0]), abs(det.bbox[3] - det.bbox[1]))
        for det in component_dets
        if det.type not in (ComponentType.GND, ComponentType.UNSUPPORTED_SYMBOL)
    ]
    if not sizes:
        sizes = [
            max(abs(det.bbox[2] - det.bbox[0]), abs(det.bbox[3] - det.bbox[1]))
            for det in component_dets
        ]
    positive = [s for s in sizes if math.isfinite(s) and s > 0.0]
    if not positive:
        return 1.0
    ratio = float(np.median(positive)) / _REF_COMPONENT_SIZE_PX
    return float(np.clip(ratio, _SCALE_RATIO_MIN, _SCALE_RATIO_MAX))


def _suppress_occlusions(
    binary_mask: np.ndarray,
    component_dets: list[RawDetection],
    text_dets: list[RawDetection],
    *,
    port_preserve_radius: int = _PORT_PRESERVE_RADIUS,
) -> np.ndarray:
    """Apply Occlusion-First masking: component interiors (port-preserved) + full text boxes."""
    height, width = binary_mask.shape
    suppressed = binary_mask.copy()

    # 1. Zero out inset interior of every component box (including unsupported_symbol).
    for det in component_dets:
        x1, y1, x2, y2 = det.bbox
        bw = max(0.0, abs(x2 - x1))
        bh = max(0.0, abs(y2 - y1))
        min_x, max_x = min(x1, x2), max(x1, x2)
        min_y, max_y = min(y1, y2), max(y1, y2)
        ix1, iy1, ix2, iy2 = _clip_box(
            (
                min_x + _BOX_INSET_RATIO * bw,
                min_y + _BOX_INSET_RATIO * bh,
                max_x - _BOX_INSET_RATIO * bw,
                max_y - _BOX_INSET_RATIO * bh,
            ),
            width,
            height,
        )
        if ix2 > ix1 and iy2 > iy1:
            suppressed[iy1:iy2, ix1:ix2] = False

    # 2. Restore small circles around visible port keypoints of simulatable components.
    preserve_mask = np.zeros((height, width), dtype=np.uint8)
    for det in component_dets:
        spec = REGISTRY[det.type]
        if len(spec.pin_slots) == 0:
            continue
        visible_ports, _ = _extract_ports_for_detection(det, len(spec.pin_slots))
        for px, py in visible_ports:
            cx, cy = int(round(px)), int(round(py))
            if 0 <= cx < width and 0 <= cy < height:
                cv2.circle(preserve_mask, (cx, cy), port_preserve_radius, 1, thickness=-1)
    suppressed |= binary_mask & (preserve_mask > 0)

    # 3. Zero out all OCR text boxes completely (no inset, never restore text strokes).
    for det in text_dets:
        tx1, ty1, tx2, ty2 = _clip_box(det.bbox, width, height)
        if tx2 > tx1 and ty2 > ty1:
            suppressed[ty1:ty2, tx1:tx2] = False

    # 4. Light 3x3 elliptical closing BEFORE crossover clearing to avoid bridging crossings.
    closed = cv2.morphologyEx(
        suppressed.astype(np.uint8) * 255, cv2.MORPH_CLOSE, _ELLIPSE_3X3, iterations=1
    )
    return np.ascontiguousarray(closed > 0, dtype=bool)


def _neighbor_count(skel_bool: np.ndarray) -> np.ndarray:
    skel_u8 = skel_bool.astype(np.uint8)
    nbrs = cv2.filter2D(skel_u8, -1, _NBR_KERNEL, borderType=cv2.BORDER_CONSTANT)
    return nbrs


def _count_exiting_branches(
    mask: np.ndarray, cx: float, cy: float, r_in: int, r_out: int
) -> int:
    """Count distinct wire branches exiting a square hole around ``(cx, cy)``."""
    height, width = mask.shape
    icx, icy = int(round(cx)), int(round(cy))
    rx1 = max(0, icx - r_out)
    ry1 = max(0, icy - r_out)
    rx2 = min(width, icx + r_out + 1)
    ry2 = min(height, icy + r_out + 1)
    if rx2 <= rx1 or ry2 <= ry1:
        return 0

    ix1 = max(rx1, icx - r_in)
    iy1 = max(ry1, icy - r_in)
    ix2 = min(rx2, icx + r_in + 1)
    iy2 = min(ry2, icy + r_in + 1)

    roi = mask[ry1:ry2, rx1:rx2].copy()
    inner_local = np.zeros(roi.shape, dtype=np.uint8)
    if ix2 > ix1 and iy2 > iy1:
        inner_local[iy1 - ry1 : iy2 - ry1, ix1 - rx1 : ix2 - rx1] = 1
        roi[inner_local > 0] = False

    if not np.any(roi) or not np.any(inner_local):
        return 0

    touch_band = (cv2.dilate(inner_local, _ONES_3X3) > 0) & (inner_local == 0)
    num_c, c_labels, c_stats, _ = cv2.connectedComponentsWithStats(
        roi.astype(np.uint8), connectivity=8
    )
    count = 0
    for cid in range(1, num_c):
        if int(c_stats[cid, cv2.CC_STAT_AREA]) < 2:
            continue
        if np.any((c_labels == cid) & touch_band):
            count += 1
    return count


def _detect_unmarked_crossings(
    suppressed: np.ndarray,
    junction_boxes: list[BBox],
    crossover_boxes: list[BBox],
) -> tuple[list[BBox], list[ErcDiagnostic]]:
    """Detect unmarked degree->=4 skeleton clusters and emit ``AMBIGUOUS_CROSSING`` warnings."""
    height, width = suppressed.shape
    if not np.any(suppressed):
        return [], []

    skel = skeletonize(suppressed)
    nbrs = _neighbor_count(skel)
    branch_yx = np.argwhere(skel & (nbrs >= 3))
    if len(branch_yx) == 0:
        return [], []

    cluster_labels = DBSCAN(eps=_BRANCH_CLUSTER_EPS_PX, min_samples=1).fit_predict(branch_yx)
    explicit_boxes = junction_boxes + crossover_boxes

    implicit_boxes: list[BBox] = []
    diagnostics: list[ErcDiagnostic] = []
    for lbl in sorted(set(int(v) for v in cluster_labels)):
        pts = branch_yx[cluster_labels == lbl]
        cy = float(pts[:, 0].mean())
        cx = float(pts[:, 1].mean())
        max_r = float(np.hypot(pts[:, 0] - cy, pts[:, 1] - cx).max())
        cluster_bbox: BBox = (
            float(pts[:, 1].min()),
            float(pts[:, 0].min()),
            float(pts[:, 1].max()) + 1.0,
            float(pts[:, 0].max()) + 1.0,
        )

        if any(
            _boxes_overlap(cluster_bbox, exp, margin=_EXPLICIT_BOX_OVERLAP_MARGIN_PX)
            for exp in explicit_boxes
        ):
            continue

        r_in = max(8, int(math.ceil(max_r + 6.0)))
        r_out = r_in + 6
        branch_count = _count_exiting_branches(suppressed, cx, cy, r_in=r_in, r_out=r_out)
        if branch_count < 4:
            continue

        half = float(r_in + 2)
        syn_box: BBox = (
            max(0.0, cx - half),
            max(0.0, cy - half),
            min(float(width), cx + half),
            min(float(height), cy + half),
        )
        if any(_boxes_overlap(syn_box, existing) for existing in implicit_boxes):
            continue

        implicit_boxes.append(syn_box)
        diagnostics.append(
            ErcDiagnostic(
                code="AMBIGUOUS_CROSSING",
                severity="warning",
                message=(
                    f"Unmarked {branch_count}-branch wire crossing at ({cx:.1f}, {cy:.1f}); "
                    "defaulted to non-connected crossover per IEEE Dot-Required rule."
                ),
                bbox=syn_box,
            )
        )

    return implicit_boxes, diagnostics


def _extract_crossing_branches(
    cc_mask: np.ndarray,
    cc_labels: np.ndarray,
    box: BBox,
) -> list[_BranchExit]:
    """Collect entering wire branches and outward unit vectors around a cleared crossover box."""
    height, width = cc_mask.shape
    x1, y1, x2, y2 = _clip_box(box, width, height)
    if x2 <= x1 or y2 <= y1:
        return []

    cx1 = max(0, x1 - _CROSSOVER_COLLAR_PX)
    cy1 = max(0, y1 - _CROSSOVER_COLLAR_PX)
    cx2 = min(width, x2 + _CROSSOVER_COLLAR_PX)
    cy2 = min(height, y2 + _CROSSOVER_COLLAR_PX)

    collar = cc_mask[cy1:cy2, cx1:cx2]
    if not np.any(collar):
        return []

    inner_local = np.zeros(collar.shape, dtype=np.uint8)
    inner_local[y1 - cy1 : y2 - cy1, x1 - cx1 : x2 - cx1] = 1
    rim_band = (cv2.dilate(inner_local, _ONES_3X3) > 0) & (inner_local == 0)

    box_cx = (x1 + x2 - 1) / 2.0
    box_cy = (y1 + y2 - 1) / 2.0

    num_c, c_labels, c_stats, _ = cv2.connectedComponentsWithStats(
        collar.astype(np.uint8), connectivity=8
    )
    branches: list[_BranchExit] = []
    for cid in range(1, num_c):
        if int(c_stats[cid, cv2.CC_STAT_AREA]) < 2:
            continue
        comp_mask = c_labels == cid
        rim_yx = np.argwhere(comp_mask & rim_band)
        if len(rim_yx) == 0:
            continue

        # Select an actual foreground pixel closest to the rim centroid as the anchor.
        rim_cy = float(rim_yx[:, 0].mean())
        rim_cx = float(rim_yx[:, 1].mean())
        d2 = (rim_yx[:, 0] - rim_cy) ** 2 + (rim_yx[:, 1] - rim_cx) ** 2
        best_idx = int(np.argmin(d2))
        anchor_y = cy1 + int(rim_yx[best_idx, 0])
        anchor_x = cx1 + int(rim_yx[best_idx, 1])
        global_cc_id = int(cc_labels[anchor_y, anchor_x])
        if global_cc_id == 0:
            continue

        all_yx = np.argwhere(comp_mask)
        gx = all_yx[:, 1].astype(np.float64) + float(cx1)
        gy = all_yx[:, 0].astype(np.float64) + float(cy1)

        # Compute outward branch direction from near-rim pixels to outer-collar pixels so
        # off-center boxes and hop-arc bridges retain accurate exit tangents.
        cheb_x = np.maximum(np.maximum(float(x1) - gx, 0.0), gx - float(x2 - 1))
        cheb_y = np.maximum(np.maximum(float(y1) - gy, 0.0), gy - float(y2 - 1))
        cheb = np.maximum(cheb_x, cheb_y)
        near_mask = cheb <= 2.0
        far_mask = cheb > 2.0

        vx, vy = 0.0, 0.0
        if np.any(near_mask) and np.any(far_mask):
            vx = float(gx[far_mask].mean() - gx[near_mask].mean())
            vy = float(gy[far_mask].mean() - gy[near_mask].mean())
        if math.hypot(vx, vy) < 1.0:
            vx = float(gx.mean() - box_cx)
            vy = float(gy.mean() - box_cy)
        norm = math.hypot(vx, vy)
        if norm < 1e-6:
            continue

        branches.append(
            _BranchExit(
                cc_id=global_cc_id,
                unit_dir=(vx / norm, vy / norm),
                inner_anchor=(anchor_x, anchor_y),
            )
        )
    return branches


def _pair_opposite_branches(
    branches: list[_BranchExit],
) -> list[tuple[_BranchExit, _BranchExit]]:
    """Greedily match disjoint branch pairs closest to 180° (``dot < -0.7``)."""
    candidates: list[tuple[float, int, int]] = []
    for i in range(len(branches)):
        ux_i, uy_i = branches[i].unit_dir
        for j in range(i + 1, len(branches)):
            ux_j, uy_j = branches[j].unit_dir
            dot = ux_i * ux_j + uy_i * uy_j
            if dot < _CROSSOVER_COS_THRESHOLD:
                candidates.append((dot, i, j))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    used: set[int] = set()
    pairs: list[tuple[_BranchExit, _BranchExit]] = []
    for _, i, j in candidates:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        pairs.append((branches[i], branches[j]))
    return pairs


def _pair_branches_with_keypoints(
    branches: list[_BranchExit],
    keypoints: list[tuple[float, float, int]],
    box: BBox,
) -> list[tuple[_BranchExit, _BranchExit]]:
    """Fuse ``[a0, a1, b0, b1]`` crossover keypoints with collar exit vectors."""
    if len(branches) < 2 or len(keypoints) < 4:
        return _pair_opposite_branches(branches)

    bw = abs(box[2] - box[0])
    bh = abs(box[3] - box[1])
    max_match_dist = max(bw, bh) * 0.75 + 14.0

    used: set[int] = set()
    pairs: list[tuple[_BranchExit, _BranchExit]] = []

    for kp_a, kp_b in ((keypoints[0], keypoints[1]), (keypoints[2], keypoints[3])):
        if kp_a[2] <= 0 or kp_b[2] <= 0:
            continue
        best_i: int | None = None
        best_di = max_match_dist
        for idx, br in enumerate(branches):
            if idx in used:
                continue
            d = math.hypot(br.inner_anchor[0] - kp_a[0], br.inner_anchor[1] - kp_a[1])
            if d <= best_di:
                best_di = d
                best_i = idx
        if best_i is None:
            continue

        best_j: int | None = None
        best_dj = max_match_dist
        for idx, br in enumerate(branches):
            if idx in used or idx == best_i:
                continue
            d = math.hypot(br.inner_anchor[0] - kp_b[0], br.inner_anchor[1] - kp_b[1])
            if d <= best_dj:
                best_dj = d
                best_j = idx
        if best_j is None:
            continue

        ux_i, uy_i = branches[best_i].unit_dir
        ux_j, uy_j = branches[best_j].unit_dir
        dot = ux_i * ux_j + uy_i * uy_j
        if dot < _CROSSOVER_KPT_COS_THRESHOLD:
            used.add(best_i)
            used.add(best_j)
            pairs.append((branches[best_i], branches[best_j]))

    remaining = [br for idx, br in enumerate(branches) if idx not in used]
    if len(remaining) >= 2:
        pairs.extend(_pair_opposite_branches(remaining))
    return pairs


def _resolve_twopass_ccl(
    cc_mask: np.ndarray,
    base_labels: np.ndarray,
    num_base_labels: int,
    per_box_pairs: list[list[tuple[_BranchExit, _BranchExit]]],
    uf: _UnionFind,
) -> None:
    """Run SINA 2026 two-pass modified CCL bridging opposite pairs one pass at a time."""
    if num_base_labels <= 1:
        return

    pass1_mask = cc_mask.astype(np.uint8)
    pass2_mask = cc_mask.astype(np.uint8)
    for pairs in per_box_pairs:
        for pair_idx, (a, b) in enumerate(pairs):
            target = pass1_mask if pair_idx % 2 == 0 else pass2_mask
            cv2.line(target, a.inner_anchor, b.inner_anchor, 1, thickness=1)

    _, labels_p1 = cv2.connectedComponents(pass1_mask, connectivity=8)
    _, labels_p2 = cv2.connectedComponents(pass2_mask, connectivity=8)

    # Locate one representative pixel per base CC (every pixel of a base CC stays connected
    # in both pass masks, so one sample per CC captures its exact pass-1 / pass-2 labels).
    flat_base = base_labels.ravel()
    nz_indices = np.flatnonzero(flat_base)
    if len(nz_indices) == 0:
        return
    nz_labels = flat_base[nz_indices]
    order = np.argsort(nz_labels, kind="mergesort")
    sorted_labels = nz_labels[order]
    _, first_pos = np.unique(sorted_labels, return_index=True)
    rep_flat_idx = nz_indices[order[first_pos]]
    rep_cc_ids = sorted_labels[first_pos]

    for pass_labels in (labels_p1, labels_p2):
        flat_pass = pass_labels.ravel()
        groups: dict[int, int] = {}
        for cc_id, fidx in zip(rep_cc_ids, rep_flat_idx):
            pass_id = int(flat_pass[fidx])
            if pass_id == 0:
                continue
            prev_cc = groups.get(pass_id)
            cid = int(cc_id)
            if prev_cc is None:
                groups[pass_id] = cid
            else:
                uf.union(prev_cc, cid)


def _walk_outward_tangent(
    skel: np.ndarray,
    nbrs: np.ndarray,
    cc_labels: np.ndarray,
    start_x: int,
    start_y: int,
    cc_id: int,
) -> tuple[float, float] | None:
    """Walk up to ``_TANGENT_WALK_STEPS`` along the CC skeleton to estimate outward tangent."""
    height, width = skel.shape
    visited: set[tuple[int, int]] = {(start_x, start_y)}
    cur_x, cur_y = start_x, start_y

    for _ in range(_TANGENT_WALK_STEPS):
        next_candidates: list[tuple[int, int]] = []
        for dy in (-1, 0, 1):
            ny = cur_y + dy
            if not (0 <= ny < height):
                continue
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx = cur_x + dx
                if not (0 <= nx < width):
                    continue
                if (nx, ny) in visited:
                    continue
                if skel[ny, nx] and int(cc_labels[ny, nx]) == cc_id:
                    next_candidates.append((nx, ny))
        if not next_candidates:
            break
        # Prefer axial step if multiple 8-neighbors appear along a staircase.
        next_candidates.sort(key=lambda pt: abs(pt[0] - cur_x) + abs(pt[1] - cur_y))
        nxt_x, nxt_y = next_candidates[0]
        visited.add((nxt_x, nxt_y))
        cur_x, cur_y = nxt_x, nxt_y
        if int(nbrs[cur_y, cur_x]) >= 3:
            break

    vx = float(start_x - cur_x)
    vy = float(start_y - cur_y)
    norm = math.hypot(vx, vy)
    if norm < 1.0:
        return None
    return (vx / norm, vy / norm)


def _heal_inter_cc_bridges(
    cc_skel: np.ndarray,
    nbrs: np.ndarray,
    cc_labels: np.ndarray,
    component_boxes: list[BBox],
    crossover_boxes: list[BBox],
    skip_crossover_filter: bool,
    bridge_radius_px: float,
    uf: _UnionFind,
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Union facing collinear degree-1 endpoints of distinct CCs within ``bridge_radius_px``."""
    if bridge_radius_px <= 0.0:
        return []

    ep_yx = np.argwhere(cc_skel & (nbrs == 1))
    if len(ep_yx) < 2:
        return []

    blocked_boxes = component_boxes + ([] if skip_crossover_filter else crossover_boxes)

    endpoints: list[_SkeletonEndpoint] = []
    for ey_raw, ex_raw in ep_yx:
        ey, ex = int(ey_raw), int(ex_raw)
        if not skip_crossover_filter and any(
            _point_in_box(ex, ey, box, margin=_BRIDGE_CROSSOVER_EXCLUDE_MARGIN_PX)
            for box in crossover_boxes
        ):
            continue
        cc_id = int(cc_labels[ey, ex])
        if cc_id == 0:
            continue
        tangent = _walk_outward_tangent(cc_skel, nbrs, cc_labels, ex, ey, cc_id)
        if tangent is None:
            continue
        endpoints.append(_SkeletonEndpoint(x=ex, y=ey, cc_id=cc_id, unit_tangent=tangent))

    if len(endpoints) < 2:
        return []

    coords = np.array([(ep.x, ep.y) for ep in endpoints], dtype=np.float64)
    tree = cKDTree(coords)
    raw_pairs = tree.query_pairs(r=bridge_radius_px)
    if not raw_pairs:
        return []

    candidates: list[tuple[float, int, int]] = []
    for i, j in raw_pairs:
        ei = endpoints[i]
        ej = endpoints[j]
        if ei.cc_id == ej.cc_id:
            continue
        dx = float(ej.x - ei.x)
        dy = float(ej.y - ei.y)
        dist = math.hypot(dx, dy)
        if dist <= 0.0 or dist > bridge_radius_px:
            continue
        vx, vy = dx / dist, dy / dist
        ti_x, ti_y = ei.unit_tangent
        tj_x, tj_y = ej.unit_tangent
        dot_i = ti_x * vx + ti_y * vy
        dot_j = tj_x * (-vx) + tj_y * (-vy)
        dot_opp = ti_x * (-tj_x) + ti_y * (-tj_y)
        if (
            dot_i > _BRIDGE_ENDPOINT_COS_THRESHOLD
            and dot_j > _BRIDGE_ENDPOINT_COS_THRESHOLD
            and dot_opp > _BRIDGE_OPPOSING_TANGENT_COS_THRESHOLD
        ):
            p1 = (float(ei.x), float(ei.y))
            p2 = (float(ej.x), float(ej.y))
            if any(_segment_intersects_box(p1, p2, box) for box in blocked_boxes):
                continue
            candidates.append((dist, i, j))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    used_endpoints: set[int] = set()
    healed: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for _, i, j in candidates:
        if i in used_endpoints or j in used_endpoints:
            continue
        ei, ej = endpoints[i], endpoints[j]
        if uf.find(ei.cc_id) == uf.find(ej.cc_id):
            continue
        uf.union(ei.cc_id, ej.cc_id)
        used_endpoints.add(i)
        used_endpoints.add(j)
        healed.append(((ei.x, ei.y), (ej.x, ej.y)))
    return healed


def _consolidate_nodes(
    cc_skel: np.ndarray,
    nbrs: np.ndarray,
    port_coords: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Consolidate skeleton endpoints, junctions, and component ports with DBSCAN."""
    pts: list[tuple[float, float]] = []
    key_yx = np.argwhere(cc_skel & ((nbrs == 1) | (nbrs >= 3)))
    for y_raw, x_raw in key_yx:
        pts.append((float(x_raw), float(y_raw)))
    pts.extend(port_coords)
    if not pts:
        return []

    arr = np.asarray(pts, dtype=np.float64)
    labels = DBSCAN(eps=_DBSCAN_NODE_EPS_PX, min_samples=1).fit_predict(arr)
    nodes: list[tuple[float, float]] = []
    for lbl in sorted(set(int(v) for v in labels)):
        cluster = arr[labels == lbl]
        nodes.append((float(cluster[:, 0].mean()), float(cluster[:, 1].mean())))
    return nodes


def _group_color(group_idx: int) -> tuple[int, int, int]:
    """Deterministic vibrant RGB color via golden-angle hue spacing."""
    hue = (group_idx * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


def _render_xray_maps(
    suppressed: np.ndarray,
    cc_labels: np.ndarray,
    uf: _UnionFind,
    components: list[ComponentNode],
    pin_refs: list[_PinRef],
    junction_boxes: list[BBox],
    explicit_crossover_boxes: list[BBox],
    implicit_crossover_boxes: list[BBox],
    crossover_links: list[tuple[tuple[int, int], tuple[int, int]]],
    healed_bridges: list[tuple[tuple[int, int], tuple[int, int]]],
    consolidated_nodes: list[tuple[float, float]],
) -> dict[str, np.ndarray]:
    """Render uint8 X-Ray debug visualizations for wire suppression, CCs, and topology."""
    height, width = suppressed.shape
    suppressed_u8 = np.ascontiguousarray(suppressed.astype(np.uint8) * 255, dtype=np.uint8)

    # Colorize connected components merged by Union-Find root.
    wire_cc_color = np.zeros((height, width, 3), dtype=np.uint8)
    max_cc = int(cc_labels.max())
    if max_cc > 0:
        lut = np.zeros((max_cc + 1, 3), dtype=np.uint8)
        root_to_color: dict[int, tuple[int, int, int]] = {}
        color_idx = 0
        for cc_id in range(1, max_cc + 1):
            root = uf.find(cc_id)
            color = root_to_color.get(root)
            if color is None:
                color = _group_color(color_idx)
                root_to_color[root] = color
                color_idx += 1
            lut[cc_id] = color
        wire_cc_color = np.ascontiguousarray(lut[cc_labels], dtype=np.uint8)

    # Build RGB topology graph overlay on dark background.
    topo = np.zeros((height, width, 3), dtype=np.uint8)
    topo[suppressed] = (90, 96, 108)

    for box in junction_boxes:
        x1, y1, x2, y2 = _clip_box(box, width, height)
        cv2.rectangle(topo, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), (40, 220, 90), 1)
    for box in explicit_crossover_boxes:
        x1, y1, x2, y2 = _clip_box(box, width, height)
        cv2.rectangle(topo, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), (0, 210, 255), 1)
    for box in implicit_crossover_boxes:
        x1, y1, x2, y2 = _clip_box(box, width, height)
        cv2.rectangle(topo, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), (255, 165, 0), 1)

    for p1, p2 in crossover_links:
        cv2.line(topo, p1, p2, (0, 230, 255), 1)
    for p1, p2 in healed_bridges:
        cv2.line(topo, p1, p2, (255, 230, 50), 2)

    for nx, ny in consolidated_nodes:
        cv2.circle(topo, (int(round(nx)), int(round(ny))), 2, (220, 220, 220), -1)

    for comp in components:
        if comp.sketch_geometry is None:
            continue
        x1, y1, x2, y2 = _clip_box(comp.sketch_geometry.bbox, width, height)
        color = (235, 70, 70) if comp.type == ComponentType.UNSUPPORTED_SYMBOL else (120, 170, 255)
        cv2.rectangle(topo, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), color, 1)
        cv2.putText(
            topo,
            comp.refdes,
            (x1, max(12, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA,
        )

    for pref in pin_refs:
        if pref.coord is None:
            continue
        px, py = int(round(pref.coord[0])), int(round(pref.coord[1]))
        net_id = components[pref.comp_idx].pins[pref.pin_idx].net_id
        if pref.snapped_xy is not None and net_id is not None:
            cv2.line(topo, (px, py), pref.snapped_xy, (70, 240, 140), 1)
            cv2.circle(topo, (px, py), 3, (70, 240, 140), -1)
            cv2.putText(
                topo,
                net_id,
                (px + 4, max(10, py - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (170, 255, 190),
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.circle(topo, (px, py), 3, (255, 80, 80), -1)

    return {
        "suppressed_wire_mask": suppressed_u8,
        "wire_cc_color": wire_cc_color,
        "topology_graph": np.ascontiguousarray(topo, dtype=np.uint8),
    }


def _best_roots_within_radius(
    coord: tuple[float, float],
    wire_yx: np.ndarray,
    wire_tree: cKDTree,
    cc_labels: np.ndarray,
    uf: _UnionFind,
    snap_radius_px: float,
) -> dict[int, tuple[float, int, tuple[int, int]]]:
    """Return ``{uf_root: (min_dist, cc_id, (wx, wy))}`` for all wire nets within radius."""
    px, py = coord
    idxs = wire_tree.query_ball_point([py, px], r=snap_radius_px)
    by_root: dict[int, tuple[float, int, tuple[int, int]]] = {}
    for raw_idx in idxs:
        wy, wx = int(wire_yx[int(raw_idx), 0]), int(wire_yx[int(raw_idx), 1])
        cc_id = int(cc_labels[wy, wx])
        if cc_id <= 0:
            continue
        root = uf.find(cc_id)
        dist = math.hypot(float(wx) - px, float(wy) - py)
        prev = by_root.get(root)
        if prev is None or dist < prev[0]:
            by_root[root] = (dist, cc_id, (wx, wy))
    return by_root


def _resolve_anti_self_short_snaps(
    *,
    pin_refs: list[_PinRef],
    wire_yx: np.ndarray,
    wire_tree: cKDTree,
    cc_labels: np.ndarray,
    uf: _UnionFind,
    snap_radius_px: float,
) -> list[_PinRef]:
    """Penalize self-shorted 2-pin snaps when a distinct reachable net exists within radius."""
    by_comp: dict[int, list[int]] = defaultdict(list)
    for ref_idx, pref in enumerate(pin_refs):
        by_comp[pref.comp_idx].append(ref_idx)

    updated = list(pin_refs)
    penalty = snap_radius_px * _SELF_SHORT_PENALTY_FACTOR

    for ref_indices in by_comp.values():
        if len(ref_indices) != 2:
            continue
        i0, i1 = ref_indices[0], ref_indices[1]
        p0, p1 = updated[i0], updated[i1]
        if (
            p0.coord is None
            or p1.coord is None
            or p0.snapped_cc_id is None
            or p1.snapped_cc_id is None
        ):
            continue
        if uf.find(p0.snapped_cc_id) != uf.find(p1.snapped_cc_id):
            continue

        roots0 = _best_roots_within_radius(
            p0.coord, wire_yx, wire_tree, cc_labels, uf, snap_radius_px
        )
        roots1 = _best_roots_within_radius(
            p1.coord, wire_yx, wire_tree, cc_labels, uf, snap_radius_px
        )
        if not roots0 or not roots1:
            continue

        best_cost = math.inf
        best_pair: tuple[
            tuple[float, int, tuple[int, int]], tuple[float, int, tuple[int, int]]
        ] | None = None
        for r0, info0 in roots0.items():
            for r1, info1 in roots1.items():
                cost = info0[0] + info1[0] + (penalty if r0 == r1 else 0.0)
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (info0, info1)
        if best_pair is None:
            continue
        (_, cc0, xy0), (_, cc1, xy1) = best_pair
        updated[i0] = _PinRef(
            comp_idx=p0.comp_idx,
            pin_idx=p0.pin_idx,
            coord=p0.coord,
            snapped_cc_id=cc0,
            snapped_xy=xy0,
        )
        updated[i1] = _PinRef(
            comp_idx=p1.comp_idx,
            pin_idx=p1.pin_idx,
            coord=p1.coord,
            snapped_cc_id=cc1,
            snapped_xy=xy1,
        )

    return updated


class WireCcTopologyBuilder:
    """Builds a structural ``CircuitIR`` from a binary wire mask and raw detections."""

    def __init__(
        self,
        crossing_mode: CrossingMode = "180deg",
        snap_radius_px: float = 22.0,
        bridge_radius_px: float = 28.0,
        scale_adaptive: bool = False,
        use_crossover_keypoints: bool = False,
    ) -> None:
        if crossing_mode not in _VALID_CROSSING_MODES:
            raise ValueError(
                f"crossing_mode must be one of {sorted(_VALID_CROSSING_MODES)}, "
                f"got {crossing_mode!r}."
            )
        if not _is_finite_nonneg(snap_radius_px):
            raise ValueError(
                f"snap_radius_px must be a finite number >= 0, got {snap_radius_px!r}."
            )
        if not _is_finite_nonneg(bridge_radius_px):
            raise ValueError(
                f"bridge_radius_px must be a finite number >= 0, got {bridge_radius_px!r}."
            )
        if not isinstance(scale_adaptive, bool):
            raise ValueError(f"scale_adaptive must be a bool, got {scale_adaptive!r}.")
        if not isinstance(use_crossover_keypoints, bool):
            raise ValueError(
                f"use_crossover_keypoints must be a bool, got {use_crossover_keypoints!r}."
            )
        self.crossing_mode: CrossingMode = crossing_mode
        self.snap_radius_px = float(snap_radius_px)
        self.bridge_radius_px = float(bridge_radius_px)
        self.scale_adaptive = scale_adaptive
        self.use_crossover_keypoints = use_crossover_keypoints
        self.last_cc_labels: np.ndarray | None = None
        self.last_cc_id_to_net_id: dict[int, str] = {}
        self.last_blocked_mask: np.ndarray | None = None
        self.last_pin_coords: dict[tuple[str, str], tuple[float, float]] = {}

    def build(
        self,
        image_size: tuple[int, int],
        wire_mask: WireMaskResult,
        detections: list[RawDetection],
    ) -> tuple[CircuitIR, dict[str, np.ndarray]]:
        """Compile wire mask and detections into a structural ``CircuitIR`` and X-Ray maps."""
        if (
            not isinstance(image_size, tuple)
            or len(image_size) != 2
            or not all(_is_valid_int(dim) and dim > 0 for dim in image_size)
        ):
            raise ValueError(
                "image_size must be a 2-tuple of positive ints (width, height), "
                f"got {image_size!r}."
            )
        width, height = image_size
        raw_mask = wire_mask.binary_mask
        if not isinstance(raw_mask, np.ndarray) or raw_mask.ndim != 2:
            raise ValueError(
                f"wire_mask.binary_mask must be a 2D numpy array, "
                f"got shape={getattr(raw_mask, 'shape', None)}."
            )
        if raw_mask.shape != (height, width):
            raise ValueError(
                f"wire_mask.binary_mask shape {raw_mask.shape} does not match "
                f"image_size (width={width}, height={height})."
            )
        binary_mask = np.ascontiguousarray(raw_mask > 0, dtype=bool)

        # Partition detections while preserving exact input order for circuit components.
        component_dets: list[RawDetection] = []
        text_dets: list[RawDetection] = []
        junction_boxes: list[BBox] = []
        explicit_crossover_boxes: list[BBox] = []
        explicit_crossover_kpts: list[list[tuple[float, float, int]]] = []
        for det in detections:
            if det.type == ComponentType.TEXT:
                text_dets.append(det)
            elif det.type == ComponentType.JUNCTION:
                junction_boxes.append(det.bbox)
            elif det.type == ComponentType.CROSSOVER:
                explicit_crossover_boxes.append(det.bbox)
                explicit_crossover_kpts.append(list(det.keypoints))
            else:
                component_dets.append(det)

        scale_ratio = (
            _compute_component_scale_ratio(component_dets) if self.scale_adaptive else 1.0
        )
        eff_preserve_r = (
            max(3, int(round(_PORT_PRESERVE_RADIUS * scale_ratio)))
            if self.scale_adaptive
            else _PORT_PRESERVE_RADIUS
        )
        eff_snap_r = self.snap_radius_px * scale_ratio
        eff_bridge_r = self.bridge_radius_px * scale_ratio

        # 1. Occlusion-First suppression (components incl. unsupported_symbol + all text boxes).
        suppressed = _suppress_occlusions(
            binary_mask,
            component_dets,
            text_dets,
            port_preserve_radius=eff_preserve_r,
        )

        # 2. Unmarked degree->=4 skeleton branch cluster detection (Review Focus #5).
        # Skipped in "off" mode so ablation never emits misleading crossover warnings or overlays.
        if self.crossing_mode != "off":
            implicit_crossover_boxes, diagnostics = _detect_unmarked_crossings(
                suppressed, junction_boxes, explicit_crossover_boxes
            )
        else:
            implicit_crossover_boxes, diagnostics = [], []
        all_crossover_boxes = explicit_crossover_boxes + implicit_crossover_boxes
        all_crossover_kpts: list[list[tuple[float, float, int]]] = explicit_crossover_kpts + [
            [] for _ in implicit_crossover_boxes
        ]

        # 3. Crossover clearing & CCL resolution ("180deg", "twopass", or "off").
        cc_mask = suppressed.copy()
        if self.crossing_mode != "off":
            for box in all_crossover_boxes:
                x1, y1, x2, y2 = _clip_box(box, width, height)
                if x2 > x1 and y2 > y1:
                    cc_mask[y1:y2, x1:x2] = False

        num_labels, cc_labels = cv2.connectedComponents(cc_mask.astype(np.uint8), connectivity=8)
        uf = _UnionFind(max(1, num_labels))
        crossover_links: list[tuple[tuple[int, int], tuple[int, int]]] = []

        if self.crossing_mode in ("180deg", "twopass") and all_crossover_boxes:
            per_box_pairs: list[list[tuple[_BranchExit, _BranchExit]]] = []
            for box, kpts in zip(all_crossover_boxes, all_crossover_kpts, strict=True):
                branches = _extract_crossing_branches(cc_mask, cc_labels, box)
                if self.use_crossover_keypoints and len(kpts) >= 4:
                    pairs = _pair_branches_with_keypoints(branches, kpts, box)
                else:
                    pairs = _pair_opposite_branches(branches)
                per_box_pairs.append(pairs)
                for a, b in pairs:
                    crossover_links.append((a.inner_anchor, b.inner_anchor))
                    if self.crossing_mode == "180deg":
                        uf.union(a.cc_id, b.cc_id)

            if self.crossing_mode == "twopass":
                _resolve_twopass_ccl(cc_mask, cc_labels, num_labels, per_box_pairs, uf)

        # 4. Short collinear inter-CC bridge healing on the post-crossover skeleton.
        cc_skel = skeletonize(cc_mask) if np.any(cc_mask) else np.zeros_like(cc_mask)
        cc_nbrs = _neighbor_count(cc_skel) if np.any(cc_skel) else np.zeros(
            cc_mask.shape, dtype=np.uint8
        )
        component_boxes = [det.bbox for det in component_dets]
        healed_bridges = _heal_inter_cc_bridges(
            cc_skel=cc_skel,
            nbrs=cc_nbrs,
            cc_labels=cc_labels,
            component_boxes=component_boxes,
            crossover_boxes=all_crossover_boxes,
            skip_crossover_filter=(self.crossing_mode == "off"),
            bridge_radius_px=eff_bridge_r,
            uf=uf,
        )

        # 5. Build provisional ComponentNodes and snap visible/fallback pins to wire CCs.
        components: list[ComponentNode] = []
        raw_pin_refs: list[_PinRef] = []
        all_port_coords: list[tuple[float, float]] = []
        prefix_counters: dict[str, int] = defaultdict(int)

        for comp_idx, det in enumerate(component_dets):
            spec = REGISTRY[det.type]
            prefix = _refdes_prefix(det.type)
            prefix_counters[prefix] += 1
            refdes = f"{prefix}{prefix_counters[prefix]}"
            port_coords, per_slot_coords = _extract_ports_for_detection(det, len(spec.pin_slots))
            all_port_coords.extend(port_coords)
            pins = [
                PinBinding(slot=slot, net_id=None, confidence=det.confidence)
                for slot in spec.pin_slots
            ]
            components.append(
                ComponentNode(
                    id=refdes,
                    type=det.type,
                    refdes=refdes,
                    sketch_geometry=SketchGeometry(
                        bbox=tuple(float(v) for v in det.bbox),  # type: ignore[arg-type]
                        port_coords=port_coords,
                        confidence=det.confidence,
                    ),
                    schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                    pins=pins,
                    provenance="detected",
                )
            )
            for pin_idx, coord in enumerate(per_slot_coords):
                raw_pin_refs.append(_PinRef(comp_idx=comp_idx, pin_idx=pin_idx, coord=coord))

        consolidated_nodes = _consolidate_nodes(cc_skel, cc_nbrs, all_port_coords)

        wire_yx = np.argwhere(cc_mask)
        pin_refs: list[_PinRef] = []
        if len(wire_yx) > 0 and eff_snap_r >= 0.0:
            wire_tree = cKDTree(wire_yx.astype(np.float64))
            for pref in raw_pin_refs:
                if pref.coord is None:
                    pin_refs.append(pref)
                    continue
                px, py = pref.coord
                dist, idx = wire_tree.query([py, px])
                if float(dist) <= eff_snap_r:
                    wy, wx = int(wire_yx[int(idx), 0]), int(wire_yx[int(idx), 1])
                    cc_id = int(cc_labels[wy, wx])
                    pin_refs.append(
                        _PinRef(
                            comp_idx=pref.comp_idx,
                            pin_idx=pref.pin_idx,
                            coord=pref.coord,
                            snapped_cc_id=cc_id if cc_id > 0 else None,
                            snapped_xy=(wx, wy) if cc_id > 0 else None,
                        )
                    )
                else:
                    pin_refs.append(pref)

            if self.scale_adaptive and eff_snap_r > 0.0:
                pin_refs = _resolve_anti_self_short_snaps(
                    pin_refs=pin_refs,
                    wire_yx=wire_yx,
                    wire_tree=wire_tree,
                    cc_labels=cc_labels,
                    uf=uf,
                    snap_radius_px=eff_snap_r,
                )
        else:
            pin_refs = raw_pin_refs

        # 6. Assemble canonical nets via Union-Find roots, merging all GND nets into "0".
        root_pins: dict[int, list[_PinRef]] = defaultdict(list)
        root_ccs: dict[int, set[int]] = defaultdict(set)
        gnd_roots: set[int] = set()
        for pref in pin_refs:
            if pref.snapped_cc_id is None:
                continue
            root = uf.find(pref.snapped_cc_id)
            root_pins[root].append(pref)
            root_ccs[root].add(pref.snapped_cc_id)
            if components[pref.comp_idx].type == ComponentType.GND:
                gnd_roots.add(root)

        root_to_net_id: dict[int, str] = {}
        nets: list[NetNode] = []
        if gnd_roots:
            gnd_ccs = sorted({cid for r in gnd_roots for cid in root_ccs[r]})
            for r in gnd_roots:
                root_to_net_id[r] = "0"
            nets.append(
                NetNode(
                    id="0",
                    is_ground=True,
                    sketch_wire_pixels_ref=f"cc:{','.join(map(str, gnd_ccs))}",
                )
            )

        non_gnd_roots = [r for r in root_pins if r not in gnd_roots]

        def _root_sort_key(root: int) -> tuple[float, float, int, int]:
            prefs = root_pins[root]
            min_y = min(p.coord[1] for p in prefs if p.coord is not None)
            min_x = min(p.coord[0] for p in prefs if p.coord is not None)
            first_comp = min(p.comp_idx for p in prefs)
            first_pin = min(p.pin_idx for p in prefs if p.comp_idx == first_comp)
            return (min_y, min_x, first_comp, first_pin)

        non_gnd_roots.sort(key=_root_sort_key)
        for net_num, root in enumerate(non_gnd_roots, start=1):
            net_id = f"N{net_num}"
            root_to_net_id[root] = net_id
            ccs = sorted(root_ccs[root])
            nets.append(
                NetNode(
                    id=net_id,
                    is_ground=False,
                    sketch_wire_pixels_ref=f"cc:{','.join(map(str, ccs))}",
                )
            )

        for pref in pin_refs:
            if pref.snapped_cc_id is None:
                continue
            root = uf.find(pref.snapped_cc_id)
            components[pref.comp_idx].pins[pref.pin_idx].net_id = root_to_net_id[root]

        ir = CircuitIR(
            image_size=(width, height),
            components=components,
            nets=nets,
            unresolved_texts=[],
            diagnostics=diagnostics,
        )
        ir = snap_sketch_to_schematic_grid(ir)

        # Record read-only topology evidence for Track R physics-guided refinement.
        cc_id_to_net_id: dict[int, str] = {}
        for cid in range(1, num_labels):
            root = uf.find(cid)
            nid = root_to_net_id.get(root)
            if nid is not None:
                cc_id_to_net_id[cid] = nid

        blocked_mask = np.zeros((height, width), dtype=bool)
        for det in component_dets:
            x1, y1, x2, y2 = det.bbox
            bw = max(0.0, abs(x2 - x1))
            bh = max(0.0, abs(y2 - y1))
            min_x, max_x = min(x1, x2), max(x1, x2)
            min_y, max_y = min(y1, y2), max(y1, y2)
            ix1, iy1, ix2, iy2 = _clip_box(
                (
                    min_x + _BOX_INSET_RATIO * bw,
                    min_y + _BOX_INSET_RATIO * bh,
                    max_x - _BOX_INSET_RATIO * bw,
                    max_y - _BOX_INSET_RATIO * bh,
                ),
                width,
                height,
            )
            if ix2 > ix1 and iy2 > iy1:
                blocked_mask[iy1:iy2, ix1:ix2] = True
        port_clear = np.zeros((height, width), dtype=np.uint8)
        for det in component_dets:
            spec = REGISTRY[det.type]
            if len(spec.pin_slots) == 0:
                continue
            visible_ports, _ = _extract_ports_for_detection(det, len(spec.pin_slots))
            for px, py in visible_ports:
                cx, cy = int(round(px)), int(round(py))
                if 0 <= cx < width and 0 <= cy < height:
                    cv2.circle(port_clear, (cx, cy), eff_preserve_r, 1, thickness=-1)
        blocked_mask &= port_clear == 0
        if self.crossing_mode != "off":
            for box in all_crossover_boxes:
                bx1, by1, bx2, by2 = _clip_box(box, width, height)
                if bx2 > bx1 and by2 > by1:
                    blocked_mask[by1:by2, bx1:bx2] = True

        pin_coords: dict[tuple[str, str], tuple[float, float]] = {}
        for comp, det in zip(components, component_dets, strict=True):
            spec = REGISTRY[det.type]
            if not spec.pin_slots:
                continue
            fallback_pts = _infer_fallback_ports(det.bbox, len(spec.pin_slots))
            for pin_idx, slot in enumerate(spec.pin_slots):
                if pin_idx < len(det.keypoints):
                    kx, ky, _ = det.keypoints[pin_idx]
                    if math.isfinite(kx) and math.isfinite(ky):
                        pin_coords[(comp.id, slot)] = (float(kx), float(ky))
                        continue
                if pin_idx < len(fallback_pts):
                    pin_coords[(comp.id, slot)] = fallback_pts[pin_idx]

        self.last_cc_labels = np.ascontiguousarray(cc_labels, dtype=np.int32)
        self.last_cc_id_to_net_id = cc_id_to_net_id
        self.last_blocked_mask = blocked_mask
        self.last_pin_coords = pin_coords

        xray_maps = _render_xray_maps(
            suppressed=suppressed,
            cc_labels=cc_labels,
            uf=uf,
            components=ir.components,
            pin_refs=pin_refs,
            junction_boxes=junction_boxes,
            explicit_crossover_boxes=explicit_crossover_boxes,
            implicit_crossover_boxes=implicit_crossover_boxes,
            crossover_links=crossover_links,
            healed_bridges=healed_bridges,
            consolidated_nodes=consolidated_nodes,
        )
        return ir, xray_maps
