"""Scale-aware 3-Constraint Hungarian text-to-component associator.

Implements PCBnet-inspired association constraints via global optimal bipartite matching:
1. Category consistency (hard-rejects contradictory explicit units and RefDes prefixes;
   rewards matching units, source AC/DC roles, and RefDes prefixes).
2. Geometric alignment (rewards horizontal/vertical alignment with the component axis).
3. Local uniqueness (separate global ``linear_sum_assignment`` passes ensure at most one
   value label and one RefDes label per component; combined labels occupy both slots).

Also provides ``mode="nearest"`` as an unconstrained nearest-centroid ablation baseline.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

from ink2sim.domain.ir import TextDetection
from ink2sim.domain.registry import REGISTRY, ComponentType
from ink2sim.ports.stages import RawDetection
from ink2sim.stages.association.grammar import ParsedLabel, parse_engineering_label

_STRUCTURAL_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.TEXT, ComponentType.JUNCTION, ComponentType.CROSSOVER}
)
_OHM_ALIASES: frozenset[str] = frozenset({"Ω", "ohm", "R"})
_OCR_PENALTY_WEIGHT = 20.0
_EDGE_CENTROID_TIEBREAKER = 0.1

ScaleMode = Literal["centroid", "edge"]


def _bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5


def _bbox_dims(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return max(0.0, bbox[2] - bbox[0]), max(0.0, bbox[3] - bbox[1])


def _centroid_distance(
    comp_bbox: tuple[float, float, float, float],
    text_bbox: tuple[float, float, float, float],
) -> float:
    cx, cy = _bbox_center(comp_bbox)
    tx, ty = _bbox_center(text_bbox)
    return math.hypot(tx - cx, ty - cy)


def _bbox_edge_distance(
    comp_bbox: tuple[float, float, float, float],
    text_bbox: tuple[float, float, float, float],
) -> float:
    dx = max(0.0, max(comp_bbox[0] - text_bbox[2], text_bbox[0] - comp_bbox[2]))
    dy = max(0.0, max(comp_bbox[1] - text_bbox[3], text_bbox[1] - comp_bbox[3]))
    return math.hypot(dx, dy)


def _effective_distance(
    comp_bbox: tuple[float, float, float, float],
    text_bbox: tuple[float, float, float, float],
    scale_mode: ScaleMode = "centroid",
) -> float:
    cd = _centroid_distance(comp_bbox, text_bbox)
    if scale_mode == "edge":
        return _bbox_edge_distance(comp_bbox, text_bbox) + _EDGE_CENTROID_TIEBREAKER * cd
    return cd


def _within_scale(
    comp_bbox: tuple[float, float, float, float],
    text_bbox: tuple[float, float, float, float],
    scale_alpha: float,
    scale_mode: ScaleMode = "centroid",
) -> bool:
    tw, th = _bbox_dims(text_bbox)
    text_size = max(tw, th)
    if scale_mode == "edge":
        cw, ch = _bbox_dims(comp_bbox)
        comp_diag = math.hypot(cw, ch)
        max_dist = scale_alpha * max(comp_diag, text_size)
        return _bbox_edge_distance(comp_bbox, text_bbox) <= max_dist
    max_dist = scale_alpha * text_size
    return _centroid_distance(comp_bbox, text_bbox) <= max_dist


def _unit_allowed(unit: str, allowed_units: tuple[str, ...]) -> bool:
    if unit == "ohm":
        return any(a in _OHM_ALIASES for a in allowed_units)
    return unit in allowed_units


def _has_value(parsed: ParsedLabel) -> bool:
    return any(
        val is not None
        for val in (parsed.value_si, parsed.dc_value_si, parsed.ac_mag_si, parsed.freq_hz)
    )


def _is_pair_compatible(comp_type: ComponentType, parsed: ParsedLabel) -> bool:
    spec = REGISTRY[comp_type]
    if spec.spice_prefix is None:
        return False
    if parsed.unit is not None and not _unit_allowed(parsed.unit, spec.allowed_units):
        return False
    if parsed.refdes is not None and parsed.refdes[0].upper() != spec.spice_prefix.upper():
        return False
    return True


def _pair_cost(
    comp: RawDetection,
    text: TextDetection,
    parsed: ParsedLabel,
    *,
    is_refdes_pass: bool,
    scale_mode: ScaleMode = "centroid",
) -> float:
    cx, cy = _bbox_center(comp.bbox)
    cw, ch = _bbox_dims(comp.bbox)
    tx, ty = _bbox_center(text.bbox)
    tw, th = _bbox_dims(text.bbox)
    dx = abs(tx - cx)
    dy = abs(ty - cy)
    dist = _effective_distance(comp.bbox, text.bbox, scale_mode=scale_mode)

    h_aligned = dx <= max(cw * 0.6, tw * 0.5)
    v_aligned = dy <= max(ch * 0.6, th * 0.5)
    align_factor = 0.75 if (h_aligned or v_aligned) else 1.0

    spec = REGISTRY[comp.type]
    category_factor = 1.0
    if is_refdes_pass:
        if (
            parsed.refdes is not None
            and spec.spice_prefix is not None
            and parsed.refdes[0].upper() == spec.spice_prefix.upper()
        ):
            category_factor *= 0.80
    else:
        if parsed.unit is not None and _unit_allowed(parsed.unit, spec.allowed_units):
            category_factor *= 0.80
        if parsed.ac_mag_si is not None and parsed.dc_value_si is None:
            if comp.type in (ComponentType.VAC, ComponentType.IAC):
                category_factor *= 0.85
        elif parsed.dc_value_si is not None and parsed.ac_mag_si is None:
            if comp.type in (ComponentType.VDC, ComponentType.IDC):
                category_factor *= 0.85
        if (
            parsed.refdes is not None
            and spec.spice_prefix is not None
            and parsed.refdes[0].upper() == spec.spice_prefix.upper()
        ):
            category_factor *= 0.90

    return dist * align_factor * category_factor + parsed.confidence_penalty * _OCR_PENALTY_WEIGHT


def _solve_bipartite_slot(
    active_comp_indices: list[int],
    active_text_indices: list[int],
    valid_costs: dict[tuple[int, int], float],
) -> list[tuple[int, int]]:
    """Solve maximum-cardinality min-cost assignment with dummy unassigned columns."""
    n_texts = len(active_text_indices)
    n_comps = len(active_comp_indices)
    if n_texts == 0 or n_comps == 0 or not valid_costs:
        return []

    max_valid = max(valid_costs.values())
    unassigned_cost = max(1e6, max_valid * 2.0 + 1.0)
    invalid_cost = unassigned_cost * 1e3

    cost_matrix = np.full((n_texts, n_comps + n_texts), invalid_cost, dtype=np.float64)
    for row in range(n_texts):
        cost_matrix[row, n_comps + row] = unassigned_cost

    for row, t_idx in enumerate(active_text_indices):
        for col, c_idx in enumerate(active_comp_indices):
            cost = valid_costs.get((t_idx, c_idx))
            if cost is not None:
                cost_matrix[row, col] = cost

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    assignments: list[tuple[int, int]] = []
    for row, col in zip(row_ind, col_ind, strict=True):
        if col < n_comps and cost_matrix[row, col] < unassigned_cost:
            assignments.append((active_text_indices[row], active_comp_indices[col]))
    return assignments


class HungarianAssociator:
    """Associates OCR ``TextDetection`` boxes with ``RawDetection`` component indices."""

    def __init__(
        self,
        mode: Literal["hungarian3", "nearest"] = "hungarian3",
        scale_alpha: float = 4.0,
        scale_mode: ScaleMode = "centroid",
    ) -> None:
        if mode not in ("hungarian3", "nearest"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'hungarian3' or 'nearest'.")
        if scale_mode not in ("centroid", "edge"):
            raise ValueError(
                f"Unsupported scale_mode {scale_mode!r}; expected 'centroid' or 'edge'."
            )
        if not math.isfinite(scale_alpha) or scale_alpha <= 0.0:
            raise ValueError(f"scale_alpha must be finite and > 0, got {scale_alpha!r}.")
        self.mode = mode
        self.scale_alpha = scale_alpha
        self.scale_mode: ScaleMode = scale_mode

    def associate(
        self,
        components: list[RawDetection],
        texts: list[TextDetection],
    ) -> tuple[dict[int, list[TextDetection]], list[TextDetection]]:
        """Return ``(matched_by_component_index, unresolved_texts)``."""
        eligible_indices = [
            idx for idx, comp in enumerate(components) if comp.type not in _STRUCTURAL_TYPES
        ]
        matched: dict[int, list[TextDetection]] = {idx: [] for idx in eligible_indices}
        if not eligible_indices or not texts:
            return matched, list(texts)

        if self.mode == "nearest":
            return self._associate_nearest(components, eligible_indices, texts, matched)
        return self._associate_hungarian3(components, eligible_indices, texts, matched)

    def _associate_nearest(
        self,
        components: list[RawDetection],
        eligible_indices: list[int],
        texts: list[TextDetection],
        matched: dict[int, list[TextDetection]],
    ) -> tuple[dict[int, list[TextDetection]], list[TextDetection]]:
        unresolved: list[TextDetection] = []
        for text in texts:
            best_idx: int | None = None
            best_dist = math.inf
            for c_idx in eligible_indices:
                comp = components[c_idx]
                dist = _effective_distance(comp.bbox, text.bbox, scale_mode=self.scale_mode)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = c_idx
            if best_idx is not None and _within_scale(
                components[best_idx].bbox,
                text.bbox,
                self.scale_alpha,
                scale_mode=self.scale_mode,
            ):
                matched[best_idx].append(text)
            else:
                unresolved.append(text)
        return matched, unresolved

    def _associate_hungarian3(
        self,
        components: list[RawDetection],
        eligible_indices: list[int],
        texts: list[TextDetection],
        matched: dict[int, list[TextDetection]],
    ) -> tuple[dict[int, list[TextDetection]], list[TextDetection]]:
        parsed_matrix: dict[tuple[int, int], ParsedLabel] = {}
        for t_idx, text in enumerate(texts):
            for c_idx in eligible_indices:
                comp = components[c_idx]
                if not _within_scale(
                    comp.bbox,
                    text.bbox,
                    self.scale_alpha,
                    scale_mode=self.scale_mode,
                ):
                    continue
                parsed = parse_engineering_label(text.raw_text, component_hint=comp.type)
                if not _is_pair_compatible(comp.type, parsed):
                    continue
                parsed_matrix[(t_idx, c_idx)] = parsed

        assigned_texts: set[int] = set()
        value_slot_filled: set[int] = set()
        refdes_slot_filled: set[int] = set()

        # Pass 1: Value slot (including combined RefDes+value labels such as "R1=10kΩ").
        value_costs: dict[tuple[int, int], float] = {}
        value_text_set: set[int] = set()
        for (t_idx, c_idx), parsed in parsed_matrix.items():
            if not _has_value(parsed):
                continue
            value_costs[(t_idx, c_idx)] = _pair_cost(
                components[c_idx],
                texts[t_idx],
                parsed,
                is_refdes_pass=False,
                scale_mode=self.scale_mode,
            )
            value_text_set.add(t_idx)

        for t_idx, c_idx in _solve_bipartite_slot(
            eligible_indices, sorted(value_text_set), value_costs
        ):
            matched[c_idx].append(texts[t_idx])
            assigned_texts.add(t_idx)
            value_slot_filled.add(c_idx)
            if parsed_matrix[(t_idx, c_idx)].refdes is not None:
                refdes_slot_filled.add(c_idx)

        # Pass 2: RefDes slot for components whose RefDes slot is still open.
        open_refdes_comps = [c_idx for c_idx in eligible_indices if c_idx not in refdes_slot_filled]
        refdes_costs: dict[tuple[int, int], float] = {}
        refdes_text_set: set[int] = set()
        for (t_idx, c_idx), parsed in parsed_matrix.items():
            if t_idx in assigned_texts or c_idx in refdes_slot_filled:
                continue
            if parsed.refdes is None or _has_value(parsed):
                continue
            refdes_costs[(t_idx, c_idx)] = _pair_cost(
                components[c_idx],
                texts[t_idx],
                parsed,
                is_refdes_pass=True,
                scale_mode=self.scale_mode,
            )
            refdes_text_set.add(t_idx)

        for t_idx, c_idx in _solve_bipartite_slot(
            open_refdes_comps, sorted(refdes_text_set), refdes_costs
        ):
            matched[c_idx].append(texts[t_idx])
            assigned_texts.add(t_idx)
            refdes_slot_filled.add(c_idx)

        unresolved = [text for t_idx, text in enumerate(texts) if t_idx not in assigned_texts]
        return matched, unresolved
