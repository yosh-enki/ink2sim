"""Five-stage IPPR/DL X-Ray artifact rendering and structured overlay metadata."""

from __future__ import annotations

import base64
import io
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ink2sim.domain.analysis import XRayArtifact
from ink2sim.domain.ir import CircuitIR, TextDetection
from ink2sim.domain.registry import ComponentType
from ink2sim.pipeline.config import WireMode
from ink2sim.ports.stages import NormalizedImage, RawDetection, WireMaskResult

# RGB colors per detection class for Stage 3 overlay rendering.
_CLASS_COLORS_RGB: dict[ComponentType, tuple[int, int, int]] = {
    ComponentType.RESISTOR: (0, 82, 204),
    ComponentType.INDUCTOR: (124, 58, 237),
    ComponentType.CAPACITOR: (8, 145, 178),
    ComponentType.VDC: (22, 163, 74),
    ComponentType.VAC: (21, 128, 61),
    ComponentType.IDC: (234, 88, 12),
    ComponentType.IAC: (217, 119, 6),
    ComponentType.GND: (30, 41, 59),
    ComponentType.TEXT: (14, 165, 233),
    ComponentType.JUNCTION: (34, 197, 94),
    ComponentType.CROSSOVER: (168, 85, 247),
    ComponentType.UNSUPPORTED_SYMBOL: (220, 38, 38),
}

_PORT_COLORS_RGB: tuple[tuple[int, int, int], ...] = (
    (220, 38, 38),
    (37, 99, 235),
    (22, 163, 74),
    (217, 119, 6),
)


def _encode_xray_png(
    name: str,
    stage: str,
    array: np.ndarray,
    metadata: dict[str, Any] | None = None,
) -> XRayArtifact:
    """Encode a 2D grayscale/bool or 3D RGB numpy array as a base64 PNG XRayArtifact."""
    if array.dtype == bool:
        arr_u8 = np.ascontiguousarray(array.astype(np.uint8) * 255)
    elif array.dtype == np.uint8:
        arr_u8 = np.ascontiguousarray(array)
    else:
        arr_u8 = np.ascontiguousarray(np.clip(array, 0, 255).astype(np.uint8))

    if arr_u8.ndim == 2:
        pil_img = Image.fromarray(arr_u8, mode="L")
    elif arr_u8.ndim == 3 and arr_u8.shape[2] == 3:
        pil_img = Image.fromarray(arr_u8, mode="RGB")
    else:
        raise ValueError(f"Unsupported X-Ray array shape {arr_u8.shape} for '{name}'.")

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return XRayArtifact(
        name=name,
        stage=stage,
        image_b64=b64,
        width=int(arr_u8.shape[1]),
        height=int(arr_u8.shape[0]),
        metadata=dict(metadata) if metadata is not None else {},
    )


def _mask_fg_ratio(mask: np.ndarray) -> float:
    if mask.size == 0:
        return 0.0
    return float(np.count_nonzero(mask > 0) / mask.size)


def _primary_wire_step_name(wire_res: WireMaskResult, wire_mode: WireMode) -> str | None:
    if wire_mode == "unet" and "unet_binary" in wire_res.xray_steps:
        return "unet_binary"
    if wire_mode == "ip" and "morphed" in wire_res.xray_steps:
        return "morphed"
    for candidate in ("unet_binary", "morphed", "thresholded", "skeleton"):
        if candidate in wire_res.xray_steps:
            return candidate
    return next(iter(wire_res.xray_steps), None)


def _render_detections_ports(
    rgb_u8: np.ndarray,
    detections: list[RawDetection],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    canvas = np.ascontiguousarray(rgb_u8.copy())
    det_records: list[dict[str, Any]] = []

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        color = _CLASS_COLORS_RGB.get(det.type, (0, 0, 184))
        thickness = 3 if det.type == ComponentType.UNSUPPORTED_SYMBOL else 2
        cv2.rectangle(canvas, p1, p2, color, thickness)

        label = f"{det.type.value} {det.confidence:.2f}"
        label_y = max(14, p1[1] - 4)
        cv2.putText(
            canvas,
            label,
            (p1[0], label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

        ports_meta: list[list[float | int]] = []
        for slot_idx, (px, py, vis) in enumerate(det.keypoints):
            ports_meta.append([float(px), float(py), int(vis)])
            if vis > 0:
                pt = (int(round(px)), int(round(py)))
                pcol = _PORT_COLORS_RGB[slot_idx % len(_PORT_COLORS_RGB)]
                cv2.circle(canvas, pt, 5, pcol, -1)
                cv2.circle(canvas, pt, 6, (255, 255, 255), 1)
                cv2.putText(
                    canvas,
                    str(slot_idx),
                    (pt[0] + 6, pt[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    pcol,
                    1,
                    cv2.LINE_AA,
                )

        det_records.append(
            {
                "type": det.type.value,
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "ports": ports_meta,
                "confidence": float(det.confidence),
            }
        )

    return canvas, det_records


def _render_ocr_association(
    rgb_u8: np.ndarray,
    ocr_texts: list[TextDetection],
    matched_by_idx: dict[int, list[TextDetection]],
    ir: CircuitIR,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    canvas = np.ascontiguousarray(rgb_u8.copy())
    matched_lookup: dict[int, int] = {}
    for comp_idx, texts in matched_by_idx.items():
        for txt in texts:
            matched_lookup[id(txt)] = comp_idx

    ocr_records: list[dict[str, Any]] = []
    for txt in ocr_texts:
        x1, y1, x2, y2 = txt.bbox
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        tx = int(round((x1 + x2) * 0.5))
        ty = int(round((y1 + y2) * 0.5))

        comp_idx = matched_lookup.get(id(txt))
        matched_comp = (
            ir.components[comp_idx]
            if comp_idx is not None and 0 <= comp_idx < len(ir.components)
            else None
        )

        if matched_comp is not None:
            box_color = (14, 165, 233)
            cv2.rectangle(canvas, p1, p2, box_color, 2)
            if matched_comp.sketch_geometry is not None:
                cx1, cy1, cx2, cy2 = matched_comp.sketch_geometry.bbox
                cx = int(round((cx1 + cx2) * 0.5))
                cy = int(round((cy1 + cy2) * 0.5))
                cv2.line(canvas, (tx, ty), (cx, cy), (22, 163, 74), 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 4, (22, 163, 74), -1)
            tag = f"{txt.raw_text} -> {matched_comp.refdes}"
            matched_id: str | None = matched_comp.id
            matched_refdes: str | None = matched_comp.refdes
        else:
            box_color = (217, 119, 6)
            cv2.rectangle(canvas, p1, p2, box_color, 2)
            tag = f"{txt.raw_text} (?)"
            matched_id = None
            matched_refdes = None

        cv2.putText(
            canvas,
            tag,
            (p1[0], max(14, p1[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            box_color,
            1,
            cv2.LINE_AA,
        )

        ocr_records.append(
            {
                "raw_text": txt.raw_text,
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "confidence": float(txt.confidence),
                "matched_component_id": matched_id,
                "matched_refdes": matched_refdes,
            }
        )

    return canvas, ocr_records


def build_five_stage_xray(
    norm: NormalizedImage,
    detections: list[RawDetection],
    wire_res: WireMaskResult,
    active_wire_mode: WireMode,
    alt_wire_res: WireMaskResult | None,
    alt_wire_mode: WireMode | None,
    topo_xray: dict[str, np.ndarray],
    ocr_texts: list[TextDetection],
    matched_by_idx: dict[int, list[TextDetection]],
    ir: CircuitIR,
    crossing_mode: str,
) -> list[XRayArtifact]:
    """Assemble the complete 5-stage IPPR/DL X-Ray inspection artifacts."""
    artifacts: list[XRayArtifact] = []

    # Stage 1: Classical IP Preprocessing
    artifacts.append(
        _encode_xray_png(
            "normalized_rgb",
            "preprocess",
            norm.rgb_u8,
            metadata={
                "original_size": list(norm.original_size),
                "scale_factor": float(norm.scale_factor),
                "exif_applied": bool(norm.exif_applied),
            },
        )
    )
    artifacts.append(_encode_xray_png("normalized_gray", "preprocess", norm.gray_u8))

    # Stage 2: Wire Extraction (active mode + optional side-by-side comparison mask)
    primary_name = _primary_wire_step_name(wire_res, active_wire_mode)
    active_fg_ratio = _mask_fg_ratio(wire_res.binary_mask)
    if wire_res.xray_steps:
        for name, arr in wire_res.xray_steps.items():
            meta: dict[str, Any] | None = None
            if name == primary_name:
                meta = {"wire_mode": active_wire_mode, "fg_ratio": active_fg_ratio}
            artifacts.append(_encode_xray_png(name, "wire", arr, metadata=meta))
    else:
        artifacts.append(
            _encode_xray_png(
                f"{active_wire_mode}_binary",
                "wire",
                wire_res.binary_mask,
                metadata={"wire_mode": active_wire_mode, "fg_ratio": active_fg_ratio},
            )
        )

    if alt_wire_res is not None and alt_wire_mode is not None:
        artifacts.append(
            _encode_xray_png(
                f"{alt_wire_mode}_comparison_binary",
                "wire",
                alt_wire_res.binary_mask,
                metadata={
                    "wire_mode": alt_wire_mode,
                    "fg_ratio": _mask_fg_ratio(alt_wire_res.binary_mask),
                },
            )
        )

    # Stage 3: Component & Port Keypoint Detection
    det_canvas, det_records = _render_detections_ports(norm.rgb_u8, detections)
    artifacts.append(
        _encode_xray_png(
            "detections_ports",
            "detect",
            det_canvas,
            metadata={"detections": det_records},
        )
    )

    # Stage 4: Wire CC-Guided Topology & Crossing Disambiguation
    crossover_count = sum(1 for d in detections if d.type == ComponentType.CROSSOVER)
    junction_count = sum(1 for d in detections if d.type == ComponentType.JUNCTION)
    topo_stats: dict[str, Any] = {
        "net_count": len(ir.nets),
        "component_count": len(ir.components),
        "crossing_mode": crossing_mode,
        "crossover_count": crossover_count,
        "junction_count": junction_count,
    }
    for name, arr in topo_xray.items():
        meta = topo_stats if name == "topology_graph" else None
        artifacts.append(_encode_xray_png(name, "topology", arr, metadata=meta))

    # Stage 5: OCR & 3-Constraint Hungarian Association
    ocr_canvas, ocr_records = _render_ocr_association(
        norm.rgb_u8,
        ocr_texts,
        matched_by_idx,
        ir,
    )
    artifacts.append(
        _encode_xray_png(
            "ocr_association",
            "associate",
            ocr_canvas,
            metadata={"ocr_detections": ocr_records},
        )
    )

    return artifacts
