"""Synthetic RLC DC/AC dataset generator and deterministic Oracle stage adapters."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ink2sim.domain.analysis import AcSweepConfig, AnalysisMode, SimulationResult
from ink2sim.domain.ir import (
    CircuitIR,
    ComponentNode,
    ComponentParams,
    NetNode,
    PinBinding,
    SchematicPlacement,
    SketchGeometry,
    TextDetection,
)
from ink2sim.domain.layout import snap_sketch_to_schematic_grid
from ink2sim.domain.registry import REGISTRY, ComponentType
from ink2sim.ports.stages import NormalizedImage, OcrResult, RawDetection
from ink2sim.stages.spice.ngspice_runner import NgspiceRunner
from training.synthetic.renderer import render_template
from training.synthetic.templates import (
    RLC_TEMPLATES,
    CircuitTemplateInstance,
    build_template,
)

_DEFAULT_AC_CONFIG = AcSweepConfig(f_start_hz=1.0, f_stop_hz=1e6, pts_per_decade=20)
_STRUCTURAL_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.TEXT, ComponentType.JUNCTION, ComponentType.CROSSOVER}
)


@dataclass
class SyntheticSample:
    """Single generated synthetic circuit with aligned masks, boxes, IR, and ngspice GT."""

    image_rgb: np.ndarray
    wire_mask: np.ndarray
    detections: list[RawDetection]
    texts: list[TextDetection]
    ground_truth_ir: CircuitIR
    ground_truth_sim: SimulationResult
    template_name: str
    degraded: bool


def _scale_bbox(
    bbox: tuple[float, float, float, float], scale: float
) -> tuple[float, float, float, float]:
    return (bbox[0] * scale, bbox[1] * scale, bbox[2] * scale, bbox[3] * scale)


def _bbox_iou(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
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
    return inter / union if union > 0.0 else 0.0


def _build_ground_truth_ir(
    instance: CircuitTemplateInstance,
    detections: list[RawDetection],
) -> CircuitIR:
    comp_dets = [d for d in detections if d.type not in _STRUCTURAL_TYPES]
    if len(comp_dets) != len(instance.components):
        raise ValueError(
            f"Component detection count mismatch: {len(comp_dets)} != {len(instance.components)}."
        )

    components: list[ComponentNode] = []
    seen_nets: dict[str, bool] = {}
    for comp, det in zip(instance.components, comp_dets, strict=True):
        spec = REGISTRY[comp.type]
        pins = [
            PinBinding(slot=slot, net_id=net_id, confidence=1.0)
            for slot, net_id in zip(spec.pin_slots, comp.pin_nets, strict=True)
        ]
        for net_id in comp.pin_nets:
            seen_nets[net_id] = net_id == "0"
        params = ComponentParams(
            value_si=comp.value_si,
            display_value=comp.display_value,
            dc_value_si=comp.dc_value_si,
            ac_mag_si=comp.ac_mag_si,
            ac_phase_deg=0.0,
            polarity_explicit=spec.polarized,
        )
        port_coords = [(float(kx), float(ky)) for kx, ky, vis in det.keypoints if vis > 0]
        components.append(
            ComponentNode(
                id=comp.id,
                type=comp.type,
                refdes=comp.refdes,
                sketch_geometry=SketchGeometry(
                    bbox=det.bbox, port_coords=port_coords, confidence=1.0
                ),
                schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                pins=pins,
                params=params,
                provenance="detected",
            )
        )

    nets = [
        NetNode(id=net_id, is_ground=is_gnd)
        for net_id, is_gnd in sorted(seen_nets.items(), key=lambda kv: (not kv[1], kv[0]))
    ]
    ir = CircuitIR(
        image_size=(instance.width, instance.height),
        components=components,
        nets=nets,
    )
    return snap_sketch_to_schematic_grid(ir)


def _serialize_detection(det: RawDetection) -> dict[str, object]:
    return {
        "type": det.type.value,
        "bbox": [float(v) for v in det.bbox],
        "confidence": float(det.confidence),
        "keypoints": [[float(kx), float(ky), int(vis)] for kx, ky, vis in det.keypoints],
    }


class OracleDetectorAdapter:
    """Deterministic ``DetectorPort`` returning stored GT detections scaled to input image."""

    def __init__(self, detections: list[RawDetection]) -> None:
        self._detections = [
            RawDetection(
                type=d.type,
                bbox=tuple(float(v) for v in d.bbox),  # type: ignore[arg-type]
                confidence=float(d.confidence),
                keypoints=[(float(kx), float(ky), int(vis)) for kx, ky, vis in d.keypoints],
            )
            for d in detections
        ]

    def detect(self, image: NormalizedImage) -> list[RawDetection]:
        scale = float(image.scale_factor)
        return [
            RawDetection(
                type=d.type,
                bbox=_scale_bbox(d.bbox, scale) if scale != 1.0 else d.bbox,
                confidence=d.confidence,
                keypoints=[
                    (kx * scale, ky * scale, vis) if scale != 1.0 else (kx, ky, vis)
                    for kx, ky, vis in d.keypoints
                ],
            )
            for d in self._detections
        ]


class OracleOcrAdapter:
    """Deterministic ``OcrPort`` matching detected text boxes to stored GT OCR labels."""

    def __init__(self, texts: list[TextDetection]) -> None:
        self._texts = [t.model_copy(deep=True) for t in texts]

    def recognize(
        self,
        image: NormalizedImage,
        text_detections: list[RawDetection],
    ) -> OcrResult:
        if not text_detections:
            return OcrResult(texts=[])

        scale = float(image.scale_factor)
        scaled_gt = [
            TextDetection(
                raw_text=t.raw_text,
                bbox=_scale_bbox(t.bbox, scale) if scale != 1.0 else t.bbox,
                confidence=t.confidence,
            )
            for t in self._texts
        ]
        used: set[int] = set()
        matched: list[TextDetection] = []
        for det in text_detections:
            best_idx: int | None = None
            best_iou = 0.0
            for idx, gt_text in enumerate(scaled_gt):
                if idx in used:
                    continue
                iou = _bbox_iou(det.bbox, gt_text.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx is not None and best_iou >= 0.5:
                used.add(best_idx)
                matched.append(scaled_gt[best_idx])
        return OcrResult(texts=matched)


class SyntheticRlcGenerator:
    """Generates paired synthetic circuit images, wire masks, GT IR, and real ngspice GT."""

    def __init__(
        self,
        seed: int = 42,
        ngspice_runner: NgspiceRunner | None = None,
    ) -> None:
        self.seed = seed
        self._rng = random.Random(seed)
        self._ngspice_runner = ngspice_runner or NgspiceRunner()

    def _generate_sample_with_mode(
        self, template_name: str, degraded: bool = False
    ) -> tuple[SyntheticSample, AnalysisMode]:
        instance = build_template(template_name, self._rng)
        rendered = render_template(instance, self._rng, degraded=degraded)
        gt_ir = _build_ground_truth_ir(instance, rendered.detections)
        ac_cfg = _DEFAULT_AC_CONFIG if instance.analysis_mode != AnalysisMode.OP else None
        gt_sim = self._ngspice_runner.simulate(
            gt_ir,
            analysis_mode=instance.analysis_mode,
            ac_config=ac_cfg,
        )
        sample = SyntheticSample(
            image_rgb=rendered.image_rgb,
            wire_mask=rendered.wire_mask,
            detections=rendered.detections,
            texts=rendered.texts,
            ground_truth_ir=gt_ir,
            ground_truth_sim=gt_sim,
            template_name=template_name,
            degraded=degraded,
        )
        return sample, instance.analysis_mode

    def generate_sample(self, template_name: str, degraded: bool = False) -> SyntheticSample:
        """Build, render, and simulate one randomized sample of ``template_name``."""
        sample, _ = self._generate_sample_with_mode(template_name, degraded=degraded)
        return sample

    def generate_dataset(
        self,
        out_dir: Path,
        n_samples: int,
        degraded: bool = False,
        split_templates: list[str] | None = None,
    ) -> Path:
        """Export PNG images, wire masks, and full GT ``manifest.json`` under ``out_dir``."""
        if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
            raise ValueError(f"n_samples must be a positive integer, got {n_samples!r}.")

        templates = list(split_templates) if split_templates is not None else sorted(RLC_TEMPLATES)
        if not templates:
            raise ValueError("split_templates must not be empty.")
        unknown = [name for name in templates if name not in RLC_TEMPLATES]
        if unknown:
            raise ValueError(f"Unknown template(s) in split_templates: {unknown}")

        out_path = Path(out_dir)
        images_dir = out_path / "images"
        masks_dir = out_path / "masks"
        images_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)

        entries: list[dict[str, object]] = []
        for idx in range(n_samples):
            template_name = templates[idx % len(templates)]
            sample, mode = self._generate_sample_with_mode(template_name, degraded=degraded)
            sample_id = f"{idx:04d}_{template_name}"
            rel_image = f"images/{sample_id}.png"
            rel_mask = f"masks/{sample_id}_wire.png"

            Image.fromarray(sample.image_rgb, mode="RGB").save(out_path / rel_image)
            Image.fromarray(sample.wire_mask.astype(np.uint8) * 255, mode="L").save(
                out_path / rel_mask
            )

            entries.append(
                {
                    "sample_id": sample_id,
                    "template_name": template_name,
                    "degraded": sample.degraded,
                    "analysis_mode": mode.value,
                    "image_path": rel_image,
                    "wire_mask_path": rel_mask,
                    "detections": [_serialize_detection(d) for d in sample.detections],
                    "texts": [t.model_dump(mode="json") for t in sample.texts],
                    "ground_truth_ir": sample.ground_truth_ir.model_dump(mode="json"),
                    "ground_truth_sim": sample.ground_truth_sim.model_dump(mode="json"),
                }
            )

        manifest = {
            "schema_version": "1.0",
            "seed": self.seed,
            "degraded": degraded,
            "templates": templates,
            "samples": entries,
        }
        manifest_path = out_path / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest_path


__all__ = [
    "OracleDetectorAdapter",
    "OracleOcrAdapter",
    "SyntheticRlcGenerator",
    "SyntheticSample",
]
