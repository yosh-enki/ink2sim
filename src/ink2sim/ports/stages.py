"""Typing Protocols and stage DTOs decoupling perception, ERC, and simulation adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from ink2sim.domain.analysis import AcSweepConfig, AnalysisMode, SimulationResult
from ink2sim.domain.ir import CircuitIR, ErcReport, TextDetection
from ink2sim.domain.registry import ComponentType


@dataclass
class RawDetection:
    """Single detector prediction in normalized image coordinates."""

    type: ComponentType
    bbox: tuple[float, float, float, float]
    confidence: float = 1.0
    keypoints: list[tuple[float, float, int]] = field(default_factory=list)


@dataclass
class NormalizedImage:
    """EXIF-oriented, aspect-preserving normalized image tensors."""

    rgb_u8: np.ndarray
    gray_u8: np.ndarray
    original_size: tuple[int, int]
    scale_factor: float
    exif_applied: bool


@dataclass
class WireMaskResult:
    """Binary wire segmentation mask, skeleton, optional prob map, and IP/DL X-Ray steps."""

    binary_mask: np.ndarray
    skeleton: np.ndarray
    xray_steps: dict[str, np.ndarray] = field(default_factory=dict)
    prob_map: np.ndarray | None = None


@dataclass
class OcrResult:
    """Recognized text strings and optional raw logit matrices produced from text regions."""

    texts: list[TextDetection]
    logits_by_text_idx: dict[int, list[np.ndarray]] = field(default_factory=dict)
    charset: tuple[str, ...] = ()


@dataclass
class RefinementContext:
    """Read-only perception evidence passed to physics-guided ERC-in-the-loop refiners."""

    unet_prob: np.ndarray | None = None
    gray_u8: np.ndarray | None = None
    wire_cc_labels: np.ndarray | None = None
    cc_id_to_net_id: dict[int, str] = field(default_factory=dict)
    blocked_mask: np.ndarray | None = None
    pin_coords: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)
    detections: list[RawDetection] = field(default_factory=list)
    ocr_logits_by_bbox: dict[tuple[float, float, float, float], list[np.ndarray]] = field(
        default_factory=dict
    )
    ocr_charset: tuple[str, ...] = ()
    analysis_mode: AnalysisMode = AnalysisMode.OP
    bleed_floating_ac: bool = False
    erc_validator: ErcValidatorPort | None = None


@runtime_checkable
class PreprocessorPort(Protocol):
    """Normalizes raw image bytes, paths, or arrays into contiguous RGB/Gray tensors."""

    def normalize(self, image_input: bytes | Path | np.ndarray) -> NormalizedImage: ...


@runtime_checkable
class WireSegmenterPort(Protocol):
    """Extracts binary wire strokes and skeleton from a normalized image."""

    def extract_wires(self, image: NormalizedImage) -> WireMaskResult: ...


@runtime_checkable
class DetectorPort(Protocol):
    """Detects circuit symbols, text regions, junctions, crossovers, and optional ports."""

    def detect(self, image: NormalizedImage) -> list[RawDetection]: ...


@runtime_checkable
class TopologyBuilderPort(Protocol):
    """Builds an initial CircuitIR graph from wire masks and detections."""

    def build(
        self,
        image_size: tuple[int, int],
        wire_mask: WireMaskResult,
        detections: list[RawDetection],
    ) -> tuple[CircuitIR, dict[str, np.ndarray]]: ...


@runtime_checkable
class OcrPort(Protocol):
    """Recognizes text labels inside detected text crops."""

    def recognize(
        self,
        image: NormalizedImage,
        text_detections: list[RawDetection],
    ) -> OcrResult: ...


@runtime_checkable
class AssociatorPort(Protocol):
    """Associates OCR texts to component indices.

    Signature: ``(components: list[RawDetection], texts: list[TextDetection])``
    -> ``tuple[dict[int, list[TextDetection]], list[TextDetection]]`` mapping
    component indices to bound texts alongside unassigned texts.
    """

    def associate(
        self,
        components: list[RawDetection],
        texts: list[TextDetection],
    ) -> tuple[dict[int, list[TextDetection]], list[TextDetection]]: ...


@runtime_checkable
class RefinerPort(Protocol):
    """Optional post-association refinement stage (e.g., physics-guided ERC-in-the-loop)."""

    def refine(
        self,
        circuit_ir: CircuitIR,
        context: RefinementContext | None = None,
    ) -> CircuitIR: ...


@runtime_checkable
class ErcValidatorPort(Protocol):
    """Canonicalizes a CircuitIR and runs Static Physics ERC checks."""

    def validate(
        self,
        circuit_ir: CircuitIR,
        analysis_mode: AnalysisMode = AnalysisMode.OP,
        bleed_floating_ac: bool = False,
    ) -> tuple[CircuitIR, ErcReport]: ...


@runtime_checkable
class SimulatorPort(Protocol):
    """Executes ERC validation and real SPICE simulation for a CircuitIR."""

    def simulate(
        self,
        circuit_ir: CircuitIR,
        analysis_mode: AnalysisMode = AnalysisMode.OP,
        ac_config: AcSweepConfig | None = None,
        bleed_floating_ac: bool = False,
    ) -> SimulationResult: ...
