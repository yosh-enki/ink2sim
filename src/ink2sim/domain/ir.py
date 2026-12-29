"""Closed, strictly typed CircuitIR Pydantic v2 domain models.

Strictly separates immutable photo-space sketch geometry from editable orthogonal
schematic layout while keeping ``pin.net_id`` as the single source of connectivity truth.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ink2sim.domain.registry import ComponentType


class SketchGeometry(BaseModel):
    """Immutable photo-space geometry in normalized image coordinates."""

    bbox: tuple[float, float, float, float]
    port_coords: list[tuple[float, float]] = Field(default_factory=list)
    confidence: float = 1.0


class SchematicPlacement(BaseModel):
    """Editable orthogonal grid placement for the Visual Echo schematic."""

    gx: int
    gy: int
    orientation_deg: Literal[0, 90, 180, 270] = 0


class PinBinding(BaseModel):
    """Authoritative binding between a component pin slot and a net ID."""

    slot: str
    net_id: str | None = None
    confidence: float = 1.0


class ComponentParams(BaseModel):
    """Component electrical parameters and OCR provenance.

    Retains ``allow_inf_nan=True`` so non-finite numbers instantiate cleanly and are
    reported by Static Physics ERC (``INVALID_VALUE``) instead of crashing parsing.
    """

    model_config = ConfigDict(allow_inf_nan=True)

    value_si: float | None = None
    display_value: str | None = None
    dc_value_si: float | None = None
    ac_mag_si: float | None = None
    ac_phase_deg: float = 0.0
    freq_hz: float | None = None
    polarity_explicit: bool = False
    raw_ocr: str | None = None
    ocr_confidence: float | None = None


class ComponentNode(BaseModel):
    """Single circuit component, source, ground symbol, or unsupported detection."""

    model_config = ConfigDict(extra="forbid")

    id: str
    type: ComponentType
    refdes: str
    sketch_geometry: SketchGeometry | None = None
    schematic_layout: SchematicPlacement
    pins: list[PinBinding] = Field(default_factory=list)
    params: ComponentParams = Field(default_factory=ComponentParams)
    provenance: Literal["detected", "user_added", "user_edited"] = "detected"


class NetNode(BaseModel):
    """Electrical net with immutable wire reference and auto-routed schematic geometry."""

    id: str
    label: str | None = None
    is_ground: bool = False
    sketch_wire_pixels_ref: str | None = None
    schematic_polylines: list[list[tuple[int, int]]] = Field(default_factory=list)


class TextDetection(BaseModel):
    """Recognized OCR text box retained for association or unresolved UI surfacing."""

    raw_text: str
    bbox: tuple[float, float, float, float]
    confidence: float = 1.0


class ErcDiagnostic(BaseModel):
    """Structured diagnostic produced by canonicalization, topology, or Static ERC."""

    code: str
    severity: Literal["error", "warning"]
    message: str
    component_ids: list[str] = Field(default_factory=list)
    net_ids: list[str] = Field(default_factory=list)
    bbox: tuple[float, float, float, float] | None = None


class ErcReport(BaseModel):
    """Summary outcome of Static Physics ERC validation."""

    passed: bool
    suggested_ground_net_id: str | None = None
    diagnostics: list[ErcDiagnostic] = Field(default_factory=list)


class CircuitIR(BaseModel):
    """Authoritative typed intermediate representation for an extracted or edited circuit."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    image_size: tuple[int, int]
    components: list[ComponentNode] = Field(default_factory=list)
    nets: list[NetNode] = Field(default_factory=list)
    unresolved_texts: list[TextDetection] = Field(default_factory=list)
    diagnostics: list[ErcDiagnostic] = Field(default_factory=list)
