"""Request and response schemas for the ink2sim FastAPI REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ink2sim.api.samples import SampleEntry
from ink2sim.domain.analysis import (
    AcSweepConfig,
    AnalysisMode,
    ParseResult,
    SimulationResult,
)
from ink2sim.domain.ir import CircuitIR, ErcReport


class HealthResponse(BaseModel):
    """Service readiness payload including live ngspice and ONNXRuntime status."""

    status: Literal["ok", "degraded"]
    ngspice_version: str
    onnx_providers: list[str] = Field(default_factory=list)
    models_loaded: bool = False
    manifest_version: str | None = None


class SimulateRequest(BaseModel):
    """JSON payload for direct CircuitIR simulation via POST /api/v1/simulate."""

    circuit_ir: CircuitIR
    analysis_mode: AnalysisMode = AnalysisMode.OP
    ac_config: AcSweepConfig | None = None
    bleed_floating_ac: bool = False


class ParseAndSimulateResponse(BaseModel):
    """Combined parse + simulation payload for POST /api/v1/parse-and-simulate."""

    parse: ParseResult
    simulation: SimulationResult


class LayoutRequest(BaseModel):
    """JSON payload for deterministic Manhattan auto-routing and ERC re-validation."""

    circuit_ir: CircuitIR
    snap_grid: bool = False
    analysis_mode: AnalysisMode = AnalysisMode.OP
    bleed_floating_ac: bool = False


class LayoutResponse(BaseModel):
    """Auto-routed CircuitIR paired with fresh Static Physics ERC diagnostics."""

    circuit_ir: CircuitIR
    erc_report: ErcReport


class ExportNetlistRequest(BaseModel):
    """JSON payload for ERC-gated SPICE netlist export."""

    circuit_ir: CircuitIR
    analysis_mode: AnalysisMode = AnalysisMode.OP
    ac_config: AcSweepConfig | None = None
    bleed_floating_ac: bool = False


class ExportNetlistResponse(BaseModel):
    """Compiled SPICE netlist text (empty when blocked by ERC) and suggested filename."""

    netlist: str
    erc_report: ErcReport
    filename: str


class SampleListResponse(BaseModel):
    """Response wrapper listing curated sample circuits."""

    samples: list[SampleEntry] = Field(default_factory=list)
