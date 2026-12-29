"""Request and response schemas for the ink2sim FastAPI REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ink2sim.domain.analysis import (
    AcSweepConfig,
    AnalysisMode,
    ParseResult,
    SimulationResult,
)
from ink2sim.domain.ir import CircuitIR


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
