"""Analysis configuration, SPICE simulation outputs, and parse result models."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from ink2sim.domain.ir import CircuitIR, ErcReport


class AnalysisMode(StrEnum):
    """Supported v1 SPICE analysis modes."""

    OP = "op"
    AC = "ac"
    BOTH = "both"


class AcSweepConfig(BaseModel):
    """Decade AC frequency sweep settings."""

    f_start_hz: float = 1.0
    f_stop_hz: float = 1e6
    pts_per_decade: int = 50


class DcOpResult(BaseModel):
    """Real DC operating-point solution extracted from ngspice.

    ``node_voltages`` is keyed by original IR net ID; ``branch_currents`` and
    ``element_powers`` are keyed by canonical ``comp.refdes`` (mapped back to
    original ``comp.id`` via ``SimulationResult.refdes_to_id``).
    """

    node_voltages: dict[str, float] = Field(default_factory=dict)
    branch_currents: dict[str, float] = Field(default_factory=dict)
    element_powers: dict[str, float] = Field(default_factory=dict)


class AcTrace(BaseModel):
    """Frequency-domain magnitude/phase trace and detected -3 dB cutoff frequencies."""

    mag_db: list[float] = Field(default_factory=list)
    phase_deg: list[float] = Field(default_factory=list)
    cutoff_hz: list[float] = Field(default_factory=list)


class AcSweepResult(BaseModel):
    """Complex AC sweep traces keyed by original IR net ID and canonical ``comp.refdes``.

    ``node_traces`` is keyed by original IR net ID; ``branch_traces`` is keyed by
    canonical ``comp.refdes`` (mapped back to original ``comp.id`` via
    ``SimulationResult.refdes_to_id``).
    """

    freq_hz: list[float] = Field(default_factory=list)
    node_traces: dict[str, AcTrace] = Field(default_factory=dict)
    branch_traces: dict[str, AcTrace] = Field(default_factory=dict)


class SimulationResult(BaseModel):
    """End-to-end result of Static ERC validation and direct ngspice execution."""

    converged: bool
    erc_report: ErcReport
    netlist: str = ""
    dc_op: DcOpResult | None = None
    ac_sweep: AcSweepResult | None = None
    ngspice_log: str = ""
    error_code: str | None = None
    injected_bleed_nodes: list[str] = Field(default_factory=list)
    refdes_to_id: dict[str, str] = Field(default_factory=dict)
    elapsed_ms: float = 0.0
    circuit_ir: CircuitIR | None = None


class XRayArtifact(BaseModel):
    """Serialized intermediate image snapshot for IPPR X-Ray inspection."""

    name: str
    stage: str
    image_b64: str
    width: int
    height: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParseResult(BaseModel):
    """Output of the image-to-CircuitIR perception and topology pipeline."""

    circuit_ir: CircuitIR
    erc_report: ErcReport
    xray_artifacts: list[XRayArtifact] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
