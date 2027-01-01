"""Pydantic pipeline configuration loaded from YAML presets or constructed in Python."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ink2sim.stages.topology.wire_cc_builder import CrossingMode

PipelineMode = Literal["ip_baseline", "dl_hybrid"]
WireMode = Literal["ip", "unet"]
AssocMode = Literal["hungarian3", "nearest"]


class PipelineConfig(BaseModel):
    """Configuration controlling perception, topology, association, ERC, and ngspice stages."""

    model_config = ConfigDict(extra="forbid")

    mode: PipelineMode = "ip_baseline"
    wire_mode: WireMode = "ip"
    crossing_mode: CrossingMode = "180deg"
    assoc_mode: AssocMode = "hungarian3"
    long_side: int = Field(default=1024, gt=0)
    bleed_floating_ac: bool = False
    ngspice_timeout_s: float = Field(default=10.0, gt=0.0)
    models_dir: Path | None = None
    device: Literal["auto", "cuda", "cpu"] = "auto"
    det_conf_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    det_component_nms_iou: float | None = Field(default=0.55, ge=0.0, le=1.0)
    wire_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @classmethod
    def from_yaml(cls, path: Path) -> PipelineConfig:
        """Load and strictly validate a ``PipelineConfig`` from a YAML file."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}.")
        return cls.model_validate(raw)
