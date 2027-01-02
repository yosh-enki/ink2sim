"""Pydantic pipeline configuration loaded from YAML presets or constructed in Python."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ink2sim.stages.association.hungarian_associator import ScaleMode as AssocScaleMode
from ink2sim.stages.ocr.parseq_ocr import OcrDecodeMode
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
    topology_scale_adaptive: bool = False
    topology_crossover_keypoints: bool = False
    assoc_mode: AssocMode = "hungarian3"
    assoc_scale_mode: AssocScaleMode = "centroid"
    assoc_scale_alpha: float = Field(default=4.0, gt=0.0)
    long_side: int = Field(default=1024, gt=0)
    bleed_floating_ac: bool = False
    ngspice_timeout_s: float = Field(default=10.0, gt=0.0)
    models_dir: Path | None = None
    device: Literal["auto", "cuda", "cpu"] = "auto"
    det_conf_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    det_component_nms_iou: float | None = Field(default=0.55, ge=0.0, le=1.0)
    det_text_nms_iou: float | None = Field(default=0.65, ge=0.0, le=1.0)
    det_tiling_enabled: bool = False
    det_tiling_overlap: float = Field(default=0.25, ge=0.0, lt=0.5)
    det_tiling_min_dim: int = Field(default=1600, ge=0)
    det_wbf_iou: float = Field(default=0.55, ge=0.0, le=1.0)
    wire_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    wire_low_threshold: float | None = Field(default=0.25, ge=0.0, le=1.0)
    ocr_decode_mode: OcrDecodeMode = "grammar_beam"
    ocr_beam_width: int = Field(default=5, ge=1)
    ocr_grammar_bonus: float = Field(default=2.0, ge=0.0)
    refiner_r1_dangling_trace: bool = True
    refiner_r1_tau_path: float = Field(default=0.10, ge=0.0, le=1.0)
    refiner_r1_max_radius_px: int = Field(default=80, ge=1)
    refiner_r2_conditioned_ocr: bool = False
    refiner_r2_beam_width: int = Field(default=15, ge=1)
    refiner_r2_grammar_bonus: float = Field(default=2.0, ge=0.0)
    refiner_r3_duplicate_prune: bool = False
    refiner_r3_overlap_iou: float = Field(default=0.45, ge=0.0, le=1.0)
    refiner_r4_crossing_recheck: bool = False
    refiner_r4_dot_prob_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    refiner_r4_dot_fill_ratio: float = Field(default=0.55, ge=0.0, le=1.0)

    @classmethod
    def from_yaml(cls, path: Path) -> PipelineConfig:
        """Load and strictly validate a ``PipelineConfig`` from a YAML file."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}.")
        return cls.model_validate(raw)
