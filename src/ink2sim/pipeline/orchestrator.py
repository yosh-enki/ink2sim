"""End-to-end PipelineOrchestrator wiring all Milestone 1 perception, ERC, and SPICE stages."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ink2sim.domain.analysis import (
    AcSweepConfig,
    AnalysisMode,
    ParseResult,
    SimulationResult,
    XRayArtifact,
)
from ink2sim.domain.ir import CircuitIR, ComponentNode, TextDetection
from ink2sim.domain.layout import autoroute_manhattan_nets, snap_sketch_to_schematic_grid
from ink2sim.domain.registry import ComponentType
from ink2sim.pipeline.config import AssocMode, PipelineConfig, WireMode
from ink2sim.pipeline.xray import (
    _encode_xray_png as _encode_xray_png,
)
from ink2sim.pipeline.xray import (
    build_five_stage_xray,
)
from ink2sim.ports.stages import (
    AssociatorPort,
    DetectorPort,
    ErcValidatorPort,
    OcrPort,
    PreprocessorPort,
    RefinementContext,
    RefinerPort,
    SimulatorPort,
    TopologyBuilderPort,
    WireSegmenterPort,
)
from ink2sim.stages.association.grammar import parse_engineering_label
from ink2sim.stages.association.hungarian_associator import HungarianAssociator
from ink2sim.stages.preprocess.normalizer import ImageNormalizer
from ink2sim.stages.refine.noop_refiner import NoOpRefiner
from ink2sim.stages.refine.physics_refiner import PhysicsGuidedRefiner
from ink2sim.stages.spice.erc import StaticPhysicsErcValidator
from ink2sim.stages.spice.ngspice_runner import NgspiceRunner
from ink2sim.stages.topology.wire_cc_builder import CrossingMode, WireCcTopologyBuilder
from ink2sim.stages.wire.ip_wire_extractor import ClassicalIpWireExtractor

_STRUCTURAL_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.TEXT, ComponentType.JUNCTION, ComponentType.CROSSOVER}
)


class PipelineUnavailableError(RuntimeError):
    """Raised when a requested pipeline mode requires weights/adapters not installed yet."""


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _apply_text_to_component(comp: ComponentNode, txt: TextDetection) -> bool:
    """Parse an assigned OCR label onto ``comp`` without discarding unparseable text."""
    parsed = parse_engineering_label(txt.raw_text, component_hint=comp.type)
    has_value = any(
        val is not None
        for val in (parsed.value_si, parsed.dc_value_si, parsed.ac_mag_si, parsed.freq_hz)
    )
    if parsed.refdes is None and not has_value:
        return False

    if parsed.refdes is not None:
        comp.refdes = parsed.refdes

    if has_value:
        if parsed.value_si is not None:
            comp.params.value_si = parsed.value_si
        if parsed.dc_value_si is not None:
            comp.params.dc_value_si = parsed.dc_value_si
        if parsed.ac_mag_si is not None:
            comp.params.ac_mag_si = parsed.ac_mag_si
        if parsed.freq_hz is not None:
            comp.params.freq_hz = parsed.freq_hz
        if parsed.display_value is not None:
            comp.params.display_value = parsed.display_value
        comp.params.raw_ocr = txt.raw_text
        comp.params.ocr_confidence = max(0.0, min(1.0, txt.confidence - parsed.confidence_penalty))

    return True


def _build_refiner(cfg: PipelineConfig) -> RefinerPort:
    if (
        cfg.refiner_r1_dangling_trace
        or cfg.refiner_r2_conditioned_ocr
        or cfg.refiner_r3_duplicate_prune
        or cfg.refiner_r4_crossing_recheck
    ):
        return PhysicsGuidedRefiner(
            enable_r1_dangling_trace=cfg.refiner_r1_dangling_trace,
            r1_tau_path=cfg.refiner_r1_tau_path,
            r1_max_radius_px=cfg.refiner_r1_max_radius_px,
            enable_r2_conditioned_ocr=cfg.refiner_r2_conditioned_ocr,
            r2_beam_width=cfg.refiner_r2_beam_width,
            r2_grammar_bonus=cfg.refiner_r2_grammar_bonus,
            enable_r3_duplicate_prune=cfg.refiner_r3_duplicate_prune,
            r3_overlap_iou=cfg.refiner_r3_overlap_iou,
            enable_r4_crossing_recheck=cfg.refiner_r4_crossing_recheck,
            r4_dot_prob_threshold=cfg.refiner_r4_dot_prob_threshold,
            r4_dot_fill_ratio=cfg.refiner_r4_dot_fill_ratio,
        )
    return NoOpRefiner()


class PipelineOrchestrator:
    """Composes pluggable perception, topology, association, ERC, and SPICE ports."""

    def __init__(
        self,
        *,
        preprocessor: PreprocessorPort,
        detector: DetectorPort,
        wire_segmenter: WireSegmenterPort,
        topology_builder: TopologyBuilderPort,
        ocr: OcrPort,
        associator: AssociatorPort,
        refiner: RefinerPort,
        erc_validator: ErcValidatorPort,
        simulator: SimulatorPort,
        config: PipelineConfig | None = None,
        _alt_wire_segmenters: dict[WireMode, WireSegmenterPort] | None = None,
        manifest_version: str | None = None,
        active_providers: list[str] | None = None,
    ) -> None:
        self.preprocessor = preprocessor
        self.detector = detector
        self.wire_segmenter = wire_segmenter
        self.topology_builder = topology_builder
        self.ocr = ocr
        self.associator = associator
        self.refiner = refiner
        self.erc_validator = erc_validator
        self.simulator = simulator
        self.config = config or PipelineConfig()
        self._alt_wire_segmenters: dict[WireMode, WireSegmenterPort] = (
            dict(_alt_wire_segmenters) if _alt_wire_segmenters is not None else {}
        )
        self.manifest_version: str | None = manifest_version
        self.active_providers: list[str] = (
            list(active_providers) if active_providers is not None else []
        )

    @classmethod
    def from_ip_baseline(
        cls,
        detector: DetectorPort,
        ocr: OcrPort,
        config: PipelineConfig | None = None,
    ) -> PipelineOrchestrator:
        """Build an orchestrator using Classical IP wire extraction and Hungarian association."""
        cfg = config or PipelineConfig()
        erc_validator = StaticPhysicsErcValidator()
        return cls(
            preprocessor=ImageNormalizer(long_side=cfg.long_side),
            detector=detector,
            wire_segmenter=ClassicalIpWireExtractor(),
            topology_builder=WireCcTopologyBuilder(
                crossing_mode=cfg.crossing_mode,
                scale_adaptive=cfg.topology_scale_adaptive,
                use_crossover_keypoints=cfg.topology_crossover_keypoints,
            ),
            ocr=ocr,
            associator=HungarianAssociator(
                mode=cfg.assoc_mode,
                scale_alpha=cfg.assoc_scale_alpha,
                scale_mode=cfg.assoc_scale_mode,
            ),
            refiner=_build_refiner(cfg),
            erc_validator=erc_validator,
            simulator=NgspiceRunner(timeout_s=cfg.ngspice_timeout_s, erc_validator=erc_validator),
            config=cfg,
        )

    @classmethod
    def from_models_dir(
        cls,
        models_dir: Path,
        config: PipelineConfig | None = None,
    ) -> PipelineOrchestrator:
        """Build an orchestrator from a SHA-256-verified ONNX model bundle directory.

        Retains a ``ClassicalIpWireExtractor`` alongside ``UnetWireSegmenter`` so
        ``with_overrides(wire_mode="ip" | "unet")`` toggles live without reloading sessions.
        """
        from ink2sim.runtime.manifest import ModelManifest
        from ink2sim.stages.detect.port_heatmap_head import CropPortHeadRefiner
        from ink2sim.stages.detect.yolo_pose_detector import YoloPoseDetector
        from ink2sim.stages.ocr.parseq_ocr import ParseqOcrAdapter
        from ink2sim.stages.wire.unet_wire_segmenter import UnetWireSegmenter

        resolved_dir = Path(models_dir)
        manifest = ModelManifest.from_yaml(resolved_dir / "manifest.yaml")
        manifest.verify_checksums(resolved_dir)

        if config is None:
            cfg = PipelineConfig(mode="dl_hybrid", wire_mode="unet", models_dir=resolved_dir)
        elif config.models_dir is None:
            cfg = config.model_copy(update={"models_dir": resolved_dir})
        else:
            cfg = config

        port_refiner: CropPortHeadRefiner | None = None
        if manifest.port_head is not None:
            ph_meta = manifest.port_head.metadata
            port_refiner = CropPortHeadRefiner(
                resolved_dir / manifest.port_head.filename,
                device=cfg.device,
                crop_size=ph_meta.get("crop_size", 320),
                pad_scale=ph_meta.get("pad_scale", 1.1),
                peak_threshold=ph_meta.get("peak_threshold", 0.25),
            )

        det_meta = manifest.detector.metadata
        tiling_meta = det_meta.get("tiling_config")
        tiling_dict = tiling_meta if isinstance(tiling_meta, dict) else {}
        tiling_enabled = bool(cfg.det_tiling_enabled or tiling_dict.get("enabled", False))
        tiling_overlap = float(
            tiling_dict.get("overlap", cfg.det_tiling_overlap)
            if not cfg.det_tiling_enabled
            else cfg.det_tiling_overlap
        )
        tiling_min_dim = int(
            tiling_dict.get("min_dim", cfg.det_tiling_min_dim)
            if not cfg.det_tiling_enabled
            else cfg.det_tiling_min_dim
        )
        wbf_iou = float(
            tiling_dict.get("wbf_iou", cfg.det_wbf_iou)
            if not cfg.det_tiling_enabled
            else cfg.det_wbf_iou
        )
        raw_remap = det_meta.get("class_id_remap") or det_meta.get("aux_unsupported_map")
        detector = YoloPoseDetector(
            resolved_dir / manifest.detector.filename,
            device=cfg.device,
            imgsz=det_meta.get("imgsz", 1024),
            conf_threshold=cfg.det_conf_threshold,
            component_nms_iou=cfg.det_component_nms_iou,
            text_nms_iou=cfg.det_text_nms_iou,
            output_format=det_meta.get("output_format", "end2end_pose"),
            port_refiner=port_refiner,
            class_id_remap=raw_remap if isinstance(raw_remap, dict) else None,
            num_raw_classes=det_meta.get("num_raw_classes"),
            tiling_enabled=tiling_enabled,
            tiling_overlap=tiling_overlap,
            tiling_min_dim=tiling_min_dim,
            wbf_iou_threshold=wbf_iou,
        )

        wire_meta = manifest.wire_seg.metadata
        unet_seg = UnetWireSegmenter(
            resolved_dir / manifest.wire_seg.filename,
            device=cfg.device,
            tile_size=wire_meta.get("tile_size", 256),
            threshold=cfg.wire_threshold,
            low_threshold=cfg.wire_low_threshold,
            output_is_logits=wire_meta.get("output_is_logits", True),
        )
        ip_seg = ClassicalIpWireExtractor()
        alt_wire_segmenters: dict[WireMode, WireSegmenterPort] = {
            "unet": unet_seg,
            "ip": ip_seg,
        }

        ocr_meta = manifest.ocr.metadata
        ocr = ParseqOcrAdapter(
            resolved_dir / manifest.ocr.filename,
            device=cfg.device,
            charset=manifest.charset,
            img_height=ocr_meta.get("img_height", 32),
            img_width=ocr_meta.get("img_width", 128),
            crop_pad_mode=ocr_meta.get("crop_pad_mode", "stretch"),
            decode_mode=cfg.ocr_decode_mode,
            beam_width=cfg.ocr_beam_width,
            grammar_bonus=cfg.ocr_grammar_bonus,
        )

        provider_lists = [
            detector.active_providers,
            unet_seg.active_providers,
            ocr.active_providers,
        ]
        if port_refiner is not None:
            provider_lists.insert(1, port_refiner.active_providers)
        active_providers: list[str] = []
        for providers in provider_lists:
            for provider in providers:
                if provider not in active_providers:
                    active_providers.append(provider)

        erc_validator = StaticPhysicsErcValidator()
        return cls(
            preprocessor=ImageNormalizer(long_side=cfg.long_side),
            detector=detector,
            wire_segmenter=alt_wire_segmenters[cfg.wire_mode],
            topology_builder=WireCcTopologyBuilder(
                crossing_mode=cfg.crossing_mode,
                scale_adaptive=cfg.topology_scale_adaptive,
                use_crossover_keypoints=cfg.topology_crossover_keypoints,
            ),
            ocr=ocr,
            associator=HungarianAssociator(
                mode=cfg.assoc_mode,
                scale_alpha=cfg.assoc_scale_alpha,
                scale_mode=cfg.assoc_scale_mode,
            ),
            refiner=_build_refiner(cfg),
            erc_validator=erc_validator,
            simulator=NgspiceRunner(timeout_s=cfg.ngspice_timeout_s, erc_validator=erc_validator),
            config=cfg,
            _alt_wire_segmenters=alt_wire_segmenters,
            manifest_version=manifest.bundle_version,
            active_providers=active_providers,
        )

    def with_overrides(
        self,
        *,
        wire_mode: WireMode | None = None,
        crossing_mode: CrossingMode | None = None,
        assoc_mode: AssocMode | None = None,
    ) -> PipelineOrchestrator:
        """Return a shallow clone with overridden wire/crossing/association stage modes."""
        updates: dict[str, object] = {}
        wire_segmenter = self.wire_segmenter
        topology_builder = self.topology_builder
        associator = self.associator

        if wire_mode is not None and wire_mode != self.config.wire_mode:
            if wire_mode not in self._alt_wire_segmenters:
                available = sorted(self._alt_wire_segmenters) or [self.config.wire_mode]
                raise ValueError(
                    f"Cannot override wire_mode to '{wire_mode}'; "
                    f"available wire segmenters: {available}."
                )
            wire_segmenter = self._alt_wire_segmenters[wire_mode]
            updates["wire_mode"] = wire_mode

        if crossing_mode is not None and crossing_mode != self.config.crossing_mode:
            if not isinstance(self.topology_builder, WireCcTopologyBuilder):
                raise ValueError(
                    "Cannot override crossing_mode on custom TopologyBuilderPort "
                    f"'{type(self.topology_builder).__name__}'."
                )
            topology_builder = WireCcTopologyBuilder(
                crossing_mode=crossing_mode,
                snap_radius_px=self.topology_builder.snap_radius_px,
                bridge_radius_px=self.topology_builder.bridge_radius_px,
                scale_adaptive=self.topology_builder.scale_adaptive,
                use_crossover_keypoints=self.topology_builder.use_crossover_keypoints,
            )
            updates["crossing_mode"] = crossing_mode
        if assoc_mode is not None and assoc_mode != self.config.assoc_mode:
            if not isinstance(self.associator, HungarianAssociator):
                raise ValueError(
                    "Cannot override assoc_mode on custom AssociatorPort "
                    f"'{type(self.associator).__name__}'."
                )
            associator = HungarianAssociator(
                mode=assoc_mode,
                scale_alpha=self.associator.scale_alpha,
                scale_mode=self.associator.scale_mode,
            )
            updates["assoc_mode"] = assoc_mode

        if not updates:
            return self

        return PipelineOrchestrator(
            preprocessor=self.preprocessor,
            detector=self.detector,
            wire_segmenter=wire_segmenter,
            topology_builder=topology_builder,
            ocr=self.ocr,
            associator=associator,
            refiner=self.refiner,
            erc_validator=self.erc_validator,
            simulator=self.simulator,
            config=self.config.model_copy(update=updates),
            _alt_wire_segmenters=self._alt_wire_segmenters,
            manifest_version=self.manifest_version,
            active_providers=self.active_providers,
        )

    def parse(
        self,
        image_bytes_or_array: bytes | Path | np.ndarray,
        include_xray: bool = False,
        analysis_mode: AnalysisMode = AnalysisMode.OP,
        bleed_floating_ac: bool | None = None,
    ) -> ParseResult:
        """Execute image normalization through layout and Static Physics ERC validation."""
        timings_ms: dict[str, float] = {}

        t0 = time.perf_counter()
        norm = self.preprocessor.normalize(image_bytes_or_array)
        timings_ms["preprocess"] = _elapsed_ms(t0)

        t0 = time.perf_counter()
        detections = self.detector.detect(norm)
        timings_ms["detect"] = _elapsed_ms(t0)

        t0 = time.perf_counter()
        wire_res = self.wire_segmenter.extract_wires(norm)
        timings_ms["wire"] = _elapsed_ms(t0)

        image_size = (int(norm.rgb_u8.shape[1]), int(norm.rgb_u8.shape[0]))
        t0 = time.perf_counter()
        ir, topo_xray = self.topology_builder.build(image_size, wire_res, detections)
        timings_ms["topology"] = _elapsed_ms(t0)

        text_dets = [d for d in detections if d.type == ComponentType.TEXT]
        component_dets = [d for d in detections if d.type not in _STRUCTURAL_TYPES]
        if len(component_dets) != len(ir.components):
            raise RuntimeError(
                f"Topology builder component count ({len(ir.components)}) does not match "
                f"non-structural detections ({len(component_dets)})."
            )

        t0 = time.perf_counter()
        ocr_res = self.ocr.recognize(norm, text_dets)
        timings_ms["ocr"] = _elapsed_ms(t0)

        t0 = time.perf_counter()
        matched_by_idx, unresolved_texts = self.associator.associate(component_dets, ocr_res.texts)
        kept_unresolved = list(unresolved_texts)
        applied_by_idx: dict[int, list[TextDetection]] = {}
        for comp_idx, assigned_texts in matched_by_idx.items():
            comp = ir.components[comp_idx]
            for txt in assigned_texts:
                if _apply_text_to_component(comp, txt):
                    applied_by_idx.setdefault(comp_idx, []).append(txt)
                else:
                    kept_unresolved.append(txt)
        ir.unresolved_texts = kept_unresolved
        timings_ms["associate"] = _elapsed_ms(t0)

        effective_bleed = (
            self.config.bleed_floating_ac if bleed_floating_ac is None else bleed_floating_ac
        )
        orig_comp_id_by_idx = {idx: comp.id for idx, comp in enumerate(ir.components)}
        t0 = time.perf_counter()
        if isinstance(self.refiner, NoOpRefiner):
            ir = self.refiner.refine(ir)
        else:
            unet_prob = wire_res.prob_map
            if unet_prob is None and "unet_prob" in wire_res.xray_steps:
                unet_prob = wire_res.xray_steps["unet_prob"].astype(np.float32) / np.float32(255.0)
            ocr_logits_by_bbox: dict[tuple[float, float, float, float], list[np.ndarray]] = {}
            for t_idx, txt in enumerate(ocr_res.texts):
                if t_idx in ocr_res.logits_by_text_idx:
                    ocr_logits_by_bbox[txt.bbox] = ocr_res.logits_by_text_idx[t_idx]
            refine_ctx = RefinementContext(
                unet_prob=unet_prob,
                gray_u8=norm.gray_u8,
                wire_cc_labels=getattr(self.topology_builder, "last_cc_labels", None),
                cc_id_to_net_id=dict(
                    getattr(self.topology_builder, "last_cc_id_to_net_id", {})
                ),
                blocked_mask=getattr(self.topology_builder, "last_blocked_mask", None),
                pin_coords=dict(getattr(self.topology_builder, "last_pin_coords", {})),
                detections=detections,
                ocr_logits_by_bbox=ocr_logits_by_bbox,
                ocr_charset=ocr_res.charset,
                analysis_mode=analysis_mode,
                bleed_floating_ac=effective_bleed,
                erc_validator=self.erc_validator,
            )
            try:
                ir = self.refiner.refine(ir, context=refine_ctx)
            except TypeError:
                ir = self.refiner.refine(ir)
        if applied_by_idx:
            new_idx_by_id = {comp.id: idx for idx, comp in enumerate(ir.components)}
            applied_by_idx = {
                new_idx_by_id[orig_comp_id_by_idx[old_idx]]: txts
                for old_idx, txts in applied_by_idx.items()
                if orig_comp_id_by_idx.get(old_idx) in new_idx_by_id
            }
        timings_ms["refine"] = _elapsed_ms(t0)

        t0 = time.perf_counter()
        ir = snap_sketch_to_schematic_grid(ir)
        ir = autoroute_manhattan_nets(ir)
        timings_ms["layout"] = _elapsed_ms(t0)

        t0 = time.perf_counter()
        ir, erc_report = self.erc_validator.validate(
            ir,
            analysis_mode=analysis_mode,
            bleed_floating_ac=effective_bleed,
        )
        timings_ms["erc"] = _elapsed_ms(t0)

        xray_artifacts: list[XRayArtifact] = []
        if include_xray:
            t0 = time.perf_counter()
            alt_wire_mode: WireMode | None = None
            alt_wire_res = None
            candidate_alt: WireMode = "ip" if self.config.wire_mode == "unet" else "unet"
            if candidate_alt in self._alt_wire_segmenters:
                alt_wire_mode = candidate_alt
                alt_wire_res = self._alt_wire_segmenters[candidate_alt].extract_wires(norm)
            xray_artifacts = build_five_stage_xray(
                norm=norm,
                detections=detections,
                wire_res=wire_res,
                active_wire_mode=self.config.wire_mode,
                alt_wire_res=alt_wire_res,
                alt_wire_mode=alt_wire_mode,
                topo_xray=topo_xray,
                ocr_texts=ocr_res.texts,
                matched_by_idx=applied_by_idx,
                ir=ir,
                crossing_mode=self.config.crossing_mode,
            )
            timings_ms["xray"] = _elapsed_ms(t0)

        return ParseResult(
            circuit_ir=ir,
            erc_report=erc_report,
            xray_artifacts=xray_artifacts,
            timings_ms=timings_ms,
        )

    def simulate(
        self,
        ir: CircuitIR,
        analysis: AnalysisMode,
        ac_config: AcSweepConfig | None = None,
        bleed_floating_ac: bool | None = None,
    ) -> SimulationResult:
        """Run Static ERC and real ``ngspice`` simulation for a ``CircuitIR``."""
        effective_bleed = (
            self.config.bleed_floating_ac if bleed_floating_ac is None else bleed_floating_ac
        )
        return self.simulator.simulate(
            ir,
            analysis_mode=analysis,
            ac_config=ac_config,
            bleed_floating_ac=effective_bleed,
        )

    def parse_and_simulate(
        self,
        image_bytes_or_array: bytes | Path | np.ndarray,
        analysis: AnalysisMode = AnalysisMode.OP,
        ac_config: AcSweepConfig | None = None,
        bleed_floating_ac: bool | None = None,
        include_xray: bool = False,
    ) -> tuple[ParseResult, SimulationResult]:
        """Run ``parse`` followed by ``simulate`` under the same analysis mode and bleed policy."""
        effective_bleed = (
            self.config.bleed_floating_ac if bleed_floating_ac is None else bleed_floating_ac
        )
        parse_res = self.parse(
            image_bytes_or_array,
            include_xray=include_xray,
            analysis_mode=analysis,
            bleed_floating_ac=effective_bleed,
        )
        sim_res = self.simulate(
            parse_res.circuit_ir,
            analysis=analysis,
            ac_config=ac_config,
            bleed_floating_ac=effective_bleed,
        )
        return parse_res, sim_res
