"""Partial-GT 5-level non-nested evaluation runner sharing the production orchestrator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ink2sim.domain.analysis import AcSweepConfig, AnalysisMode, SimulationResult
from ink2sim.domain.ir import CircuitIR, ErcReport, TextDetection
from ink2sim.domain.registry import ComponentType
from ink2sim.pipeline.config import PipelineConfig
from ink2sim.pipeline.orchestrator import PipelineOrchestrator
from ink2sim.ports.stages import RawDetection
from training.eval.metrics import (
    bbox_iou,
    compare_ac_sweep,
    compare_dc_op,
    compute_box_map,
    compute_cer_wer,
    compute_port_oks_l2,
    compute_terminal_pair_prf1,
    compute_wire_iou,
    find_bipartite_isomorphism,
)
from training.synthetic.generator import OracleDetectorAdapter, OracleOcrAdapter

_ALL_LEVELS: frozenset[int] = frozenset({1, 2, 3, 4, 5})
_SOURCE_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.VDC, ComponentType.VAC, ComponentType.IDC, ComponentType.IAC}
)
_GROUND_ERROR_CODES: frozenset[str] = frozenset(
    {"MISSING_GROUND", "RESERVED_GROUND_NET_COLLISION"}
)


def _resolve_path(manifest_dir: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else manifest_dir / candidate


def _deserialize_detection(raw: dict[str, Any]) -> RawDetection:
    bbox_vals = raw["bbox"]
    bbox = (float(bbox_vals[0]), float(bbox_vals[1]), float(bbox_vals[2]), float(bbox_vals[3]))
    keypoints = [(float(kp[0]), float(kp[1]), int(kp[2])) for kp in raw.get("keypoints", [])]
    return RawDetection(
        type=ComponentType(raw["type"]),
        bbox=bbox,
        confidence=float(raw.get("confidence", 1.0)),
        keypoints=keypoints,
    )


def _scale_detection(det: RawDetection, scale: float) -> RawDetection:
    if scale == 1.0:
        return det
    return RawDetection(
        type=det.type,
        bbox=(
            det.bbox[0] * scale,
            det.bbox[1] * scale,
            det.bbox[2] * scale,
            det.bbox[3] * scale,
        ),
        confidence=det.confidence,
        keypoints=[(kx * scale, ky * scale, vis) for kx, ky, vis in det.keypoints],
    )


def _scale_text(txt: TextDetection, scale: float) -> TextDetection:
    if scale == 1.0:
        return txt
    return TextDetection(
        raw_text=txt.raw_text,
        bbox=(
            txt.bbox[0] * scale,
            txt.bbox[1] * scale,
            txt.bbox[2] * scale,
            txt.bbox[3] * scale,
        ),
        confidence=txt.confidence,
    )


def _infer_analysis_mode(
    sample: dict[str, Any], gt_sim: SimulationResult | None
) -> AnalysisMode:
    raw_mode = sample.get("analysis_mode")
    if raw_mode is not None:
        return AnalysisMode(raw_mode)
    if gt_sim is not None:
        if gt_sim.dc_op is not None and gt_sim.ac_sweep is not None:
            return AnalysisMode.BOTH
        if gt_sim.ac_sweep is not None:
            return AnalysisMode.AC
    return AnalysisMode.OP


def _derive_ac_config(
    sample: dict[str, Any], gt_sim: SimulationResult | None
) -> AcSweepConfig | None:
    raw_cfg = sample.get("ac_config")
    if isinstance(raw_cfg, dict):
        return AcSweepConfig.model_validate(raw_cfg)
    if gt_sim is not None and gt_sim.ac_sweep is not None and len(gt_sim.ac_sweep.freq_hz) >= 2:
        freqs = gt_sim.ac_sweep.freq_hz
        f_start = float(freqs[0])
        f_stop = float(freqs[-1])
        decades = math.log10(f_stop / f_start) if f_start > 0.0 and f_stop > f_start else 0.0
        pts = max(1, round((len(freqs) - 1) / decades)) if decades > 0.0 else 50
        return AcSweepConfig(f_start_hz=f_start, f_stop_hz=f_stop, pts_per_decade=pts)
    return None


def _allows_180_phase_flip(gt_ir: CircuitIR | None, pred_ir: CircuitIR) -> bool:
    ref_ir = gt_ir if gt_ir is not None else pred_ir
    sources = [comp for comp in ref_ir.components if comp.type in _SOURCE_TYPES]
    return (
        len(sources) == 1
        and sources[0].type == ComponentType.VAC
        and not sources[0].params.polarity_explicit
    )


def _pair_ocr_texts(
    pred_texts: list[TextDetection], gt_texts: list[TextDetection]
) -> tuple[list[str], list[str]]:
    """Pair predicted OCR detections to GT boxes by highest IoU >= 0.5 (missed -> '')."""
    used_pred: set[int] = set()
    paired_preds: list[str] = []
    paired_gts: list[str] = []
    for gt_txt in gt_texts:
        best_idx: int | None = None
        best_iou = 0.0
        for p_idx, pred_txt in enumerate(pred_texts):
            if p_idx in used_pred:
                continue
            iou = bbox_iou(pred_txt.bbox, gt_txt.bbox)
            if iou > best_iou:
                best_iou = iou
                best_idx = p_idx
        if best_idx is not None and best_iou >= 0.5:
            used_pred.add(best_idx)
            paired_preds.append(pred_texts[best_idx].raw_text)
        else:
            paired_preds.append("")
        paired_gts.append(gt_txt.raw_text)
    return paired_preds, paired_gts


def _has_error(erc_report: ErcReport, codes: set[str] | frozenset[str]) -> bool:
    return any(d.severity == "error" and d.code in codes for d in erc_report.diagnostics)


def _mean_or_none(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def _compare_functional(
    sim_res: SimulationResult,
    gt_sim: SimulationResult,
    rel_tol: float,
    allow_180_phase_flip: bool,
    net_mapping: dict[str, str] | None,
    component_mapping: dict[str, str] | None = None,
    unpolarized_refdes: set[str] | frozenset[str] | None = None,
) -> bool:
    if not sim_res.converged:
        return False
    checked = False
    if gt_sim.dc_op is not None:
        if sim_res.dc_op is None:
            return False
        if not compare_dc_op(
            sim_res.dc_op,
            gt_sim.dc_op,
            rel_tol=rel_tol,
            net_mapping=net_mapping,
            component_mapping=component_mapping,
            unpolarized_refdes=unpolarized_refdes,
        ):
            return False
        checked = True
    if gt_sim.ac_sweep is not None:
        if sim_res.ac_sweep is None:
            return False
        if not compare_ac_sweep(
            sim_res.ac_sweep,
            gt_sim.ac_sweep,
            rel_tol=rel_tol,
            allow_180_phase_flip=allow_180_phase_flip,
            net_mapping=net_mapping,
        ):
            return False
        checked = True
    return checked


class FiveLevelEvalRunner:
    """Evaluates manifests across Levels 1–5 without nesting or duplicated runtime logic."""

    def __init__(
        self,
        orchestrator: PipelineOrchestrator | None = None,
        use_oracle_perception: bool = False,
        config: PipelineConfig | None = None,
        models_dir: Path | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.use_oracle_perception = use_oracle_perception
        self.config = config
        self.models_dir = Path(models_dir) if models_dir is not None else None
        self._cached_orchestrator: PipelineOrchestrator | None = None

    def _validate_runner_config(self) -> None:
        if (
            self.use_oracle_perception
            and self.config is not None
            and self.config.mode == "dl_hybrid"
        ):
            raise RuntimeError(
                "Mode 'dl_hybrid' cannot run with --oracle / use_oracle_perception=True: "
                "dl_hybrid requires Milestone 2 DL weights/adapters (U-Net++ / YOLO26s-Pose / "
                "PARSeq). Use mode 'ip_baseline' for oracle evaluation."
            )
        if not self.use_oracle_perception and self.orchestrator is None and self.models_dir is None:
            raise RuntimeError(
                "FiveLevelEvalRunner requires an orchestrator or models_dir when "
                "use_oracle_perception=False."
            )

    def _orchestrator_for_sample(
        self,
        gt_detections: list[RawDetection] | None,
        gt_texts: list[TextDetection] | None,
    ) -> PipelineOrchestrator:
        self._validate_runner_config()
        if self.use_oracle_perception:
            return PipelineOrchestrator.from_ip_baseline(
                detector=OracleDetectorAdapter(gt_detections or []),
                ocr=OracleOcrAdapter(gt_texts or []),
                config=self.config,
            )
        if self.orchestrator is not None:
            return self.orchestrator
        if self._cached_orchestrator is None:
            assert self.models_dir is not None
            self._cached_orchestrator = PipelineOrchestrator.from_models_dir(
                self.models_dir, config=self.config
            )
        return self._cached_orchestrator

    def evaluate_manifest(
        self, manifest_path: Path, levels: set[int] | None = None
    ) -> dict[str, Any]:
        """Execute requested evaluation levels on every sample carrying required GT fields."""
        self._validate_runner_config()

        path = Path(manifest_path)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        samples: list[dict[str, Any]] = manifest.get("samples", [])
        manifest_dir = path.parent

        req_levels = set(_ALL_LEVELS) if levels is None else set(levels)
        invalid = req_levels - _ALL_LEVELS
        if invalid:
            raise ValueError(f"Invalid evaluation level(s): {sorted(invalid)}; expected 1..5.")

        # Level 1 accumulators.
        l1_samples = 0
        det_preds_all: list[list[RawDetection]] = []
        det_gts_all: list[list[RawDetection]] = []
        wire_ious: list[float] = []
        ocr_preds_all: list[str] = []
        ocr_gts_all: list[str] = []

        # Level 2 accumulators.
        l2_passed: list[float] = []
        l2_zero_dangling: list[float] = []
        l2_dc_path_valid: list[float] = []
        l2_ground_valid: list[float] = []
        unsupported_tp = 0
        unsupported_fp = 0

        caveats: list[str] = []

        def _record_caveat(raw_caveat: Any) -> None:
            text = str(raw_caveat).strip()
            if text and text not in caveats:
                caveats.append(text)

        for raw_caveat in manifest.get("caveats") or []:
            _record_caveat(raw_caveat)

        # Level 3 accumulators.
        l3_iso: list[float] = []
        l3_f1: list[float] = []
        l3_edits: list[float] = []
        l3_ned: list[float] = []

        # Level 4 accumulators.
        l4_overall: list[float] = []
        l4_op: list[float] = []
        l4_ac: list[float] = []

        # Level 5 accumulators.
        l5_tol1: list[float] = []
        l5_tol5: list[float] = []

        need_sim = bool({4, 5} & req_levels)
        need_parse = bool({2, 3, 4, 5} & req_levels)

        for sample in samples:
            for raw_caveat in sample.get("caveats") or []:
                _record_caveat(raw_caveat)
            raw_img_path = sample.get("image_path")
            if raw_img_path is None:
                continue
            img_path = _resolve_path(manifest_dir, str(raw_img_path))

            gt_detections = (
                [_deserialize_detection(d) for d in sample["detections"]]
                if "detections" in sample and sample["detections"] is not None
                else None
            )
            gt_texts = (
                [TextDetection.model_validate(t) for t in sample["texts"]]
                if "texts" in sample and sample["texts"] is not None
                else None
            )
            gt_ir = (
                CircuitIR.model_validate(sample["ground_truth_ir"])
                if "ground_truth_ir" in sample and sample["ground_truth_ir"] is not None
                else None
            )
            gt_sim = (
                SimulationResult.model_validate(sample["ground_truth_sim"])
                if "ground_truth_sim" in sample and sample["ground_truth_sim"] is not None
                else None
            )
            raw_wire_path = sample.get("wire_mask_path")
            wire_mask_path = (
                _resolve_path(manifest_dir, str(raw_wire_path))
                if raw_wire_path is not None
                else None
            )

            sample_orch = self._orchestrator_for_sample(gt_detections, gt_texts)
            analysis_mode = _infer_analysis_mode(sample, gt_sim)
            ac_config = _derive_ac_config(sample, gt_sim)

            if 1 in req_levels:
                contributed_l1 = False
                norm = sample_orch.preprocessor.normalize(img_path)
                scale = float(norm.scale_factor)
                pred_dets: list[RawDetection] | None = None

                if gt_detections is not None:
                    pred_dets = sample_orch.detector.detect(norm)
                    det_preds_all.append(pred_dets)
                    det_gts_all.append([_scale_detection(d, scale) for d in gt_detections])
                    contributed_l1 = True

                if wire_mask_path is not None:
                    if not wire_mask_path.exists():
                        raise FileNotFoundError(
                            f"Wire mask referenced in manifest not found: {wire_mask_path}"
                        )
                    pred_wire = sample_orch.wire_segmenter.extract_wires(norm).binary_mask
                    with Image.open(wire_mask_path) as mask_img:
                        gt_mask_u8 = np.asarray(mask_img.convert("L"), dtype=np.uint8)
                    if gt_mask_u8.shape != pred_wire.shape:
                        gt_mask_u8 = cv2.resize(
                            gt_mask_u8,
                            (pred_wire.shape[1], pred_wire.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        )
                    wire_ious.append(compute_wire_iou(pred_wire, gt_mask_u8 > 0))
                    contributed_l1 = True

                if gt_texts is not None:
                    if pred_dets is None:
                        pred_dets = sample_orch.detector.detect(norm)
                    text_dets = [d for d in pred_dets if d.type == ComponentType.TEXT]
                    ocr_out = sample_orch.ocr.recognize(norm, text_dets)
                    scaled_gt_texts = [_scale_text(t, scale) for t in gt_texts]
                    p_str, g_str = _pair_ocr_texts(ocr_out.texts, scaled_gt_texts)
                    ocr_preds_all.extend(p_str)
                    ocr_gts_all.extend(g_str)
                    contributed_l1 = True

                if contributed_l1:
                    l1_samples += 1

            if not need_parse:
                continue

            if need_sim:
                parse_res, sim_res = sample_orch.parse_and_simulate(
                    img_path,
                    analysis=analysis_mode,
                    ac_config=ac_config,
                )
            else:
                parse_res = sample_orch.parse(img_path, analysis_mode=analysis_mode)
                sim_res = None

            if 2 in req_levels:
                erc = parse_res.erc_report
                l2_passed.append(1.0 if erc.passed else 0.0)
                l2_zero_dangling.append(0.0 if _has_error(erc, {"DANGLING_PIN"}) else 1.0)
                l2_dc_path_valid.append(0.0 if _has_error(erc, {"NO_DC_PATH_TO_GROUND"}) else 1.0)
                l2_ground_valid.append(0.0 if _has_error(erc, _GROUND_ERROR_CODES) else 1.0)
                if _has_error(erc, {"UNSUPPORTED_COMPONENT_TYPE"}):
                    has_gt_label = gt_detections is not None or gt_ir is not None
                    if has_gt_label:
                        gt_has_unsupported = (
                            gt_detections is not None
                            and any(
                                d.type == ComponentType.UNSUPPORTED_SYMBOL for d in gt_detections
                            )
                        ) or (
                            gt_ir is not None
                            and any(
                                c.type == ComponentType.UNSUPPORTED_SYMBOL
                                for c in gt_ir.components
                            )
                        )
                        if gt_has_unsupported:
                            unsupported_tp += 1
                        else:
                            unsupported_fp += 1

            iso = None
            net_mapping: dict[str, str] | None = None
            component_mapping: dict[str, str] | None = None
            unpolarized_refdes: set[str] | None = None
            if gt_ir is not None and (3 in req_levels or 5 in req_levels):
                iso = find_bipartite_isomorphism(parse_res.circuit_ir, gt_ir)
                if iso is not None:
                    net_mapping, component_mapping, unpolarized_refdes = iso

            if 3 in req_levels and gt_ir is not None:
                l3_iso.append(1.0 if iso is not None else 0.0)
                tp = compute_terminal_pair_prf1(parse_res.circuit_ir, gt_ir)
                l3_f1.append(tp["f1"])
                l3_edits.append(tp["edit_count"])
                l3_ned.append(tp["ned"])

            if 4 in req_levels and sim_res is not None:
                l4_overall.append(1.0 if sim_res.converged else 0.0)
                if analysis_mode in {AnalysisMode.OP, AnalysisMode.BOTH}:
                    l4_op.append(1.0 if (sim_res.converged and sim_res.dc_op is not None) else 0.0)
                if analysis_mode in {AnalysisMode.AC, AnalysisMode.BOTH}:
                    l4_ac.append(
                        1.0 if (sim_res.converged and sim_res.ac_sweep is not None) else 0.0
                    )

            if 5 in req_levels and sim_res is not None and gt_sim is not None:
                if gt_sim.dc_op is not None or gt_sim.ac_sweep is not None:
                    allow_flip = _allows_180_phase_flip(gt_ir, parse_res.circuit_ir)
                    ok_1 = _compare_functional(
                        sim_res,
                        gt_sim,
                        rel_tol=0.01,
                        allow_180_phase_flip=allow_flip,
                        net_mapping=net_mapping,
                        component_mapping=component_mapping,
                        unpolarized_refdes=unpolarized_refdes,
                    )
                    ok_5 = _compare_functional(
                        sim_res,
                        gt_sim,
                        rel_tol=0.05,
                        allow_180_phase_flip=allow_flip,
                        net_mapping=net_mapping,
                        component_mapping=component_mapping,
                        unpolarized_refdes=unpolarized_refdes,
                    )
                    l5_tol1.append(1.0 if ok_1 else 0.0)
                    l5_tol5.append(1.0 if ok_5 else 0.0)

        box_map = compute_box_map(det_preds_all, det_gts_all) if det_gts_all else None
        port_metrics = compute_port_oks_l2(det_preds_all, det_gts_all) if det_gts_all else None
        cer, wer = compute_cer_wer(ocr_preds_all, ocr_gts_all) if ocr_gts_all else (None, None)
        unsupported_denom = unsupported_tp + unsupported_fp
        unsupported_refusal_precision = (
            float(unsupported_tp / unsupported_denom) if unsupported_denom > 0 else None
        )

        return {
            "manifest_path": str(path),
            "n_total_samples": len(samples),
            "use_oracle_perception": self.use_oracle_perception,
            "levels_requested": sorted(req_levels),
            "caveats": caveats,
            "level1_perception": {
                "n_evaluated": l1_samples,
                "map50": box_map["map50"] if box_map is not None else None,
                "map50_95": box_map["map50_95"] if box_map is not None else None,
                "mean_port_oks": port_metrics["mean_oks"] if port_metrics is not None else None,
                "mean_port_l2_px": port_metrics["mean_l2_px"] if port_metrics is not None else None,
                "mean_wire_iou": _mean_or_none(wire_ious),
                "cer": cer,
                "wer": wer,
            },
            "level2_erc": {
                "n_evaluated": len(l2_passed),
                "pass_rate": _mean_or_none(l2_passed),
                "zero_dangling_rate": _mean_or_none(l2_zero_dangling),
                "dc_path_valid_rate": _mean_or_none(l2_dc_path_valid),
                "ground_valid_rate": _mean_or_none(l2_ground_valid),
                "unsupported_refusal_precision": unsupported_refusal_precision,
            },
            "level3_topology": {
                "n_evaluated": len(l3_iso),
                "bipartite_isomorphism_rate": _mean_or_none(l3_iso),
                "mean_terminal_pair_f1": _mean_or_none(l3_f1),
                "mean_edit_count": _mean_or_none(l3_edits),
                "mean_ned": _mean_or_none(l3_ned),
            },
            "level4_executability": {
                "n_evaluated": len(l4_overall),
                "overall_rate": _mean_or_none(l4_overall),
                "op_rate": _mean_or_none(l4_op),
                "ac_rate": _mean_or_none(l4_ac),
            },
            "level5_functional": {
                "n_evaluated": len(l5_tol1),
                "tol_1pct_rate": _mean_or_none(l5_tol1),
                "tol_5pct_rate": _mean_or_none(l5_tol5),
            },
        }
