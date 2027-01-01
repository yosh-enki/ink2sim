"""OFAT (One-Factor-at-a-Time) experiment runner, diagnostics, and summary CSV logger.

Enforces validation-only selection by default (refusing ``*test*`` manifests unless
``allow_test=True`` is explicitly passed), reuses the exact production
``PipelineOrchestrator`` + ``FiveLevelEvalRunner`` + ``benchmark_runtime`` stack, and
writes structured JSON artifacts under ``reports/ofat/<EXP_ID>/`` plus an upserted row
in ``reports/ofat/summary.csv``.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ink2sim.domain.analysis import AnalysisMode, SimulationResult
from ink2sim.domain.registry import ComponentType
from ink2sim.pipeline.config import PipelineConfig
from ink2sim.pipeline.orchestrator import PipelineOrchestrator
from training.eval.benchmark_runtime import RuntimeBenchmarkReport, benchmark_runtime
from training.eval.metrics import bbox_iou
from training.eval.runner import FiveLevelEvalRunner

_STRUCTURAL_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.TEXT, ComponentType.JUNCTION, ComponentType.CROSSOVER}
)
_TEST_SPLIT_RE = re.compile(r"(?:^|[_\-\s/\\])test(?:$|[_\-\s.])", re.IGNORECASE)

OFAT_SUMMARY_COLUMNS: tuple[str, ...] = (
    "exp_id",
    "track",
    "parent_anchor",
    "single_factor_changed",
    "val_primary_metric",
    "val_l1_map50",
    "val_l1_cer",
    "val_l2_erc",
    "val_l3_iso",
    "val_l3_f1",
    "val_l4_ac",
    "val_l5_1pct",
    "val_l5_5pct",
    "cghd_val_key_metric",
    "cuda_lat_ms",
    "peak_vram_gib",
    "decision",
    "artifact_path",
)


def validate_manifest_split(manifest_path: Path, *, allow_test: bool = False) -> None:
    """Enforce Validation-Only Selection by blocking ``*test*`` manifests unless unlocked."""
    if allow_test:
        return
    name = Path(manifest_path).name
    if _TEST_SPLIT_RE.search(name):
        raise ValueError(
            f"Validation-only guard blocked test manifest '{manifest_path}'. "
            "OFAT tuning and Promote/Reject decisions must use val splits only "
            "(pass allow_test=True only for final end-of-track lock-in)."
        )


def upsert_summary_csv(csv_path: Path, row: dict[str, Any]) -> None:
    """Insert or update ``row`` keyed by ``exp_id`` in ``reports/ofat/summary.csv``."""
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    normalized = {col: str(row.get(col, "")) for col in OFAT_SUMMARY_COLUMNS}
    exp_id = normalized["exp_id"]
    if not exp_id:
        raise ValueError("OFAT summary row must contain a non-empty 'exp_id'.")

    rows: list[dict[str, str]] = []
    updated = False
    if target.is_file():
        with target.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for existing in reader:
                clean = {col: str(existing.get(col, "")) for col in OFAT_SUMMARY_COLUMNS}
                if clean["exp_id"] == exp_id:
                    rows.append(normalized)
                    updated = True
                else:
                    rows.append(clean)
    if not updated:
        rows.append(normalized)

    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(OFAT_SUMMARY_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def _metric_get(eval_report: dict[str, Any], section: str, key: str) -> float | None:
    sec = eval_report.get(section)
    if not isinstance(sec, dict):
        return None
    val = sec.get(key)
    return None if val is None else float(val)


def compute_metric_deltas(
    candidate_eval: dict[str, Any],
    anchor_eval: dict[str, Any],
) -> dict[str, float | None]:
    """Compute signed metric deltas ``candidate - anchor`` across Levels 1–5."""
    specs: tuple[tuple[str, str, str], ...] = (
        ("l1_map50", "level1_perception", "map50"),
        ("l1_map50_95", "level1_perception", "map50_95"),
        ("l1_port_oks", "level1_perception", "mean_port_oks"),
        ("l1_wire_iou", "level1_perception", "mean_wire_iou"),
        ("l1_cer", "level1_perception", "cer"),
        ("l1_wer", "level1_perception", "wer"),
        ("l2_erc_pass", "level2_erc", "pass_rate"),
        ("l2_zero_dangling", "level2_erc", "zero_dangling_rate"),
        ("l3_iso", "level3_topology", "bipartite_isomorphism_rate"),
        ("l3_f1", "level3_topology", "mean_terminal_pair_f1"),
        ("l3_edit_count", "level3_topology", "mean_edit_count"),
        ("l4_overall", "level4_executability", "overall_rate"),
        ("l4_op", "level4_executability", "op_rate"),
        ("l4_ac", "level4_executability", "ac_rate"),
        ("l5_tol_1pct", "level5_functional", "tol_1pct_rate"),
        ("l5_tol_5pct", "level5_functional", "tol_5pct_rate"),
    )
    deltas: dict[str, float | None] = {}
    for name, sec, key in specs:
        c_val = _metric_get(candidate_eval, sec, key)
        a_val = _metric_get(anchor_eval, sec, key)
        deltas[name] = None if (c_val is None or a_val is None) else float(c_val - a_val)
    return deltas


def _resolve_manifest_path(manifest_dir: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else manifest_dir / candidate


def _infer_sample_analysis_mode(sample: dict[str, Any]) -> AnalysisMode:
    raw_mode = sample.get("analysis_mode")
    if raw_mode is not None:
        return AnalysisMode(raw_mode)
    raw_sim = sample.get("ground_truth_sim")
    if raw_sim is not None:
        gt_sim = SimulationResult.model_validate(raw_sim)
        if gt_sim.dc_op is not None and gt_sim.ac_sweep is not None:
            return AnalysisMode.BOTH
        if gt_sim.ac_sweep is not None:
            return AnalysisMode.AC
    return AnalysisMode.OP


def collect_val_diagnostics(
    orchestrator: PipelineOrchestrator,
    manifest_path: Path,
    *,
    overlap_iou: float = 0.45,
) -> dict[str, Any]:
    """Collect granular ERC error, unresolved text, and overlapping-component diagnostics."""
    path = Path(manifest_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples: list[dict[str, Any]] = payload.get("samples", [])
    manifest_dir = path.parent

    erc_error_counts: Counter[str] = Counter()
    erc_warning_counts: Counter[str] = Counter()
    overlap_pair_types: Counter[str] = Counter()
    erc_failed_samples = 0
    unresolved_texts_total = 0
    samples_with_unresolved = 0
    samples_with_overlap = 0
    overlap_pairs_total = 0
    failed_sample_ids: list[str] = []

    for idx, sample in enumerate(samples):
        raw_img = sample.get("image_path")
        if raw_img is None:
            continue
        sample_id = str(sample.get("id", f"sample_{idx}"))
        img_path = _resolve_manifest_path(manifest_dir, str(raw_img))

        norm = orchestrator.preprocessor.normalize(img_path)
        dets = orchestrator.detector.detect(norm)
        comp_dets = [d for d in dets if d.type not in _STRUCTURAL_TYPES]
        sample_overlaps = 0
        for i in range(len(comp_dets)):
            for j in range(i + 1, len(comp_dets)):
                if bbox_iou(comp_dets[i].bbox, comp_dets[j].bbox) >= overlap_iou:
                    sample_overlaps += 1
                    pair_label = "+".join(
                        sorted((comp_dets[i].type.value, comp_dets[j].type.value))
                    )
                    overlap_pair_types[pair_label] += 1
        if sample_overlaps > 0:
            samples_with_overlap += 1
            overlap_pairs_total += sample_overlaps

        mode = _infer_sample_analysis_mode(sample)
        parse_res = orchestrator.parse(img_path, analysis_mode=mode)
        if not parse_res.erc_report.passed:
            erc_failed_samples += 1
            failed_sample_ids.append(sample_id)
        for diag in parse_res.erc_report.diagnostics:
            if diag.severity == "error":
                erc_error_counts[diag.code] += 1
            else:
                erc_warning_counts[diag.code] += 1
        n_unres = len(parse_res.circuit_ir.unresolved_texts)
        if n_unres > 0:
            samples_with_unresolved += 1
            unresolved_texts_total += n_unres

    return {
        "n_samples": len(samples),
        "overlap_iou_threshold": float(overlap_iou),
        "erc_failed_samples": erc_failed_samples,
        "erc_error_counts": dict(sorted(erc_error_counts.items())),
        "erc_warning_counts": dict(sorted(erc_warning_counts.items())),
        "unresolved_texts_total": unresolved_texts_total,
        "samples_with_unresolved_texts": samples_with_unresolved,
        "samples_with_component_overlap": samples_with_overlap,
        "component_overlap_pairs_total": overlap_pairs_total,
        "overlap_pair_types": dict(sorted(overlap_pair_types.items())),
        "erc_failed_sample_ids": failed_sample_ids,
    }


def _fmt_with_delta(value: float | None, delta: float | None, *, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    base = f"{value:.{digits}f}"
    if delta is None:
        return base
    sign = "+" if delta >= 0 else ""
    return f"{base} ({sign}{delta:.{digits}f})"


def run_ofat_experiment(
    *,
    exp_id: str,
    track: str,
    parent_anchor: str,
    single_factor_changed: str,
    models_dir: Path,
    val_manifest: Path,
    config: PipelineConfig,
    reports_root: Path = Path("reports/ofat"),
    decision: str = "TBD",
    primary_metric_summary: str | None = None,
    cghd_val_key_metric: str = "N/A (not local)",
    run_diagnostics: bool = True,
    run_runtime_bench: bool = True,
    runtime_max_images: int | None = None,
    allow_test: bool = False,
    update_summary: bool = True,
) -> dict[str, Any]:
    """Run a single controlled OFAT experiment on ``val_manifest`` and write artifacts."""
    validate_manifest_split(val_manifest, allow_test=allow_test)
    out_dir = Path(reports_root) / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)

    orchestrator = PipelineOrchestrator.from_models_dir(Path(models_dir), config=config)
    runner = FiveLevelEvalRunner(orchestrator=orchestrator, use_oracle_perception=False)
    eval_val = runner.evaluate_manifest(Path(val_manifest))
    (out_dir / "eval_val.json").write_text(
        json.dumps(eval_val, indent=2) + "\n",
        encoding="utf-8",
    )

    diagnostics: dict[str, Any] | None = None
    if run_diagnostics:
        diagnostics = collect_val_diagnostics(orchestrator, Path(val_manifest))
        (out_dir / "diagnostics_val.json").write_text(
            json.dumps(diagnostics, indent=2) + "\n",
            encoding="utf-8",
        )

    runtime_report: RuntimeBenchmarkReport | None = None
    if run_runtime_bench:
        payload = json.loads(Path(val_manifest).read_text(encoding="utf-8"))
        manifest_dir = Path(val_manifest).parent
        image_paths = [
            _resolve_manifest_path(manifest_dir, str(s["image_path"]))
            for s in payload.get("samples", [])
            if s.get("image_path") is not None
        ]
        if runtime_max_images is not None:
            image_paths = image_paths[:runtime_max_images]
        runtime_report = benchmark_runtime(
            Path(models_dir),
            image_paths,
            device=config.device,
            wire_mode=config.wire_mode,
            warmup_runs=2,
            config=config,
            orchestrator=orchestrator,
        )
        (out_dir / "runtime_cuda.json").write_text(
            json.dumps(runtime_report.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )

    anchor_eval_path = Path(reports_root) / parent_anchor / "eval_val.json"
    deltas: dict[str, float | None] | None = None
    if parent_anchor not in ("", "-") and anchor_eval_path.is_file():
        anchor_eval = json.loads(anchor_eval_path.read_text(encoding="utf-8"))
        deltas = compute_metric_deltas(eval_val, anchor_eval)

    lat_ms = (
        round(runtime_report.median_latency_s * 1000.0, 1) if runtime_report is not None else None
    )
    vram_gib = (
        round(runtime_report.peak_vram_gb, 3)
        if (runtime_report is not None and runtime_report.peak_vram_gb is not None)
        else None
    )

    l1_map50 = _metric_get(eval_val, "level1_perception", "map50")
    l1_cer = _metric_get(eval_val, "level1_perception", "cer")
    l2_erc = _metric_get(eval_val, "level2_erc", "pass_rate")
    l3_iso = _metric_get(eval_val, "level3_topology", "bipartite_isomorphism_rate")
    l3_f1 = _metric_get(eval_val, "level3_topology", "mean_terminal_pair_f1")
    l4_ac = _metric_get(eval_val, "level4_executability", "ac_rate")
    l5_1 = _metric_get(eval_val, "level5_functional", "tol_1pct_rate")
    l5_5 = _metric_get(eval_val, "level5_functional", "tol_5pct_rate")

    if primary_metric_summary is None:
        primary_metric_summary = (
            f"L5@1%={_fmt_with_delta(l5_1, deltas['l5_tol_1pct'] if deltas else None)}; "
            f"L3Iso={_fmt_with_delta(l3_iso, deltas['l3_iso'] if deltas else None)}"
        )

    summary_row = {
        "exp_id": exp_id,
        "track": track,
        "parent_anchor": parent_anchor,
        "single_factor_changed": single_factor_changed,
        "val_primary_metric": primary_metric_summary,
        "val_l1_map50": _fmt_with_delta(l1_map50, deltas["l1_map50"] if deltas else None),
        "val_l1_cer": _fmt_with_delta(l1_cer, deltas["l1_cer"] if deltas else None),
        "val_l2_erc": _fmt_with_delta(l2_erc, deltas["l2_erc_pass"] if deltas else None),
        "val_l3_iso": _fmt_with_delta(l3_iso, deltas["l3_iso"] if deltas else None),
        "val_l3_f1": _fmt_with_delta(l3_f1, deltas["l3_f1"] if deltas else None),
        "val_l4_ac": _fmt_with_delta(l4_ac, deltas["l4_ac"] if deltas else None),
        "val_l5_1pct": _fmt_with_delta(l5_1, deltas["l5_tol_1pct"] if deltas else None),
        "val_l5_5pct": _fmt_with_delta(l5_5, deltas["l5_tol_5pct"] if deltas else None),
        "cghd_val_key_metric": cghd_val_key_metric,
        "cuda_lat_ms": f"{lat_ms:.1f}" if lat_ms is not None else "N/A",
        "peak_vram_gib": f"{vram_gib:.3f}" if vram_gib is not None else "N/A",
        "decision": decision,
        "artifact_path": f"{Path(reports_root) / exp_id}/",
    }

    experiment_record: dict[str, Any] = {
        "schema_version": "1.0",
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "exp_id": exp_id,
        "track": track,
        "parent_anchor": parent_anchor,
        "single_factor_changed": single_factor_changed,
        "decision": decision,
        "models_dir": str(models_dir),
        "manifest_version": orchestrator.manifest_version,
        "val_manifest": str(val_manifest),
        "config": config.model_dump(mode="json"),
        "eval_val": eval_val,
        "deltas_vs_anchor": deltas,
        "diagnostics_val": diagnostics,
        "runtime_summary": (
            {
                "providers": runtime_report.providers,
                "median_latency_ms": lat_ms,
                "p95_latency_ms": round(runtime_report.p95_latency_s * 1000.0, 1),
                "peak_vram_gib": vram_gib,
                "stage_median_ms": runtime_report.stage_median_ms,
                "passed_latency_gate": runtime_report.passed_latency_gate,
                "passed_vram_gate": runtime_report.passed_vram_gate,
                "passed": runtime_report.passed,
            }
            if runtime_report is not None
            else None
        ),
        "summary_row": summary_row,
    }
    (out_dir / "experiment.json").write_text(
        json.dumps(experiment_record, indent=2) + "\n",
        encoding="utf-8",
    )

    if update_summary:
        upsert_summary_csv(Path(reports_root) / "summary.csv", summary_row)

    return experiment_record


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a controlled OFAT experiment on val split.")
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--track", required=True)
    parser.add_argument("--parent-anchor", default="-")
    parser.add_argument("--factor", required=True)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--val-manifest",
        type=Path,
        default=Path("data/processed/eval_manifests/val.json"),
    )
    parser.add_argument("--config", type=Path, default=Path("configs/dl_hybrid.yaml"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    parser.add_argument("--reports-root", type=Path, default=Path("reports/ofat"))
    parser.add_argument("--decision", default="TBD")
    parser.add_argument("--skip-diagnostics", action="store_true")
    parser.add_argument("--skip-runtime", action="store_true")
    parser.add_argument("--runtime-max-images", type=int, default=None)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--no-summary", action="store_true")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=JSON_VALUE",
        help="Override a single PipelineConfig field (repeatable).",
    )
    return parser


def _apply_config_overrides(cfg: PipelineConfig, overrides: Sequence[str]) -> PipelineConfig:
    updates: dict[str, Any] = {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid --override '{item}'; expected KEY=JSON_VALUE.")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        try:
            val = json.loads(raw_val)
        except json.JSONDecodeError:
            val = raw_val
        updates[key] = val
    return cfg.model_copy(update=updates) if updates else cfg


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m training.eval.ofat``."""
    args = _build_parser().parse_args(argv)
    cfg = PipelineConfig.from_yaml(args.config).model_copy(update={"device": args.device})
    cfg = _apply_config_overrides(cfg, args.override)
    rec = run_ofat_experiment(
        exp_id=args.exp_id,
        track=args.track,
        parent_anchor=args.parent_anchor,
        single_factor_changed=args.factor,
        models_dir=args.models_dir,
        val_manifest=args.val_manifest,
        config=cfg,
        reports_root=args.reports_root,
        decision=args.decision,
        run_diagnostics=not args.skip_diagnostics,
        run_runtime_bench=not args.skip_runtime,
        runtime_max_images=args.runtime_max_images,
        allow_test=args.allow_test,
        update_summary=not args.no_summary,
    )
    print(json.dumps(rec["summary_row"], indent=2))
    return 0


__all__ = [
    "OFAT_SUMMARY_COLUMNS",
    "collect_val_diagnostics",
    "compute_metric_deltas",
    "main",
    "run_ofat_experiment",
    "upsert_summary_csv",
    "validate_manifest_split",
]

if __name__ == "__main__":
    raise SystemExit(main())
