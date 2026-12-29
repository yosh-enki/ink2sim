"""Controlled 5-level ablation suite and non-nested Markdown/JSON report generator.

Runs a configurable matrix of wire-segmentation, crossing-resolution, and
text-component association settings through ``FiveLevelEvalRunner`` (sharing
the exact production ``PipelineOrchestrator``), keeping all five evaluation
levels strictly separate and PyTorch-free.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from ink2sim.pipeline.config import PipelineConfig
from ink2sim.pipeline.orchestrator import PipelineOrchestrator
from training.eval.runner import FiveLevelEvalRunner

WireMode = Literal["ip", "unet"]
CrossingMode = Literal["off", "180deg", "twopass"]
AssocMode = Literal["nearest", "hungarian3"]

_LEVEL_KEYS: tuple[str, ...] = (
    "level1_perception",
    "level2_erc",
    "level3_topology",
    "level4_executability",
    "level5_functional",
)
_REAL_CAMERA_SPLIT_RE = re.compile(
    r"(?:^|[_\-\s])(?:cghd|digitize|circuit1k|camera|real(?:$|[_\-\s\d]|cam))"
)


@dataclass(frozen=True)
class AblationRunSpec:
    """Single controlled ablation configuration over wire, crossing, and association stages."""

    name: str
    wire_mode: WireMode
    crossing_mode: CrossingMode
    assoc_mode: AssocMode


DEFAULT_ABLATION_MATRIX: tuple[AblationRunSpec, ...] = (
    AblationRunSpec(
        name="dl_hybrid_full",
        wire_mode="unet",
        crossing_mode="180deg",
        assoc_mode="hungarian3",
    ),
    AblationRunSpec(
        name="ip_wire_baseline",
        wire_mode="ip",
        crossing_mode="180deg",
        assoc_mode="hungarian3",
    ),
    AblationRunSpec(
        name="crossing_off",
        wire_mode="unet",
        crossing_mode="off",
        assoc_mode="hungarian3",
    ),
    AblationRunSpec(
        name="crossing_twopass",
        wire_mode="unet",
        crossing_mode="twopass",
        assoc_mode="hungarian3",
    ),
    AblationRunSpec(
        name="assoc_nearest",
        wire_mode="unet",
        crossing_mode="180deg",
        assoc_mode="nearest",
    ),
)

ORACLE_IP_ABLATION_MATRIX: tuple[AblationRunSpec, ...] = (
    AblationRunSpec(
        name="ip_180_hungarian3",
        wire_mode="ip",
        crossing_mode="180deg",
        assoc_mode="hungarian3",
    ),
    AblationRunSpec(
        name="ip_off_hungarian3",
        wire_mode="ip",
        crossing_mode="off",
        assoc_mode="hungarian3",
    ),
    AblationRunSpec(
        name="ip_twopass_hungarian3",
        wire_mode="ip",
        crossing_mode="twopass",
        assoc_mode="hungarian3",
    ),
    AblationRunSpec(
        name="ip_180_nearest",
        wire_mode="ip",
        crossing_mode="180deg",
        assoc_mode="nearest",
    ),
)


def _is_real_camera_split(dataset_name: str) -> bool:
    """Return True when ``dataset_name`` identifies a real-camera / hand-drawn benchmark split."""
    lower = dataset_name.lower()
    if "synthetic" in lower:
        return False
    return bool(_REAL_CAMERA_SPLIT_RE.search(lower))


def _fmt_metric(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        return f"{value:.3f}"
    return str(value)


def _evaluate_port_head_contingency(
    datasets: dict[str, Any],
    *,
    threshold: float,
) -> dict[str, Any]:
    """Check whether any real-camera split falls below ``threshold`` on Level-1 mean port OKS."""
    triggered_splits: list[dict[str, Any]] = []
    real_camera_evaluated = 0

    for dataset_name, ds_entry in datasets.items():
        if not _is_real_camera_split(dataset_name):
            continue
        runs = ds_entry.get("runs") or {}
        for run_name, run_entry in runs.items():
            l1 = run_entry.get("level1_perception") or {}
            raw_oks = l1.get("mean_port_oks")
            if raw_oks is None:
                continue
            oks = float(raw_oks)
            real_camera_evaluated += 1
            if not math.isfinite(oks) or oks < threshold:
                triggered_splits.append(
                    {
                        "dataset": dataset_name,
                        "run": run_name,
                        "mean_port_oks": oks,
                        "is_real_camera": True,
                    }
                )

    triggered = bool(triggered_splits)
    recommendation: str | None = None
    if triggered:
        split_list = ", ".join(
            (
                f"{item['dataset']}/{item['run']} ({item['mean_port_oks']:.3f} < {threshold:.3f})"
                if math.isfinite(item["mean_port_oks"])
                else (
                    f"{item['dataset']}/{item['run']} "
                    f"({item['mean_port_oks']}, non-finite; threshold {threshold:.3f})"
                )
            )
            for item in triggered_splits
        )
        recommendation = (
            "Real-camera Level-1 mean_port_oks fell below the contingency threshold "
            f"({threshold:.3f}) or was non-finite on: {split_list}. Train and register the "
            "decoupled CropPortHeadRefiner (training/models/port_heatmap.py) in "
            "models/manifest.yaml under `port_head` and re-run this ablation suite."
        )

    return {
        "threshold": float(threshold),
        "triggered": triggered,
        "triggered_splits": triggered_splits,
        "real_camera_splits_evaluated": real_camera_evaluated,
        "recommendation": recommendation,
    }


def _collect_caveats_by_dataset(report: dict[str, Any]) -> dict[str, list[str]]:
    raw_map = report.get("caveats_by_dataset")
    datasets = report.get("datasets") or {}
    collected: dict[str, list[str]] = {}

    if isinstance(raw_map, dict):
        for ds_name, items in raw_map.items():
            collected[str(ds_name)] = [str(c) for c in (items or []) if str(c).strip()]

    for ds_name, ds_entry in datasets.items():
        bucket = collected.setdefault(str(ds_name), [])
        for c in ds_entry.get("caveats") or []:
            text = str(c).strip()
            if text and text not in bucket:
                bucket.append(text)
        for run_entry in (ds_entry.get("runs") or {}).values():
            for c in run_entry.get("caveats") or []:
                text = str(c).strip()
                if text and text not in bucket:
                    bucket.append(text)

    return collected


def _render_md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def render_ablation_markdown(report: dict[str, Any]) -> str:
    """Render a structured 5-level ablation JSON report dict as non-nested Markdown."""
    datasets: dict[str, Any] = report.get("datasets") or {}
    raw_contingency = report.get("port_head_contingency")
    if isinstance(raw_contingency, dict):
        contingency = raw_contingency
        threshold = float(contingency.get("threshold", 0.75))
    else:
        threshold = float(report.get("port_oks_contingency_threshold", 0.75))
        contingency = _evaluate_port_head_contingency(datasets, threshold=threshold)

    use_oracle = bool(report.get("use_oracle_perception", False))
    models_dir = report.get("models_dir")
    manifest_version = report.get("manifest_version")

    perception_label = "oracle (IP baseline only)" if use_oracle else "live ONNX bundle"
    lines: list[str] = [
        "# ink2sim — 5-Level Controlled Ablation Report",
        "",
        f"- **Perception Mode:** {perception_label}",
        f"- **Models Dir:** `{models_dir}`" if models_dir else "- **Models Dir:** `None`",
    ]
    if manifest_version:
        lines.append(f"- **Manifest Version:** `{manifest_version}`")
    lines.append(f"- **Port-Head Contingency Threshold:** `{threshold:.3f}`")
    lines.append("")

    # CropPortHeadRefiner contingency banner.
    lines.extend(["## Port-Head Contingency Status", ""])
    if contingency.get("triggered"):
        triggered_items = contingency.get("triggered_splits") or []
        has_non_finite = any(
            not math.isfinite(float(item["mean_port_oks"])) for item in triggered_items
        )
        reason = (
            f"real-camera `mean_port_oks < {threshold:.3f}` or non-finite"
            if has_non_finite
            else f"real-camera `mean_port_oks < {threshold:.3f}`"
        )
        lines.append(
            f"> **WARNING — CONTINGENCY TRIGGERED:** `CropPortHeadRefiner` recommended ({reason})."
        )
        lines.append(">")
        for item in triggered_items:
            oks_val = float(item["mean_port_oks"])
            oks_str = f"{oks_val:.3f}" if math.isfinite(oks_val) else _fmt_metric(oks_val)
            lines.append(
                f"> - `{item['dataset']}` / `{item['run']}`: "
                f"`mean_port_oks = {oks_str}` "
                f"(threshold `{threshold:.3f}`)"
            )
        lines.append(">")
        lines.append(
            "> Action: Train the decoupled `CropPortHeadRefiner` "
            "(`training/models/port_heatmap.py`), register it under `port_head` in "
            "`models/manifest.yaml`, and re-run the ablation suite."
        )
    elif int(contingency.get("real_camera_splits_evaluated", 0)) > 0:
        lines.append(
            f"> **OK:** All evaluated real-camera splits achieved "
            f"`mean_port_oks >= {threshold:.3f}`. `CropPortHeadRefiner` contingency not needed."
        )
    else:
        lines.append(
            "> **N/A:** No real-camera split with port keypoint ground truth was evaluated; "
            "port-head contingency remains unchecked."
        )
    lines.append("")

    # Per-dataset non-nested 5-level tables.
    for dataset_name, ds_entry in datasets.items():
        n_total = ds_entry.get("n_total_samples", "?")
        manifest_path = ds_entry.get("manifest_path", "")
        runs: dict[str, Any] = ds_entry.get("runs") or {}
        split_kind = "real-camera" if _is_real_camera_split(dataset_name) else "synthetic/other"
        lines.extend(
            [
                f"## Dataset: `{dataset_name}`",
                "",
                f"- **Split Class:** {split_kind}",
                f"- **Samples:** `{n_total}`",
                f"- **Manifest:** `{manifest_path}`",
                "",
                "### Non-Nested 5-Level Summary",
                "",
            ]
        )

        summary_headers = (
            "Run",
            "Wire",
            "Crossing",
            "Assoc",
            "L1 mAP@0.5",
            "L1 Port OKS",
            "L1 Wire IoU",
            "L1 CER",
            "L2 ERC Pass",
            "L2 Refusal Prec",
            "L3 Iso",
            "L3 F1",
            "L3 NED",
            "L4 Overall",
            "L4 OP",
            "L4 AC",
            "L5 @1%",
            "L5 @5%",
        )
        summary_rows: list[list[str]] = []
        l1_rows: list[list[str]] = []
        l2_rows: list[list[str]] = []
        l3_rows: list[list[str]] = []
        l4_rows: list[list[str]] = []
        l5_rows: list[list[str]] = []

        for run_name, run_entry in runs.items():
            cfg = run_entry.get("config") or {}
            wire = str(cfg.get("wire_mode", "—"))
            crossing = str(cfg.get("crossing_mode", "—"))
            assoc = str(cfg.get("assoc_mode", "—"))
            l1 = run_entry.get("level1_perception") or {}
            l2 = run_entry.get("level2_erc") or {}
            l3 = run_entry.get("level3_topology") or {}
            l4 = run_entry.get("level4_executability") or {}
            l5 = run_entry.get("level5_functional") or {}

            summary_rows.append(
                [
                    f"`{run_name}`",
                    wire,
                    crossing,
                    assoc,
                    _fmt_metric(l1.get("map50")),
                    _fmt_metric(l1.get("mean_port_oks")),
                    _fmt_metric(l1.get("mean_wire_iou")),
                    _fmt_metric(l1.get("cer")),
                    _fmt_metric(l2.get("pass_rate")),
                    _fmt_metric(l2.get("unsupported_refusal_precision")),
                    _fmt_metric(l3.get("bipartite_isomorphism_rate")),
                    _fmt_metric(l3.get("mean_terminal_pair_f1")),
                    _fmt_metric(l3.get("mean_ned")),
                    _fmt_metric(l4.get("overall_rate")),
                    _fmt_metric(l4.get("op_rate")),
                    _fmt_metric(l4.get("ac_rate")),
                    _fmt_metric(l5.get("tol_1pct_rate")),
                    _fmt_metric(l5.get("tol_5pct_rate")),
                ]
            )
            l1_rows.append(
                [
                    f"`{run_name}`",
                    _fmt_metric(l1.get("n_evaluated")),
                    _fmt_metric(l1.get("map50")),
                    _fmt_metric(l1.get("map50_95")),
                    _fmt_metric(l1.get("mean_port_oks")),
                    _fmt_metric(l1.get("mean_port_l2_px")),
                    _fmt_metric(l1.get("mean_wire_iou")),
                    _fmt_metric(l1.get("cer")),
                    _fmt_metric(l1.get("wer")),
                ]
            )
            l2_rows.append(
                [
                    f"`{run_name}`",
                    _fmt_metric(l2.get("n_evaluated")),
                    _fmt_metric(l2.get("pass_rate")),
                    _fmt_metric(l2.get("zero_dangling_rate")),
                    _fmt_metric(l2.get("dc_path_valid_rate")),
                    _fmt_metric(l2.get("ground_valid_rate")),
                    _fmt_metric(l2.get("unsupported_refusal_precision")),
                ]
            )
            l3_rows.append(
                [
                    f"`{run_name}`",
                    _fmt_metric(l3.get("n_evaluated")),
                    _fmt_metric(l3.get("bipartite_isomorphism_rate")),
                    _fmt_metric(l3.get("mean_terminal_pair_f1")),
                    _fmt_metric(l3.get("mean_edit_count")),
                    _fmt_metric(l3.get("mean_ned")),
                ]
            )
            l4_rows.append(
                [
                    f"`{run_name}`",
                    _fmt_metric(l4.get("n_evaluated")),
                    _fmt_metric(l4.get("overall_rate")),
                    _fmt_metric(l4.get("op_rate")),
                    _fmt_metric(l4.get("ac_rate")),
                ]
            )
            l5_rows.append(
                [
                    f"`{run_name}`",
                    _fmt_metric(l5.get("n_evaluated")),
                    _fmt_metric(l5.get("tol_1pct_rate")),
                    _fmt_metric(l5.get("tol_5pct_rate")),
                ]
            )

        lines.extend(_render_md_table(summary_headers, summary_rows))
        lines.extend(["", "### Level 1 — Visual Perception", ""])
        lines.extend(
            _render_md_table(
                (
                    "Run",
                    "n",
                    "mAP@0.5",
                    "mAP@0.5:0.95",
                    "Port OKS",
                    "Port L2 (px)",
                    "Wire IoU",
                    "CER",
                    "WER",
                ),
                l1_rows,
            )
        )
        lines.extend(["", "### Level 2 — Schema & Static ERC Validity", ""])
        lines.extend(
            _render_md_table(
                (
                    "Run",
                    "n",
                    "ERC Pass",
                    "Zero Dangling",
                    "DC Path Valid",
                    "Ground Valid",
                    "Unsupported Refusal Prec",
                ),
                l2_rows,
            )
        )
        lines.extend(["", "### Level 3 — Topological Graph Equivalence", ""])
        lines.extend(
            _render_md_table(
                ("Run", "n", "Bipartite Iso", "Terminal-Pair F1", "Edit Count", "NED"),
                l3_rows,
            )
        )
        lines.extend(["", "### Level 4 — Simulator Executability", ""])
        lines.extend(
            _render_md_table(("Run", "n", "Overall", "DC OP", "AC Sweep"), l4_rows)
        )
        lines.extend(["", "### Level 5 — Functional Electrical Equivalence", ""])
        lines.extend(_render_md_table(("Run", "n", "Tol 1%", "Tol 5%"), l5_rows))
        lines.append("")

    # Optional HOG + Linear SVM isolated-symbol baseline section.
    hog_bench = report.get("hog_svm_benchmark")
    if isinstance(hog_bench, dict) and hog_bench:
        lines.extend(["## HOG + Linear SVM Isolated-Symbol Baseline", ""])
        hog_rows = [[f"`{key}`", _fmt_metric(val)] for key, val in hog_bench.items()]
        lines.extend(_render_md_table(("Metric", "Value"), hog_rows))
        lines.append("")

    # Dataset caveats & scope notes section.
    caveats_by_ds = _collect_caveats_by_dataset(report)
    lines.extend(["## Dataset Caveats & Scope Notes", ""])
    emitted_caveat = False
    for ds_name, items in caveats_by_ds.items():
        if not items:
            continue
        emitted_caveat = True
        lines.append(f"### `{ds_name}`")
        lines.append("")
        for item in items:
            clean_item = " ".join(item.splitlines())
            lines.append(f"- {clean_item}")
        lines.append("")
    if not emitted_caveat:
        lines.extend(["No dataset caveats reported.", ""])

    return "\n".join(lines)


def _validate_suite_args(
    manifests: dict[str, Path],
    *,
    models_dir: Path | None,
    use_oracle_perception: bool,
    matrix: Sequence[AblationRunSpec],
    port_oks_contingency_threshold: float,
) -> None:
    if not manifests:
        raise ValueError("manifests must contain at least one dataset entry.")
    if not matrix:
        raise ValueError("matrix must contain at least one AblationRunSpec.")
    seen_names: set[str] = set()
    for spec in matrix:
        if spec.name in seen_names:
            raise ValueError(f"Duplicate ablation run name in matrix: '{spec.name}'.")
        seen_names.add(spec.name)
    if (
        math.isnan(port_oks_contingency_threshold)
        or not (0.0 <= port_oks_contingency_threshold <= 1.0)
    ):
        raise ValueError(
            "port_oks_contingency_threshold must be within [0.0, 1.0], "
            f"got {port_oks_contingency_threshold!r}."
        )
    if models_dir is None and not use_oracle_perception:
        raise ValueError(
            "Either models_dir or use_oracle_perception=True must be provided."
        )
    if use_oracle_perception:
        unet_runs = [spec.name for spec in matrix if spec.wire_mode == "unet"]
        if unet_runs:
            raise ValueError(
                f"Cannot run wire_mode='unet' with use_oracle_perception=True ({unet_runs}); "
                "oracle mode uses PipelineOrchestrator.from_ip_baseline. Pass models_dir "
                "without --oracle for UNet runs, or use wire_mode='ip'."
            )


def run_ablation_suite(
    manifests: dict[str, Path],
    *,
    models_dir: Path | None = None,
    use_oracle_perception: bool = False,
    out_dir: Path,
    matrix: Sequence[AblationRunSpec] = DEFAULT_ABLATION_MATRIX,
    port_oks_contingency_threshold: float = 0.75,
    hog_svm_benchmark: dict[str, float] | None = None,
) -> tuple[Path, Path]:
    """Execute the controlled ablation matrix and write JSON + Markdown reports.

    Returns ``(out_dir / "ablation_report.json", out_dir / "ablation_report.md")``.
    """
    _validate_suite_args(
        manifests,
        models_dir=models_dir,
        use_oracle_perception=use_oracle_perception,
        matrix=matrix,
        port_oks_contingency_threshold=port_oks_contingency_threshold,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    base_orch: PipelineOrchestrator | None = None
    manifest_version: str | None = None
    if not use_oracle_perception:
        assert models_dir is not None
        base_orch = PipelineOrchestrator.from_models_dir(Path(models_dir))
        manifest_version = base_orch.manifest_version

    datasets_out: dict[str, dict[str, Any]] = {
        ds_name: {
            "manifest_path": str(Path(manifest_path)),
            "n_total_samples": 0,
            "caveats": [],
            "runs": {},
        }
        for ds_name, manifest_path in manifests.items()
    }
    caveats_by_dataset: dict[str, list[str]] = {ds_name: [] for ds_name in manifests}

    for spec in matrix:
        if use_oracle_perception:
            cfg = PipelineConfig(
                mode="ip_baseline",
                wire_mode=spec.wire_mode,
                crossing_mode=spec.crossing_mode,
                assoc_mode=spec.assoc_mode,
            )
            runner = FiveLevelEvalRunner(use_oracle_perception=True, config=cfg)
        else:
            assert base_orch is not None
            run_orch = base_orch.with_overrides(
                wire_mode=spec.wire_mode,
                crossing_mode=spec.crossing_mode,
                assoc_mode=spec.assoc_mode,
            )
            runner = FiveLevelEvalRunner(orchestrator=run_orch, use_oracle_perception=False)

        for ds_name, manifest_path in manifests.items():
            eval_res = runner.evaluate_manifest(Path(manifest_path))
            ds_entry = datasets_out[ds_name]
            ds_entry["n_total_samples"] = int(eval_res["n_total_samples"])
            run_caveats = [
                str(c).strip() for c in (eval_res.get("caveats") or []) if str(c).strip()
            ]
            for text in run_caveats:
                if text not in ds_entry["caveats"]:
                    ds_entry["caveats"].append(text)
                if text not in caveats_by_dataset[ds_name]:
                    caveats_by_dataset[ds_name].append(text)

            run_payload: dict[str, Any] = {
                "config": asdict(spec),
                "caveats": run_caveats,
            }
            for level_key in _LEVEL_KEYS:
                run_payload[level_key] = eval_res[level_key]
            ds_entry["runs"][spec.name] = run_payload

    contingency = _evaluate_port_head_contingency(
        datasets_out, threshold=port_oks_contingency_threshold
    )
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "use_oracle_perception": use_oracle_perception,
        "models_dir": (
            None if use_oracle_perception or models_dir is None else str(models_dir)
        ),
        "manifest_version": manifest_version,
        "port_oks_contingency_threshold": float(port_oks_contingency_threshold),
        "matrix": [asdict(spec) for spec in matrix],
        "datasets": datasets_out,
        "caveats_by_dataset": caveats_by_dataset,
        "port_head_contingency": contingency,
        "hog_svm_benchmark": (
            {str(k): float(v) for k, v in hog_svm_benchmark.items()}
            if hog_svm_benchmark is not None
            else None
        ),
    }

    json_path = out_path / "ablation_report.json"
    md_path = out_path / "ablation_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_ablation_markdown(report), encoding="utf-8")
    return json_path, md_path


def _parse_manifest_args(
    raw_items: Sequence[str], parser: argparse.ArgumentParser
) -> dict[str, Path]:
    manifests: dict[str, Path] = {}
    for item in raw_items:
        if "=" not in item:
            parser.error(f"Invalid --manifest '{item}'; expected NAME=PATH.")
        name, raw_path = item.split("=", 1)
        name = name.strip()
        raw_path = raw_path.strip()
        if not name or not raw_path:
            parser.error(f"Invalid --manifest '{item}'; both NAME and PATH must be non-empty.")
        if name in manifests:
            parser.error(f"Duplicate --manifest dataset name '{name}'.")
        manifests[name] = Path(raw_path)
    return manifests


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m training.eval.ablation``."""
    parser = argparse.ArgumentParser(
        description="Run controlled 5-level ablation suite and write JSON + Markdown reports."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Path to SHA-256-verified ONNX model bundle directory.",
    )
    parser.add_argument(
        "--manifest",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Named evaluation manifest (repeatable).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory where ablation_report.json and ablation_report.md are written.",
    )
    parser.add_argument(
        "--oracle",
        action="store_true",
        help="Use oracle detector/OCR perception (IP baseline only; rejects wire_mode='unet').",
    )
    parser.add_argument(
        "--matrix",
        choices=("default", "ip_oracle"),
        default=None,
        help=(
            "Ablation matrix preset (defaults to 'ip_oracle' when --oracle is set "
            "and 'default' otherwise)."
        ),
    )
    parser.add_argument(
        "--port-oks-threshold",
        type=float,
        default=0.75,
        help="Real-camera Level-1 mean_port_oks threshold triggering CropPortHeadRefiner.",
    )
    args = parser.parse_args(argv)
    manifests = _parse_manifest_args(args.manifest, parser)
    matrix_name = args.matrix if args.matrix is not None else (
        "ip_oracle" if args.oracle else "default"
    )
    selected_matrix = (
        ORACLE_IP_ABLATION_MATRIX if matrix_name == "ip_oracle" else DEFAULT_ABLATION_MATRIX
    )

    try:
        json_path, md_path = run_ablation_suite(
            manifests,
            models_dir=args.models_dir,
            use_oracle_perception=args.oracle,
            out_dir=args.out_dir,
            matrix=selected_matrix,
            port_oks_contingency_threshold=args.port_oks_threshold,
        )
    except ValueError as exc:
        parser.error(str(exc))

    print(f"Wrote ablation JSON: {json_path}")
    print(f"Wrote ablation Markdown: {md_path}")
    return 0


__all__ = [
    "DEFAULT_ABLATION_MATRIX",
    "ORACLE_IP_ABLATION_MATRIX",
    "AblationRunSpec",
    "main",
    "render_ablation_markdown",
    "run_ablation_suite",
]

if __name__ == "__main__":
    raise SystemExit(main())
