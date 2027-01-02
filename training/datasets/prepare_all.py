"""Unified dataset harmonization, leakage-gate verification, and multi-format export CLI."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from training.datasets.cghd import harmonize_cghd
from training.datasets.circuit1k import harmonize_circuit1k
from training.datasets.digitize_hcd import harmonize_digitize_hcd
from training.datasets.port_crops import (
    build_port_crops_dataset,
    resolve_digitize_port_root,
)
from training.datasets.schema import (
    HarmonizedSample,
    export_eval_manifest,
    export_ocr_crops_dataset,
    export_unet_wire_dataset,
    export_yolo_detect_dataset,
    export_yolo_pose_dataset,
    validate_drafter_disjoint,
)
from training.datasets.synthetic_dataset import build_template_disjoint_synthetic


def prepare_all(
    out_dir: Path,
    *,
    cghd_dir: Path | None = None,
    digitize_dir: Path | None = None,
    circuit1k_dir: Path | None = None,
    synthetic_train: int = 600,
    synthetic_val: int = 100,
    synthetic_test: int = 100,
    seed: int = 42,
    degraded_ratio: float = 0.7,
    export_port_crops: bool = False,
    port_crops_max_per_class: int | None = None,
    export_yolo_detect: bool = False,
    export_yolo_detect_aux17: bool = False,
) -> dict[str, Any]:
    """Harmonize all enabled datasets, enforce zero leakage, and export unified artifacts."""
    for name, count in (
        ("synthetic_train", synthetic_train),
        ("synthetic_val", synthetic_val),
        ("synthetic_test", synthetic_test),
    ):
        if count < 0:
            raise ValueError(f"{name} must be non-negative, got {count}.")

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    all_samples: list[HarmonizedSample] = []
    if cghd_dir is not None:
        all_samples.extend(harmonize_cghd(Path(cghd_dir)))
    if digitize_dir is not None:
        all_samples.extend(harmonize_digitize_hcd(Path(digitize_dir), seed=seed))
    if circuit1k_dir is not None:
        all_samples.extend(harmonize_circuit1k(Path(circuit1k_dir), seed=seed))
    if synthetic_train > 0 or synthetic_val > 0 or synthetic_test > 0:
        all_samples.extend(
            build_template_disjoint_synthetic(
                root / "raw_synthetic",
                n_train=synthetic_train,
                n_val=synthetic_val,
                n_test=synthetic_test,
                seed=seed,
                degraded_ratio=degraded_ratio,
            )
        )

    if not all_samples:
        raise ValueError(
            "No dataset sources enabled: provide at least one external dataset directory "
            "or positive synthetic split count."
        )

    validate_drafter_disjoint(all_samples)

    yolo_yaml = export_yolo_pose_dataset(all_samples, root / "yolo_pose")
    yolo_det_yaml: Path | None = None
    if export_yolo_detect:
        yolo_det_yaml = export_yolo_detect_dataset(
            all_samples, root / "yolo_det", taxonomy_mode="canonical_12"
        )
    yolo_det_aux17_yaml: Path | None = None
    if export_yolo_detect_aux17:
        yolo_det_aux17_yaml = export_yolo_detect_dataset(
            all_samples, root / "yolo_det_aux17", taxonomy_mode="aux_17"
        )
    unet_manifest = export_unet_wire_dataset(all_samples, root / "unet_wire")
    ocr_manifest = export_ocr_crops_dataset(all_samples, root / "parseq_ocr")

    port_crops_manifest: Path | None = None
    if export_port_crops:
        digitize_port_root = (
            resolve_digitize_port_root(Path(digitize_dir)) if digitize_dir is not None else None
        )
        kp_samples = [s for s in all_samples if s.has_keypoints]
        if digitize_port_root is not None or kp_samples:
            port_crops_manifest = build_port_crops_dataset(
                root / "port_crops",
                digitize_port_dir=digitize_port_root,
                synthetic_samples=kp_samples or None,
                max_digitize_per_class=port_crops_max_per_class,
                seed=seed,
            )

    eval_dir = root / "eval_manifests"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_paths: dict[str, str] = {}

    val_samples = [s for s in all_samples if s.split == "val"]
    test_samples = [s for s in all_samples if s.split == "test"]
    if val_samples:
        eval_paths["val"] = str(export_eval_manifest(val_samples, eval_dir / "val.json"))
    if test_samples:
        eval_paths["test"] = str(export_eval_manifest(test_samples, eval_dir / "test.json"))

    val_by_dataset: dict[str, list[HarmonizedSample]] = defaultdict(list)
    for sample in val_samples:
        val_by_dataset[sample.dataset_name].append(sample)
    for ds_name, ds_samples in sorted(val_by_dataset.items()):
        out_file = eval_dir / f"{ds_name}_val.json"
        eval_paths[f"{ds_name}_val"] = str(export_eval_manifest(ds_samples, out_file))

    test_by_dataset: dict[str, list[HarmonizedSample]] = defaultdict(list)
    for sample in test_samples:
        test_by_dataset[sample.dataset_name].append(sample)
    for ds_name, ds_samples in sorted(test_by_dataset.items()):
        out_file = eval_dir / f"{ds_name}_test.json"
        eval_paths[f"{ds_name}_test"] = str(export_eval_manifest(ds_samples, out_file))

    counts_by_dataset: dict[str, dict[str, int]] = {}
    caveats_by_dataset: dict[str, list[str]] = {}
    split_totals: Counter[str] = Counter()
    for sample in all_samples:
        ds_counts = counts_by_dataset.setdefault(
            sample.dataset_name, {"train": 0, "val": 0, "test": 0}
        )
        ds_counts[sample.split] += 1
        split_totals[sample.split] += 1
        ds_caveats = caveats_by_dataset.setdefault(sample.dataset_name, [])
        for caveat in sample.caveats:
            if caveat not in ds_caveats:
                ds_caveats.append(caveat)

    exports_dict: dict[str, Any] = {
        "yolo_pose": str(yolo_yaml),
        "unet_wire": str(unet_manifest),
        "parseq_ocr": str(ocr_manifest),
        "eval_manifests": eval_paths,
    }
    if yolo_det_yaml is not None:
        exports_dict["yolo_det"] = str(yolo_det_yaml)
    if yolo_det_aux17_yaml is not None:
        exports_dict["yolo_det_aux17"] = str(yolo_det_aux17_yaml)
    if port_crops_manifest is not None:
        exports_dict["port_crops"] = str(port_crops_manifest)

    summary: dict[str, Any] = {
        "total_samples": len(all_samples),
        "split_totals": dict(sorted(split_totals.items())),
        "datasets": counts_by_dataset,
        "caveats_by_dataset": caveats_by_dataset,
        "exports": exports_dict,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.datasets.prepare_all",
        description=(
            "Harmonize CGHD, Digitize-HCD, Circuit1K, and template-disjoint synthetic RLC "
            "datasets into unified YOLO-Pose, U-Net++, PARSeq OCR, and Eval manifests."
        ),
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument("--cghd-dir", type=Path, default=None, help="Path to raw CGHD dataset.")
    parser.add_argument(
        "--digitize-dir", type=Path, default=None, help="Path to raw Digitize-HCD dataset."
    )
    parser.add_argument(
        "--circuit1k-dir", type=Path, default=None, help="Path to raw Circuit1K dataset."
    )
    parser.add_argument(
        "--synthetic-train", type=int, default=600, help="Number of synthetic train samples."
    )
    parser.add_argument(
        "--synthetic-val", type=int, default=100, help="Number of synthetic val samples."
    )
    parser.add_argument(
        "--synthetic-test", type=int, default=100, help="Number of synthetic test samples."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splits/generation.")
    parser.add_argument(
        "--degraded-ratio",
        type=float,
        default=0.7,
        help="Fraction of synthetic samples passed through CameraDegradationAugmenter.",
    )
    parser.add_argument(
        "--export-port-crops",
        action="store_true",
        help="Also export CropPortHead manifest from Digitize-HCD + synthetic keypoints.",
    )
    parser.add_argument(
        "--port-crops-max-per-class",
        type=int,
        default=None,
        help="Optional per-class cap on Digitize-HCD port crops when --export-port-crops is set.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for unified dataset harmonization."""
    args = _build_parser().parse_args(argv)
    summary = prepare_all(
        args.out_dir,
        cghd_dir=args.cghd_dir,
        digitize_dir=args.digitize_dir,
        circuit1k_dir=args.circuit1k_dir,
        synthetic_train=args.synthetic_train,
        synthetic_val=args.synthetic_val,
        synthetic_test=args.synthetic_test,
        seed=args.seed,
        degraded_ratio=args.degraded_ratio,
        export_port_crops=args.export_port_crops,
        port_crops_max_per_class=args.port_crops_max_per_class,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main", "prepare_all"]
