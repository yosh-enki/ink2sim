"""Local RTX 4050 / CPU end-to-end smoke-train, ONNX export, parity, and inference gate."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ink2sim.domain.analysis import AnalysisMode
from ink2sim.pipeline.config import PipelineConfig
from ink2sim.pipeline.orchestrator import PipelineOrchestrator
from ink2sim.runtime.manifest import ModelManifest
from training.datasets.prepare_all import prepare_all
from training.models.bundle import build_model_manifest
from training.models.parseq_ocr import (
    ParseqTrainConfig,
    export_parseq_onnx,
    train_parseq_ocr,
)
from training.models.unet_wire import (
    UnetTrainConfig,
    export_unet_onnx,
    train_unet_wire,
)
from training.models.yolo_pose import (
    YoloPoseTrainConfig,
    export_yolo_pose_onnx,
    train_yolo_pose,
)

_VALID_DEVICES: frozenset[str] = frozenset({"auto", "cuda", "cpu"})


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def run_local_smoke_train(work_dir: Path, device: str = "auto") -> dict[str, Any]:
    """Run a 1-epoch template-disjoint smoke train, ONNX export, parity, and inference check."""
    if device not in _VALID_DEVICES:
        raise ValueError(
            f"Unsupported device {device!r}; expected one of {sorted(_VALID_DEVICES)}."
        )

    root = Path(work_dir).resolve()
    prepared_dir = root / "prepared"
    runs_dir = root / "runs"
    models_dir = root / "models"
    root.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    timings_ms: dict[str, float] = {}
    seed = 42
    yolo_imgsz = 128
    unet_tile_size = 128

    t0 = time.perf_counter()
    dataset_summary = prepare_all(
        prepared_dir,
        synthetic_train=6,
        synthetic_val=3,
        synthetic_test=3,
        seed=seed,
        degraded_ratio=0.5,
    )
    timings_ms["dataset_prepare"] = _elapsed_ms(t0)

    yolo_yaml = Path(dataset_summary["exports"]["yolo_pose"])
    unet_data_dir = Path(dataset_summary["exports"]["unet_wire"]).parent
    parseq_data_dir = Path(dataset_summary["exports"]["parseq_ocr"]).parent

    # 1. YOLO26n-Pose 1-epoch smoke train + FP32 parity ONNX export
    t0 = time.perf_counter()
    yolo_ckpt = train_yolo_pose(
        YoloPoseTrainConfig(
            data_yaml=yolo_yaml,
            out_dir=runs_dir / "yolo_pose",
            model_spec="yolo26n-pose.yaml",
            imgsz=yolo_imgsz,
            epochs=1,
            batch=2,
            seed=seed,
            device=device,
            name="yolo26n_smoke",
            pretrained=False,
            end2end=True,
            workers=0,
            smoke=True,
        )
    )
    timings_ms["yolo_train"] = _elapsed_ms(t0)

    t0 = time.perf_counter()
    yolo_onnx = models_dir / "yolo26n_pose_smoke.onnx"
    yolo_report = export_yolo_pose_onnx(
        yolo_ckpt,
        yolo_onnx,
        imgsz=yolo_imgsz,
        end2end=True,
        max_det=300,
        tolerance=1e-3,
    )
    timings_ms["yolo_export"] = _elapsed_ms(t0)

    # 2. U-Net++ 1-epoch smoke train + FP32 parity ONNX export
    t0 = time.perf_counter()
    unet_ckpt = train_unet_wire(
        UnetTrainConfig(
            data_dir=unet_data_dir,
            out_dir=runs_dir / "unet_wire",
            encoder_name="mobilenet_v3_large",
            encoder_weights=None,
            tile_size=unet_tile_size,
            epochs=1,
            batch_size=2,
            seed=seed,
            device=device,
            smoke=True,
        )
    )
    timings_ms["unet_train"] = _elapsed_ms(t0)

    t0 = time.perf_counter()
    unet_onnx = models_dir / "unet_wire_smoke.onnx"
    unet_report = export_unet_onnx(
        unet_ckpt,
        unet_onnx,
        encoder_name="mobilenet_v3_large",
        tile_size=unet_tile_size,
        tolerance=1e-4,
    )
    timings_ms["unet_export"] = _elapsed_ms(t0)

    # 3. PARSeq 1-epoch smoke train + FP32 parity ONNX export
    t0 = time.perf_counter()
    parseq_ckpt = train_parseq_ocr(
        ParseqTrainConfig(
            data_dir=parseq_data_dir,
            out_dir=runs_dir / "parseq_ocr",
            encoder_name="vit_tiny_patch16_224",
            pretrained_encoder=False,
            img_height=32,
            img_width=128,
            max_len=24,
            epochs=1,
            batch_size=4,
            seed=seed,
            device=device,
            smoke=True,
        )
    )
    timings_ms["parseq_train"] = _elapsed_ms(t0)

    t0 = time.perf_counter()
    parseq_onnx = models_dir / "parseq_ocr_smoke.onnx"
    parseq_report = export_parseq_onnx(
        parseq_ckpt,
        parseq_onnx,
        tolerance=1e-4,
    )
    timings_ms["parseq_export"] = _elapsed_ms(t0)

    parity_reports = {
        "yolo_pose": asdict(yolo_report),
        "unet_wire": asdict(unet_report),
        "parseq_ocr": asdict(parseq_report),
    }
    all_parity_passed = all(bool(rep["passed"]) for rep in parity_reports.values())

    # 4. Assemble and verify manifest.yaml
    t0 = time.perf_counter()
    manifest_path = build_model_manifest(
        models_dir,
        detector_onnx=yolo_onnx,
        wire_onnx=unet_onnx,
        ocr_onnx=parseq_onnx,
        bundle_version="m2a-smoke",
        detector_output_format="end2end_pose",
        training_info={
            "mode": "smoke",
            "seed": seed,
            "device": device,
            "epochs": 1,
            "yolo_model_spec": "yolo26n-pose.yaml",
            "yolo_imgsz": yolo_imgsz,
            "unet_tile_size": unet_tile_size,
            "split_totals": dataset_summary["split_totals"],
            "parity_reports": parity_reports,
        },
    )
    ModelManifest.from_yaml(manifest_path).verify_checksums(models_dir)
    timings_ms["manifest_build"] = _elapsed_ms(t0)

    # 5. Held-out test inference pass through production PipelineOrchestrator
    test_manifest_path = Path(dataset_summary["exports"]["eval_manifests"]["test"])
    test_payload = json.loads(test_manifest_path.read_text(encoding="utf-8"))
    test_samples = test_payload.get("samples", [])
    if not test_samples:
        raise RuntimeError(f"No held-out test samples found in {test_manifest_path}.")
    test_sample = test_samples[0]
    raw_img_path = Path(test_sample["image_path"])
    test_image_path = (
        raw_img_path if raw_img_path.is_absolute() else (test_manifest_path.parent / raw_img_path)
    )

    t0 = time.perf_counter()
    orchestrator = PipelineOrchestrator.from_models_dir(
        models_dir,
        config=PipelineConfig(mode="dl_hybrid", wire_mode="unet", device=device),  # type: ignore[arg-type]
    )
    parse_res = orchestrator.parse(test_image_path, analysis_mode=AnalysisMode.OP)
    timings_ms["inference_parse"] = _elapsed_ms(t0)

    active_providers = list(orchestrator.active_providers)
    if device == "cuda" and "CUDAExecutionProvider" not in active_providers:
        raise RuntimeError(
            f"Requested CUDAExecutionProvider, but orchestrator initialized with "
            f"{active_providers}."
        )

    return {
        "device": device,
        "all_parity_passed": all_parity_passed,
        "inference_ok": parse_res.circuit_ir is not None,
        "manifest_path": str(manifest_path),
        "models_dir": str(models_dir),
        "active_providers": active_providers,
        "parity_reports": parity_reports,
        "timings_ms": {k: round(v, 3) for k, v in timings_ms.items()},
        "dataset_summary": {
            "total_samples": dataset_summary["total_samples"],
            "split_totals": dataset_summary["split_totals"],
        },
        "test_sample_id": str(test_sample["sample_id"]),
        "parse_summary": {
            "num_components": len(parse_res.circuit_ir.components),
            "num_nets": len(parse_res.circuit_ir.nets),
            "num_erc_diagnostics": len(parse_res.erc_report.diagnostics),
            "stage_timings_ms": {k: round(v, 3) for k, v in parse_res.timings_ms.items()},
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.smoke_train_local",
        description=(
            "Run a 1-epoch local smoke train for YOLO26n-Pose, U-Net++, and PARSeq, "
            "export opset-17 ONNX models with FP32 parity verification, build manifest.yaml, "
            "and execute PipelineOrchestrator.from_models_dir on a held-out test sample."
        ),
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Scratch working directory for datasets, checkpoints, and ONNX bundle.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Execution device preference for training and ONNX Runtime inference.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint printing a JSON summary and exiting 0 iff parity & inference pass."""
    args = _build_parser().parse_args(argv)
    summary = run_local_smoke_train(args.work_dir, device=args.device)
    print(json.dumps(summary, indent=2))
    ok = bool(summary.get("all_parity_passed")) and bool(summary.get("inference_ok"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main", "run_local_smoke_train"]
