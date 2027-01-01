"""PyTorch-free RTX 4050 CUDA & CPU runtime latency and peak VRAM profiler."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ink2sim.pipeline.config import PipelineConfig
from ink2sim.pipeline.orchestrator import PipelineOrchestrator

DeviceOption = Literal["auto", "cuda", "cpu"]
WireModeOption = Literal["unet", "ip"]
_MIB_PER_GIB = 1024.0
_BYTES_PER_GIB = float(1024**3)


@dataclass(frozen=True)
class RuntimeBenchmarkReport:
    """Structured runtime benchmark output with explicit latency and VRAM gates."""

    models_dir: str
    manifest_version: str | None
    device_requested: str
    wire_mode: str
    providers: list[str]
    n_images: int
    warmup_runs: int
    latencies_s: list[float]
    median_latency_s: float
    mean_latency_s: float
    p95_latency_s: float
    stage_median_ms: dict[str, float]
    peak_vram_gb: float | None
    max_latency_s: float
    max_vram_gb: float
    passed_latency_gate: bool
    passed_vram_gate: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize this benchmark report to a JSON-compatible dictionary."""
        return asdict(self)


def _sample_process_vram_gb() -> float | None:
    """Sample current PID GPU memory usage in GiB via ``nvidia-smi`` without importing torch."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return None
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    target_pid = os.getpid()
    total_mib = 0.0
    matched = False
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
            used_mib = float(parts[1])
        except ValueError:
            continue
        if pid == target_pid and math.isfinite(used_mib) and used_mib >= 0.0:
            total_mib += used_mib
            matched = True
    return (total_mib / _MIB_PER_GIB) if matched else None


def _sample_torch_peak_vram_gb() -> float | None:
    """Read ``torch.cuda.max_memory_allocated`` only when torch is already imported."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return None
    try:
        if cuda.is_available() and cuda.is_initialized():
            allocated = float(cuda.max_memory_allocated())
            if math.isfinite(allocated) and allocated > 0.0:
                return allocated / _BYTES_PER_GIB
    except Exception:
        return None
    return None


def _sample_peak_vram_gb(current_peak: float | None) -> float | None:
    candidates: list[float] = []
    if current_peak is not None:
        candidates.append(current_peak)
    smi_gb = _sample_process_vram_gb()
    if smi_gb is not None:
        candidates.append(smi_gb)
    torch_gb = _sample_torch_peak_vram_gb()
    if torch_gb is not None:
        candidates.append(torch_gb)
    return max(candidates) if candidates else None


def benchmark_runtime(
    models_dir: Path,
    sample_images: Sequence[Path],
    *,
    device: DeviceOption = "auto",
    wire_mode: WireModeOption = "unet",
    warmup_runs: int = 2,
    max_latency_s: float = 2.5,
    max_vram_gb: float = 2.5,
    config: PipelineConfig | None = None,
    orchestrator: PipelineOrchestrator | None = None,
) -> RuntimeBenchmarkReport:
    """Warm up and profile ``PipelineOrchestrator.from_models_dir`` parse latency and VRAM."""
    if not sample_images:
        raise ValueError("sample_images must not be empty.")
    if warmup_runs < 0:
        raise ValueError(f"warmup_runs must be >= 0, got {warmup_runs}.")
    if not math.isfinite(max_latency_s) or max_latency_s <= 0.0:
        raise ValueError(f"max_latency_s must be finite and > 0, got {max_latency_s!r}.")
    if not math.isfinite(max_vram_gb) or max_vram_gb <= 0.0:
        raise ValueError(f"max_vram_gb must be finite and > 0, got {max_vram_gb!r}.")

    resolved_models_dir = Path(models_dir)
    image_paths = [Path(p) for p in sample_images]
    for img_path in image_paths:
        if not img_path.is_file():
            raise FileNotFoundError(f"Benchmark sample image not found: {img_path}")

    if orchestrator is None:
        mode = "dl_hybrid" if wire_mode == "unet" else "ip_baseline"
        if config is None:
            effective_config = PipelineConfig(
                mode=mode,
                wire_mode=wire_mode,
                device=device,
                models_dir=resolved_models_dir,
            )
        else:
            effective_config = config.model_copy(
                update={
                    "wire_mode": wire_mode,
                    "device": device,
                    "models_dir": resolved_models_dir,
                }
            )
        orchestrator = PipelineOrchestrator.from_models_dir(
            resolved_models_dir, config=effective_config
        )

    peak_vram_gb = _sample_peak_vram_gb(None)
    for idx in range(warmup_runs):
        orchestrator.parse(image_paths[idx % len(image_paths)])
        peak_vram_gb = _sample_peak_vram_gb(peak_vram_gb)

    latencies_s: list[float] = []
    stage_timings: dict[str, list[float]] = defaultdict(list)
    for img_path in image_paths:
        t0 = time.perf_counter()
        parse_res = orchestrator.parse(img_path)
        elapsed_s = time.perf_counter() - t0
        latencies_s.append(float(elapsed_s))
        for stage_name, stage_ms in parse_res.timings_ms.items():
            stage_timings[stage_name].append(float(stage_ms))
        peak_vram_gb = _sample_peak_vram_gb(peak_vram_gb)

    latency_arr = np.asarray(latencies_s, dtype=np.float64)
    median_latency_s = float(np.median(latency_arr))
    mean_latency_s = float(np.mean(latency_arr))
    p95_latency_s = float(np.percentile(latency_arr, 95))
    stage_median_ms = {
        stage_name: float(np.median(np.asarray(vals, dtype=np.float64)))
        for stage_name, vals in sorted(stage_timings.items())
    }

    providers = list(orchestrator.active_providers)
    cuda_active = ("CUDAExecutionProvider" in providers) or (device == "cuda")
    passed_latency_gate = bool(median_latency_s <= max_latency_s)
    if cuda_active:
        passed_vram_gate = bool(peak_vram_gb is not None and peak_vram_gb < max_vram_gb)
    else:
        passed_vram_gate = True if peak_vram_gb is None else bool(peak_vram_gb < max_vram_gb)
    if cuda_active and peak_vram_gb is None:
        print(
            "WARNING: CUDA is active/requested but peak GPU VRAM could not be measured "
            "via nvidia-smi or torch; failing VRAM gate closed.",
            file=sys.stderr,
        )

    return RuntimeBenchmarkReport(
        models_dir=str(resolved_models_dir),
        manifest_version=orchestrator.manifest_version,
        device_requested=device,
        wire_mode=wire_mode,
        providers=providers,
        n_images=len(image_paths),
        warmup_runs=warmup_runs,
        latencies_s=latencies_s,
        median_latency_s=median_latency_s,
        mean_latency_s=mean_latency_s,
        p95_latency_s=p95_latency_s,
        stage_median_ms=stage_median_ms,
        peak_vram_gb=peak_vram_gb,
        max_latency_s=float(max_latency_s),
        max_vram_gb=float(max_vram_gb),
        passed_latency_gate=passed_latency_gate,
        passed_vram_gate=passed_vram_gate,
        passed=bool(passed_latency_gate and passed_vram_gate),
    )


def _load_manifest_images(manifest_path: Path, max_images: int | None) -> list[Path]:
    resolved_manifest = Path(manifest_path)
    payload = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    manifest_dir = resolved_manifest.parent
    images: list[Path] = []
    for sample in payload.get("samples", []):
        raw_path = sample.get("image_path")
        if raw_path is None:
            continue
        candidate = Path(str(raw_path))
        images.append(candidate if candidate.is_absolute() else manifest_dir / candidate)
        if max_images is not None and len(images) >= max_images:
            break
    if not images:
        raise ValueError(f"No sample image paths found in manifest: {resolved_manifest}")
    return images


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark ink2sim ONNX bundle latency and peak GPU VRAM."
    )
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--wire-mode", choices=("unet", "ip"), default="unet")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--max-latency-s", type=float, default=2.5)
    parser.add_argument("--max-vram-gb", type=float, default=2.5)
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m training.eval.benchmark_runtime``."""
    args = _build_parser().parse_args(argv)
    if args.max_images is not None and args.max_images <= 0:
        raise ValueError(f"--max-images must be > 0, got {args.max_images}.")

    sample_images = _load_manifest_images(args.dataset_manifest, args.max_images)
    report = benchmark_runtime(
        args.models_dir,
        sample_images,
        device=args.device,
        wire_mode=args.wire_mode,
        warmup_runs=args.warmup,
        max_latency_s=args.max_latency_s,
        max_vram_gb=args.max_vram_gb,
    )
    text = json.dumps(report.to_dict(), indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["RuntimeBenchmarkReport", "benchmark_runtime", "main"]
