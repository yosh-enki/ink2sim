"""Lazy ONNX Runtime session creation with CUDA-to-CPU execution provider fallback."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from ink2sim.runtime.manifest import ModelIntegrityError

logger = logging.getLogger(__name__)

DevicePreference = Literal["auto", "cuda", "cpu"]


def select_execution_providers(
    device: DevicePreference = "auto",
    available_providers: Sequence[str] | None = None,
) -> list[str]:
    """Select ordered ONNX Runtime execution providers for ``device``."""
    if available_providers is None:
        from ink2sim.pipeline.orchestrator import PipelineUnavailableError

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise PipelineUnavailableError(
                "ONNX Runtime is not installed. Install the [onnx] extra via "
                "`uv sync --extra onnx`."
            ) from exc
        available = list(ort.get_available_providers())
    else:
        available = list(available_providers)

    has_cuda = "CUDAExecutionProvider" in available
    has_cpu = "CPUExecutionProvider" in available
    cuda_chain = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if has_cpu
        else ["CUDAExecutionProvider"]
    )

    if device == "cpu":
        if not has_cpu:
            raise RuntimeError(
                f"Requested CPUExecutionProvider is unavailable; available={available}."
            )
        return ["CPUExecutionProvider"]

    if device == "cuda":
        if not has_cuda:
            raise RuntimeError(
                f"Requested CUDAExecutionProvider is unavailable; available={available}."
            )
        return cuda_chain

    if device == "auto":
        if has_cuda:
            return cuda_chain
        if has_cpu:
            return ["CPUExecutionProvider"]
        raise RuntimeError(f"No supported ONNX Runtime execution provider found in {available}.")

    raise ValueError(f"Unsupported device preference: {device!r}.")


def create_onnx_session(
    model_path: Path,
    device: DevicePreference = "auto",
    intra_op_threads: int | None = None,
) -> tuple[Any, list[str]]:
    """Create an ``onnxruntime.InferenceSession`` lazily with GPU-to-CPU fallback."""
    from ink2sim.pipeline.orchestrator import PipelineUnavailableError

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise PipelineUnavailableError(
            "ONNX Runtime is not installed. Install the [onnx] extra via "
            "`uv sync --extra onnx`."
        ) from exc

    resolved_path = Path(model_path)
    if not resolved_path.is_file():
        raise ModelIntegrityError(f"ONNX model file is missing: {resolved_path}")

    providers = select_execution_providers(
        device=device, available_providers=ort.get_available_providers()
    )

    if "CUDAExecutionProvider" in providers and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as exc:
            logger.warning("onnxruntime.preload_dlls() raised %s; continuing session init.", exc)

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if intra_op_threads is not None:
        if intra_op_threads <= 0:
            raise ValueError(f"intra_op_threads must be positive, got {intra_op_threads}.")
        sess_options.intra_op_num_threads = intra_op_threads

    try:
        session = ort.InferenceSession(
            str(resolved_path),
            sess_options=sess_options,
            providers=providers,
        )
    except Exception as exc:
        can_fallback = (
            device == "auto"
            and "CUDAExecutionProvider" in providers
            and "CPUExecutionProvider" in providers
        )
        if can_fallback:
            logger.warning(
                "CUDAExecutionProvider initialization failed for %s (%s); falling back to CPU.",
                resolved_path,
                exc,
            )
            session = ort.InferenceSession(
                str(resolved_path),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
        else:
            raise

    active_providers = list(session.get_providers())
    if device == "cuda" and "CUDAExecutionProvider" not in active_providers:
        raise RuntimeError(
            f"Requested CUDAExecutionProvider, but session initialized with {active_providers}."
        )
    return session, active_providers
