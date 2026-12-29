"""NumPy-only PyTorch-vs-ONNXRuntime FP32 numerical parity verifier."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ParityReport:
    """Summary of an FP32 numerical parity comparison between PyTorch and ONNX Runtime."""

    max_abs_diff: float
    mean_abs_diff: float
    tolerance: float
    passed: bool
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]


def assert_onnx_parity(
    pt_outputs: Sequence[np.ndarray],
    ort_outputs: Sequence[np.ndarray],
    tolerance: float,
    *,
    input_shape: tuple[int, ...] = (),
) -> ParityReport:
    """Compare PyTorch and ONNX Runtime outputs and raise ``AssertionError`` on drift."""
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(float(tolerance))
        or float(tolerance) < 0.0
    ):
        raise ValueError(f"tolerance must be a finite non-negative number, got {tolerance!r}.")
    tol = float(tolerance)

    if len(pt_outputs) == 0 or len(ort_outputs) == 0:
        raise ValueError("pt_outputs and ort_outputs must be non-empty sequences.")
    if len(pt_outputs) != len(ort_outputs):
        raise AssertionError(
            f"ONNX parity output count mismatch: PyTorch returned {len(pt_outputs)}, "
            f"ONNX Runtime returned {len(ort_outputs)}."
        )

    max_abs_diff = 0.0
    total_abs_sum = 0.0
    total_elements = 0
    primary_output_shape: tuple[int, ...] = ()

    for idx, (pt_raw, ort_raw) in enumerate(zip(pt_outputs, ort_outputs, strict=True)):
        pt_arr = np.asarray(pt_raw, dtype=np.float64)
        ort_arr = np.asarray(ort_raw, dtype=np.float64)
        if idx == 0:
            primary_output_shape = tuple(int(dim) for dim in pt_arr.shape)
        if pt_arr.shape != ort_arr.shape:
            raise AssertionError(
                f"ONNX parity shape mismatch on output[{idx}]: "
                f"PyTorch {pt_arr.shape} vs ONNX Runtime {ort_arr.shape}."
            )
        if not np.all(np.isfinite(pt_arr)) or not np.all(np.isfinite(ort_arr)):
            raise AssertionError(
                f"ONNX parity failure: non-finite values detected in output[{idx}]."
            )
        if pt_arr.size == 0:
            raise ValueError(f"Output tensor output[{idx}] is empty.")

        abs_diff = np.abs(pt_arr - ort_arr)
        cur_max = float(np.max(abs_diff))
        if cur_max > max_abs_diff:
            max_abs_diff = cur_max
        total_abs_sum += float(np.sum(abs_diff))
        total_elements += int(abs_diff.size)

    mean_abs_diff = total_abs_sum / float(total_elements)
    passed = max_abs_diff <= tol
    report = ParityReport(
        max_abs_diff=max_abs_diff,
        mean_abs_diff=mean_abs_diff,
        tolerance=tol,
        passed=passed,
        input_shape=tuple(int(dim) for dim in input_shape),
        output_shape=primary_output_shape,
    )
    if not passed:
        raise AssertionError(
            f"ONNX FP32 parity check failed: max_abs_diff={max_abs_diff:.3e} > "
            f"tolerance={tol:.3e} (mean_abs_diff={mean_abs_diff:.3e}, "
            f"input_shape={report.input_shape}, output_shape={report.output_shape})."
        )
    return report


__all__ = ["ParityReport", "assert_onnx_parity"]
