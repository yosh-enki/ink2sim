"""Model training, ONNX export, and FP32 parity verification helpers.

Only numpy-only parity utilities are imported eagerly so callers without the
optional ``[train]`` extra can import ``training.models.parity`` cleanly.
"""

from __future__ import annotations

from training.models.parity import ParityReport, assert_onnx_parity

__all__ = ["ParityReport", "assert_onnx_parity"]
