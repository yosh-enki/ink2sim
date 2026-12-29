"""Parametric synthetic RLC DC/AC circuit generator and oracle stage adapters."""

from training.synthetic.generator import (
    OracleDetectorAdapter,
    OracleOcrAdapter,
    SyntheticRlcGenerator,
    SyntheticSample,
)
from training.synthetic.templates import RLC_TEMPLATES, build_template

__all__ = [
    "OracleDetectorAdapter",
    "OracleOcrAdapter",
    "RLC_TEMPLATES",
    "SyntheticRlcGenerator",
    "SyntheticSample",
    "build_template",
]
