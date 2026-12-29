"""Model bundle manifest schema, SHA-256 verification, and engineering charset."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ink2sim.domain.registry import CLASS_ID_TO_TYPE

ENGINEERING_CHARSET: tuple[str, ...] = (
    *tuple("0123456789"),
    *tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    *tuple("abcdefghijklmnopqrstuvwxyz"),
    ".",
    ",",
    "+",
    "-",
    "/",
    "Ω",
    "µ",
    "°",
    "∠",
    "(",
    ")",
    " ",
)

_EXPECTED_CLASS_NAMES: list[str] = [CLASS_ID_TO_TYPE[i].value for i in range(12)]
_SHA256_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")


class ModelIntegrityError(RuntimeError):
    """Raised when a model artifact is missing, unreadable, or fails SHA-256 verification."""


def compute_sha256(path: Path) -> str:
    """Compute the lowercase SHA-256 hex digest of ``path`` using streaming reads."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ModelIntegrityError(f"Model artifact is missing: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class ModelArtifactSpec(BaseModel):
    """Metadata and SHA-256 digest for a single exported ONNX model artifact."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1)
    sha256: str
    task: str = Field(min_length=1)
    input_shape: list[int | str] = Field(min_length=1)
    version: str = Field(min_length=1)
    license: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        if not _SHA256_RE.fullmatch(value):
            raise ValueError(f"Expected 64-character hex SHA-256 digest, got {value!r}.")
        return value.lower()


class ModelManifest(BaseModel):
    """Validated bundle manifest binding detector, wire segmenter, OCR, and optional port head."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    bundle_version: str = Field(min_length=1)
    detector: ModelArtifactSpec
    wire_seg: ModelArtifactSpec
    ocr: ModelArtifactSpec
    port_head: ModelArtifactSpec | None = None
    class_names: list[str]
    charset: list[str]
    training_info: dict[str, Any] = Field(default_factory=dict)

    @field_validator("class_names")
    @classmethod
    def _validate_class_names(cls, value: list[str]) -> list[str]:
        if value != _EXPECTED_CLASS_NAMES:
            raise ValueError(
                f"Manifest class_names {value!r} does not match canonical 12-class taxonomy "
                f"{_EXPECTED_CLASS_NAMES!r}."
            )
        return value

    @field_validator("charset")
    @classmethod
    def _validate_charset(cls, value: list[str]) -> list[str]:
        if not value or len(set(value)) != len(value):
            raise ValueError("Manifest charset must be a non-empty list of unique symbols.")
        return value

    @classmethod
    def from_yaml(cls, path: Path) -> ModelManifest:
        """Load and strictly validate a ``ModelManifest`` from a YAML file."""
        manifest_path = Path(path)
        raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(
                f"Expected YAML mapping in {manifest_path}, got {type(raw).__name__}."
            )
        return cls.model_validate(raw)

    def verify_checksums(self, models_dir: Path) -> None:
        """Verify all declared model files exist under ``models_dir`` and match SHA-256."""
        resolved_base = Path(models_dir).resolve()
        artifacts: list[tuple[str, ModelArtifactSpec]] = [
            ("detector", self.detector),
            ("wire_seg", self.wire_seg),
            ("ocr", self.ocr),
        ]
        if self.port_head is not None:
            artifacts.append(("port_head", self.port_head))

        for slot, spec in artifacts:
            rel_path = Path(spec.filename)
            if rel_path.is_absolute():
                raise ModelIntegrityError(
                    f"Model artifact '{slot}' filename must be relative to models_dir, "
                    f"got {spec.filename!r}."
                )
            resolved_artifact = (resolved_base / rel_path).resolve()
            if not resolved_artifact.is_relative_to(resolved_base):
                raise ModelIntegrityError(
                    f"Model artifact '{slot}' escapes models_dir: {spec.filename!r}."
                )
            if not resolved_artifact.is_file():
                raise ModelIntegrityError(
                    f"Model artifact '{slot}' is missing at {resolved_artifact}."
                )
            actual = compute_sha256(resolved_artifact)
            if actual != spec.sha256:
                raise ModelIntegrityError(
                    f"Model artifact '{slot}' ({spec.filename}) checksum mismatch: "
                    f"expected {spec.sha256}, got {actual}."
                )
