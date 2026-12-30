"""Curated Sample Gallery loader with strict manifest allowlist validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

_SAMPLES_DIR = Path(__file__).resolve().parent.parent / "assets" / "samples"
_MANIFEST_PATH = _SAMPLES_DIR / "manifest.json"


class SampleEntry(BaseModel):
    """Public metadata for a curated sample circuit in the Sample Gallery."""

    id: str
    title: str
    description: str
    category: Literal["dc", "ac"]
    recommended_analysis: Literal["op", "ac"]
    image_url: str


def _load_manifest_records() -> list[dict[str, str]]:
    if not _MANIFEST_PATH.is_file():
        return []
    raw = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    items = raw.get("samples", [])
    if not isinstance(items, list):
        return []
    return [
        item
        for item in items
        if isinstance(item, dict) and "id" in item and "filename" in item
    ]


def list_samples() -> list[SampleEntry]:
    """Return all curated sample gallery entries from the packaged manifest."""
    entries: list[SampleEntry] = []
    for rec in _load_manifest_records():
        sample_id = str(rec["id"])
        entries.append(
            SampleEntry(
                id=sample_id,
                title=str(rec["title"]),
                description=str(rec["description"]),
                category=rec["category"],  # type: ignore[arg-type]
                recommended_analysis=rec["recommended_analysis"],  # type: ignore[arg-type]
                image_url=f"/api/v1/samples/{sample_id}/image",
            )
        )
    return entries


def load_sample_image(sample_id: str) -> bytes:
    """Load PNG bytes for an allowlisted sample ID, raising KeyError if not present."""
    allowlist: dict[str, str] = {
        str(rec["id"]): str(rec["filename"]) for rec in _load_manifest_records()
    }
    filename = allowlist.get(sample_id)
    if filename is None:
        raise KeyError(f"Unknown sample ID: {sample_id!r}")
    candidate = (_SAMPLES_DIR / filename).resolve()
    samples_root = _SAMPLES_DIR.resolve()
    if samples_root not in candidate.parents or not candidate.is_file():
        raise KeyError(f"Sample image file unavailable for ID: {sample_id!r}")
    return candidate.read_bytes()
