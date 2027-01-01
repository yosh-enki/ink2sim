"""Tests for the E0-stress hard-camera synthetic validation benchmark builder."""

from __future__ import annotations

import json
from pathlib import Path

from training.datasets.synthetic_dataset import SYNTHETIC_TEMPLATE_SPLITS
from training.eval.ofat import validate_manifest_split


def test_build_stress_val_benchmark_generates_aligned_val_only_manifest(tmp_path: Path) -> None:
    from training.datasets.stress_benchmark import (
        STRESS_VAL_TEMPLATES,
        build_stress_val_benchmark,
    )

    # Stress val templates must NEVER overlap with held-out test templates.
    test_templates = set(SYNTHETIC_TEMPLATE_SPLITS["test"])
    assert set(STRESS_VAL_TEMPLATES).isdisjoint(test_templates)

    manifest_path = tmp_path / "eval_manifests" / "val_stress.json"
    out_dir = tmp_path / "synthetic_stress_val"
    built_path = build_stress_val_benchmark(
        out_dir=out_dir,
        manifest_path=manifest_path,
        n_samples=8,
        seed=42,
    )
    assert built_path == manifest_path
    assert manifest_path.is_file()

    # Must pass validation-only OFAT guard.
    validate_manifest_split(manifest_path, allow_test=False)

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = payload["samples"]
    assert len(samples) == 8

    seen_templates = set()
    has_crossover = False
    for sample in samples:
        assert sample["split"] == "val"
        assert sample["template_id"] not in test_templates
        seen_templates.add(sample["template_id"])
        img_path = manifest_path.parent / sample["image_path"]
        mask_path = manifest_path.parent / sample["wire_mask_path"]
        assert img_path.is_file()
        assert mask_path.is_file()
        assert sample["ground_truth_sim"]["converged"] is True
        if any(d["type"] == "crossover" for d in sample["detections"]):
            has_crossover = True

    assert len(seen_templates) == len(STRESS_VAL_TEMPLATES)
    assert has_crossover is True
