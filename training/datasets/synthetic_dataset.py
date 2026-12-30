"""Template-disjoint synthetic RLC DC/AC dataset builder with camera degradations."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image

from ink2sim.domain.ir import CircuitIR, SketchGeometry, TextDetection
from ink2sim.domain.registry import ComponentType
from ink2sim.ports.stages import RawDetection
from training.datasets.augmentations import CameraDegradationAugmenter
from training.datasets.schema import HarmonizedSample, SplitName, validate_drafter_disjoint
from training.synthetic.generator import SyntheticRlcGenerator
from training.synthetic.templates import RLC_TEMPLATES

SYNTHETIC_TEMPLATE_SPLITS: dict[SplitName, tuple[str, ...]] = {
    "train": (
        "dc_divider",
        "dc_multi_branch_isrc",
        "dc_rl_two_branch_crossover",
        "ac_rc_lowpass",
        "ac_rlc_bandpass",
        "ac_shunt_rl_isrc_crossover",
    ),
    "val": ("ac_rl_highpass", "ac_rlc_notch"),
    "test": ("dc_bridge_with_crossover", "ac_parallel_rlc_with_junction_and_crossover"),
}

_STRUCTURAL_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.TEXT, ComponentType.JUNCTION, ComponentType.CROSSOVER}
)
_SPLIT_SEED_OFFSETS: dict[SplitName, int] = {"train": 0, "val": 100_000, "test": 200_000}


def _validate_template_partition() -> None:
    seen: dict[str, SplitName] = {}
    for split, templates in SYNTHETIC_TEMPLATE_SPLITS.items():
        if not templates:
            raise ValueError(f"SYNTHETIC_TEMPLATE_SPLITS[{split!r}] must not be empty.")
        for name in templates:
            if name in seen:
                raise ValueError(
                    f"Template {name!r} appears in both {seen[name]!r} and {split!r}."
                )
            seen[name] = split
    expected = set(RLC_TEMPLATES.keys())
    if set(seen.keys()) != expected:
        missing = sorted(expected - set(seen.keys()))
        extra = sorted(set(seen.keys()) - expected)
        raise ValueError(
            f"SYNTHETIC_TEMPLATE_SPLITS must partition RLC_TEMPLATES exactly "
            f"(missing={missing}, extra={extra})."
        )


def _validate_count(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")


def _augmentation_preserves_annotations(
    raw_detections: list[RawDetection],
    raw_texts: list[TextDetection],
    aug_detections: list[RawDetection],
    aug_texts: list[TextDetection],
) -> bool:
    if len(aug_detections) != len(raw_detections) or len(aug_texts) != len(raw_texts):
        return False
    for raw_det, aug_det in zip(raw_detections, aug_detections, strict=True):
        if aug_det.type != raw_det.type:
            return False
        raw_vis = sum(1 for _, _, v in raw_det.keypoints if v > 0)
        aug_vis = sum(1 for _, _, v in aug_det.keypoints if v > 0)
        if aug_vis != raw_vis:
            return False
    return True


def _update_ir_sketch_geometry(
    gt_ir: CircuitIR,
    detections: list[RawDetection],
) -> CircuitIR:
    comp_dets = [d for d in detections if d.type not in _STRUCTURAL_TYPES]
    if len(comp_dets) != len(gt_ir.components):
        raise RuntimeError(
            f"Component detection count ({len(comp_dets)}) drifted from ground_truth_ir "
            f"({len(gt_ir.components)}) after augmentation."
        )
    updated_components = []
    for comp, det in zip(gt_ir.components, comp_dets, strict=True):
        port_coords = [(float(kx), float(ky)) for kx, ky, vis in det.keypoints if vis > 0]
        updated_components.append(
            comp.model_copy(
                update={
                    "sketch_geometry": SketchGeometry(
                        bbox=det.bbox,
                        port_coords=port_coords,
                        confidence=float(det.confidence),
                    )
                }
            )
        )
    return gt_ir.model_copy(update={"components": updated_components})


def build_template_disjoint_synthetic(
    out_dir: Path,
    *,
    n_train: int,
    n_val: int,
    n_test: int,
    seed: int = 42,
    degraded_ratio: float = 0.7,
) -> list[HarmonizedSample]:
    """Build template-disjoint clean + camera-degraded synthetic RLC samples with full 5-level GT.

    Every sample carries real ``ngspice`` simulation ground truth produced by
    ``SyntheticRlcGenerator``; camera degradations warp ``image_rgb``, ``wire_mask``,
    component boxes/keypoints, and text boxes identically through a single homography.
    """
    _validate_template_partition()
    _validate_count("n_train", n_train)
    _validate_count("n_val", n_val)
    _validate_count("n_test", n_test)
    if not (0.0 <= float(degraded_ratio) <= 1.0):
        raise ValueError(f"degraded_ratio must be in [0.0, 1.0], got {degraded_ratio!r}.")

    root = Path(out_dir)
    counts: dict[SplitName, int] = {"train": n_train, "val": n_val, "test": n_test}
    samples: list[HarmonizedSample] = []

    for split in ("train", "val", "test"):
        n_split = counts[split]  # type: ignore[index]
        if n_split == 0:
            continue

        templates = SYNTHETIC_TEMPLATE_SPLITS[split]  # type: ignore[index]
        offset = _SPLIT_SEED_OFFSETS[split]  # type: ignore[index]
        gen = SyntheticRlcGenerator(seed=seed + offset)
        augmenter = CameraDegradationAugmenter(seed=seed + 10_000 + offset)

        n_degraded = round(n_split * float(degraded_ratio))
        pick_rng = random.Random(seed + 20_000 + offset)
        degraded_indices = set(pick_rng.sample(range(n_split), k=n_degraded))

        images_dir = root / split / "images"
        masks_dir = root / split / "masks"
        images_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(n_split):
            template_name = templates[idx % len(templates)]
            raw = gen.generate_sample(template_name, degraded=False)
            should_degrade = idx in degraded_indices

            image_rgb: np.ndarray = raw.image_rgb
            wire_mask: np.ndarray = raw.wire_mask
            detections: list[RawDetection] = raw.detections
            texts: list[TextDetection] = raw.texts
            gt_ir: CircuitIR = raw.ground_truth_ir

            if should_degrade:
                aug = None
                for _attempt in range(5):
                    cand = augmenter.apply(
                        raw.image_rgb,
                        wire_mask=raw.wire_mask,
                        detections=raw.detections,
                        texts=raw.texts,
                    )
                    if _augmentation_preserves_annotations(
                        raw.detections, raw.texts, cand.detections, cand.texts
                    ):
                        aug = cand
                        break
                if aug is None or aug.wire_mask is None:
                    raise RuntimeError(
                        "Camera degradation clipped detections, texts, or visible keypoints "
                        f"out of frame for {template_name}."
                    )
                image_rgb = aug.image_rgb
                wire_mask = aug.wire_mask
                detections = aug.detections
                texts = aug.texts
                gt_ir = _update_ir_sketch_geometry(raw.ground_truth_ir, detections)

            sample_id = f"syn_{split}_{idx:04d}_{template_name}"
            img_path = images_dir / f"{sample_id}.png"
            mask_path = masks_dir / f"{sample_id}_wire.png"
            Image.fromarray(image_rgb, mode="RGB").save(img_path)
            Image.fromarray((wire_mask > 0).astype(np.uint8) * 255, mode="L").save(mask_path)

            img_h, img_w = image_rgb.shape[:2]
            samples.append(
                HarmonizedSample(
                    sample_id=sample_id,
                    dataset_name="synthetic_degraded",
                    split=split,  # type: ignore[arg-type]
                    drafter_id=None,
                    template_id=template_name,
                    image_path=img_path,
                    image_size=(int(img_w), int(img_h)),
                    detections=detections,
                    texts=texts,
                    wire_mask_path=mask_path,
                    has_keypoints=True,
                    has_detections=True,
                    has_texts=True,
                    ground_truth_ir=gt_ir,
                    ground_truth_sim=raw.ground_truth_sim,
                    caveats=[],
                )
            )

    validate_drafter_disjoint(samples)
    return samples


__all__ = ["SYNTHETIC_TEMPLATE_SPLITS", "build_template_disjoint_synthetic"]
