"""Track D5 train-only realistic hand-drawn synthetic RLC circuit generator.

Strictly uses ``SYNTHETIC_TEMPLATE_SPLITS["train"]`` so val/test templates and manifests
are never touched. Adds variable stroke widths, blue/navy/graphite pen inks, organic
curved hand-drawn wires, diverse/handwritten engineering fonts, and mixed smartphone
camera/stress paper degradations to narrow the synthetic-to-CGHD domain gap.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

from ink2sim.domain.analysis import AcSweepConfig, AnalysisMode
from ink2sim.stages.spice.ngspice_runner import NgspiceRunner
from training.datasets.augmentations import CameraDegradationAugmenter
from training.datasets.schema import HarmonizedSample, validate_drafter_disjoint
from training.datasets.stress_benchmark import StressCameraDegradationAugmenter
from training.datasets.synthetic_dataset import (
    SYNTHETIC_TEMPLATE_SPLITS,
    _augmentation_preserves_annotations,
    _update_ir_sketch_geometry,
    _validate_count,
    _validate_template_partition,
)
from training.datasets.synthetic_ocr_crops import (
    _font_supports_text,
    discover_latin_engineering_fonts,
)
from training.synthetic.generator import _build_ground_truth_ir
from training.synthetic.renderer import RenderStyle, render_template
from training.synthetic.templates import build_template

_DEFAULT_AC_CONFIG = AcSweepConfig(f_start_hz=1.0, f_stop_hz=1e6, pts_per_decade=20)

# Diverse hand-drawn pen & pencil RGB ink palettes (black gel, graphite pencil, blue/navy pen).
_INK_PALETTES: tuple[tuple[str, tuple[int, int], tuple[int, int], tuple[int, int]], ...] = (
    ("black_gel", (14, 38), (14, 38), (16, 44)),
    ("graphite_pencil", (62, 112), (62, 112), (66, 118)),
    ("blue_ballpoint", (18, 52), (42, 92), (130, 198)),
    ("navy_pen", (16, 46), (34, 72), (105, 162)),
    ("dark_charcoal", (36, 68), (38, 70), (42, 76)),
)

# Paper tints (white, warm notebook cream, cool recycled paper, soft legal pad).
_PAPER_PALETTES: tuple[tuple[tuple[int, int], tuple[int, int], tuple[int, int]], ...] = (
    ((246, 255), (246, 255), (246, 255)),
    ((244, 254), (238, 250), (222, 240)),
    ((234, 246), (238, 248), (242, 252)),
    ((245, 253), (242, 250), (212, 232)),
)


def _sample_ink_color(rng: random.Random) -> tuple[int, int, int]:
    _name, r_rng, g_rng, b_rng = rng.choice(_INK_PALETTES)
    return (
        rng.randint(r_rng[0], r_rng[1]),
        rng.randint(g_rng[0], g_rng[1]),
        rng.randint(b_rng[0], b_rng[1]),
    )


def _sample_paper_color(rng: random.Random) -> tuple[int, int, int]:
    r_rng, g_rng, b_rng = rng.choice(_PAPER_PALETTES)
    return (
        rng.randint(r_rng[0], r_rng[1]),
        rng.randint(g_rng[0], g_rng[1]),
        rng.randint(b_rng[0], b_rng[1]),
    )


def _pick_supported_font(
    fonts: Sequence[Path],
    sample_texts: Sequence[str],
    size: int,
    rng: random.Random,
) -> Path | None:
    if not fonts:
        return None
    joined = "".join(sample_texts)
    indices = list(range(len(fonts)))
    rng.shuffle(indices)
    for idx in indices[:6]:
        cand = fonts[idx]
        try:
            font = ImageFont.truetype(str(cand), size=size)
        except OSError:
            continue
        if _font_supports_text(font, joined):
            return cand
    return None


def build_realistic_synthetic_train(
    out_dir: Path,
    *,
    n_train: int = 2500,
    seed: int = 42,
    stress_ratio: float = 0.35,
    camera_ratio: float = 0.55,
    simulate_gt: bool = False,
    extra_font_dirs: Sequence[Path] = (),
) -> list[HarmonizedSample]:
    """Generate train-only realistic hand-drawn synthetic RLC circuits for Track D5 scaling."""
    _validate_template_partition()
    _validate_count("n_train", n_train)
    if n_train == 0:
        return []
    if not (0.0 <= float(stress_ratio) <= 1.0) or not (0.0 <= float(camera_ratio) <= 1.0):
        raise ValueError("stress_ratio and camera_ratio must be in [0.0, 1.0].")
    if float(stress_ratio) + float(camera_ratio) > 1.0 + 1e-9:
        raise ValueError("stress_ratio + camera_ratio must be <= 1.0.")

    root = Path(out_dir)
    images_dir = root / "train" / "images"
    masks_dir = root / "train" / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    train_templates = SYNTHETIC_TEMPLATE_SPLITS["train"]
    rng = random.Random(seed + 500_000)
    cam_aug = CameraDegradationAugmenter(seed=seed + 510_000)
    stress_aug = StressCameraDegradationAugmenter(seed=seed + 520_000)
    fonts = discover_latin_engineering_fonts(extra_font_dirs=extra_font_dirs)
    ngspice = NgspiceRunner() if simulate_gt else None

    samples: list[HarmonizedSample] = []
    for idx in range(n_train):
        template_name = train_templates[idx % len(train_templates)]
        instance = build_template(template_name, rng)

        label_strings = [
            s
            for comp in instance.components
            for s in (comp.refdes, comp.display_value)
            if s
        ]
        font_size = rng.randint(14, 21)
        font_path = _pick_supported_font(fonts, label_strings, font_size, rng)
        style = RenderStyle(
            ink_color=_sample_ink_color(rng),
            bg_color=_sample_paper_color(rng),
            wire_thickness=rng.choice((2, 2, 3, 3, 4, 5)),
            symbol_thickness=rng.choice((2, 3, 3, 4, 5)),
            jitter_amp=rng.uniform(1.0, 2.4),
            wire_curve_amp=rng.uniform(1.5, 6.5),
            font_path=font_path,
            font_size=font_size,
        )
        rendered = render_template(instance, rng, degraded=False, style=style)

        gt_ir = _build_ground_truth_ir(instance, rendered.detections) if simulate_gt else None
        gt_sim = None
        if simulate_gt and ngspice is not None and gt_ir is not None:
            ac_cfg = _DEFAULT_AC_CONFIG if instance.analysis_mode != AnalysisMode.OP else None
            gt_sim = ngspice.simulate(gt_ir, analysis_mode=instance.analysis_mode, ac_config=ac_cfg)

        image_rgb = rendered.image_rgb
        wire_mask = rendered.wire_mask
        detections = rendered.detections
        texts = rendered.texts

        roll = rng.random()
        if roll < float(stress_ratio):
            for _attempt in range(5):
                cand_rgb, cand_mask, cand_dets, cand_texts = stress_aug.apply_with_wire_fades(
                    rendered.image_rgb,
                    rendered.wire_mask,
                    rendered.detections,
                    rendered.texts,
                )
                if _augmentation_preserves_annotations(
                    rendered.detections, rendered.texts, cand_dets, cand_texts
                ):
                    image_rgb, wire_mask, detections, texts = (
                        cand_rgb,
                        cand_mask,
                        cand_dets,
                        cand_texts,
                    )
                    if gt_ir is not None:
                        gt_ir = _update_ir_sketch_geometry(gt_ir, detections)
                    break
        elif roll < float(stress_ratio) + float(camera_ratio):
            for _attempt in range(5):
                cand = cam_aug.apply(
                    rendered.image_rgb,
                    wire_mask=rendered.wire_mask,
                    detections=rendered.detections,
                    texts=rendered.texts,
                )
                if cand.wire_mask is not None and _augmentation_preserves_annotations(
                    rendered.detections, rendered.texts, cand.detections, cand.texts
                ):
                    image_rgb = cand.image_rgb
                    wire_mask = cand.wire_mask
                    detections = cand.detections
                    texts = cand.texts
                    if gt_ir is not None:
                        gt_ir = _update_ir_sketch_geometry(gt_ir, detections)
                    break

        sample_id = f"syn_real_train_{idx:04d}_{template_name}"
        img_path = images_dir / f"{sample_id}.png"
        mask_path = masks_dir / f"{sample_id}_wire.png"
        Image.fromarray(image_rgb, mode="RGB").save(img_path)
        Image.fromarray((wire_mask > 0).astype(np.uint8) * 255, mode="L").save(mask_path)

        img_h, img_w = image_rgb.shape[:2]
        samples.append(
            HarmonizedSample(
                sample_id=sample_id,
                dataset_name="synthetic_realistic_train",
                split="train",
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
                ground_truth_sim=gt_sim,
                caveats=[],
            )
        )

    validate_drafter_disjoint(samples)
    return samples


__all__ = ["build_realistic_synthetic_train"]
