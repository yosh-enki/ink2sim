"""Hard-camera synthetic validation stress benchmark builder (E0-stress).

Generates a 100% template-disjoint (never touching held-out test templates) validation
stress split with heavy notebook grids, half-page cast shadows, faint pencil strokes with
localized wire-fading breaks, skewed/straight crossovers, and scale/perspective variation
to sharply evaluate Track S (S3, S6, S7, S8) and Track R on local RTX 4050.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ink2sim.domain.analysis import AcSweepConfig, AnalysisMode
from ink2sim.domain.ir import TextDetection
from ink2sim.domain.registry import ComponentType
from ink2sim.ports.stages import RawDetection
from ink2sim.stages.spice.ngspice_runner import NgspiceRunner
from training.datasets.augmentations import CameraDegradationAugmenter
from training.synthetic.generator import _build_ground_truth_ir, _serialize_detection
from training.synthetic.renderer import render_template
from training.synthetic.templates import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    CircuitTemplateInstance,
    ComponentSpec,
    CrossoverSpec,
    JunctionSpec,
    WireSegment,
    build_template,
)

_DEFAULT_AC_CONFIG = AcSweepConfig(f_start_hz=1.0, f_stop_hz=1e6, pts_per_decade=20)
_R_STRESS = (
    (220.0, "220Ω"),
    (470.0, "470Ω"),
    (1e3, "1kΩ"),
    (2.2e3, "2.2kΩ"),
    (4.7e3, "4.7kΩ"),
    (10e3, "10kΩ"),
)
_C_STRESS = (
    (10e-9, "10nF"),
    (47e-9, "47nF"),
    (100e-9, "100nF"),
    (220e-9, "220nF"),
    (1e-6, "1µF"),
)
_L_STRESS = (
    (1e-3, "1mH"),
    (4.7e-3, "4.7mH"),
    (10e-3, "10mH"),
    (47e-3, "47mH"),
)
_VAC_STRESS = ((1.0, "1V AC"), (2.0, "2V AC"), (5.0, "5V AC"))
_VDC_STRESS = ((5.0, "5V"), (9.0, "9V"), (12.0, "12V"))

STRESS_VAL_TEMPLATES: tuple[str, ...] = (
    "ac_rl_highpass",
    "ac_rlc_notch",
    "stress_ac_crossover_rlc",
    "stress_dc_dense_crossover",
)


def _make_stress_ac_crossover_rlc(rng: random.Random) -> CircuitTemplateInstance:
    """Validation-only AC RLC template with an electrically observable wire crossover."""
    v_val, v_lbl = rng.choice(_VAC_STRESS)
    r1_val, r1_lbl = rng.choice(_R_STRESS)
    r2_val, r2_lbl = rng.choice(_R_STRESS)
    r3_val, r3_lbl = rng.choice(_R_STRESS)
    l1_val, l1_lbl = rng.choice(_L_STRESS)
    c1_val, c1_lbl = rng.choice(_C_STRESS)
    style = rng.choice(("plus", "plus", "hop_arc"))
    skew = rng.choice((-16, 0, 16)) if style == "plus" else 0

    components = [
        ComponentSpec(
            id="V1",
            refdes="V1",
            type=ComponentType.VAC,
            cx=180,
            cy=390,
            orientation="v",
            pin_nets=("n_in", "0"),
            label_sides=("left", "right"),
            dc_value_si=0.0,
            ac_mag_si=v_val,
            display_value=v_lbl,
        ),
        ComponentSpec(
            id="R1",
            refdes="R1",
            type=ComponentType.RESISTOR,
            cx=350,
            cy=170,
            orientation="h",
            pin_nets=("n_in", "n_a"),
            label_sides=("above", "below"),
            resistor_style=rng.choice(("zigzag", "iec")),
            value_si=r1_val,
            display_value=r1_lbl,
        ),
        ComponentSpec(
            id="R3",
            refdes="R3",
            type=ComponentType.RESISTOR,
            cx=640,
            cy=170,
            orientation="h",
            pin_nets=("n_a", "n_b"),
            label_sides=("above", "below"),
            resistor_style=rng.choice(("zigzag", "iec")),
            value_si=r3_val,
            display_value=r3_lbl,
        ),
        ComponentSpec(
            id="L1",
            refdes="L1",
            type=ComponentType.INDUCTOR,
            cx=350,
            cy=310,
            orientation="h",
            pin_nets=("n_in", "n_b"),
            label_sides=("above", "below"),
            value_si=l1_val,
            display_value=l1_lbl,
        ),
        ComponentSpec(
            id="R2",
            refdes="R2",
            type=ComponentType.RESISTOR,
            cx=520,
            cy=460,
            orientation="v",
            pin_nets=("n_a", "0"),
            label_sides=("left", "right"),
            resistor_style=rng.choice(("zigzag", "iec")),
            value_si=r2_val,
            display_value=r2_lbl,
        ),
        ComponentSpec(
            id="C1",
            refdes="C1",
            type=ComponentType.CAPACITOR,
            cx=780,
            cy=440,
            orientation="v",
            pin_nets=("n_b", "0"),
            label_sides=("left", "right"),
            value_si=c1_val,
            display_value=c1_lbl,
        ),
        ComponentSpec(
            id="G1",
            refdes="G1",
            type=ComponentType.GND,
            cx=180,
            cy=630,
            orientation="v",
            pin_nets=("0",),
        ),
    ]

    vert_pts: tuple[tuple[int, int], ...] = (
        ((520, 170), (520 + skew, 240), (520, 310), (520 - skew, 370), (520, 424))
        if skew != 0
        else ((520, 170), (520, 424))
    )
    wires = [
        WireSegment(((180, 354), (180, 170), (314, 170)), "n_in"),
        WireSegment(((180, 310), (314, 310)), "n_in"),
        WireSegment(((386, 170), (604, 170)), "n_a"),
        WireSegment(vert_pts, "n_a"),
        WireSegment(((386, 310), (780, 310)), "n_b"),
        WireSegment(((676, 170), (780, 170), (780, 404)), "n_b"),
        WireSegment(((180, 426), (180, 580), (780, 580), (780, 476)), "0"),
        WireSegment(((520, 496), (520, 580)), "0"),
        WireSegment(((180, 580), (180, 630)), "0"),
    ]
    junctions = [
        JunctionSpec(180, 310, draw_dot=True),
        JunctionSpec(520, 170, draw_dot=True),
        JunctionSpec(780, 310, draw_dot=True),
        JunctionSpec(520, 580, draw_dot=True),
        JunctionSpec(180, 580, draw_dot=True),
    ]
    crossovers = [CrossoverSpec(520, 310, style=style)]
    return CircuitTemplateInstance(
        template_name="stress_ac_crossover_rlc",
        analysis_mode=AnalysisMode.BOTH,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        components=components,
        wires=wires,
        junctions=junctions,
        crossovers=crossovers,
    )


def _make_stress_dc_dense_crossover(rng: random.Random) -> CircuitTemplateInstance:
    """Validation-only DC multi-branch template with observable crossover & capacitor bridge."""
    v_val, v_lbl = rng.choice(_VDC_STRESS)
    r1_val, r1_lbl = rng.choice(_R_STRESS)
    r2_val, r2_lbl = rng.choice(_R_STRESS)
    r3_val, r3_lbl = rng.choice(_R_STRESS)
    r4_val, r4_lbl = rng.choice(_R_STRESS)
    c1_val, c1_lbl = rng.choice(_C_STRESS)
    style = rng.choice(("plus", "plus", "hop_arc"))
    skew = rng.choice((-18, 0, 18)) if style == "plus" else 0

    components = [
        ComponentSpec(
            id="V1",
            refdes="V1",
            type=ComponentType.VDC,
            cx=180,
            cy=390,
            orientation="v",
            pin_nets=("n_in", "0"),
            label_sides=("left", "right"),
            dc_value_si=v_val,
            display_value=v_lbl,
        ),
        ComponentSpec(
            id="R1",
            refdes="R1",
            type=ComponentType.RESISTOR,
            cx=350,
            cy=170,
            orientation="h",
            pin_nets=("n_in", "n_a"),
            label_sides=("above", "below"),
            resistor_style=rng.choice(("zigzag", "iec")),
            value_si=r1_val,
            display_value=r1_lbl,
        ),
        ComponentSpec(
            id="C1",
            refdes="C1",
            type=ComponentType.CAPACITOR,
            cx=640,
            cy=170,
            orientation="h",
            pin_nets=("n_a", "n_b"),
            label_sides=("above", "below"),
            value_si=c1_val,
            display_value=c1_lbl,
        ),
        ComponentSpec(
            id="R3",
            refdes="R3",
            type=ComponentType.RESISTOR,
            cx=350,
            cy=310,
            orientation="h",
            pin_nets=("n_in", "n_b"),
            label_sides=("above", "below"),
            resistor_style=rng.choice(("zigzag", "iec")),
            value_si=r3_val,
            display_value=r3_lbl,
        ),
        ComponentSpec(
            id="R2",
            refdes="R2",
            type=ComponentType.RESISTOR,
            cx=520,
            cy=460,
            orientation="v",
            pin_nets=("n_a", "0"),
            label_sides=("left", "right"),
            resistor_style=rng.choice(("zigzag", "iec")),
            value_si=r2_val,
            display_value=r2_lbl,
        ),
        ComponentSpec(
            id="R4",
            refdes="R4",
            type=ComponentType.RESISTOR,
            cx=780,
            cy=450,
            orientation="v",
            pin_nets=("n_b", "0"),
            label_sides=("left", "right"),
            resistor_style=rng.choice(("zigzag", "iec")),
            value_si=r4_val,
            display_value=r4_lbl,
        ),
        ComponentSpec(
            id="G1",
            refdes="G1",
            type=ComponentType.GND,
            cx=180,
            cy=630,
            orientation="v",
            pin_nets=("0",),
        ),
    ]

    vert_pts: tuple[tuple[int, int], ...] = (
        ((520, 170), (520 + skew, 240), (520, 310), (520 - skew, 370), (520, 424))
        if skew != 0
        else ((520, 170), (520, 424))
    )
    wires = [
        WireSegment(((180, 354), (180, 170), (314, 170)), "n_in"),
        WireSegment(((180, 310), (314, 310)), "n_in"),
        WireSegment(((386, 170), (604, 170)), "n_a"),
        WireSegment(vert_pts, "n_a"),
        WireSegment(((386, 310), (780, 310)), "n_b"),
        WireSegment(((676, 170), (780, 170), (780, 414)), "n_b"),
        WireSegment(((180, 426), (180, 580), (780, 580), (780, 486)), "0"),
        WireSegment(((520, 496), (520, 580)), "0"),
        WireSegment(((180, 580), (180, 630)), "0"),
    ]
    junctions = [
        JunctionSpec(180, 310, draw_dot=True),
        JunctionSpec(520, 170, draw_dot=True),
        JunctionSpec(780, 310, draw_dot=True),
        JunctionSpec(520, 580, draw_dot=True),
        JunctionSpec(180, 580, draw_dot=True),
    ]
    crossovers = [CrossoverSpec(520, 310, style=style)]
    return CircuitTemplateInstance(
        template_name="stress_dc_dense_crossover",
        analysis_mode=AnalysisMode.OP,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        components=components,
        wires=wires,
        junctions=junctions,
        crossovers=crossovers,
    )


def _build_stress_instance(template_name: str, rng: random.Random) -> CircuitTemplateInstance:
    if template_name == "stress_ac_crossover_rlc":
        return _make_stress_ac_crossover_rlc(rng)
    if template_name == "stress_dc_dense_crossover":
        return _make_stress_dc_dense_crossover(rng)
    return build_template(template_name, rng)


class StressCameraDegradationAugmenter(CameraDegradationAugmenter):
    """Stronger camera/pencil stress augmenter for E0-stress evaluation.

    Adds heavy notebook grid lines, half-page cast shadow, faint pencil contrast,
    localized faint wire-dropout segments, stronger tilt/perspective, and wider scale
    variation while preserving exact homography alignment with wire_mask and GT boxes.
    """

    def __init__(self, seed: int = 42) -> None:
        super().__init__(
            seed=seed,
            max_rotation_deg=6.5,
            scale_range=(0.76, 1.15),
            perspective_frac=0.038,
            jpeg_quality_range=(35, 62),
        )

    def _apply_paper_lines(self, img_f32: np.ndarray) -> np.ndarray:
        h, w = img_f32.shape[:2]
        pattern = np.ones((h, w, 3), dtype=np.float32)
        spacing = int(self._rng.integers(18, 30))
        strength = float(self._rng.uniform(0.24, 0.42))
        line_tint = np.array([0.42, 0.54, 0.78], dtype=np.float32)
        factor = 1.0 - strength * (1.0 - line_tint)

        offset_y = int(self._rng.integers(0, spacing))
        for y in range(offset_y, h, spacing):
            pattern[y : min(h, y + 2), :, :] *= factor
        offset_x = int(self._rng.integers(0, spacing))
        for x in range(offset_x, w, spacing):
            pattern[:, x : min(w, x + 2), :] *= factor
        return img_f32 * pattern

    def _apply_illumination_shadow(self, img_f32: np.ndarray) -> np.ndarray:
        # Combine base gradient with a steep half-page cast shadow.
        base = super()._apply_illumination_shadow(img_f32)
        h, w = base.shape[:2]
        ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        theta = float(self._rng.uniform(0.0, 2.0 * np.pi))
        shift = float(self._rng.uniform(-0.18, 0.18))
        signed = (xs - 0.5) * np.cos(theta) + (ys - 0.5) * np.sin(theta) - shift
        steepness = float(self._rng.uniform(14.0, 28.0))
        shadow_mask = 1.0 / (1.0 + np.exp(-steepness * signed))
        drop = float(self._rng.uniform(0.28, 0.46))
        gain = 1.0 - drop * shadow_mask
        return base * gain[:, :, None]

    def _apply_stroke_fading(self, img_u8: np.ndarray) -> np.ndarray:
        # Faint pencil rendering: mild thinning + stronger ink contrast lift.
        kernel = np.ones((2, 2), dtype=np.uint8)
        thinned = cv2.dilate(img_u8, kernel, iterations=1)
        alpha = float(self._rng.uniform(0.32, 0.55))
        blended = img_u8.astype(np.float32) * (1.0 - alpha) + thinned.astype(np.float32) * alpha
        fade = float(self._rng.uniform(0.18, 0.34))
        paper = 242.0
        return np.clip(blended * (1.0 - fade) + paper * fade, 0.0, 255.0)

    def apply_with_wire_fades(
        self,
        image_rgb: np.ndarray,
        wire_mask: np.ndarray,
        detections: list[RawDetection],
        texts: list[TextDetection],
    ) -> tuple[np.ndarray, np.ndarray, list[RawDetection], list[TextDetection]]:
        """Apply stress degradations plus 1-2 localized faint-pencil stretches on wires."""
        aug = self.apply(image_rgb, wire_mask=wire_mask, detections=detections, texts=texts)
        assert aug.wire_mask is not None
        out = aug.image_rgb.astype(np.float32)
        h, w = out.shape[:2]

        # Pick 1-2 wire pixels away from component boxes and softly fade a small patch
        # (simulating light pencil pressure breaks without fully erasing symbols).
        ys, xs = np.nonzero(aug.wire_mask)
        if len(xs) > 40:
            paper_col = np.array(self._estimate_paper_color(aug.image_rgb), dtype=np.float32)
            n_fades = int(self._rng.integers(1, 3))
            for _ in range(n_fades):
                pick = int(self._rng.integers(0, len(xs)))
                cx, cy = int(xs[pick]), int(ys[pick])
                rx = int(self._rng.integers(10, 20))
                ry = int(self._rng.integers(10, 20))
                yy, xx = np.ogrid[
                    max(0, cy - ry) : min(h, cy + ry + 1),
                    max(0, cx - rx) : min(w, cx + rx + 1),
                ]
                dist2 = ((xx - cx) / max(1.0, float(rx))) ** 2 + (
                    (yy - cy) / max(1.0, float(ry))
                ) ** 2
                weight = np.clip(1.0 - dist2, 0.0, 1.0).astype(np.float32)
                strength = float(self._rng.uniform(0.55, 0.78))
                patch = out[
                    max(0, cy - ry) : min(h, cy + ry + 1),
                    max(0, cx - rx) : min(w, cx + rx + 1),
                ]
                blend = (weight * strength)[:, :, None]
                out[
                    max(0, cy - ry) : min(h, cy + ry + 1),
                    max(0, cx - rx) : min(w, cx + rx + 1),
                ] = patch * (1.0 - blend) + paper_col[None, None, :] * blend

        final_rgb = np.ascontiguousarray(np.clip(out, 0.0, 255.0).astype(np.uint8))
        return final_rgb, np.ascontiguousarray(aug.wire_mask, dtype=bool), aug.detections, aug.texts


def build_stress_val_benchmark(
    *,
    out_dir: Path = Path("data/processed/synthetic_stress_val"),
    manifest_path: Path = Path("data/processed/eval_manifests/val_stress.json"),
    n_samples: int = 100,
    seed: int = 42,
) -> Path:
    """Build the E0-stress hard-camera synthetic validation benchmark manifest."""
    rng = random.Random(seed)
    augmenter = StressCameraDegradationAugmenter(seed=seed + 700_000)
    ngspice = NgspiceRunner()

    out_root = Path(out_dir)
    images_dir = out_root / "images"
    masks_dir = out_root / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    manifest_file = Path(manifest_path)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, object]] = []
    for idx in range(n_samples):
        template_name = STRESS_VAL_TEMPLATES[idx % len(STRESS_VAL_TEMPLATES)]
        instance = _build_stress_instance(template_name, rng)
        rendered = render_template(instance, rng, degraded=False)
        gt_ir = _build_ground_truth_ir(instance, rendered.detections)
        ac_cfg = _DEFAULT_AC_CONFIG if instance.analysis_mode != AnalysisMode.OP else None
        gt_sim = ngspice.simulate(gt_ir, analysis_mode=instance.analysis_mode, ac_config=ac_cfg)
        if not gt_sim.converged:
            raise RuntimeError(
                f"Ground-truth ngspice failed for stress template {template_name!r} sample {idx}."
            )

        stress_rgb, stress_mask, stress_dets, stress_texts = augmenter.apply_with_wire_fades(
            rendered.image_rgb,
            rendered.wire_mask,
            rendered.detections,
            rendered.texts,
        )

        sample_id = f"stress_val_{idx:04d}_{template_name}"
        img_file = images_dir / f"{sample_id}.png"
        mask_file = masks_dir / f"{sample_id}_wire.png"
        Image.fromarray(stress_rgb, mode="RGB").save(img_file)
        Image.fromarray(stress_mask.astype(np.uint8) * 255, mode="L").save(mask_file)

        rel_img = os.path.relpath(img_file, manifest_file.parent)
        rel_mask = os.path.relpath(mask_file, manifest_file.parent)
        entries.append(
            {
                "id": sample_id,
                "sample_id": sample_id,
                "dataset_name": "synthetic_stress_val",
                "split": "val",
                "drafter_id": f"stress_val_{idx % 10}",
                "template_id": template_name,
                "has_keypoints": True,
                "analysis_mode": instance.analysis_mode.value,
                "image_path": rel_img,
                "wire_mask_path": rel_mask,
                "detections": [_serialize_detection(d) for d in stress_dets],
                "texts": [t.model_dump(mode="json") for t in stress_texts],
                "ground_truth_ir": gt_ir.model_dump(mode="json"),
                "ground_truth_sim": gt_sim.model_dump(mode="json"),
                "caveats": [],
            }
        )

    manifest = {
        "schema_version": "1.0",
        "benchmark_id": "E0-stress",
        "seed": seed,
        "templates": list(STRESS_VAL_TEMPLATES),
        "samples": entries,
        "caveats": [],
    }
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_file


def main() -> int:
    parser = argparse.ArgumentParser(description="Build E0-stress hard-camera val benchmark.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/synthetic_stress_val"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/eval_manifests/val_stress.json"),
    )
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = build_stress_val_benchmark(
        out_dir=args.out_dir,
        manifest_path=args.manifest,
        n_samples=args.n_samples,
        seed=args.seed,
    )
    print(f"Built E0-stress manifest at {out} ({args.n_samples} samples)")
    return 0


__all__ = [
    "STRESS_VAL_TEMPLATES",
    "StressCameraDegradationAugmenter",
    "build_stress_val_benchmark",
]

if __name__ == "__main__":
    raise SystemExit(main())
