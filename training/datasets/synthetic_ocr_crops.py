"""Handwritten-font synthetic engineering OCR crop generator & Circuit1K train extractor (O5)."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ink2sim.runtime.manifest import ENGINEERING_CHARSET
from training.datasets.ocr_augmentations import OcrCropAugmenter

_CHARSET_SET: frozenset[str] = frozenset(ENGINEERING_CHARSET)

# Standard E12 / textbook RLC values and engineering formatting variants.
_STD_NUMS: tuple[str, ...] = (
    "1",
    "1.2",
    "1.5",
    "2",
    "2.2",
    "2.5",
    "3.3",
    "4.7",
    "5",
    "6.8",
    "8.2",
    "10",
    "12",
    "15",
    "18",
    "20",
    "22",
    "24",
    "27",
    "33",
    "39",
    "47",
    "50",
    "56",
    "68",
    "75",
    "82",
    "100",
    "120",
    "150",
    "200",
    "220",
    "270",
    "330",
    "470",
    "500",
    "680",
    "820",
    "0.1",
    "0.22",
    "0.47",
)

_PREFERRED_FONT_PATTERNS: tuple[str, ...] = (
    "*Z003*",
    "*Comic*",
    "*Caveat*",
    "*Kalam*",
    "*Patrick*",
    "*Architects*",
    "*IndieFlower*",
    "*Dancing*",
    "*Italic*",
    "*Oblique*",
    "*DejaVuSans*",
    "*DejaVuSerif*",
    "*LiberationSans*",
    "*LiberationSerif*",
    "*NimbusSans*",
    "*NimbusRoman*",
    "*NotoSans-Regular*",
    "*NotoSans-Bold*",
    "*NotoSansMath*",
)


def discover_latin_engineering_fonts(extra_font_dirs: Sequence[Path] = ()) -> list[Path]:
    """Discover readable Latin/math TrueType/OpenType fonts installed on the host."""
    search_dirs: list[Path] = [Path(d) for d in extra_font_dirs]
    for sys_dir in (
        Path("/usr/share/fonts/truetype"),
        Path("/usr/share/fonts/opentype"),
        Path("/usr/local/share/fonts"),
        Path.home() / ".fonts",
    ):
        if sys_dir.is_dir():
            search_dirs.append(sys_dir)

    found: list[Path] = []
    seen: set[Path] = set()
    # Skip non-Latin scripts (CJK, Arabic, Devanagari, etc.) so glyphs render reliably.
    skip_tokens = (
        "cjk",
        "arabic",
        "hebrew",
        "bengali",
        "tamil",
        "telugu",
        "malayalam",
        "kannada",
        "devanagari",
        "ethiopic",
        "nushu",
        "cherokee",
        "emoji",
        "symbol",
        "dingbat",
        "hangul",
        "thai",
        "khmer",
        "myanmar",
        "sinhala",
        "tibetan",
    )

    for root in search_dirs:
        if not root.is_dir():
            continue
        for pat in _PREFERRED_FONT_PATTERNS:
            for cand in sorted(root.rglob(pat)):
                if cand.suffix.lower() not in {".ttf", ".otf"} or not cand.is_file():
                    continue
                low = cand.name.lower()
                if any(tok in low for tok in skip_tokens):
                    continue
                resolved = cand.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(resolved)
    return found


def _font_supports_text(font: ImageFont.FreeTypeFont, text: str) -> bool:
    """Quick glyph-support check (avoids tofu boxes for 'Ω', 'µ', '°', '∠')."""
    try:
        for ch in text:
            if ch == " ":
                continue
            mask = font.getmask(ch)
            if mask.size[0] == 0 or mask.size[1] == 0:
                return False
    except Exception:
        return False
    return True


def sample_engineering_label(rng: random.Random) -> str:
    """Sample a diverse, valid engineering schematic label strictly inside ENGINEERING_CHARSET."""
    bucket = rng.random()
    num = rng.choice(_STD_NUMS)

    if bucket < 0.20:
        # Reference designators & short 2-3 char labels (critical for O2/CGHD)
        kind = rng.random()
        if kind < 0.25:
            return f"R{rng.randint(1, 30)}"
        if kind < 0.45:
            return f"C{rng.randint(1, 25)}"
        if kind < 0.60:
            return f"L{rng.randint(1, 20)}"
        if kind < 0.75:
            return rng.choice(["V1", "V2", "Vs", "Vin", "Vout", "Vcc", "Vdd", "Va", "Vb"])
        if kind < 0.90:
            return rng.choice(["I1", "I2", "Is", "Iin", "Iout", "GND", "gnd"])
        return rng.choice(["+", "-", "+/-", "N1", "N2", "A", "B"])

    if bucket < 0.40:
        # Resistors
        unit = rng.choice(["Ω", "kΩ", "k", "K", "MΩ", "M", "Ohm", "ohm", "R", "mΩ"])
        sep = rng.choice(["", "", "", " "])
        return f"{num}{sep}{unit}"

    if bucket < 0.57:
        # Capacitors
        unit = rng.choice(["pF", "nF", "µF", "uF", "mF", "F", "pf", "nf", "uf"])
        sep = rng.choice(["", "", "", " "])
        return f"{num}{sep}{unit}"

    if bucket < 0.70:
        # Inductors
        unit = rng.choice(["nH", "µH", "uH", "mH", "H", "mh", "uh"])
        sep = rng.choice(["", "", "", " "])
        return f"{num}{sep}{unit}"

    if bucket < 0.82:
        # Voltage sources (DC & AC)
        if rng.random() < 0.55:
            unit = rng.choice(["V", "mV", "V DC", "Vdc", "V"])
            return f"{num}{unit}"
        ac_fmt = rng.choice(
            [
                f"{num}V AC",
                f"{num}mV AC",
                f"{num}V(AC)",
                f"{num}Vac",
                f"{num}V 1kHz",
                f"{num}V∠0°",
                f"{num}V∠{rng.choice([0, 30, 45, 90, -45, -90])}°",
            ]
        )
        return ac_fmt

    if bucket < 0.91:
        # Current sources (DC & AC)
        if rng.random() < 0.55:
            unit = rng.choice(["mA", "A", "µA", "uA", "mA DC"])
            return f"{num}{unit}"
        return rng.choice([f"{num}mA AC", f"{num}A AC", f"{num}uA AC", f"{num}mA(AC)"])

    if bucket < 0.96:
        # Frequencies & angles
        return rng.choice(
            [
                f"{num}Hz",
                f"{num}kHz",
                f"{num}MHz",
                f"{rng.choice([50, 60, 100, 500, 1000])}Hz",
                f"∠{rng.choice([0, 30, 45, 60, 90, -30, -45, -90])}°",
            ]
        )

    # Compound refdes + value labels
    comp_choices = [
        f"R{rng.randint(1, 9)}={num}kΩ",
        f"R{rng.randint(1, 9)} {num}k",
        f"C{rng.randint(1, 9)}={num}nF",
        f"C{rng.randint(1, 9)} {num}µF",
        f"L{rng.randint(1, 9)}={num}mH",
        f"V{rng.randint(1, 4)}={num}V",
        f"I{rng.randint(1, 4)} {num}mA AC",
    ]
    return rng.choice(comp_choices)


def _render_handwritten_crop(
    text: str,
    font_paths: Sequence[Path],
    py_rng: random.Random,
    np_rng: np.random.Generator,
    augmenter: OcrCropAugmenter,
) -> np.ndarray:
    """Render one engineering label crop with variable font, ink, slant, and camera artifacts."""
    font_size = py_rng.randint(18, 36)
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None
    if font_paths:
        # Try up to 6 random fonts to find one supporting any Greek/degree glyph in `text`.
        for _ in range(6):
            cand_path = py_rng.choice(font_paths)
            try:
                cand_font = ImageFont.truetype(str(cand_path), size=font_size)
                if _font_supports_text(cand_font, text):
                    font = cand_font
                    break
            except Exception:
                continue
    if font is None:
        # Fallback to DejaVuSans if present, else PIL default.
        dejavu = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        if dejavu.is_file():
            font = ImageFont.truetype(str(dejavu), size=font_size)
        else:
            font = ImageFont.load_default()

    # Paper tint (bright white, warm cream, slightly shadowed notebook gray).
    base_lum = int(np_rng.integers(212, 253))
    paper_rgb = (
        int(np.clip(base_lum + int(np_rng.integers(-6, 6)), 195, 255)),
        int(np.clip(base_lum + int(np_rng.integers(-8, 4)), 190, 255)),
        int(np.clip(base_lum + int(np_rng.integers(-14, 4)), 180, 255)),
    )

    # Ink color (black, pencil gray, blue ballpoint, occasional dark red/green).
    ink_roll = py_rng.random()
    if ink_roll < 0.55:
        v = int(np_rng.integers(10, 65))
        ink_rgb = (v, v, v)
    elif ink_roll < 0.80:
        # Blue ballpoint pen
        ink_rgb = (
            int(np_rng.integers(15, 55)),
            int(np_rng.integers(25, 80)),
            int(np_rng.integers(95, 175)),
        )
    elif ink_roll < 0.93:
        # Light graphite pencil
        v = int(np_rng.integers(70, 125))
        ink_rgb = (v, v, v)
    else:
        # Dark red / green ink
        ink_rgb = (int(np_rng.integers(90, 150)), 25, 25)

    # Measure text with slight per-character baseline/spacing jitter for handwritten feel.
    dummy = Image.new("RGB", (16, 16), paper_rgb)
    draw_m = ImageDraw.Draw(dummy)
    char_boxes: list[tuple[str, int, int, int, int]] = []
    total_w = 0
    max_h = 0
    spacing_bias = py_rng.randint(-1, 3)
    for ch in text:
        bbox = draw_m.textbbox((0, 0), ch, font=font)
        cw = max(4, int(bbox[2] - bbox[0]))
        ch_h = max(8, int(bbox[3] - bbox[1]))
        char_boxes.append((ch, int(bbox[0]), int(bbox[1]), cw, ch_h))
        total_w += cw + spacing_bias + py_rng.randint(-1, 2)
        max_h = max(max_h, ch_h)

    pad_x = py_rng.randint(6, 18)
    pad_y = py_rng.randint(5, 14)
    canvas_w = max(20, total_w + 2 * pad_x)
    canvas_h = max(18, max_h + 2 * pad_y)
    canvas = Image.new("RGB", (canvas_w, canvas_h), paper_rgb)
    draw = ImageDraw.Draw(canvas)

    cursor_x = pad_x
    for ch, bx0, by0, cw, ch_h in char_boxes:
        jitter_y = py_rng.randint(-2, 2)
        y_pos = pad_y + (max_h - ch_h) // 2 - by0 + jitter_y
        draw.text((cursor_x - bx0, y_pos), ch, fill=ink_rgb, font=font)
        cursor_x += cw + spacing_bias + py_rng.randint(-1, 2)

    arr = np.ascontiguousarray(canvas, dtype=np.uint8)

    # Optional shear/slant mimicking cursive/angled handwriting (-12 deg to +12 deg).
    if py_rng.random() < 0.55:
        shear = float(np_rng.uniform(-0.20, 0.20))
        h, w = arr.shape[:2]
        mat = np.array([[1.0, shear, -shear * h * 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)
        arr = cv2.warpAffine(
            arr,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=paper_rgb,
        )

    # Mild stroke thickness variation (erode dark ink = bolder marker; dilate = finer pen).
    thick_roll = py_rng.random()
    if thick_roll < 0.25:
        arr = cv2.erode(arr, np.ones((2, 2), dtype=np.uint8), iterations=1)
    elif thick_roll < 0.45:
        arr = cv2.dilate(arr, np.ones((2, 2), dtype=np.uint8), iterations=1)

    # Apply realistic camera/paper degradation pipeline on 80% of synthetic crops.
    if py_rng.random() < 0.80:
        arr = augmenter.apply(arr)

    return np.ascontiguousarray(arr, dtype=np.uint8)


def generate_synthetic_ocr_crops(
    out_dir: Path,
    *,
    n_samples: int = 10_000,
    seed: int = 42,
    extra_font_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Generate ``n_samples`` train-only handwritten-font synthetic engineering OCR crops (O5)."""
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}.")

    root = Path(out_dir)
    crops_dir = root / "crops" / "train"
    labels_dir = root / "labels"
    crops_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    augmenter = OcrCropAugmenter(profile="handwritten_camera", seed=seed + 1000)
    font_paths = discover_latin_engineering_fonts(extra_font_dirs=extra_font_dirs)

    rows: list[dict[str, str]] = []
    for idx in range(n_samples):
        label = sample_engineering_label(py_rng)
        # Strictly filter to ENGINEERING_CHARSET (never emit out-of-vocab symbols).
        cleaned = "".join(ch for ch in label if ch in _CHARSET_SET).strip()
        if not cleaned:
            cleaned = "10kΩ"
        crop_rgb = _render_handwritten_crop(cleaned, font_paths, py_rng, np_rng, augmenter)
        rel_path = f"crops/train/synth_ocr_{idx:05d}.png"
        Image.fromarray(crop_rgb, mode="RGB").save(root / rel_path)
        rows.append(
            {
                "image": rel_path,
                "text": cleaned,
                "sample_id": f"synth_ocr_{idx:05d}",
                "dataset_name": "synthetic_ocr_handwritten",
            }
        )

    jsonl_path = labels_dir / "train.jsonl"
    jsonl_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "dataset_name": "synthetic_ocr_handwritten",
        "count": len(rows),
        "seed": seed,
        "fonts_discovered": len(font_paths),
        "labels_jsonl": str(jsonl_path),
    }
    (root / "manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def extract_circuit1k_ocr_train_jsonl(
    circuit1k_dir: Path,
    out_dir: Path,
    *,
    seed: int = 42,
) -> Path | None:
    """Export Circuit1K OCR crops (train split only) for O5 scaling without touching val/test."""
    from training.datasets.circuit1k import harmonize_circuit1k
    from training.datasets.schema import export_ocr_crops_dataset

    samples = harmonize_circuit1k(Path(circuit1k_dir), seed=seed)
    export_ocr_crops_dataset(samples, Path(out_dir))
    train_jsonl = Path(out_dir) / "labels" / "train.jsonl"
    if not train_jsonl.is_file() or train_jsonl.stat().st_size == 0:
        return None
    return train_jsonl


__all__ = [
    "discover_latin_engineering_fonts",
    "extract_circuit1k_ocr_train_jsonl",
    "generate_synthetic_ocr_crops",
    "sample_engineering_label",
]
