"""Digitize-HCD Component Port Location Data + Synthetic crop converter for CropPortHead.

Converts Digitize-HCD's ``Component Port Location Data/`` (320x320 component crops +
2D Gaussian heatmaps) and/or harmonized synthetic samples (with ground-truth terminal
keypoints) into a unified ``manifest.json`` consumable by
``training.models.port_heatmap.PortCropDataset``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from ink2sim.domain.registry import REGISTRY, ComponentType
from training.datasets.digitize_hcd import _extract_top_k_peaks
from training.datasets.schema import HarmonizedSample, SplitName

DEFAULT_CROP_SIZE = 320
DEFAULT_PAD_SCALE = 1.1
DEFAULT_NUM_PORTS = 4

_IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
_HEATMAP_EXTS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy")

_UNPOLARIZED_TWO_PIN: frozenset[ComponentType] = frozenset(
    {
        ComponentType.RESISTOR,
        ComponentType.INDUCTOR,
        ComponentType.CAPACITOR,
        ComponentType.VAC,
    }
)
_POLARIZED_TWO_PIN: frozenset[ComponentType] = frozenset(
    {ComponentType.VDC, ComponentType.IDC, ComponentType.IAC}
)

# Official Digitize-HCD `Component Port Location Data/` folder names -> ComponentType.
_PORT_FOLDER_CLASS_MAP: dict[str, ComponentType] = {
    "resistor": ComponentType.RESISTOR,
    "capacitor": ComponentType.CAPACITOR,
    "inductor": ComponentType.INDUCTOR,
    "v-dc": ComponentType.VDC,
    "v_dc": ComponentType.VDC,
    "vdc": ComponentType.VDC,
    "dc voltage source": ComponentType.VDC,
    "dc_voltage_source": ComponentType.VDC,
    "v-ac": ComponentType.VAC,
    "v_ac": ComponentType.VAC,
    "vac": ComponentType.VAC,
    "ac voltage source": ComponentType.VAC,
    "ac_voltage_source": ComponentType.VAC,
    "i-dc": ComponentType.IDC,
    "i_dc": ComponentType.IDC,
    "idc": ComponentType.IDC,
    "dc current source": ComponentType.IDC,
    "dc_current_source": ComponentType.IDC,
    "i-ac": ComponentType.IAC,
    "i_ac": ComponentType.IAC,
    "iac": ComponentType.IAC,
    "ac current source": ComponentType.IAC,
    "ac_current_source": ComponentType.IAC,
    "gnd": ComponentType.GND,
    "ground": ComponentType.GND,
    "wire overlap": ComponentType.CROSSOVER,
    "wire_overlap": ComponentType.CROSSOVER,
    "wire crossover": ComponentType.CROSSOVER,
    "wire_crossover": ComponentType.CROSSOVER,
    "crossover": ComponentType.CROSSOVER,
}

_VDC_POS_NAMES: frozenset[str] = frozenset({"positive", "pos", "plus", "+"})
_VDC_NEG_NAMES: frozenset[str] = frozenset({"negative", "neg", "minus", "-"})
_ISRC_TAIL_NAMES: frozenset[str] = frozenset(
    {"flowing from", "flowing_from", "from", "tail", "start", "source", "negative", "neg"}
)
_ISRC_HEAD_NAMES: frozenset[str] = frozenset(
    {"flowing to", "flowing_to", "to", "head", "end", "sink", "positive", "pos"}
)

_AUG_SUFFIX_RE = re.compile(
    r"(?:[_\-](?:aug|rot|flip|blur|noise|shift|crop|copy)\d*)+$", re.IGNORECASE
)
_VOL_OR_CKT_PREFIX_RE = re.compile(
    r"^((?:vol(?:unteer)?|drafter|writer|user|circuit|ckt)[_\-]?\d+)(?:[_\-]|$)",
    re.IGNORECASE,
)
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _norm_key(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def _safe_name(text: str) -> str:
    return _SAFE_NAME_RE.sub("_", text.strip()).strip("_") or "item"


def _expected_port_count(comp_type: ComponentType) -> int:
    if comp_type is ComponentType.CROSSOVER:
        return DEFAULT_NUM_PORTS
    return len(REGISTRY[comp_type].pin_slots)


def resolve_digitize_port_root(base_dir: Path) -> Path | None:
    """Locate Digitize-HCD ``Component Port Location Data`` under ``base_dir`` if present."""
    root = Path(base_dir)
    if not root.is_dir():
        return None
    for cand in (
        root / "Component Port Location Data",
        root / "Digitize-HCD Dataset" / "Component Port Location Data",
        root,
    ):
        if not cand.is_dir():
            continue
        for child in cand.iterdir():
            if not child.is_dir():
                continue
            if (child / "Input Images").is_dir() or (child / "Output Heatmaps").is_dir():
                return cand
    return None


def strip_green_bbox_overlay(rgb_u8: np.ndarray) -> np.ndarray:
    """Neutralize Digitize-HCD's baked-in bright green bounding-box overlay via inpainting.

    Normal grayscale/camera/pen/blue-grid images have no saturated green overlay pixels
    (``G - max(R, B) >= 35`` and ``G >= 80``), so this is an O(1) no-op on clean crops
    while cleanly bridging ink leads across the 2-3 px green rectangle border on
    Digitize-HCD ``Input Images``.
    """
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {rgb_u8.shape!r}.")
    r = rgb_u8[:, :, 0].astype(np.int16)
    g = rgb_u8[:, :, 1].astype(np.int16)
    b = rgb_u8[:, :, 2].astype(np.int16)
    green_mask = ((g - np.maximum(r, b)) >= 35) & (g >= 80)
    if not np.any(green_mask):
        return np.ascontiguousarray(rgb_u8, dtype=np.uint8)

    mask_u8 = (green_mask.astype(np.uint8)) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_u8 = cv2.dilate(mask_u8, kernel, iterations=1)
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb_u8, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    inpainted = cv2.inpaint(bgr, mask_u8, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    return np.ascontiguousarray(cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def _canonicalize_unpolarized_pair(
    p0: tuple[float, float], p1: tuple[float, float]
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Order unpolarized 2-pin pair canonically (left->right horiz, top->bottom vert)."""
    dx = abs(p1[0] - p0[0])
    dy = abs(p1[1] - p0[1])
    if dx >= dy:
        return (p0, p1) if (p0[0], p0[1]) <= (p1[0], p1[1]) else (p1, p0)
    return (p0, p1) if (p0[1], p0[0]) <= (p1[1], p1[0]) else (p1, p0)


def _canonicalize_crossover_pairs(
    pair_a: tuple[tuple[float, float], tuple[float, float]],
    pair_b: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]:
    """Order two crossing wire endpoint pairs with the more-horizontal wire in slots (0, 1)."""
    ca = _canonicalize_unpolarized_pair(pair_a[0], pair_a[1])
    cb = _canonicalize_unpolarized_pair(pair_b[0], pair_b[1])

    def _pair_sort_key(
        pair: tuple[tuple[float, float], tuple[float, float]],
    ) -> tuple[float, float, float]:
        horiz_bias = abs(pair[1][0] - pair[0][0]) - abs(pair[1][1] - pair[0][1])
        # Higher horiz_bias (more horizontal) sorts first -> negate it.
        return (-horiz_bias, min(pair[0][0], pair[1][0]), min(pair[0][1], pair[1][1]))

    first, second = (ca, cb) if _pair_sort_key(ca) <= _pair_sort_key(cb) else (cb, ca)
    return (first[0], first[1], second[0], second[1])


def _pad_keypoints_4(points: Sequence[tuple[float, float]]) -> list[list[float | int]]:
    slots: list[list[float | int]] = [
        [float(px), float(py), 2] for px, py in points[:DEFAULT_NUM_PORTS]
    ]
    while len(slots) < DEFAULT_NUM_PORTS:
        slots.append([0.0, 0.0, 0])
    return slots


def _load_2d_heatmap(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.asarray(np.load(path), dtype=np.float32)
        if arr.ndim == 2:
            return arr
        if arr.ndim == 3:
            return arr[0] if arr.shape[0] <= 4 else arr[:, :, 0]
        raise ValueError(f"Expected 2D/3D heatmap in {path}, got shape {arr.shape!r}.")
    with Image.open(path) as img:
        gray = np.asarray(ImageOps.exif_transpose(img).convert("L"), dtype=np.float32)
    return gray / np.float32(255.0)


def _peaks_to_crop_xy(
    hm_2d: np.ndarray,
    k: int,
    *,
    crop_size: int = DEFAULT_CROP_SIZE,
    min_distance: int = 12,
    min_val: float = 0.15,
) -> list[tuple[float, float]] | None:
    hm_h, hm_w = hm_2d.shape[:2]
    if hm_h == 0 or hm_w == 0:
        return None
    peaks = _extract_top_k_peaks(hm_2d, k, min_distance=min_distance, min_val=min_val)
    if any(p is None for p in peaks):
        return None
    out: list[tuple[float, float]] = []
    for p in peaks:
        assert p is not None
        px, py = p
        kx = (float(px) + 0.5) / float(hm_w) * float(crop_size)
        ky = (float(py) + 0.5) / float(hm_h) * float(crop_size)
        out.append((kx, ky))
    return out


def _index_heatmaps_by_stem(directory: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    if not directory.is_dir():
        return index
    for p in sorted(directory.iterdir()):
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _HEATMAP_EXTS:
            index[p.stem] = p
    return index


def _match_polarized_subfolders(
    subdirs: Sequence[Path],
    slot0_names: frozenset[str],
    slot1_names: frozenset[str],
) -> tuple[Path, Path] | None:
    s0: Path | None = None
    s1: Path | None = None
    for d in subdirs:
        key = _norm_key(d.name)
        raw_lower = d.name.strip().lower()
        if s0 is None and (key in slot0_names or raw_lower in slot0_names):
            s0 = d
        elif s1 is None and (key in slot1_names or raw_lower in slot1_names):
            s1 = d
    if s0 is not None and s1 is not None:
        return (s0, s1)
    return None


def _infer_crop_group_id(class_key: str, stem: str) -> str:
    """Group augmented/same-volunteer crops together so they stay in the same split."""
    m = _VOL_OR_CKT_PREFIX_RE.match(stem)
    if m is not None:
        return f"{class_key}:{m.group(1).lower()}"
    base = _AUG_SUFFIX_RE.sub("", stem)
    return f"{class_key}:{base}"


def _assign_group_splits(
    group_ids: Sequence[str],
    *,
    seed: int,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
) -> dict[str, SplitName]:
    unique = sorted(set(group_ids))
    rng = random.Random(seed)
    rng.shuffle(unique)
    n = len(unique)
    if n == 0:
        return {}
    if n == 1:
        return {unique[0]: "train"}
    if n == 2:
        return {unique[0]: "train", unique[1]: "val"}

    n_test = max(1, round(n * test_ratio)) if test_ratio > 0.0 else 0
    n_val = max(1, round(n * val_ratio)) if val_ratio > 0.0 else 0
    while n_test + n_val >= n and n_test > 0:
        n_test -= 1
    while n_test + n_val >= n and n_val > 1:
        n_val -= 1

    split_map: dict[str, SplitName] = {}
    for idx, gid in enumerate(unique):
        if idx < n_test:
            split_map[gid] = "test"
        elif idx < n_test + n_val:
            split_map[gid] = "val"
        else:
            split_map[gid] = "train"
    return split_map


def _resize_rgb(rgb_u8: np.ndarray, crop_size: int) -> np.ndarray:
    h, w = rgb_u8.shape[:2]
    if h == crop_size and w == crop_size:
        return np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    interp = cv2.INTER_AREA if (crop_size < h and crop_size < w) else cv2.INTER_LINEAR
    return np.ascontiguousarray(
        cv2.resize(rgb_u8, (int(crop_size), int(crop_size)), interpolation=interp),
        dtype=np.uint8,
    )


def _extract_white_padded_crop_and_kpts(
    rgb_u8: np.ndarray,
    bbox: tuple[float, float, float, float],
    keypoints: Sequence[tuple[float, float, int]],
    *,
    pad_scale: float = DEFAULT_PAD_SCALE,
    crop_size: int = DEFAULT_CROP_SIZE,
) -> tuple[np.ndarray, list[tuple[float, float]]] | None:
    """Extract a white-padded square crop matching ``CropPortHeadRefiner`` bit-for-bit."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0.0 or bh <= 0.0:
        return None

    h, w = rgb_u8.shape[:2]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = max(1, int(round(pad_scale * max(bw, bh))))
    crop_x0 = int(math.floor(cx - side / 2.0))
    crop_y0 = int(math.floor(cy - side / 2.0))
    crop_x1 = crop_x0 + side
    crop_y1 = crop_y0 + side

    mapped: list[tuple[float, float]] = []
    for gx, gy, vis in keypoints:
        if int(vis) <= 0 or not (math.isfinite(gx) and math.isfinite(gy)):
            return None
        kx = (float(gx) - float(crop_x0)) / float(side) * float(crop_size)
        ky = (float(gy) - float(crop_y0)) / float(side) * float(crop_size)
        if kx < 0.0 or kx > float(crop_size) or ky < 0.0 or ky > float(crop_size):
            return None
        mapped.append((kx, ky))

    crop = np.full((side, side, 3), 255, dtype=np.uint8)
    src_x0 = max(0, crop_x0)
    src_y0 = max(0, crop_y0)
    src_x1 = min(w, crop_x1)
    src_y1 = min(h, crop_y1)
    if src_x1 > src_x0 and src_y1 > src_y0:
        dst_x0 = src_x0 - crop_x0
        dst_y0 = src_y0 - crop_y0
        crop[dst_y0 : dst_y0 + (src_y1 - src_y0), dst_x0 : dst_x0 + (src_x1 - src_x0)] = rgb_u8[
            src_y0:src_y1, src_x0:src_x1
        ]
    return _resize_rgb(crop, crop_size), mapped


def _collect_digitize_class_entries(
    class_dir: Path,
    comp_type: ComponentType,
    *,
    crop_size: int,
    stats: dict[str, Any],
) -> list[tuple[Path, str, list[list[float | int]]]]:
    """Decode ``(image_path, group_id, keypoints_4)`` tuples for one Digitize-HCD class folder."""
    input_dir = class_dir / "Input Images"
    hm_root = class_dir / "Output Heatmaps"
    if not input_dir.is_dir() or not hm_root.is_dir():
        return []

    img_files = sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _IMAGE_EXTS
    )
    if not img_files:
        return []

    subdirs = sorted(d for d in hm_root.iterdir() if d.is_dir() and not d.name.startswith("."))
    flat_hms = _index_heatmaps_by_stem(hm_root)
    class_key = comp_type.value

    entries: list[tuple[Path, str, list[list[float | int]]]] = []

    if comp_type in _POLARIZED_TWO_PIN:
        slot_names = (
            (_VDC_POS_NAMES, _VDC_NEG_NAMES)
            if comp_type is ComponentType.VDC
            else (_ISRC_TAIL_NAMES, _ISRC_HEAD_NAMES)
        )
        matched = _match_polarized_subfolders(subdirs, slot_names[0], slot_names[1])
        if matched is None:
            # Never fabricate polarity order from a single heatmap (e.g. Digitize-HCD I-AC).
            stats["skipped_unpolarized_polarized_class"][class_dir.name] = len(img_files)
            return []
        hm0_map = _index_heatmaps_by_stem(matched[0])
        hm1_map = _index_heatmaps_by_stem(matched[1])
        for img_path in img_files:
            p0_file = hm0_map.get(img_path.stem)
            p1_file = hm1_map.get(img_path.stem)
            if p0_file is None or p1_file is None:
                stats["skipped_missing_heatmap"] += 1
                continue
            pts0 = _peaks_to_crop_xy(
                _load_2d_heatmap(p0_file), 1, crop_size=crop_size, min_distance=1
            )
            pts1 = _peaks_to_crop_xy(
                _load_2d_heatmap(p1_file), 1, crop_size=crop_size, min_distance=1
            )
            if pts0 is None or pts1 is None:
                stats["skipped_invalid_peaks"] += 1
                continue
            gid = _infer_crop_group_id(class_key, img_path.stem)
            entries.append((img_path, gid, _pad_keypoints_4([pts0[0], pts1[0]])))
        return entries

    if comp_type is ComponentType.CROSSOVER:
        if len(subdirs) < 2:
            stats["skipped_missing_heatmap"] += len(img_files)
            return []
        hm_a_map = _index_heatmaps_by_stem(subdirs[0])
        hm_b_map = _index_heatmaps_by_stem(subdirs[1])
        for img_path in img_files:
            pa_file = hm_a_map.get(img_path.stem)
            pb_file = hm_b_map.get(img_path.stem)
            if pa_file is None or pb_file is None:
                stats["skipped_missing_heatmap"] += 1
                continue
            pts_a = _peaks_to_crop_xy(_load_2d_heatmap(pa_file), 2, crop_size=crop_size)
            pts_b = _peaks_to_crop_xy(_load_2d_heatmap(pb_file), 2, crop_size=crop_size)
            if pts_a is None or pts_b is None:
                stats["skipped_invalid_peaks"] += 1
                continue
            ordered = _canonicalize_crossover_pairs((pts_a[0], pts_a[1]), (pts_b[0], pts_b[1]))
            gid = _infer_crop_group_id(class_key, img_path.stem)
            entries.append((img_path, gid, _pad_keypoints_4(ordered)))
        return entries

    if comp_type is ComponentType.GND:
        hm_map = flat_hms if flat_hms else (_index_heatmaps_by_stem(subdirs[0]) if subdirs else {})
        for img_path in img_files:
            hm_file = hm_map.get(img_path.stem)
            if hm_file is None:
                stats["skipped_missing_heatmap"] += 1
                continue
            pts = _peaks_to_crop_xy(
                _load_2d_heatmap(hm_file), 1, crop_size=crop_size, min_distance=1
            )
            if pts is None:
                stats["skipped_invalid_peaks"] += 1
                continue
            gid = _infer_crop_group_id(class_key, img_path.stem)
            entries.append((img_path, gid, _pad_keypoints_4(pts)))
        return entries

    if comp_type in _UNPOLARIZED_TWO_PIN:
        if len(subdirs) >= 2:
            hm0_map = _index_heatmaps_by_stem(subdirs[0])
            hm1_map = _index_heatmaps_by_stem(subdirs[1])
            for img_path in img_files:
                f0 = hm0_map.get(img_path.stem)
                f1 = hm1_map.get(img_path.stem)
                if f0 is None or f1 is None:
                    stats["skipped_missing_heatmap"] += 1
                    continue
                p0 = _peaks_to_crop_xy(_load_2d_heatmap(f0), 1, crop_size=crop_size, min_distance=1)
                p1 = _peaks_to_crop_xy(_load_2d_heatmap(f1), 1, crop_size=crop_size, min_distance=1)
                if p0 is None or p1 is None:
                    stats["skipped_invalid_peaks"] += 1
                    continue
                c0, c1 = _canonicalize_unpolarized_pair(p0[0], p1[0])
                gid = _infer_crop_group_id(class_key, img_path.stem)
                entries.append((img_path, gid, _pad_keypoints_4([c0, c1])))
            return entries

        hm_map = flat_hms if flat_hms else (_index_heatmaps_by_stem(subdirs[0]) if subdirs else {})
        for img_path in img_files:
            hm_file = hm_map.get(img_path.stem)
            if hm_file is None:
                stats["skipped_missing_heatmap"] += 1
                continue
            pts = _peaks_to_crop_xy(_load_2d_heatmap(hm_file), 2, crop_size=crop_size)
            if pts is None:
                stats["skipped_invalid_peaks"] += 1
                continue
            c0, c1 = _canonicalize_unpolarized_pair(pts[0], pts[1])
            gid = _infer_crop_group_id(class_key, img_path.stem)
            entries.append((img_path, gid, _pad_keypoints_4([c0, c1])))
        return entries

    return entries


def build_port_crops_dataset(
    out_dir: Path,
    *,
    digitize_port_dir: Path | None = None,
    synthetic_samples: Sequence[HarmonizedSample] | None = None,
    crop_size: int = DEFAULT_CROP_SIZE,
    pad_scale: float = DEFAULT_PAD_SCALE,
    strip_green_box: bool = True,
    max_digitize_per_class: int | None = None,
    seed: int = 42,
) -> Path:
    """Build a ``PortCropDataset`` manifest from Digitize-HCD port crops and/or synthetic samples.

    Digitize-HCD crops are split deterministically per class by inferred group ID (80/10/10),
    with optional green bounding-box overlay removal. Synthetic samples preserve their
    exact template-disjoint ``sample.split`` (``train``/``val``/``test``) to guarantee zero
    leakage with downstream evaluation sets.
    """
    if digitize_port_dir is None and not synthetic_samples:
        raise ValueError(
            "Provide at least one source: digitize_port_dir or non-empty synthetic_samples."
        )
    if max_digitize_per_class is not None and max_digitize_per_class <= 0:
        raise ValueError(
            f"max_digitize_per_class must be positive or None, got {max_digitize_per_class!r}."
        )

    out_path = Path(out_dir)
    for split in ("train", "val", "test"):
        (out_path / "images" / split).mkdir(parents=True, exist_ok=True)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    counts_by_source: Counter[str] = Counter()
    counts_by_class: dict[str, dict[str, int]] = defaultdict(
        lambda: {"train": 0, "val": 0, "test": 0}
    )
    stats: dict[str, Any] = {
        "skipped_unsupported_classes": [],
        "skipped_unpolarized_polarized_class": {},
        "skipped_missing_heatmap": 0,
        "skipped_invalid_peaks": 0,
        "skipped_synthetic_out_of_bounds": 0,
        "strip_green_box": bool(strip_green_box),
        "max_digitize_per_class": max_digitize_per_class,
    }

    # 1. Digitize-HCD `Component Port Location Data/`
    if digitize_port_dir is not None:
        port_root = resolve_digitize_port_root(Path(digitize_port_dir))
        if port_root is None:
            raise FileNotFoundError(
                f"Digitize-HCD Component Port Location Data not found under {digitize_port_dir}."
            )

        for class_idx, class_dir in enumerate(
            sorted(d for d in port_root.iterdir() if d.is_dir() and not d.name.startswith("."))
        ):
            raw_lower = class_dir.name.strip().lower()
            comp_type = _PORT_FOLDER_CLASS_MAP.get(raw_lower) or _PORT_FOLDER_CLASS_MAP.get(
                _norm_key(class_dir.name)
            )
            if comp_type is None or _expected_port_count(comp_type) == 0:
                stats["skipped_unsupported_classes"].append(class_dir.name)
                continue

            class_entries = _collect_digitize_class_entries(
                class_dir, comp_type, crop_size=crop_size, stats=stats
            )
            if not class_entries:
                continue

            if max_digitize_per_class is not None and len(class_entries) > max_digitize_per_class:
                rng = random.Random(seed + 1009 * (class_idx + 1))
                # Subsample at group granularity to keep same-group crops together.
                by_group: dict[str, list[tuple[Path, str, list[list[float | int]]]]] = defaultdict(
                    list
                )
                for item in class_entries:
                    by_group[item[1]].append(item)
                gids = sorted(by_group)
                rng.shuffle(gids)
                selected: list[tuple[Path, str, list[list[float | int]]]] = []
                for gid in gids:
                    if len(selected) >= max_digitize_per_class:
                        break
                    remaining = max_digitize_per_class - len(selected)
                    selected.extend(by_group[gid][:remaining])
                class_entries = selected

            split_by_group = _assign_group_splits(
                [gid for _, gid, _ in class_entries],
                seed=seed + 37 * (class_idx + 1),
            )
            for idx, (img_path, gid, kpts_4) in enumerate(class_entries):
                split = split_by_group[gid]
                with Image.open(img_path) as img:
                    rgb = np.ascontiguousarray(
                        ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8
                    )
                if strip_green_box:
                    rgb = strip_green_bbox_overlay(rgb)
                rgb = _resize_rgb(rgb, crop_size)

                rel_img = (
                    f"images/{split}/dhcd_{comp_type.value}_{idx:05d}_{_safe_name(img_path.stem)}.png"
                )
                Image.fromarray(rgb, mode="RGB").save(out_path / rel_img)
                splits[split].append(
                    {
                        "image": rel_img,
                        "keypoints": kpts_4,
                        "component_type": comp_type.value,
                        "source": "digitize_hcd",
                        "group_id": gid,
                    }
                )
                counts_by_source["digitize_hcd"] += 1
                counts_by_class[comp_type.value][split] += 1

    # 2. Harmonized synthetic samples (preserving exact template-disjoint split)
    if synthetic_samples:
        for sample in synthetic_samples:
            if not sample.has_keypoints:
                continue
            with Image.open(sample.image_path) as img:
                rgb_full = np.ascontiguousarray(
                    ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8
                )
            safe_sid = _safe_name(sample.sample_id)
            for det_idx, det in enumerate(sample.detections):
                need = _expected_port_count(det.type)
                if need == 0 or len(det.keypoints) < need:
                    continue
                kpts_used = det.keypoints[:need]
                if any(int(vis) <= 0 for _, _, vis in kpts_used):
                    continue
                extracted = _extract_white_padded_crop_and_kpts(
                    rgb_full,
                    det.bbox,
                    kpts_used,
                    pad_scale=pad_scale,
                    crop_size=crop_size,
                )
                if extracted is None:
                    stats["skipped_synthetic_out_of_bounds"] += 1
                    continue
                crop_rgb, mapped_pts = extracted
                if det.type in _UNPOLARIZED_TWO_PIN and len(mapped_pts) == 2:
                    c0, c1 = _canonicalize_unpolarized_pair(mapped_pts[0], mapped_pts[1])
                    mapped_pts = [c0, c1]
                elif det.type is ComponentType.CROSSOVER and len(mapped_pts) == 4:
                    ordered = _canonicalize_crossover_pairs(
                        (mapped_pts[0], mapped_pts[1]), (mapped_pts[2], mapped_pts[3])
                    )
                    mapped_pts = list(ordered)

                rel_img = (
                    f"images/{sample.split}/syn_{safe_sid}_{det_idx:02d}_{det.type.value}.png"
                )
                Image.fromarray(crop_rgb, mode="RGB").save(out_path / rel_img)
                splits[sample.split].append(
                    {
                        "image": rel_img,
                        "keypoints": _pad_keypoints_4(mapped_pts),
                        "component_type": det.type.value,
                        "source": sample.dataset_name,
                        "sample_id": sample.sample_id,
                    }
                )
                counts_by_source[sample.dataset_name] += 1
                counts_by_class[det.type.value][sample.split] += 1

    if not splits["train"] or not splits["val"]:
        raise ValueError(
            "Port crops dataset requires non-empty train and val splits; "
            f"got train={len(splits['train'])}, val={len(splits['val'])}."
        )

    manifest = {
        "schema_version": "1.0",
        "crop_size": int(crop_size),
        "pad_scale": float(pad_scale),
        "num_ports": DEFAULT_NUM_PORTS,
        "counts_by_source": dict(sorted(counts_by_source.items())),
        "counts_by_class": dict(sorted(counts_by_class.items())),
        "split_totals": {k: len(v) for k, v in splits.items()},
        "stats": stats,
        "splits": splits,
    }
    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.datasets.port_crops",
        description=(
            "Convert Digitize-HCD Component Port Location Data and/or synthetic RLC samples "
            "into a unified PortCropDataset manifest.json for CropPortHead training."
        ),
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument(
        "--digitize-port-dir",
        type=Path,
        default=None,
        help="Path to Digitize-HCD root or 'Component Port Location Data' directory.",
    )
    parser.add_argument(
        "--synthetic-train",
        type=int,
        default=0,
        help="Optional synthetic train circuits to generate and mix into port crops.",
    )
    parser.add_argument(
        "--synthetic-val",
        type=int,
        default=0,
        help="Optional synthetic val circuits to generate and mix into port crops.",
    )
    parser.add_argument(
        "--synthetic-test",
        type=int,
        default=0,
        help="Optional synthetic test circuits to generate and mix into port crops.",
    )
    parser.add_argument(
        "--degraded-ratio",
        type=float,
        default=0.7,
        help="Camera degradation fraction for generated synthetic circuits.",
    )
    parser.add_argument(
        "--max-digitize-per-class",
        type=int,
        default=None,
        help="Optional cap per Digitize-HCD class folder for balanced/fast training.",
    )
    parser.add_argument(
        "--keep-green-box",
        action="store_true",
        help="Disable automatic removal of Digitize-HCD's green bounding-box overlay.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for building CropPortHead training crops."""
    args = _build_parser().parse_args(argv)
    syn_samples: list[HarmonizedSample] | None = None
    if args.synthetic_train > 0 or args.synthetic_val > 0 or args.synthetic_test > 0:
        from training.datasets.synthetic_dataset import build_template_disjoint_synthetic

        syn_samples = build_template_disjoint_synthetic(
            args.out_dir / "_raw_synthetic_for_ports",
            n_train=args.synthetic_train,
            n_val=args.synthetic_val,
            n_test=args.synthetic_test,
            seed=args.seed,
            degraded_ratio=args.degraded_ratio,
        )

    manifest_path = build_port_crops_dataset(
        args.out_dir,
        digitize_port_dir=args.digitize_port_dir,
        synthetic_samples=syn_samples,
        strip_green_box=not args.keep_green_box,
        max_digitize_per_class=args.max_digitize_per_class,
        seed=args.seed,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "manifest_path": str(manifest_path),
                "split_totals": payload["split_totals"],
                "counts_by_source": payload["counts_by_source"],
                "counts_by_class": payload["counts_by_class"],
                "stats": payload["stats"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_CROP_SIZE",
    "DEFAULT_NUM_PORTS",
    "DEFAULT_PAD_SCALE",
    "build_port_crops_dataset",
    "main",
    "resolve_digitize_port_root",
    "strip_green_bbox_overlay",
]
