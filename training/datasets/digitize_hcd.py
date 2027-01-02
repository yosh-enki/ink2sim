"""Digitize-HCD dataset harmonizer with volunteer-disjoint splits & port heatmap decoding."""

from __future__ import annotations

import csv
import json
import math
import random
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ink2sim.domain.ir import TextDetection
from ink2sim.domain.registry import ComponentType
from ink2sim.ports.stages import RawDetection
from training.datasets.schema import (
    HarmonizedSample,
    SplitName,
    map_external_class,
    validate_drafter_disjoint,
)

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
_VOLUNTEER_RE = re.compile(
    r"^(?:vol(?:unteer)?|drafter|writer|user|d|v)[_\-]?(\d+)(?:[_\-]|$)", re.IGNORECASE
)
_CIRCUIT_STEM_RE = re.compile(r"^circuit[_\-]?(\d+)$", re.IGNORECASE)
_MASK_EXTS: tuple[str, ...] = (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")
_DEFAULT_PAD_SCALE = 1.1
_DEFAULT_MIN_PEAK_DIST = 8
_DEFAULT_MIN_PEAK_VAL = 0.1


def _assign_volunteer_splits(volunteer_ids: Sequence[str], seed: int) -> dict[str, SplitName]:
    unique_ids = sorted(set(volunteer_ids))
    rng = random.Random(seed)
    rng.shuffle(unique_ids)

    n = len(unique_ids)
    if n == 0:
        return {}
    if n == 1:
        return {unique_ids[0]: "train"}
    if n == 2:
        return {unique_ids[0]: "train", unique_ids[1]: "test"}

    n_test = max(1, round(n * 0.15))
    n_val = max(1, round(n * 0.15))
    while n_test + n_val >= n and n_val > 1:
        n_val -= 1
    while n_test + n_val >= n and n_test > 1:
        n_test -= 1

    split_map: dict[str, SplitName] = {}
    for idx, vol_id in enumerate(unique_ids):
        if idx < n_test:
            split_map[vol_id] = "test"
        elif idx < n_test + n_val:
            split_map[vol_id] = "val"
        else:
            split_map[vol_id] = "train"
    return split_map


def _infer_volunteer_id(raw_value: Any, image_path: Path, raw_dir: Path) -> tuple[str, bool]:
    """Return ``(group_id, inferred_per_image_fallback)``."""
    if raw_value is not None and str(raw_value).strip():
        return str(raw_value).strip(), False

    match = _VOLUNTEER_RE.match(image_path.stem)
    if match is not None:
        return match.group(1), False

    try:
        rel_parts = image_path.resolve().relative_to(raw_dir.resolve()).parts
    except ValueError:
        rel_parts = ()
    if len(rel_parts) >= 3:
        # e.g. images/<volunteer_id>/<filename>
        parent_name = rel_parts[-2].strip()
        if parent_name and parent_name.lower() not in {
            "images",
            "circuit diagram images",
            "train",
            "val",
            "test",
        }:
            return parent_name, False

    ckt_match = _CIRCUIT_STEM_RE.match(image_path.stem)
    if ckt_match is not None:
        # Public Digitize-HCD release filenames are `circuit_<id>.jpg` with no volunteer column.
        return f"circuit_{ckt_match.group(1)}", True

    if "_" in image_path.stem:
        prefix = image_path.stem.split("_", 1)[0].strip()
        if prefix:
            return prefix, False

    raise ValueError(f"Unable to determine volunteer/drafter ID for image {image_path}.")


def _resolve_file(raw_dir: Path, raw_path: str | Path, extra_dirs: Sequence[Path] = ()) -> Path:
    p = Path(raw_path)
    if p.is_absolute() and p.is_file():
        return p
    for base in (raw_dir, *extra_dirs, raw_dir / "images", raw_dir / "Circuit Diagram Images"):
        cand = base / p
        if cand.is_file():
            return cand
        cand_name = base / p.name
        if cand_name.is_file():
            return cand_name
    raise FileNotFoundError(f"Referenced file {raw_path!r} not found under {raw_dir}.")


def _load_heatmap_chw(raw_dir: Path, spec: Any, extra_dirs: Sequence[Path] = ()) -> np.ndarray:
    """Load a 2D Gaussian port heatmap from ``.npy``, image file, or per-channel list."""
    if isinstance(spec, (list, tuple)):
        channels = [_load_heatmap_chw(raw_dir, item, extra_dirs)[0] for item in spec]
        return np.stack(channels, axis=0).astype(np.float32)

    hm_path = _resolve_file(raw_dir, str(spec), extra_dirs)
    if hm_path.suffix.lower() == ".npy":
        arr = np.asarray(np.load(hm_path), dtype=np.float32)
        if arr.ndim == 2:
            return arr[None, :, :]
        if arr.ndim == 3:
            if arr.shape[0] <= 4 and arr.shape[0] < arr.shape[1] and arr.shape[0] < arr.shape[2]:
                return arr
            return np.transpose(arr, (2, 0, 1))
        raise ValueError(f"Expected 2D or 3D heatmap in {hm_path}, got shape {arr.shape!r}.")

    with Image.open(hm_path) as img:
        raw_arr = np.asarray(img)
    if raw_arr.dtype == np.uint8:
        arr_f = raw_arr.astype(np.float32) / 255.0
    else:
        arr_f = raw_arr.astype(np.float32)
    if arr_f.ndim == 2:
        return arr_f[None, :, :]
    if arr_f.ndim == 3:
        rgb_part = arr_f[:, :, :3] if arr_f.shape[2] >= 3 else arr_f
        if rgb_part.shape[2] >= 2 and all(
            np.array_equal(rgb_part[:, :, 0], rgb_part[:, :, ch])
            for ch in range(1, rgb_part.shape[2])
        ):
            return np.transpose(rgb_part[:, :, :1], (2, 0, 1))
        return np.transpose(arr_f, (2, 0, 1))
    raise ValueError(f"Expected 2D or 3D heatmap image in {hm_path}, got shape {arr_f.shape!r}.")


def _extract_top_k_peaks(
    hm_2d: np.ndarray,
    k: int,
    *,
    min_distance: int = _DEFAULT_MIN_PEAK_DIST,
    min_val: float = _DEFAULT_MIN_PEAK_VAL,
) -> list[tuple[int, int] | None]:
    """Greedy NMS peak extractor guaranteeing pairwise Euclidean separation >= min_distance."""
    work = np.array(hm_2d, dtype=np.float32, copy=True)
    work[~np.isfinite(work)] = -np.inf
    h, w = work.shape
    peaks: list[tuple[int, int] | None] = []
    yy, xx = np.ogrid[:h, :w]
    r2 = float(min_distance * min_distance)

    for _ in range(k):
        flat_idx = int(np.argmax(work))
        py, px = np.unravel_index(flat_idx, (h, w))
        peak_val = float(work[py, px])
        if not math.isfinite(peak_val) or peak_val < min_val:
            peaks.append(None)
            continue
        peaks.append((int(px), int(py)))
        mask = (xx - px) ** 2 + (yy - py) ** 2 < r2
        work[mask] = -np.inf
    return peaks


def _crop_to_image_xy(
    px: int,
    py: int,
    hm_w: int,
    hm_h: int,
    bbox: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    pad_scale: float = _DEFAULT_PAD_SCALE,
) -> tuple[float, float]:
    """Inverse-project crop heatmap pixel ``(px, py)`` into full-image coordinates."""
    x1, y1, x2, y2 = bbox
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = pad_scale * max(x2 - x1, y2 - y1)
    crop_x0 = cx - 0.5 * side
    crop_y0 = cy - 0.5 * side
    gx = float(np.clip(crop_x0 + (px + 0.5) / float(hm_w) * side, 0.0, float(img_w)))
    gy = float(np.clip(crop_y0 + (py + 0.5) / float(hm_h) * side, 0.0, float(img_h)))
    return gx, gy


def _decode_port_heatmap(
    comp_type: ComponentType,
    heatmap_chw: np.ndarray,
    bbox: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    *,
    pad_scale: float = _DEFAULT_PAD_SCALE,
    min_distance: int = _DEFAULT_MIN_PEAK_DIST,
    min_val: float = _DEFAULT_MIN_PEAK_VAL,
) -> list[tuple[float, float, int]]:
    n_ch, hm_h, hm_w = heatmap_chw.shape
    if n_ch == 0 or hm_h == 0 or hm_w == 0:
        return []

    def _to_kp(peak: tuple[int, int] | None) -> tuple[float, float, int]:
        if peak is None:
            return (0.0, 0.0, 0)
        gx, gy = _crop_to_image_xy(peak[0], peak[1], hm_w, hm_h, bbox, img_w, img_h, pad_scale)
        return (gx, gy, 2)

    if comp_type == ComponentType.CROSSOVER:
        if n_ch >= 2:
            peaks_a = _extract_top_k_peaks(
                heatmap_chw[0], 2, min_distance=min_distance, min_val=min_val
            )
            peaks_b = _extract_top_k_peaks(
                heatmap_chw[1], 2, min_distance=min_distance, min_val=min_val
            )
            return [_to_kp(p) for p in (*peaks_a, *peaks_b)]
        peaks_4 = _extract_top_k_peaks(
            heatmap_chw[0], 4, min_distance=min_distance, min_val=min_val
        )
        return [_to_kp(p) for p in peaks_4]

    if comp_type in _UNPOLARIZED_TWO_PIN:
        if n_ch == 1:
            peaks = _extract_top_k_peaks(
                heatmap_chw[0], 2, min_distance=min_distance, min_val=min_val
            )
            return [_to_kp(p) for p in peaks]
        return [
            _to_kp(_extract_top_k_peaks(heatmap_chw[ch], 1, min_distance=1, min_val=min_val)[0])
            for ch in range(2)
        ]

    if comp_type in _POLARIZED_TWO_PIN:
        if n_ch < 2 or np.array_equal(heatmap_chw[0], heatmap_chw[1]):
            # Never fabricate polarity order from a single or duplicated heatmap channel.
            return [(0.0, 0.0, 0), (0.0, 0.0, 0)]
        return [
            _to_kp(_extract_top_k_peaks(heatmap_chw[ch], 1, min_distance=1, min_val=min_val)[0])
            for ch in range(2)
        ]

    if comp_type == ComponentType.GND:
        peak = _extract_top_k_peaks(heatmap_chw[0], 1, min_distance=1, min_val=min_val)[0]
        return [_to_kp(peak)]

    return []


def _parse_bbox(raw_bbox: Sequence[Any], width: int, height: int, *, xywh: bool = False) -> tuple[
    float, float, float, float
] | None:
    vals = [float(v) for v in raw_bbox]
    if len(vals) != 4:
        return None
    if xywh:
        x1, y1, bw, bh = vals
        x2, y2 = x1 + bw, y1 + bh
    else:
        x1, y1, x2, y2 = vals
    x1 = min(max(x1, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    x2 = min(max(x2, 0.0), float(width))
    y2 = min(max(y2, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _polygon_to_bbox(
    poly: Any, width: int, height: int
) -> tuple[float, float, float, float] | None:
    if not poly:
        return None
    arr = np.asarray(poly, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size < 4 or arr.size % 2 != 0:
            return None
        pts = arr.reshape(-1, 2)
    elif arr.ndim == 2 and arr.shape[1] == 2:
        pts = arr
    else:
        return None
    x1 = min(max(float(np.min(pts[:, 0])), 0.0), float(width))
    y1 = min(max(float(np.min(pts[:, 1])), 0.0), float(height))
    x2 = min(max(float(np.max(pts[:, 0])), 0.0), float(width))
    y2 = min(max(float(np.max(pts[:, 1])), 0.0), float(height))
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    return (x1, y1, x2, y2)


def _parse_text_entry(
    entry: dict[str, Any], width: int, height: int
) -> TextDetection | None:
    raw_text = str(entry.get("text") or entry.get("label") or entry.get("value") or "").strip()
    if not raw_text:
        return None
    bbox: tuple[float, float, float, float] | None = None
    if "polygon" in entry and entry["polygon"] is not None:
        bbox = _polygon_to_bbox(entry["polygon"], width, height)
    elif "bbox" in entry and entry["bbox"] is not None:
        bbox = _parse_bbox(entry["bbox"], width, height, xywh=entry.get("bbox_format") == "xywh")
        if bbox is not None and (bbox[2] - bbox[0] < 2.0 or bbox[3] - bbox[1] < 2.0):
            bbox = None
    if bbox is None:
        return None
    return TextDetection(raw_text=raw_text, bbox=bbox, confidence=1.0)


def _find_wire_mask(raw_dir: Path, image_stem: str) -> Path | None:
    for subdir in ("masks", "segmentation", "Masks", "Segmentation"):
        d = raw_dir / subdir
        if not d.is_dir():
            continue
        for stem in (image_stem, f"{image_stem}_mask", f"{image_stem}_wire"):
            for ext in _MASK_EXTS:
                cand = d / f"{stem}{ext}"
                if cand.is_file():
                    return cand
    return None


def _parse_records_from_json(raw_dir: Path, json_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported Digitize-HCD JSON structure in {json_path}.")

    if "samples" in payload and isinstance(payload["samples"], list):
        return [r for r in payload["samples"] if isinstance(r, dict)]

    # COCO-style layout: images + annotations + categories.
    if "images" in payload and "annotations" in payload:
        cat_map: dict[Any, str] = {
            c["id"]: str(c["name"]) for c in payload.get("categories", []) if isinstance(c, dict)
        }
        anns_by_img: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for ann in payload["annotations"]:
            if isinstance(ann, dict):
                anns_by_img[ann["image_id"]].append(ann)

        records: list[dict[str, Any]] = []
        for img_entry in payload["images"]:
            if not isinstance(img_entry, dict):
                continue
            img_id = img_entry["id"]
            anns: list[dict[str, Any]] = []
            for ann in anns_by_img.get(img_id, []):
                label = ann.get("label") or ann.get("class") or cat_map.get(ann.get("category_id"))
                if label is None:
                    continue
                item = dict(ann)
                item["label"] = str(label)
                item.setdefault("bbox_format", "xywh")
                anns.append(item)
            rec: dict[str, Any] = {
                "image": img_entry.get("file_name") or img_entry.get("image"),
                "volunteer_id": (
                    img_entry.get("volunteer_id")
                    or img_entry.get("drafter_id")
                    or img_entry.get("writer_id")
                ),
                "annotations": anns,
            }
            for key in ("texts", "ocr", "wire_mask"):
                if key in img_entry:
                    rec[key] = img_entry[key]
            records.append(rec)
        return records

    return [payload]


def _parse_records_from_csv(raw_dir: Path, csv_path: Path) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            img_ref = (row.get("image") or row.get("filename") or "").strip()
            if not img_ref:
                continue
            rec = grouped.setdefault(
                img_ref,
                {
                    "image": img_ref,
                    "volunteer_id": row.get("volunteer_id")
                    or row.get("drafter_id")
                    or row.get("writer_id"),
                    "annotations": [],
                },
            )
            label = (row.get("label") or row.get("class") or row.get("category") or "").strip()
            if not label:
                continue
            xmin = row.get("xmin") or row.get("x1")
            ymin = row.get("ymin") or row.get("y1")
            xmax = row.get("xmax") or row.get("x2")
            ymax = row.get("ymax") or row.get("y2")
            if any(v in (None, "") for v in (xmin, ymin, xmax, ymax)):
                continue
            ann: dict[str, Any] = {
                "label": label,
                "bbox": [float(xmin), float(ymin), float(xmax), float(ymax)],  # type: ignore[arg-type]
            }
            hm_ref = (row.get("heatmap_path") or row.get("heatmap") or "").strip()
            if hm_ref:
                ann["heatmap_path"] = hm_ref
            rec["annotations"].append(ann)

    def _norm_ref(ref: str) -> str:
        return Path(ref.replace("\\", "/")).as_posix().lstrip("./")

    by_norm: dict[str, str] = {_norm_ref(k): k for k in grouped}
    by_name: dict[str, list[str]] = defaultdict(list)
    by_stem: dict[str, list[str]] = defaultdict(list)
    for key in grouped:
        p = Path(key)
        by_name[p.name].append(key)
        by_stem[p.stem].append(key)

    def _resolve_grouped_key(img_ref: str) -> str | None:
        norm = _norm_ref(img_ref)
        if norm in by_norm:
            return by_norm[norm]
        p = Path(img_ref)
        name_hits = by_name.get(p.name, [])
        if len(name_hits) == 1:
            return name_hits[0]
        stem_hits = by_stem.get(p.stem, [])
        if len(stem_hits) == 1:
            return stem_hits[0]
        return None

    for ocr_name in ("ocr.csv", "texts.csv"):
        ocr_path = raw_dir / ocr_name
        if not ocr_path.is_file():
            continue
        with ocr_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                img_ref = (row.get("image") or row.get("filename") or "").strip()
                matched_key = _resolve_grouped_key(img_ref) if img_ref else None
                if matched_key is None:
                    continue
                rec = grouped[matched_key]
                texts_list = rec.setdefault("texts", [])
                text_str = (row.get("text") or row.get("label") or "").strip()
                if not text_str:
                    continue
                if row.get("polygon"):
                    texts_list.append({"text": text_str, "polygon": json.loads(row["polygon"])})
                elif all(row.get(k) not in (None, "") for k in ("xmin", "ymin", "xmax", "ymax")):
                    texts_list.append(
                        {
                            "text": text_str,
                            "bbox": [
                                float(row["xmin"]),
                                float(row["ymin"]),
                                float(row["xmax"]),
                                float(row["ymax"]),
                            ],
                        }
                    )
    return list(grouped.values())


def _merge_text_annotations(raw_dir: Path, records: list[dict[str, Any]]) -> None:
    """Merge official Digitize-HCD ``text_annotations.json`` (``data_list``) into records."""
    txt_json = raw_dir / "text_annotations.json"
    if not txt_json.is_file():
        return
    payload = json.loads(txt_json.read_text(encoding="utf-8"))
    data_list = payload.get("data_list") if isinstance(payload, dict) else None
    if not isinstance(data_list, list):
        return

    by_name: dict[str, dict[str, Any]] = {}
    for rec in records:
        raw_img = rec.get("image") or rec.get("filename") or rec.get("image_path")
        if raw_img:
            by_name[Path(str(raw_img)).name] = rec

    for item in data_list:
        if not isinstance(item, dict):
            continue
        fname = Path(str(item.get("file_name") or item.get("image") or "")).name
        rec = by_name.get(fname)
        if rec is None:
            continue
        instances = item.get("instances")
        if not isinstance(instances, list):
            continue
        texts_list = rec.setdefault("texts", [])
        rec["_add_text_detections"] = True
        for inst in instances:
            if isinstance(inst, dict):
                texts_list.append(inst)


def _resolve_data_root(raw_dir: Path) -> Path:
    for cand in (
        raw_dir,
        raw_dir / "Component Symbol and Text Label Data",
        raw_dir / "Digitize-HCD Dataset" / "Component Symbol and Text Label Data",
    ):
        if (cand / "component_annotations.json").is_file() or (cand / "annotations.json").is_file():
            return cand
    return raw_dir


def _discover_records(raw_dir: Path) -> list[dict[str, Any]]:
    for json_name in (
        "annotations.json",
        "digitize_hcd.json",
        "coco.json",
        "component_annotations.json",
    ):
        cand = raw_dir / json_name
        if cand.is_file():
            records = _parse_records_from_json(raw_dir, cand)
            _merge_text_annotations(raw_dir, records)
            return records

    for ann_dir_name in ("annotations", "labels"):
        ann_dir = raw_dir / ann_dir_name
        if ann_dir.is_dir():
            json_files = sorted(ann_dir.glob("*.json"))
            if json_files:
                records = []
                for jf in json_files:
                    records.extend(_parse_records_from_json(raw_dir, jf))
                return records

    for csv_name in ("annotations.csv", "labels.csv", "boxes.csv"):
        cand = raw_dir / csv_name
        if cand.is_file():
            return _parse_records_from_csv(raw_dir, cand)

    raise FileNotFoundError(
        f"No Digitize-HCD JSON or CSV annotations found under {raw_dir}."
    )


def harmonize_digitize_hcd(raw_dir: Path, seed: int = 42) -> list[HarmonizedSample]:
    """Harmonize Digitize-HCD with volunteer-disjoint 70/15/15 splits and heatmap peak decoding.

    ``drafter_id`` is namespaced as ``"digitize_hcd:<volunteer_id>"`` to prevent false
    collisions with numeric drafter IDs from other datasets.
    """
    root = Path(raw_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Digitize-HCD directory not found: {root}")
    data_root = _resolve_data_root(root)

    records = _discover_records(data_root)
    if not records:
        raise FileNotFoundError(f"Digitize-HCD annotations under {data_root} are empty.")

    resolved_items: list[tuple[dict[str, Any], Path, str, bool]] = []
    for rec in records:
        raw_img = rec.get("image") or rec.get("filename") or rec.get("image_path")
        if not raw_img:
            raise ValueError(f"Digitize-HCD record missing image path: {rec!r}")
        img_path = _resolve_file(data_root, str(raw_img))
        vol_id, no_public_vol = _infer_volunteer_id(
            rec.get("volunteer_id") or rec.get("drafter_id") or rec.get("writer_id"),
            img_path,
            data_root,
        )
        resolved_items.append((rec, img_path, vol_id, no_public_vol))

    split_by_vol = _assign_volunteer_splits([v for _, _, v, _ in resolved_items], seed=seed)

    samples: list[HarmonizedSample] = []
    seen_ids: set[str] = set()
    for rec, img_path, vol_id, no_public_vol in resolved_items:
        with Image.open(img_path) as img:
            width, height = img.size

        raw_anns = rec.get("annotations") or rec.get("boxes") or []
        detections: list[RawDetection] = []
        raw_labels: list[str] = []
        any_keypoints = False
        extra_hm_dirs = [data_root / "heatmaps", img_path.parent]

        for ann in raw_anns:
            raw_label = str(ann.get("label") or ann.get("class") or ann.get("category") or "")
            if not raw_label.strip():
                continue
            raw_bbox = ann.get("bbox")
            if raw_bbox is None:
                continue
            bbox = _parse_bbox(raw_bbox, width, height, xywh=ann.get("bbox_format") == "xywh")
            if bbox is None:
                continue

            comp_type = map_external_class("digitize_hcd", raw_label)
            keypoints: list[tuple[float, float, int]] = []
            hm_spec = ann.get("heatmap_path") or ann.get("heatmap")
            if hm_spec is not None:
                hm_chw = _load_heatmap_chw(data_root, hm_spec, extra_dirs=extra_hm_dirs)
                pad_scale = float(ann.get("pad_scale", _DEFAULT_PAD_SCALE))
                keypoints = _decode_port_heatmap(
                    comp_type, hm_chw, bbox, width, height, pad_scale=pad_scale
                )
            elif ann.get("keypoints"):
                keypoints = [
                    (float(kx), float(ky), int(vis)) for kx, ky, vis in ann["keypoints"][:4]
                ]

            if any(vis > 0 for _, _, vis in keypoints):
                any_keypoints = True

            detections.append(
                RawDetection(
                    type=comp_type,
                    bbox=bbox,
                    confidence=float(ann.get("confidence", 1.0)),
                    keypoints=keypoints,
                )
            )
            raw_labels.append(raw_label.strip())

        has_ocr_field = "texts" in rec or "ocr" in rec
        raw_texts = rec.get("texts") if "texts" in rec else rec.get("ocr")
        texts: list[TextDetection] = []
        if isinstance(raw_texts, list):
            for entry in raw_texts:
                if isinstance(entry, dict):
                    parsed_txt = _parse_text_entry(entry, width, height)
                    if parsed_txt is not None:
                        texts.append(parsed_txt)

        if rec.get("_add_text_detections") and texts:
            for txt in texts:
                detections.append(
                    RawDetection(
                        type=ComponentType.TEXT,
                        bbox=txt.bbox,
                        confidence=1.0,
                        keypoints=[],
                    )
                )
                raw_labels.append("text")

        wire_mask_path: Path | None = None
        if rec.get("wire_mask") or rec.get("wire_mask_path"):
            wire_mask_path = _resolve_file(
                data_root, str(rec.get("wire_mask") or rec["wire_mask_path"])
            )
        else:
            wire_mask_path = _find_wire_mask(data_root, img_path.stem)

        sample_id = f"dhcd_{img_path.stem}"
        if sample_id in seen_ids:
            sample_id = f"dhcd_{vol_id}_{len(seen_ids)}"
        seen_ids.add(sample_id)

        caveats = ["digitize_hcd_no_public_volunteer_id"] if no_public_vol else []

        samples.append(
            HarmonizedSample(
                sample_id=sample_id,
                dataset_name="digitize_hcd",
                split=split_by_vol[vol_id],
                drafter_id=f"digitize_hcd:{vol_id}",
                template_id=None,
                image_path=img_path,
                image_size=(width, height),
                detections=detections,
                texts=texts,
                wire_mask_path=wire_mask_path,
                has_keypoints=any_keypoints,
                has_detections=True,
                has_texts=has_ocr_field or bool(texts),
                ground_truth_ir=None,
                ground_truth_sim=None,
                caveats=caveats,
                raw_detection_labels=raw_labels,
            )
        )

    validate_drafter_disjoint(samples)
    return samples


__all__ = ["harmonize_digitize_hcd"]
