"""Circuit1K (Sketch2Sim) dataset harmonizer with explicit dataset caveats."""

from __future__ import annotations

import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from ink2sim.domain.ir import (
    CircuitIR,
    ComponentNode,
    ComponentParams,
    NetNode,
    PinBinding,
    SchematicPlacement,
    TextDetection,
)
from ink2sim.domain.registry import REGISTRY, ComponentType
from ink2sim.ports.stages import RawDetection
from training.datasets.schema import (
    HarmonizedSample,
    SplitName,
    map_external_class,
    validate_drafter_disjoint,
)

CIRCUIT1K_CAVEATS: tuple[str, ...] = (
    "no_drafter_ids",
    "implicit_ground",
    "unpolarized_sources",
    "dc_only",
)
_DEFAULT_CLASSES: tuple[str, ...] = ("resistor", "inductor", "capacitor", "vdc", "vac", "idc")
_IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
_NETLIST_EXTS: tuple[str, ...] = (".cir", ".net", ".sp", ".txt")
_SPICE_PREFIX_TO_TYPE: dict[str, ComponentType] = {
    "R": ComponentType.RESISTOR,
    "L": ComponentType.INDUCTOR,
    "C": ComponentType.CAPACITOR,
    "V": ComponentType.VDC,
    "I": ComponentType.IDC,
}
_SPICE_MULTIPLIERS: dict[str, float] = {
    "f": 1e-15,
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "meg": 1e6,
    "g": 1e9,
    "t": 1e12,
    "mil": 25.4e-6,
}
_SPICE_VALUE_RE = re.compile(
    r"^(?P<num>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?P<mult>meg|mil|[fpnumkgt])?"
    r"(?P<unit>ohms?|hz|[vafh])?$",
    re.IGNORECASE,
)
_SPICE_REFDES_LIKE_RE = re.compile(r"^[A-Za-z][0-9_]")


def _load_class_names(raw_dir: Path) -> list[str]:
    classes_txt = raw_dir / "classes.txt"
    if classes_txt.is_file():
        lines = [ln.strip() for ln in classes_txt.read_text(encoding="utf-8").splitlines()]
        names = [ln for ln in lines if ln]
        if names:
            return names

    for yaml_name in ("data.yaml", "dataset.yaml"):
        yaml_path = raw_dir / yaml_name
        if yaml_path.is_file():
            cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and "names" in cfg:
                raw_names = cfg["names"]
                if isinstance(raw_names, list):
                    return [str(v) for v in raw_names]
                if isinstance(raw_names, dict):
                    return [str(raw_names[k]) for k in sorted(raw_names, key=lambda x: int(x))]

    return list(_DEFAULT_CLASSES)


def _discover_images(raw_dir: Path) -> list[tuple[Path, SplitName | None]]:
    split_items: list[tuple[Path, SplitName | None]] = []
    for split in ("train", "val", "test"):
        for cand_dir in (raw_dir / "images" / split, raw_dir / split / "images"):
            if cand_dir.is_dir():
                for p in sorted(cand_dir.rglob("*")):
                    if p.is_file() and p.suffix.lower() in _IMAGE_EXTS:
                        split_items.append((p, split))  # type: ignore[arg-type]
    if split_items:
        return split_items

    img_root = raw_dir / "images" if (raw_dir / "images").is_dir() else raw_dir
    unsplit = sorted(
        p
        for p in img_root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in _IMAGE_EXTS
        and "ocr_crops" not in p.parts
        and "crops" not in p.parts
    )
    return [(p, None) for p in unsplit]


def _assign_70_20_10_splits(images: list[Path], seed: int) -> dict[Path, SplitName]:
    ordered = sorted(images)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    n = len(ordered)
    if n == 0:
        return {}
    if n == 1:
        return {ordered[0]: "train"}
    if n == 2:
        return {ordered[0]: "train", ordered[1]: "test"}

    n_test = max(1, round(n * 0.10))
    n_val = max(1, round(n * 0.20))
    while n_test + n_val >= n and n_val > 1:
        n_val -= 1
    while n_test + n_val >= n and n_test > 1:
        n_test -= 1

    out: dict[Path, SplitName] = {}
    for idx, img_path in enumerate(ordered):
        if idx < n_test:
            out[img_path] = "test"
        elif idx < n_test + n_val:
            out[img_path] = "val"
        else:
            out[img_path] = "train"
    return out


def _find_yolo_label(raw_dir: Path, img_path: Path, split_hint: SplitName | None) -> Path | None:
    candidates: list[Path] = []
    if split_hint is not None:
        candidates.extend(
            [
                raw_dir / "labels" / split_hint / f"{img_path.stem}.txt",
                raw_dir / split_hint / "labels" / f"{img_path.stem}.txt",
            ]
        )
    candidates.extend(
        [
            raw_dir / "labels" / f"{img_path.stem}.txt",
            img_path.with_suffix(".txt"),
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _parse_yolo_labels(
    label_path: Path | None, class_names: list[str], width: int, height: int
) -> tuple[list[RawDetection], list[str]]:
    if label_path is None:
        return [], []
    detections: list[RawDetection] = []
    raw_labels: list[str] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        tokens = raw_line.strip().split()
        if len(tokens) < 5:
            continue
        try:
            cls_id = int(float(tokens[0]))
            cx, cy, bw, bh = (float(v) for v in tokens[1:5])
        except ValueError:
            continue
        raw_name = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"class_{cls_id}"
        comp_type = map_external_class("circuit1k", raw_name)

        x1 = min(max((cx - 0.5 * bw) * width, 0.0), float(width))
        y1 = min(max((cy - 0.5 * bh) * height, 0.0), float(height))
        x2 = min(max((cx + 0.5 * bw) * width, 0.0), float(width))
        y2 = min(max((cy + 0.5 * bh) * height, 0.0), float(height))
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(
            RawDetection(type=comp_type, bbox=(x1, y1, x2, y2), confidence=1.0, keypoints=[])
        )
        raw_labels.append(raw_name)
    return detections, raw_labels


def _parse_ocr_bbox_from_row(row: dict[str, Any]) -> tuple[float, float, float, float] | None:
    if row.get("bbox") is not None:
        raw_bbox = row["bbox"]
        if isinstance(raw_bbox, str):
            raw_bbox = json.loads(raw_bbox)
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
            x1, y1, x2, y2 = (float(v) for v in raw_bbox)
            return (x1, y1, x2, y2)

    for keys in (("xmin", "ymin", "xmax", "ymax"), ("x1", "y1", "x2", "y2")):
        if all(row.get(k) not in (None, "") for k in keys):
            x1, y1, x2, y2 = (float(row[k]) for k in keys)
            return (x1, y1, x2, y2)
    return None


def _load_ocr_annotations(raw_dir: Path) -> tuple[dict[str, list[TextDetection]], bool]:
    """Load OCR text boxes keyed by parent image filename and stem."""
    by_key: dict[str, list[TextDetection]] = defaultdict(list)
    found_any_file = False

    def _add_row(row: dict[str, Any]) -> None:
        img_ref = str(
            row.get("image") or row.get("filename") or row.get("sample_id") or ""
        ).strip()
        text_val = str(row.get("text") or row.get("label") or "").strip()
        if not img_ref or not text_val:
            return
        bbox = _parse_ocr_bbox_from_row(row)
        if bbox is None or bbox[2] - bbox[0] < 2.0 or bbox[3] - bbox[1] < 2.0:
            return
        det = TextDetection(raw_text=text_val, bbox=bbox, confidence=1.0)
        by_key[Path(img_ref).name].append(det)
        stem = Path(img_ref).stem
        if stem != Path(img_ref).name:
            by_key[stem].append(det)

    for csv_path in (
        raw_dir / "ocr.csv",
        raw_dir / "ocr_labels.csv",
        raw_dir / "texts.csv",
        raw_dir / "ocr" / "labels.csv",
        raw_dir / "ocr" / "ocr.csv",
    ):
        if csv_path.is_file():
            found_any_file = True
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    _add_row(row)

    for json_path in (raw_dir / "ocr.json", raw_dir / "ocr" / "ocr.json"):
        if json_path.is_file():
            found_any_file = True
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            rows = payload if isinstance(payload, list) else payload.get("annotations", [])
            for row in rows:
                if isinstance(row, dict):
                    _add_row(row)

    for jsonl_path in (raw_dir / "ocr.jsonl", raw_dir / "ocr" / "labels.jsonl"):
        if jsonl_path.is_file():
            found_any_file = True
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped:
                    row = json.loads(stripped)
                    if isinstance(row, dict):
                        _add_row(row)

    return by_key, found_any_file


def _parse_spice_value(token: str) -> tuple[float | None, str]:
    cleaned = token.strip()
    match = _SPICE_VALUE_RE.fullmatch(cleaned)
    if match is None:
        return None, cleaned
    base = float(match.group("num"))
    mult_str = match.group("mult")
    mult = _SPICE_MULTIPLIERS[mult_str.lower()] if mult_str is not None else 1.0
    value = base * mult
    if not math.isfinite(value):
        return None, cleaned
    return value, cleaned


def _select_spice_value_token(val_tokens: list[str]) -> str:
    if val_tokens[0].upper() == "DC" and len(val_tokens) >= 2:
        return val_tokens[1]
    return val_tokens[0]


def _is_spice_element_line(tokens: list[str]) -> bool:
    if len(tokens) < 4:
        return False
    refdes = tokens[0]
    if _SPICE_REFDES_LIKE_RE.match(refdes):
        return True
    if refdes[0].upper() in _SPICE_PREFIX_TO_TYPE:
        val_si, _ = _parse_spice_value(_select_spice_value_token(tokens[3:]))
        return val_si is not None
    return False


def _find_netlist(raw_dir: Path, img_path: Path) -> Path | None:
    for subdir in (raw_dir / "netlists", raw_dir / "spice", img_path.parent):
        if not subdir.is_dir():
            continue
        for ext in _NETLIST_EXTS:
            cand = subdir / f"{img_path.stem}{ext}"
            if cand.is_file():
                return cand
    return None


def _parse_dc_netlist_ir(netlist_path: Path, image_size: tuple[int, int]) -> CircuitIR | None:
    components: list[ComponentNode] = []
    nets_seen: dict[str, bool] = {}

    for line_idx, raw_line in enumerate(netlist_path.read_text(encoding="utf-8").splitlines()):
        line = raw_line.strip()
        if not line or line.startswith("*") or line.startswith(";"):
            continue
        if line.startswith("."):
            directive = line.split()[0].lower()
            if directive in {".subckt", ".model"}:
                return None
            continue
        tokens = line.split()
        if line_idx == 0 and not _is_spice_element_line(tokens):
            # Standard SPICE title card on line 1.
            continue
        if len(tokens) < 4:
            return None
        refdes = tokens[0]
        comp_type = _SPICE_PREFIX_TO_TYPE.get(refdes[0].upper())
        if comp_type is None:
            return None

        raw_n1, raw_n2 = tokens[1], tokens[2]
        n1 = "0" if raw_n1.lower() in {"0", "gnd"} else raw_n1
        n2 = "0" if raw_n2.lower() in {"0", "gnd"} else raw_n2
        nets_seen[n1] = nets_seen.get(n1, False) or (n1 == "0")
        nets_seen[n2] = nets_seen.get(n2, False) or (n2 == "0")

        val_tok = _select_spice_value_token(tokens[3:])
        val_si, display_val = _parse_spice_value(val_tok)

        spec = REGISTRY[comp_type]
        pins = [
            PinBinding(slot=slot, net_id=net_id, confidence=1.0)
            for slot, net_id in zip(spec.pin_slots, (n1, n2), strict=True)
        ]
        if comp_type in (ComponentType.VDC, ComponentType.IDC):
            params = ComponentParams(
                value_si=val_si,
                dc_value_si=val_si,
                display_value=display_val,
                polarity_explicit=False,
            )
        else:
            params = ComponentParams(
                value_si=val_si,
                display_value=display_val,
                polarity_explicit=False,
            )

        components.append(
            ComponentNode(
                id=refdes,
                type=comp_type,
                refdes=refdes,
                sketch_geometry=None,
                schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
                pins=pins,
                params=params,
                provenance="detected",
            )
        )

    if not components:
        return None

    nets = [
        NetNode(id=nid, is_ground=is_gnd)
        for nid, is_gnd in sorted(nets_seen.items(), key=lambda kv: (not kv[1], kv[0]))
    ]
    return CircuitIR(image_size=image_size, components=components, nets=nets)


def harmonize_circuit1k(raw_dir: Path, seed: int = 42) -> list[HarmonizedSample]:
    """Harmonize Circuit1K (Sketch2Sim) with explicit caveats and optional DC netlist IR."""
    root = Path(raw_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Circuit1K directory not found: {root}")

    class_names = _load_class_names(root)
    discovered = _discover_images(root)
    if not discovered:
        raise FileNotFoundError(f"No Circuit1K images found under {root}")

    unsplit_imgs = [img for img, split in discovered if split is None]
    assigned_splits = _assign_70_20_10_splits(unsplit_imgs, seed=seed)
    ocr_by_key, ocr_source_present = _load_ocr_annotations(root)

    samples: list[HarmonizedSample] = []
    seen_ids: set[str] = set()
    for img_path, split_hint in discovered:
        split: SplitName = split_hint if split_hint is not None else assigned_splits[img_path]
        with Image.open(img_path) as img:
            width, height = img.size

        label_path = _find_yolo_label(root, img_path, split_hint)
        detections, raw_labels = _parse_yolo_labels(label_path, class_names, width, height)

        texts = list(ocr_by_key.get(img_path.name) or ocr_by_key.get(img_path.stem) or [])
        netlist_path = _find_netlist(root, img_path)
        gt_ir = _parse_dc_netlist_ir(netlist_path, (width, height)) if netlist_path else None

        sample_id = f"c1k_{img_path.stem}"
        if sample_id in seen_ids:
            sample_id = f"c1k_{split}_{img_path.stem}_{len(seen_ids)}"
        seen_ids.add(sample_id)

        samples.append(
            HarmonizedSample(
                sample_id=sample_id,
                dataset_name="circuit1k",
                split=split,
                drafter_id=None,
                template_id=None,
                image_path=img_path,
                image_size=(width, height),
                detections=detections,
                texts=texts,
                wire_mask_path=None,
                has_keypoints=False,
                has_detections=True,
                has_texts=ocr_source_present or bool(texts),
                ground_truth_ir=gt_ir,
                ground_truth_sim=None,
                caveats=list(CIRCUIT1K_CAVEATS),
                raw_detection_labels=raw_labels,
            )
        )

    validate_drafter_disjoint(samples)
    return samples


__all__ = ["CIRCUIT1K_CAVEATS", "harmonize_circuit1k"]
