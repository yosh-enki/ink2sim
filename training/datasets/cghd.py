"""CGHD v15/v16 Pascal VOC dataset harmonizer with Bayer drafter-disjoint splits."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Set as AbstractSet
from pathlib import Path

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

_IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
_MASK_EXTS: tuple[str, ...] = (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")
_DRAFTER_DIR_RE = re.compile(r"^drafter_(-?\d+)$", re.IGNORECASE)
_DRAFTER_RE = re.compile(r"^C(-?\d+)(?:[_\-]|$)", re.IGNORECASE)
_DEFAULT_VAL_DRAFTERS: frozenset[int] = frozenset({21, 22})
_DEFAULT_TEST_DRAFTERS: frozenset[int] = frozenset({23, 24})


def _exif_image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as img:
        width, height = img.size
        exif = img.getexif()
        orient = int(exif.get(274, 1)) if exif else 1
    if orient in (5, 6, 7, 8):
        return (height, width)
    return (width, height)


def _extract_drafter_num(
    *candidates: str,
    xml_path: Path | None = None,
    img_path: Path | None = None,
) -> int:
    for path_cand in (xml_path, img_path):
        if path_cand is None:
            continue
        for part in reversed(path_cand.parts):
            match = _DRAFTER_DIR_RE.match(part)
            if match is not None:
                return int(match.group(1))
    for text in candidates:
        stem = Path(text).stem
        match = _DRAFTER_RE.match(stem)
        if match is not None:
            return int(match.group(1))
    raise ValueError(
        f"Unable to parse CGHD drafter ID from candidates {candidates!r}; "
        "expected 'drafter_<id>' parent folder or filename prefix matching 'C<drafter>_'."
    )


def _find_xml_files(raw_dir: Path) -> list[Path]:
    for subdir in ("annotations", "Annotations", "labels"):
        candidate_dir = raw_dir / subdir
        if candidate_dir.is_dir():
            xmls = sorted(p for p in candidate_dir.rglob("*.xml") if not p.name.startswith("."))
            if xmls:
                return xmls
    return sorted(
        p
        for p in raw_dir.rglob("*.xml")
        if not any(part.startswith(".") for part in p.relative_to(raw_dir).parts)
    )


def _resolve_image_path(raw_dir: Path, xml_path: Path, xml_filename: str | None) -> Path:
    search_dirs: list[Path] = []
    for cand in (
        raw_dir / "images",
        raw_dir / "Images",
        xml_path.parent.parent / "images",
        xml_path.parent.parent / "Images",
        xml_path.parent,
        raw_dir,
    ):
        if cand.is_dir() and cand not in search_dirs:
            search_dirs.append(cand)

    if xml_filename:
        rel_name = Path(xml_filename).name
        for base in search_dirs:
            direct = base / rel_name
            if direct.is_file():
                return direct

    stems = [xml_path.stem]
    if xml_filename:
        fn_stem = Path(xml_filename).stem
        if fn_stem not in stems:
            stems.insert(0, fn_stem)

    for base in search_dirs:
        for stem in stems:
            for ext in _IMAGE_EXTS:
                cand = base / f"{stem}{ext}"
                if cand.is_file():
                    return cand

    raise FileNotFoundError(
        f"Image matching CGHD annotation {xml_path} (filename={xml_filename!r}) "
        f"not found under {raw_dir}."
    )


def _find_stroke_mask(raw_dir: Path, xml_path: Path, image_stem: str) -> Path | None:
    mask_dirs: list[Path] = []
    for base in (raw_dir, xml_path.parent.parent):
        for name in ("segmentation", "masks", "Segmentation", "Masks"):
            cand_dir = base / name
            if cand_dir.is_dir() and cand_dir not in mask_dirs:
                mask_dirs.append(cand_dir)

    stem_candidates = (image_stem, f"{image_stem}_mask", f"{image_stem}_seg", f"{image_stem}_wire")
    for mask_dir in mask_dirs:
        for stem in stem_candidates:
            for ext in _MASK_EXTS:
                cand = mask_dir / f"{stem}{ext}"
                if cand.is_file():
                    return cand
    return None


def _clip_bbox(
    xmin: float, ymin: float, xmax: float, ymax: float, width: int, height: int
) -> tuple[float, float, float, float] | None:
    x1 = min(max(xmin, 0.0), float(width))
    y1 = min(max(ymin, 0.0), float(height))
    x2 = min(max(xmax, 0.0), float(width))
    y2 = min(max(ymax, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _parse_voc_xml(
    root: ET.Element, width: int, height: int
) -> tuple[list[RawDetection], list[TextDetection], list[str]]:
    detections: list[RawDetection] = []
    texts: list[TextDetection] = []
    raw_labels: list[str] = []

    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip()
        if not raw_name:
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            xmin = float(bnd.findtext("xmin") or "")
            ymin = float(bnd.findtext("ymin") or "")
            xmax = float(bnd.findtext("xmax") or "")
            ymax = float(bnd.findtext("ymax") or "")
        except ValueError:
            continue

        bbox = _clip_bbox(xmin, ymin, xmax, ymax, width, height)
        if bbox is None:
            continue

        comp_type = map_external_class("cghd", raw_name)
        detections.append(
            RawDetection(type=comp_type, bbox=bbox, confidence=1.0, keypoints=[])
        )
        raw_labels.append(raw_name)
        if comp_type == ComponentType.TEXT:
            for tag in ("text", "value", "ocr"):
                txt_val = (obj.findtext(tag) or "").strip()
                if txt_val:
                    texts.append(TextDetection(raw_text=txt_val, bbox=bbox, confidence=1.0))
                    break

    return detections, texts, raw_labels


def harmonize_cghd(
    raw_dir: Path,
    val_drafters: AbstractSet[int] = _DEFAULT_VAL_DRAFTERS,
    test_drafters: AbstractSet[int] = _DEFAULT_TEST_DRAFTERS,
) -> list[HarmonizedSample]:
    """Harmonize a CGHD v15/v16 directory using Bayer drafter-disjoint splits.

    Unrecognized or non-RLC symbols are mapped explicitly to
    ``ComponentType.UNSUPPORTED_SYMBOL``, keypoints are marked absent
    (``has_keypoints=False`` so YOLO-Pose exports mask all slots with ``v=0``),
    and ``drafter_id`` is namespaced as ``"cghd:<id>"``.
    """
    root = Path(raw_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"CGHD directory not found: {root}")

    val_set = frozenset(int(d) for d in val_drafters)
    test_set = frozenset(int(d) for d in test_drafters)
    overlap = val_set & test_set
    if overlap:
        raise ValueError(
            f"val_drafters and test_drafters must be disjoint; overlap={sorted(overlap)}."
        )

    xml_files = _find_xml_files(root)
    if not xml_files:
        raise FileNotFoundError(f"No Pascal VOC XML annotations found under {root}")

    samples: list[HarmonizedSample] = []
    seen_ids: set[str] = set()
    for xml_path in xml_files:
        xml_root = ET.parse(xml_path).getroot()
        xml_filename = (xml_root.findtext("filename") or "").strip() or None
        img_path = _resolve_image_path(root, xml_path, xml_filename)

        drafter_candidates = [img_path.stem, xml_path.stem]
        if xml_filename is not None:
            drafter_candidates.append(xml_filename)
        drafter_num = _extract_drafter_num(
            *drafter_candidates, xml_path=xml_path, img_path=img_path
        )

        if drafter_num in test_set:
            split: SplitName = "test"
        elif drafter_num in val_set:
            split = "val"
        else:
            split = "train"

        width, height = _exif_image_size(img_path)

        detections, texts, raw_labels = _parse_voc_xml(xml_root, width, height)
        wire_mask_path = _find_stroke_mask(root, xml_path, img_path.stem)
        if wire_mask_path is not None and _exif_image_size(wire_mask_path) != (width, height):
            wire_mask_path = None

        sample_id = f"cghd_{img_path.stem}"
        if sample_id in seen_ids:
            rel_tag = "_".join(xml_path.relative_to(root).with_suffix("").parts)
            sample_id = f"cghd_{rel_tag}"
        seen_ids.add(sample_id)

        samples.append(
            HarmonizedSample(
                sample_id=sample_id,
                dataset_name="cghd",
                split=split,
                drafter_id=f"cghd:{drafter_num}",
                template_id=None,
                image_path=img_path,
                image_size=(width, height),
                detections=detections,
                texts=texts,
                wire_mask_path=wire_mask_path,
                has_keypoints=False,
                has_detections=True,
                has_texts=bool(texts),
                ground_truth_ir=None,
                ground_truth_sim=None,
                caveats=[],
                raw_detection_labels=raw_labels,
            )
        )

    validate_drafter_disjoint(samples)
    return samples


__all__ = ["harmonize_cghd"]
