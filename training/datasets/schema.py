"""Harmonized dataset schema, drafter/template leakage guard, and multi-format exporters."""

from __future__ import annotations

import json
import math
import re
import shutil
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from PIL import Image, ImageOps

from ink2sim.domain.analysis import SimulationResult
from ink2sim.domain.ir import CircuitIR, TextDetection
from ink2sim.domain.registry import CLASS_ID_TO_TYPE, REGISTRY, ComponentType
from ink2sim.ports.stages import RawDetection
from ink2sim.runtime.manifest import ENGINEERING_CHARSET

SplitName = Literal["train", "val", "test"]
ExternalDatasetName = Literal["cghd", "digitize_hcd", "circuit1k"]
TaxonomyMode = Literal["canonical_12", "aux_17"]

_VALID_SPLITS: tuple[SplitName, ...] = ("train", "val", "test")
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ENGINEERING_CHARSET_SET: frozenset[str] = frozenset(ENGINEERING_CHARSET)

AUX17_CLASS_NAMES: tuple[str, ...] = (
    *(CLASS_ID_TO_TYPE[i].value for i in range(11)),
    "diode",
    "transistor",
    "opamp_ic",
    "switch_relay",
    "meter_probe",
    "other_unsupported",
)
AUX17_UNSUPPORTED_CLASS_IDS: tuple[int, ...] = (11, 12, 13, 14, 15, 16)
AUX17_TO_CANONICAL_CLASS_ID: dict[int, int] = {
    **{i: i for i in range(11)},
    **{i: REGISTRY[ComponentType.UNSUPPORTED_SYMBOL].class_id for i in AUX17_UNSUPPORTED_CLASS_IDS},
}

_AUX17_DIODE_LABELS: frozenset[str] = frozenset(
    {
        "diode",
        "diode.light_emitting",
        "diode.thyrector",
        "diode.zener",
        "diode.schottky",
        "diode.tunnel",
        "diode.varactor",
        "diode.photo",
        "zener diode",
        "zener_diode",
        "led",
        "thyristor",
        "triac",
        "diac",
        "optocoupler",
    }
)
_AUX17_TRANSISTOR_LABELS: frozenset[str] = frozenset(
    {
        "transistor",
        "transistor.bjt",
        "transistor.fet",
        "transistor.photo",
        "bjt",
        "bjt_npn",
        "bjt_pnp",
        "mosfet",
        "mosfet_n",
        "mosfet_p",
        "jfet",
    }
)
_AUX17_OPAMP_IC_LABELS: frozenset[str] = frozenset(
    {
        "operational_amplifier",
        "operational_amplifier.schmitt_trigger",
        "opamp",
        "op_amp",
        "operational amplifier",
        "integrated_circuit",
        "integrated_circuit.ne555",
        "integrated_circuit.voltage_regulator",
        "and",
        "or",
        "not",
        "nand",
        "nor",
        "xor",
        "xnor",
        "flipflop",
        "multiplexer",
        "delay",
        "dac_adc",
        "block",
    }
)
_AUX17_SWITCH_RELAY_LABELS: frozenset[str] = frozenset(
    {
        "switch",
        "relay",
        "fuse",
        "motor",
        "transformer",
        "inductor.coupled",
        "magnetic_core",
        "potentiometer",
        "mechanical",
    }
)
_AUX17_METER_PROBE_LABELS: frozenset[str] = frozenset(
    {
        "probe",
        "probe.voltage",
        "probe.current",
        "voltmeter",
        "ammeter",
        "dependent voltage source",
        "dependent_voltage_source",
        "dependent current source",
        "dependent_current_source",
        "controlled source",
        "controlled_source",
        "v-dc (one port)",
        "v_dc_(one_port)",
        "v-dc (one-port)",
        "v_dc_one_port",
        "voltage.dc_ac",
        "current.dc_ac",
        "vss",
        "vdd",
        "vcc",
        "source",
    }
)


class DataLeakageError(RuntimeError):
    """Raised when a drafter_id or template_id appears in more than one dataset split."""


@dataclass
class HarmonizedSample:
    """Unified multi-dataset training/evaluation sample matching the closed 12-class IR."""

    sample_id: str
    dataset_name: str
    split: SplitName
    drafter_id: str | None
    template_id: str | None
    image_path: Path
    image_size: tuple[int, int]  # (width, height)
    detections: list[RawDetection]
    texts: list[TextDetection]
    wire_mask_path: Path | None = None
    has_keypoints: bool = False
    has_detections: bool | None = None
    has_texts: bool | None = None
    ground_truth_ir: CircuitIR | None = None
    ground_truth_sim: SimulationResult | None = None
    caveats: list[str] = field(default_factory=list)
    raw_detection_labels: list[str] | None = None


# Explicit CGHD v15/v16 class map (59+ canonical DFKI dotted labels and common aliases).
_CGHD_CLASS_MAP: dict[str, ComponentType] = {
    # Simulatable RLC & source classes
    "resistor": ComponentType.RESISTOR,
    "resistor.adjustable": ComponentType.RESISTOR,
    "resistor.photo": ComponentType.UNSUPPORTED_SYMBOL,
    "resistor.network": ComponentType.UNSUPPORTED_SYMBOL,
    "capacitor": ComponentType.CAPACITOR,
    "capacitor.unpolarized": ComponentType.CAPACITOR,
    "capacitor.polarized": ComponentType.CAPACITOR,
    "capacitor.adjustable": ComponentType.CAPACITOR,
    "inductor": ComponentType.INDUCTOR,
    "inductor.ferrite": ComponentType.INDUCTOR,
    "inductor.coupled": ComponentType.UNSUPPORTED_SYMBOL,
    "voltage.dc": ComponentType.VDC,
    "voltage.dc.source": ComponentType.VDC,
    "voltage.battery": ComponentType.VDC,
    "voltage.ac": ComponentType.VAC,
    "voltage.ac.source": ComponentType.VAC,
    "voltage.dc_ac": ComponentType.UNSUPPORTED_SYMBOL,
    "current.dc": ComponentType.IDC,
    "current.ac": ComponentType.IAC,
    "current.dc_ac": ComponentType.UNSUPPORTED_SYMBOL,
    # Ground & structural classes
    "gnd": ComponentType.GND,
    "ground": ComponentType.GND,
    "earth": ComponentType.GND,
    "chassis": ComponentType.GND,
    "text": ComponentType.TEXT,
    "junction": ComponentType.JUNCTION,
    "crossover": ComponentType.CROSSOVER,
    "crossing": ComponentType.CROSSOVER,
    "hop": ComponentType.CROSSOVER,
    "wire_crossover": ComponentType.CROSSOVER,
    # Unsupported CGHD active, digital, electro-mechanical, and auxiliary classes
    "diode": ComponentType.UNSUPPORTED_SYMBOL,
    "diode.light_emitting": ComponentType.UNSUPPORTED_SYMBOL,
    "diode.thyrector": ComponentType.UNSUPPORTED_SYMBOL,
    "diode.zener": ComponentType.UNSUPPORTED_SYMBOL,
    "diode.schottky": ComponentType.UNSUPPORTED_SYMBOL,
    "diode.tunnel": ComponentType.UNSUPPORTED_SYMBOL,
    "diode.varactor": ComponentType.UNSUPPORTED_SYMBOL,
    "diode.photo": ComponentType.UNSUPPORTED_SYMBOL,
    "transistor": ComponentType.UNSUPPORTED_SYMBOL,
    "transistor.bjt": ComponentType.UNSUPPORTED_SYMBOL,
    "transistor.fet": ComponentType.UNSUPPORTED_SYMBOL,
    "transistor.photo": ComponentType.UNSUPPORTED_SYMBOL,
    "bjt": ComponentType.UNSUPPORTED_SYMBOL,
    "mosfet": ComponentType.UNSUPPORTED_SYMBOL,
    "jfet": ComponentType.UNSUPPORTED_SYMBOL,
    "thyristor": ComponentType.UNSUPPORTED_SYMBOL,
    "triac": ComponentType.UNSUPPORTED_SYMBOL,
    "diac": ComponentType.UNSUPPORTED_SYMBOL,
    "operational_amplifier": ComponentType.UNSUPPORTED_SYMBOL,
    "operational_amplifier.schmitt_trigger": ComponentType.UNSUPPORTED_SYMBOL,
    "opamp": ComponentType.UNSUPPORTED_SYMBOL,
    "integrated_circuit": ComponentType.UNSUPPORTED_SYMBOL,
    "integrated_circuit.ne555": ComponentType.UNSUPPORTED_SYMBOL,
    "integrated_circuit.voltage_regulator": ComponentType.UNSUPPORTED_SYMBOL,
    "switch": ComponentType.UNSUPPORTED_SYMBOL,
    "relay": ComponentType.UNSUPPORTED_SYMBOL,
    "fuse": ComponentType.UNSUPPORTED_SYMBOL,
    "lamp": ComponentType.UNSUPPORTED_SYMBOL,
    "speaker": ComponentType.UNSUPPORTED_SYMBOL,
    "microphone": ComponentType.UNSUPPORTED_SYMBOL,
    "antenna": ComponentType.UNSUPPORTED_SYMBOL,
    "crystal": ComponentType.UNSUPPORTED_SYMBOL,
    "motor": ComponentType.UNSUPPORTED_SYMBOL,
    "transformer": ComponentType.UNSUPPORTED_SYMBOL,
    "magnetic_core": ComponentType.UNSUPPORTED_SYMBOL,
    "optocoupler": ComponentType.UNSUPPORTED_SYMBOL,
    "socket": ComponentType.UNSUPPORTED_SYMBOL,
    "terminal": ComponentType.UNSUPPORTED_SYMBOL,
    "mechanical": ComponentType.UNSUPPORTED_SYMBOL,
    "varistor": ComponentType.UNSUPPORTED_SYMBOL,
    "thermistor": ComponentType.UNSUPPORTED_SYMBOL,
    "potentiometer": ComponentType.UNSUPPORTED_SYMBOL,
    "optical": ComponentType.UNSUPPORTED_SYMBOL,
    "probe": ComponentType.UNSUPPORTED_SYMBOL,
    "probe.voltage": ComponentType.UNSUPPORTED_SYMBOL,
    "probe.current": ComponentType.UNSUPPORTED_SYMBOL,
    "and": ComponentType.UNSUPPORTED_SYMBOL,
    "or": ComponentType.UNSUPPORTED_SYMBOL,
    "not": ComponentType.UNSUPPORTED_SYMBOL,
    "nand": ComponentType.UNSUPPORTED_SYMBOL,
    "nor": ComponentType.UNSUPPORTED_SYMBOL,
    "xor": ComponentType.UNSUPPORTED_SYMBOL,
    "xnor": ComponentType.UNSUPPORTED_SYMBOL,
    "flipflop": ComponentType.UNSUPPORTED_SYMBOL,
    "multiplexer": ComponentType.UNSUPPORTED_SYMBOL,
    "delay": ComponentType.UNSUPPORTED_SYMBOL,
    "dac_adc": ComponentType.UNSUPPORTED_SYMBOL,
    "vss": ComponentType.UNSUPPORTED_SYMBOL,
    "vdd": ComponentType.UNSUPPORTED_SYMBOL,
    "vcc": ComponentType.UNSUPPORTED_SYMBOL,
    "source": ComponentType.UNSUPPORTED_SYMBOL,
    "block": ComponentType.UNSUPPORTED_SYMBOL,
    "unknown": ComponentType.UNSUPPORTED_SYMBOL,
}

# Explicit Digitize-HCD class map (17 classes: 16 components + wire crossover, plus aliases).
_DIGITIZE_HCD_CLASS_MAP: dict[str, ComponentType] = {
    "resistor": ComponentType.RESISTOR,
    "capacitor": ComponentType.CAPACITOR,
    "inductor": ComponentType.INDUCTOR,
    "dc voltage source": ComponentType.VDC,
    "dc_voltage_source": ComponentType.VDC,
    "voltage.dc": ComponentType.VDC,
    "v_dc": ComponentType.VDC,
    "v-dc": ComponentType.VDC,
    "vdc": ComponentType.VDC,
    "battery": ComponentType.VDC,
    "ac voltage source": ComponentType.VAC,
    "ac_voltage_source": ComponentType.VAC,
    "voltage.ac": ComponentType.VAC,
    "v_ac": ComponentType.VAC,
    "v-ac": ComponentType.VAC,
    "vac": ComponentType.VAC,
    "dc current source": ComponentType.IDC,
    "dc_current_source": ComponentType.IDC,
    "current.dc": ComponentType.IDC,
    "i_dc": ComponentType.IDC,
    "i-dc": ComponentType.IDC,
    "idc": ComponentType.IDC,
    "ac current source": ComponentType.IAC,
    "ac_current_source": ComponentType.IAC,
    "current.ac": ComponentType.IAC,
    "i_ac": ComponentType.IAC,
    "i-ac": ComponentType.IAC,
    "iac": ComponentType.IAC,
    "v-dc (one port)": ComponentType.UNSUPPORTED_SYMBOL,
    "v_dc_(one_port)": ComponentType.UNSUPPORTED_SYMBOL,
    "v-dc (one-port)": ComponentType.UNSUPPORTED_SYMBOL,
    "v_dc_one_port": ComponentType.UNSUPPORTED_SYMBOL,
    "ground": ComponentType.GND,
    "gnd": ComponentType.GND,
    "wire crossover": ComponentType.CROSSOVER,
    "wire_crossover": ComponentType.CROSSOVER,
    "crossover": ComponentType.CROSSOVER,
    "junction": ComponentType.JUNCTION,
    "text": ComponentType.TEXT,
    # Unsupported Digitize-HCD active/other classes
    "diode": ComponentType.UNSUPPORTED_SYMBOL,
    "zener diode": ComponentType.UNSUPPORTED_SYMBOL,
    "zener_diode": ComponentType.UNSUPPORTED_SYMBOL,
    "led": ComponentType.UNSUPPORTED_SYMBOL,
    "bjt": ComponentType.UNSUPPORTED_SYMBOL,
    "bjt_npn": ComponentType.UNSUPPORTED_SYMBOL,
    "bjt_pnp": ComponentType.UNSUPPORTED_SYMBOL,
    "mosfet": ComponentType.UNSUPPORTED_SYMBOL,
    "mosfet_n": ComponentType.UNSUPPORTED_SYMBOL,
    "mosfet_p": ComponentType.UNSUPPORTED_SYMBOL,
    "opamp": ComponentType.UNSUPPORTED_SYMBOL,
    "op_amp": ComponentType.UNSUPPORTED_SYMBOL,
    "operational amplifier": ComponentType.UNSUPPORTED_SYMBOL,
    "switch": ComponentType.UNSUPPORTED_SYMBOL,
    "fuse": ComponentType.UNSUPPORTED_SYMBOL,
    "transformer": ComponentType.UNSUPPORTED_SYMBOL,
    "potentiometer": ComponentType.UNSUPPORTED_SYMBOL,
    "dependent voltage source": ComponentType.UNSUPPORTED_SYMBOL,
    "dependent current source": ComponentType.UNSUPPORTED_SYMBOL,
    "controlled source": ComponentType.UNSUPPORTED_SYMBOL,
    "voltmeter": ComponentType.UNSUPPORTED_SYMBOL,
    "ammeter": ComponentType.UNSUPPORTED_SYMBOL,
}

# Explicit Circuit1K (Sketch2Sim) class map (6 RLC classes + text/structural aliases).
_CIRCUIT1K_CLASS_MAP: dict[str, ComponentType] = {
    "resistor": ComponentType.RESISTOR,
    "r": ComponentType.RESISTOR,
    "inductor": ComponentType.INDUCTOR,
    "l": ComponentType.INDUCTOR,
    "capacitor": ComponentType.CAPACITOR,
    "c": ComponentType.CAPACITOR,
    "vdc": ComponentType.VDC,
    "voltage.dc": ComponentType.VDC,
    "dc_voltage": ComponentType.VDC,
    "dc_voltage_source": ComponentType.VDC,
    "voltage_source": ComponentType.VDC,
    "vac": ComponentType.VAC,
    "voltage.ac": ComponentType.VAC,
    "ac_voltage": ComponentType.VAC,
    "ac_voltage_source": ComponentType.VAC,
    "idc": ComponentType.IDC,
    "current.dc": ComponentType.IDC,
    "dc_current": ComponentType.IDC,
    "dc_current_source": ComponentType.IDC,
    "current_source": ComponentType.IDC,
    "iac": ComponentType.IAC,
    "current.ac": ComponentType.IAC,
    "ac_current": ComponentType.IAC,
    "ac_current_source": ComponentType.IAC,
    "gnd": ComponentType.GND,
    "ground": ComponentType.GND,
    "text": ComponentType.TEXT,
    "junction": ComponentType.JUNCTION,
    "crossover": ComponentType.CROSSOVER,
    "diode": ComponentType.UNSUPPORTED_SYMBOL,
    "bjt": ComponentType.UNSUPPORTED_SYMBOL,
    "mosfet": ComponentType.UNSUPPORTED_SYMBOL,
    "opamp": ComponentType.UNSUPPORTED_SYMBOL,
    "switch": ComponentType.UNSUPPORTED_SYMBOL,
    "fuse": ComponentType.UNSUPPORTED_SYMBOL,
}

_DATASET_CLASS_MAPS: dict[str, dict[str, ComponentType]] = {
    "cghd": _CGHD_CLASS_MAP,
    "digitize_hcd": _DIGITIZE_HCD_CLASS_MAP,
    "circuit1k": _CIRCUIT1K_CLASS_MAP,
}


def map_external_class(dataset_name: ExternalDatasetName, raw_label: str) -> ComponentType:
    """Map an external dataset class string into the closed 12-class taxonomy.

    Unrecognized non-structural labels default explicitly to
    ``ComponentType.UNSUPPORTED_SYMBOL`` so they are never silently coerced into
    a simulatable RLC element.
    """
    class_map = _DATASET_CLASS_MAPS.get(dataset_name)
    if class_map is None:
        raise ValueError(
            f"Unknown dataset_name {dataset_name!r}; expected one of {sorted(_DATASET_CLASS_MAPS)}."
        )
    normalized = raw_label.strip().lower()
    if normalized in class_map:
        return class_map[normalized]
    canonical = re.sub(r"[\s\-]+", "_", normalized)
    return class_map.get(canonical, ComponentType.UNSUPPORTED_SYMBOL)


def map_external_class_aux17(dataset_name: ExternalDatasetName, raw_label: str) -> int:
    """Map an external dataset class string into the 17-class Track D4 auxiliary taxonomy.

    Classes ``0..10`` match canonical ``REGISTRY`` IDs identically; ``UNSUPPORTED_SYMBOL``
    splits into 6 fine-grained buckets (``11=diode``, ``12=transistor``, ``13=opamp_ic``,
    ``14=switch_relay``, ``15=meter_probe``, ``16=other_unsupported``) that collapse back
    to canonical class ``11`` at inference.
    """
    canon = map_external_class(dataset_name, raw_label)
    if canon != ComponentType.UNSUPPORTED_SYMBOL:
        return REGISTRY[canon].class_id

    normalized = raw_label.strip().lower()
    canonical = re.sub(r"[\s\-]+", "_", normalized)
    candidates = (normalized, canonical)
    if any(c in _AUX17_DIODE_LABELS or c.startswith("diode.") for c in candidates):
        return 11
    if any(
        c in _AUX17_TRANSISTOR_LABELS
        or c.startswith("transistor.")
        or c.startswith("bjt")
        or c.startswith("mosfet")
        for c in candidates
    ):
        return 12
    if any(
        c in _AUX17_OPAMP_IC_LABELS
        or c.startswith("operational_amplifier.")
        or c.startswith("integrated_circuit.")
        for c in candidates
    ):
        return 13
    if any(c in _AUX17_SWITCH_RELAY_LABELS for c in candidates):
        return 14
    if any(c in _AUX17_METER_PROBE_LABELS or c.startswith("probe.") for c in candidates):
        return 15
    return 16


def validate_drafter_disjoint(samples: Sequence[HarmonizedSample]) -> None:
    """Assert zero ``drafter_id`` or ``template_id`` overlap across train/val/test splits."""
    drafter_splits: dict[str, set[str]] = defaultdict(set)
    template_splits: dict[str, set[str]] = defaultdict(set)

    for sample in samples:
        if sample.split not in _VALID_SPLITS:
            raise ValueError(
                f"Sample {sample.sample_id!r} has invalid split {sample.split!r}; "
                f"expected one of {_VALID_SPLITS}."
            )
        if sample.drafter_id is not None:
            drafter_splits[sample.drafter_id].add(sample.split)
        if sample.template_id is not None:
            template_splits[sample.template_id].add(sample.split)

    drafter_leaks = {
        did: sorted(splits) for did, splits in drafter_splits.items() if len(splits) > 1
    }
    template_leaks = {
        tid: sorted(splits) for tid, splits in template_splits.items() if len(splits) > 1
    }
    if drafter_leaks or template_leaks:
        parts: list[str] = []
        if drafter_leaks:
            detail = ", ".join(f"{k!r} in {v}" for k, v in sorted(drafter_leaks.items()))
            parts.append(f"drafter_id overlap: {detail}")
        if template_leaks:
            detail = ", ".join(f"{k!r} in {v}" for k, v in sorted(template_leaks.items()))
            parts.append(f"template_id overlap: {detail}")
        raise DataLeakageError("Cross-split data leakage detected — " + "; ".join(parts))


def _safe_stem(sample_id: str) -> str:
    cleaned = _SAFE_STEM_RE.sub("_", sample_id.strip()).strip("_")
    if not cleaned:
        raise ValueError(f"Sample ID {sample_id!r} cannot be converted to a safe filename stem.")
    return cleaned


def _clip01(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def _link_or_copy(src: Path, dst: Path) -> None:
    resolved_src = src.resolve()
    if not resolved_src.is_file():
        raise FileNotFoundError(f"Source file not found: {resolved_src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.resolve() == resolved_src:
            return
        dst.unlink()
    try:
        dst.symlink_to(resolved_src)
    except (OSError, NotImplementedError):
        shutil.copy2(resolved_src, dst)


def _relative_or_abs(target: Path, base_dir: Path) -> str:
    resolved_target = target.resolve()
    resolved_base = base_dir.resolve()
    try:
        return resolved_target.relative_to(resolved_base).as_posix()
    except ValueError:
        return str(resolved_target)


def _resolve_detection_class_id(
    det: RawDetection,
    *,
    taxonomy_mode: TaxonomyMode,
    dataset_name: str,
    raw_label: str | None,
) -> int:
    if taxonomy_mode == "canonical_12":
        return REGISTRY[det.type].class_id
    if taxonomy_mode != "aux_17":
        raise ValueError(
            f"Unknown taxonomy_mode {taxonomy_mode!r}; expected 'canonical_12' or 'aux_17'."
        )
    if det.type != ComponentType.UNSUPPORTED_SYMBOL:
        return REGISTRY[det.type].class_id
    if raw_label is not None and dataset_name in _DATASET_CLASS_MAPS:
        return map_external_class_aux17(dataset_name, raw_label)  # type: ignore[arg-type]
    return 16


def _format_yolo_detect_line(
    det: RawDetection,
    width: int,
    height: int,
    *,
    cls_id: int,
) -> str | None:
    w_f = float(width)
    h_f = float(height)
    x1 = min(max(float(det.bbox[0]), 0.0), w_f)
    y1 = min(max(float(det.bbox[1]), 0.0), h_f)
    x2 = min(max(float(det.bbox[2]), 0.0), w_f)
    y2 = min(max(float(det.bbox[3]), 0.0), h_f)
    if x2 <= x1 or y2 <= y1:
        return None

    cx = _clip01(((x1 + x2) * 0.5) / w_f)
    cy = _clip01(((y1 + y2) * 0.5) / h_f)
    bw = _clip01((x2 - x1) / w_f)
    bh = _clip01((y2 - y1) / h_f)
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _format_yolo_pose_line(
    det: RawDetection,
    width: int,
    height: int,
    *,
    has_keypoints: bool,
    cls_id: int | None = None,
) -> str | None:
    resolved_cls_id = REGISTRY[det.type].class_id if cls_id is None else int(cls_id)
    box_part = _format_yolo_detect_line(det, width, height, cls_id=resolved_cls_id)
    if box_part is None:
        return None

    w_f = float(width)
    h_f = float(height)
    slots: list[tuple[float, float, int]] = []
    if has_keypoints:
        for kx, ky, vis in det.keypoints[:4]:
            if int(vis) <= 0:
                slots.append((0.0, 0.0, 0))
            else:
                v_out = 2 if int(vis) >= 2 else 1
                slots.append((_clip01(float(kx) / w_f), _clip01(float(ky) / h_f), v_out))
    while len(slots) < 4:
        slots.append((0.0, 0.0, 0))

    kp_tokens = " ".join(f"{kx:.6f} {ky:.6f} {v}" for kx, ky, v in slots)
    return f"{box_part} {kp_tokens}"


def _export_yolo_dataset_impl(
    samples: Sequence[HarmonizedSample],
    out_dir: Path,
    *,
    include_keypoints: bool,
    taxonomy_mode: TaxonomyMode,
) -> Path:
    if taxonomy_mode not in ("canonical_12", "aux_17"):
        raise ValueError(
            f"Unknown taxonomy_mode {taxonomy_mode!r}; expected 'canonical_12' or 'aux_17'."
        )
    validate_drafter_disjoint(samples)
    out_path = Path(out_dir)
    present_splits = {s.split for s in samples}
    splits_to_init: list[SplitName] = ["train", "val"]
    if "test" in present_splits:
        splits_to_init.append("test")

    for split in splits_to_init:
        (out_path / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_path / "labels" / split).mkdir(parents=True, exist_ok=True)

    seen_stems: set[tuple[str, str]] = set()
    for sample in samples:
        width, height = sample.image_size
        if width <= 0 or height <= 0:
            raise ValueError(
                f"Sample {sample.sample_id!r} has invalid image_size {sample.image_size!r}."
            )
        stem = _safe_stem(sample.sample_id)
        key = (sample.split, stem)
        if key in seen_stems:
            raise ValueError(f"Duplicate sanitized sample stem {stem!r} in split {sample.split!r}.")
        seen_stems.add(key)

        ext = sample.image_path.suffix or ".png"
        dst_img = out_path / "images" / sample.split / f"{stem}{ext}"
        _link_or_copy(sample.image_path, dst_img)

        raw_labels = (
            sample.raw_detection_labels
            if (
                sample.raw_detection_labels is not None
                and len(sample.raw_detection_labels) == len(sample.detections)
            )
            else None
        )
        lines: list[str] = []
        for idx, det in enumerate(sample.detections):
            raw_lbl = raw_labels[idx] if raw_labels is not None else None
            cls_id = _resolve_detection_class_id(
                det,
                taxonomy_mode=taxonomy_mode,
                dataset_name=sample.dataset_name,
                raw_label=raw_lbl,
            )
            if include_keypoints:
                line = _format_yolo_pose_line(
                    det, width, height, has_keypoints=sample.has_keypoints, cls_id=cls_id
                )
            else:
                line = _format_yolo_detect_line(det, width, height, cls_id=cls_id)
            if line is not None:
                lines.append(line)

        dst_lbl = out_path / "labels" / sample.split / f"{stem}.txt"
        content = "\n".join(lines) + ("\n" if lines else "")
        dst_lbl.write_text(content, encoding="utf-8")

    names_map = (
        {cid: CLASS_ID_TO_TYPE[cid].value for cid in range(12)}
        if taxonomy_mode == "canonical_12"
        else {cid: name for cid, name in enumerate(AUX17_CLASS_NAMES)}
    )
    dataset_cfg: dict[str, Any] = {
        "path": str(out_path.resolve()),
        "train": "images/train",
        "val": "images/val",
    }
    if include_keypoints:
        dataset_cfg["kpt_shape"] = [4, 3]
    dataset_cfg["names"] = names_map
    if "test" in present_splits:
        dataset_cfg["test"] = "images/test"

    yaml_path = out_path / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(dataset_cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


def export_yolo_pose_dataset(
    samples: Sequence[HarmonizedSample],
    out_dir: Path,
    *,
    taxonomy_mode: TaxonomyMode = "canonical_12",
) -> Path:
    """Export harmonized samples to Ultralytics YOLO-Pose format (4 keypoint slots)."""
    return _export_yolo_dataset_impl(
        samples,
        out_dir,
        include_keypoints=True,
        taxonomy_mode=taxonomy_mode,
    )


def export_yolo_detect_dataset(
    samples: Sequence[HarmonizedSample],
    out_dir: Path,
    *,
    taxonomy_mode: TaxonomyMode = "canonical_12",
) -> Path:
    """Export harmonized samples to standard 5-column YOLO/RT-DETR detection format."""
    return _export_yolo_dataset_impl(
        samples,
        out_dir,
        include_keypoints=False,
        taxonomy_mode=taxonomy_mode,
    )


def export_unet_wire_dataset(samples: Sequence[HarmonizedSample], out_dir: Path) -> Path:
    """Export samples with binary wire masks for U-Net++ tiled stroke segmentation."""
    validate_drafter_disjoint(samples)
    out_path = Path(out_dir)
    records_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in _VALID_SPLITS}
    for split in _VALID_SPLITS:
        (out_path / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_path / "masks" / split).mkdir(parents=True, exist_ok=True)

    seen_stems: set[tuple[str, str]] = set()
    for sample in samples:
        if sample.wire_mask_path is None:
            continue
        stem = _safe_stem(sample.sample_id)
        key = (sample.split, stem)
        if key in seen_stems:
            raise ValueError(f"Duplicate sanitized sample stem {stem!r} in split {sample.split!r}.")
        seen_stems.add(key)

        img_ext = sample.image_path.suffix or ".png"
        mask_ext = sample.wire_mask_path.suffix or ".png"
        rel_img = f"images/{sample.split}/{stem}{img_ext}"
        rel_mask = f"masks/{sample.split}/{stem}{mask_ext}"
        _link_or_copy(sample.image_path, out_path / rel_img)
        if sample.dataset_name == "cghd":
            with Image.open(sample.wire_mask_path) as m_img:
                m_transposed = ImageOps.exif_transpose(m_img)
                m_arr = np.asarray(m_transposed.convert("L"), dtype=np.uint8)
            if float(m_arr.mean()) > 127.0:
                rel_mask = f"masks/{sample.split}/{stem}.png"
                inv_mask = ((m_arr < 128).astype(np.uint8)) * 255
                dst_mask = out_path / rel_mask
                dst_mask.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(inv_mask, mode="L").save(dst_mask)
            else:
                _link_or_copy(sample.wire_mask_path, out_path / rel_mask)
        else:
            _link_or_copy(sample.wire_mask_path, out_path / rel_mask)

        records_by_split[sample.split].append(
            {
                "sample_id": sample.sample_id,
                "dataset_name": sample.dataset_name,
                "drafter_id": sample.drafter_id,
                "template_id": sample.template_id,
                "image": rel_img,
                "mask": rel_mask,
            }
        )

    manifest = {
        "schema_version": "1.0",
        "splits": records_by_split,
    }
    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def export_ocr_crops_dataset(samples: Sequence[HarmonizedSample], out_dir: Path) -> Path:
    """Export 10%-padded text crops and JSONL labels per split for PARSeq engineering OCR."""
    validate_drafter_disjoint(samples)
    out_path = Path(out_dir)
    labels_dir = out_path / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    for split in _VALID_SPLITS:
        (out_path / "crops" / split).mkdir(parents=True, exist_ok=True)

    rows_by_split: dict[str, list[dict[str, str]]] = {split: [] for split in _VALID_SPLITS}
    skipped_degenerate = 0
    out_of_charset: set[str] = set()
    seen_stems: set[tuple[str, str]] = set()

    for sample in samples:
        non_empty = [(idx, txt) for idx, txt in enumerate(sample.texts) if txt.raw_text.strip()]
        if not non_empty:
            continue

        stem = _safe_stem(sample.sample_id)
        key = (sample.split, stem)
        if key in seen_stems:
            raise ValueError(f"Duplicate sanitized sample stem {stem!r} in split {sample.split!r}.")
        seen_stems.add(key)

        with Image.open(sample.image_path) as img:
            transposed = ImageOps.exif_transpose(img)
            arr = np.asarray(transposed.convert("RGB"), dtype=np.uint8)
        img_h, img_w = arr.shape[:2]

        for idx, txt in non_empty:
            x1, y1, x2, y2 = (float(v) for v in txt.bbox)
            bw = x2 - x1
            bh = y2 - y1
            if bw < 2.0 or bh < 2.0:
                skipped_degenerate += 1
                continue

            pad_x = 0.10 * bw
            pad_y = 0.10 * bh
            cx1 = max(0, int(math.floor(x1 - pad_x)))
            cy1 = max(0, int(math.floor(y1 - pad_y)))
            cx2 = min(img_w, int(math.ceil(x2 + pad_x)))
            cy2 = min(img_h, int(math.ceil(y2 + pad_y)))
            if cx2 - cx1 < 2 or cy2 - cy1 < 2:
                skipped_degenerate += 1
                continue

            rel_crop = f"crops/{sample.split}/{stem}_{idx}.png"
            crop_path = out_path / rel_crop
            Image.fromarray(arr[cy1:cy2, cx1:cx2], mode="RGB").save(crop_path)

            for ch in txt.raw_text.strip():
                if ch not in _ENGINEERING_CHARSET_SET:
                    out_of_charset.add(ch)

            rows_by_split[sample.split].append(
                {
                    "image": rel_crop,
                    "text": txt.raw_text,
                    "sample_id": sample.sample_id,
                    "dataset_name": sample.dataset_name,
                }
            )

    split_summary: dict[str, dict[str, Any]] = {}
    for split in _VALID_SPLITS:
        rows = rows_by_split[split]
        rel_jsonl = f"labels/{split}.jsonl"
        jsonl_path = out_path / rel_jsonl
        jsonl_content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        jsonl_path.write_text(jsonl_content, encoding="utf-8")
        split_summary[split] = {"labels_jsonl": rel_jsonl, "count": len(rows)}

    manifest = {
        "schema_version": "1.0",
        "charset": list(ENGINEERING_CHARSET),
        "splits": split_summary,
        "skipped_degenerate": skipped_degenerate,
        "out_of_charset_chars": sorted(out_of_charset),
    }
    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def _serialize_detection(det: RawDetection) -> dict[str, Any]:
    return {
        "type": det.type.value,
        "bbox": [float(v) for v in det.bbox],
        "confidence": float(det.confidence),
        "keypoints": [[float(kx), float(ky), int(vis)] for kx, ky, vis in det.keypoints],
    }


def export_eval_manifest(samples: Sequence[HarmonizedSample], out_dir: Path) -> Path:
    """Export a partial-GT manifest directly consumable by ``FiveLevelEvalRunner``."""
    validate_drafter_disjoint(samples)
    out_path = Path(out_dir)
    if out_path.suffix == ".json":
        manifest_path = out_path
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_path.mkdir(parents=True, exist_ok=True)
        manifest_path = out_path / "eval_manifest.json"

    manifest_dir = manifest_path.parent
    entries: list[dict[str, Any]] = []
    caveats_seen: list[str] = []

    for sample in samples:
        for caveat in sample.caveats:
            if caveat not in caveats_seen:
                caveats_seen.append(caveat)

        serialized_detections = (
            None
            if (
                sample.has_detections is False
                or (sample.has_detections is None and not sample.detections)
            )
            else [_serialize_detection(det) for det in sample.detections]
        )
        serialized_texts = (
            None
            if sample.has_texts is False or (sample.has_texts is None and not sample.texts)
            else [txt.model_dump(mode="json") for txt in sample.texts]
        )

        entries.append(
            {
                "sample_id": sample.sample_id,
                "dataset_name": sample.dataset_name,
                "split": sample.split,
                "drafter_id": sample.drafter_id,
                "template_id": sample.template_id,
                "has_keypoints": bool(sample.has_keypoints),
                "image_path": _relative_or_abs(sample.image_path, manifest_dir),
                "detections": serialized_detections,
                "texts": serialized_texts,
                "wire_mask_path": (
                    _relative_or_abs(sample.wire_mask_path, manifest_dir)
                    if sample.wire_mask_path is not None
                    else None
                ),
                "ground_truth_ir": (
                    sample.ground_truth_ir.model_dump(mode="json")
                    if sample.ground_truth_ir is not None
                    else None
                ),
                "ground_truth_sim": (
                    sample.ground_truth_sim.model_dump(mode="json")
                    if sample.ground_truth_sim is not None
                    else None
                ),
                "caveats": list(sample.caveats),
            }
        )

    payload = {
        "schema_version": "1.0",
        "samples": entries,
        "caveats": caveats_seen,
    }
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


__all__ = [
    "AUX17_CLASS_NAMES",
    "AUX17_TO_CANONICAL_CLASS_ID",
    "AUX17_UNSUPPORTED_CLASS_IDS",
    "DataLeakageError",
    "HarmonizedSample",
    "TaxonomyMode",
    "export_eval_manifest",
    "export_ocr_crops_dataset",
    "export_unet_wire_dataset",
    "export_yolo_detect_dataset",
    "export_yolo_pose_dataset",
    "map_external_class",
    "map_external_class_aux17",
    "validate_drafter_disjoint",
]
