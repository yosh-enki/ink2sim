"""Central closed component taxonomy and pin-semantics registry (single source of truth).

Shared across perception/keypoint decoding, topology assembly, static ERC validation,
SPICE netlist emission, schematic rendering, and UI editing.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

SymbolRole = Literal[
    "component",
    "source",
    "ground",
    "text",
    "junction",
    "crossover",
    "unsupported",
]


class ComponentType(StrEnum):
    """Closed 12-class v1 perception and IR taxonomy."""

    RESISTOR = "resistor"
    INDUCTOR = "inductor"
    CAPACITOR = "capacitor"
    VDC = "vdc"
    VAC = "vac"
    IDC = "idc"
    IAC = "iac"
    GND = "gnd"
    TEXT = "text"
    JUNCTION = "junction"
    CROSSOVER = "crossover"
    UNSUPPORTED_SYMBOL = "unsupported_symbol"


class V2ReservedType(StrEnum):
    """Reserved v2 active/semiconductor symbol classes (disabled in v1 perception)."""

    DIODE = "diode"
    BJT_NPN = "bjt_npn"
    BJT_PNP = "bjt_pnp"
    MOSFET_N = "mosfet_n"
    MOSFET_P = "mosfet_p"
    OPAMP = "opamp"


@dataclass(frozen=True)
class SymbolSpec:
    """Canonical semantics for a single circuit symbol class."""

    class_id: int
    role: SymbolRole
    pin_slots: tuple[str, ...]
    polarized: bool
    spice_prefix: str | None
    allowed_units: tuple[str, ...]
    v1_simulatable: bool


REGISTRY: dict[ComponentType, SymbolSpec] = {
    ComponentType.RESISTOR: SymbolSpec(
        class_id=0,
        role="component",
        pin_slots=("p0", "p1"),
        polarized=False,
        spice_prefix="R",
        allowed_units=("Ω", "ohm", "R"),
        v1_simulatable=True,
    ),
    ComponentType.INDUCTOR: SymbolSpec(
        class_id=1,
        role="component",
        pin_slots=("p0", "p1"),
        polarized=False,
        spice_prefix="L",
        allowed_units=("H",),
        v1_simulatable=True,
    ),
    ComponentType.CAPACITOR: SymbolSpec(
        class_id=2,
        role="component",
        pin_slots=("p0", "p1"),
        polarized=False,
        spice_prefix="C",
        allowed_units=("F",),
        v1_simulatable=True,
    ),
    ComponentType.VDC: SymbolSpec(
        class_id=3,
        role="source",
        pin_slots=("pos", "neg"),
        polarized=True,
        spice_prefix="V",
        allowed_units=("V",),
        v1_simulatable=True,
    ),
    ComponentType.VAC: SymbolSpec(
        class_id=4,
        role="source",
        pin_slots=("p0", "p1"),
        polarized=False,
        spice_prefix="V",
        allowed_units=("V", "Hz", "deg"),
        v1_simulatable=True,
    ),
    ComponentType.IDC: SymbolSpec(
        class_id=5,
        role="source",
        pin_slots=("tail", "head"),
        polarized=True,
        spice_prefix="I",
        allowed_units=("A",),
        v1_simulatable=True,
    ),
    ComponentType.IAC: SymbolSpec(
        class_id=6,
        role="source",
        pin_slots=("tail", "head"),
        polarized=True,
        spice_prefix="I",
        allowed_units=("A", "Hz", "deg"),
        v1_simulatable=True,
    ),
    ComponentType.GND: SymbolSpec(
        class_id=7,
        role="ground",
        pin_slots=("p0",),
        polarized=False,
        spice_prefix=None,
        allowed_units=(),
        v1_simulatable=True,
    ),
    ComponentType.TEXT: SymbolSpec(
        class_id=8,
        role="text",
        pin_slots=(),
        polarized=False,
        spice_prefix=None,
        allowed_units=(),
        v1_simulatable=False,
    ),
    ComponentType.JUNCTION: SymbolSpec(
        class_id=9,
        role="junction",
        pin_slots=(),
        polarized=False,
        spice_prefix=None,
        allowed_units=(),
        v1_simulatable=False,
    ),
    ComponentType.CROSSOVER: SymbolSpec(
        class_id=10,
        role="crossover",
        pin_slots=(),
        polarized=False,
        spice_prefix=None,
        allowed_units=(),
        v1_simulatable=False,
    ),
    ComponentType.UNSUPPORTED_SYMBOL: SymbolSpec(
        class_id=11,
        role="unsupported",
        pin_slots=(),
        polarized=False,
        spice_prefix=None,
        allowed_units=(),
        v1_simulatable=False,
    ),
}

CLASS_ID_TO_TYPE: dict[int, ComponentType] = {
    spec.class_id: component_type for component_type, spec in REGISTRY.items()
}

V2_REGISTRY: dict[V2ReservedType, SymbolSpec] = {
    V2ReservedType.DIODE: SymbolSpec(
        class_id=12,
        role="component",
        pin_slots=("anode", "cathode"),
        polarized=True,
        spice_prefix="D",
        allowed_units=("V", "A"),
        v1_simulatable=False,
    ),
    V2ReservedType.BJT_NPN: SymbolSpec(
        class_id=13,
        role="component",
        pin_slots=("c", "b", "e"),
        polarized=True,
        spice_prefix="Q",
        allowed_units=(),
        v1_simulatable=False,
    ),
    V2ReservedType.BJT_PNP: SymbolSpec(
        class_id=14,
        role="component",
        pin_slots=("c", "b", "e"),
        polarized=True,
        spice_prefix="Q",
        allowed_units=(),
        v1_simulatable=False,
    ),
    V2ReservedType.MOSFET_N: SymbolSpec(
        class_id=15,
        role="component",
        pin_slots=("d", "g", "s"),
        polarized=True,
        spice_prefix="M",
        allowed_units=(),
        v1_simulatable=False,
    ),
    V2ReservedType.MOSFET_P: SymbolSpec(
        class_id=16,
        role="component",
        pin_slots=("d", "g", "s"),
        polarized=True,
        spice_prefix="M",
        allowed_units=(),
        v1_simulatable=False,
    ),
    V2ReservedType.OPAMP: SymbolSpec(
        class_id=17,
        role="component",
        pin_slots=("in_p", "in_n", "out", "vcc", "vee"),
        polarized=True,
        spice_prefix="X",
        allowed_units=(),
        v1_simulatable=False,
    ),
}
