"""Parametric RLC DC/AC schematic templates with explicit IEEE Dot-Required crossings."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from ink2sim.domain.analysis import AnalysisMode
from ink2sim.domain.registry import ComponentType

CANVAS_WIDTH = 1024
CANVAS_HEIGHT = 768

COMP_LEN = 72
COMP_THICK = 40
GND_W = 36
GND_H = 28
JUNCTION_HALF = 10
CROSS_HALF_PLUS = 16
CROSS_HALF_HOP = 18

Orientation = Literal["h", "v"]
LabelSide = Literal["left", "right", "above", "below"]
ResistorStyle = Literal["zigzag", "iec"]
CrossingStyle = Literal["plus", "hop_arc"]
BBox = tuple[float, float, float, float]
Keypoint = tuple[float, float, int]


@dataclass(frozen=True)
class ComponentSpec:
    """Placed schematic component or ground symbol with exact net bindings."""

    id: str
    refdes: str
    type: ComponentType
    cx: int
    cy: int
    orientation: Orientation
    pin_nets: tuple[str, ...]
    flip_polarity: bool = False
    label_sides: tuple[LabelSide, LabelSide] | None = None
    resistor_style: ResistorStyle = "zigzag"
    value_si: float | None = None
    dc_value_si: float | None = None
    ac_mag_si: float | None = None
    display_value: str | None = None


@dataclass(frozen=True)
class WireSegment:
    """Orthogonal polyline segment belonging to a single electrical net."""

    points: tuple[tuple[int, int], ...]
    net_id: str


@dataclass(frozen=True)
class JunctionSpec:
    """Explicit solder-dot wire junction location."""

    x: int
    y: int
    draw_dot: bool = True


@dataclass(frozen=True)
class CrossoverSpec:
    """Explicit IEEE Dot-Required non-connected crossing location."""

    x: int
    y: int
    style: CrossingStyle = "plus"


@dataclass(frozen=True)
class CircuitTemplateInstance:
    """Complete concrete geometry and electrical spec for one rendered synthetic circuit."""

    template_name: str
    analysis_mode: AnalysisMode
    width: int
    height: int
    components: list[ComponentSpec]
    wires: list[WireSegment]
    junctions: list[JunctionSpec]
    crossovers: list[CrossoverSpec]


_R_VALUES: tuple[tuple[float, str], ...] = (
    (100.0, "100Ω"),
    (220.0, "220Ω"),
    (330.0, "330Ω"),
    (470.0, "470Ω"),
    (680.0, "680Ω"),
    (1e3, "1kΩ"),
    (1.5e3, "1.5kΩ"),
    (2.2e3, "2.2kΩ"),
    (3.3e3, "3.3kΩ"),
    (4.7e3, "4.7kΩ"),
    (6.8e3, "6.8kΩ"),
    (10e3, "10kΩ"),
    (22e3, "22kΩ"),
    (47e3, "47kΩ"),
    (100e3, "100kΩ"),
)
_R_LOW: tuple[tuple[float, str], ...] = (
    (100.0, "100Ω"),
    (220.0, "220Ω"),
    (330.0, "330Ω"),
    (470.0, "470Ω"),
    (680.0, "680Ω"),
    (1e3, "1kΩ"),
    (2.2e3, "2.2kΩ"),
)
_R_MID: tuple[tuple[float, str], ...] = (
    (470.0, "470Ω"),
    (1e3, "1kΩ"),
    (2.2e3, "2.2kΩ"),
    (3.3e3, "3.3kΩ"),
    (4.7e3, "4.7kΩ"),
    (10e3, "10kΩ"),
)
_R_HIGH: tuple[tuple[float, str], ...] = (
    (4.7e3, "4.7kΩ"),
    (6.8e3, "6.8kΩ"),
    (10e3, "10kΩ"),
    (22e3, "22kΩ"),
    (47e3, "47kΩ"),
)
_C_VALUES: tuple[tuple[float, str], ...] = (
    (1e-9, "1nF"),
    (2.2e-9, "2.2nF"),
    (4.7e-9, "4.7nF"),
    (10e-9, "10nF"),
    (22e-9, "22nF"),
    (47e-9, "47nF"),
    (100e-9, "100nF"),
    (220e-9, "220nF"),
    (470e-9, "470nF"),
    (1e-6, "1µF"),
    (2.2e-6, "2.2µF"),
    (4.7e-6, "4.7µF"),
    (10e-6, "10µF"),
    (47e-6, "47µF"),
    (100e-6, "100µF"),
)
_C_AC: tuple[tuple[float, str], ...] = (
    (10e-9, "10nF"),
    (22e-9, "22nF"),
    (47e-9, "47nF"),
    (100e-9, "100nF"),
    (220e-9, "220nF"),
    (470e-9, "470nF"),
    (1e-6, "1µF"),
)
_L_VALUES: tuple[tuple[float, str], ...] = (
    (100e-6, "100µH"),
    (220e-6, "220µH"),
    (470e-6, "470µH"),
    (1e-3, "1mH"),
    (2.2e-3, "2.2mH"),
    (4.7e-3, "4.7mH"),
    (10e-3, "10mH"),
    (22e-3, "22mH"),
    (47e-3, "47mH"),
    (100e-3, "100mH"),
)
_L_AC: tuple[tuple[float, str], ...] = (
    (1e-3, "1mH"),
    (2.2e-3, "2.2mH"),
    (4.7e-3, "4.7mH"),
    (10e-3, "10mH"),
    (22e-3, "22mH"),
    (47e-3, "47mH"),
    (100e-3, "100mH"),
)
_VDC_VALUES: tuple[tuple[float, str], ...] = (
    (1.0, "1V"),
    (3.3, "3.3V"),
    (5.0, "5V"),
    (9.0, "9V"),
    (10.0, "10V"),
    (12.0, "12V"),
    (15.0, "15V"),
    (18.0, "18V"),
    (24.0, "24V"),
)
_VAC_VALUES: tuple[tuple[float, str], ...] = (
    (1.0, "1V AC"),
    (2.0, "2V AC"),
    (5.0, "5V AC"),
    (10.0, "10V AC"),
)
_IDC_VALUES: tuple[tuple[float, str], ...] = (
    (1e-3, "1mA"),
    (2e-3, "2mA"),
    (5e-3, "5mA"),
    (10e-3, "10mA"),
    (20e-3, "20mA"),
)
_IAC_VALUES: tuple[tuple[float, str], ...] = (
    (1e-3, "1mA AC"),
    (5e-3, "5mA AC"),
    (10e-3, "10mA AC"),
    (20e-3, "20mA AC"),
)


def component_bbox_and_ports(comp: ComponentSpec) -> tuple[BBox, list[Keypoint]]:
    """Return exact axis-aligned bbox and REGISTRY-ordered port keypoints for ``comp``."""
    cx, cy = float(comp.cx), float(comp.cy)
    if comp.type == ComponentType.GND:
        half_w = GND_W * 0.5
        bbox: BBox = (cx - half_w, cy, cx + half_w, cy + GND_H)
        return bbox, [(cx, cy, 2)]

    half_len = COMP_LEN * 0.5
    half_thick = COMP_THICK * 0.5
    if comp.orientation == "h":
        bbox = (cx - half_len, cy - half_thick, cx + half_len, cy + half_thick)
        p_a = (cx - half_len, cy, 2)
        p_b = (cx + half_len, cy, 2)
    else:
        bbox = (cx - half_thick, cy - half_len, cx + half_thick, cy + half_len)
        p_a = (cx, cy - half_len, 2)
        p_b = (cx, cy + half_len, 2)

    ports = [p_b, p_a] if comp.flip_polarity else [p_a, p_b]
    return bbox, ports


def _pick_style(rng: random.Random) -> ResistorStyle:
    return rng.choice(("zigzag", "iec"))


def _pick_crossing_style(rng: random.Random) -> CrossingStyle:
    return rng.choice(("plus", "hop_arc"))


def _make_dc_divider(rng: random.Random) -> CircuitTemplateInstance:
    v_val, v_lbl = rng.choice(_VDC_VALUES)
    r1_val, r1_lbl = rng.choice(_R_VALUES)
    r2_val, r2_lbl = rng.choice(_R_VALUES)
    components = [
        ComponentSpec(
            id="V1",
            refdes="V1",
            type=ComponentType.VDC,
            cx=220,
            cy=380,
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
            cx=460,
            cy=180,
            orientation="h",
            pin_nets=("n_in", "n_out"),
            label_sides=("above", "below"),
            resistor_style=_pick_style(rng),
            value_si=r1_val,
            display_value=r1_lbl,
        ),
        ComponentSpec(
            id="R2",
            refdes="R2",
            type=ComponentType.RESISTOR,
            cx=700,
            cy=380,
            orientation="v",
            pin_nets=("n_out", "0"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r2_val,
            display_value=r2_lbl,
        ),
        ComponentSpec(
            id="G1",
            refdes="G1",
            type=ComponentType.GND,
            cx=220,
            cy=620,
            orientation="v",
            pin_nets=("0",),
        ),
    ]
    wires = [
        WireSegment(((220, 344), (220, 180), (424, 180)), "n_in"),
        WireSegment(((496, 180), (700, 180), (700, 344)), "n_out"),
        WireSegment(((220, 416), (220, 580), (700, 580), (700, 416)), "0"),
        WireSegment(((220, 580), (220, 620)), "0"),
    ]
    return CircuitTemplateInstance(
        template_name="dc_divider",
        analysis_mode=AnalysisMode.OP,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        components=components,
        wires=wires,
        junctions=[],
        crossovers=[],
    )


def _make_dc_bridge_with_crossover(rng: random.Random) -> CircuitTemplateInstance:
    # Deliberately asymmetric branches keep V(n_a) != V(n_b), so shorting the crossover fails L5.
    v_val, v_lbl = rng.choice(_VDC_VALUES)
    r1_val, r1_lbl = rng.choice(_R_LOW)
    r2_val, r2_lbl = rng.choice(_R_HIGH)
    r3_val, r3_lbl = rng.choice(_R_HIGH)
    r4_val, r4_lbl = rng.choice(_R_LOW)
    r5_val, r5_lbl = rng.choice(_R_MID)

    components = [
        ComponentSpec(
            id="V1",
            refdes="V1",
            type=ComponentType.VDC,
            cx=140,
            cy=380,
            orientation="v",
            pin_nets=("n_top", "0"),
            label_sides=("left", "right"),
            dc_value_si=v_val,
            display_value=v_lbl,
        ),
        ComponentSpec(
            id="R1",
            refdes="R1",
            type=ComponentType.RESISTOR,
            cx=400,
            cy=265,
            orientation="v",
            pin_nets=("n_top", "n_a"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r1_val,
            display_value=r1_lbl,
        ),
        ComponentSpec(
            id="R2",
            refdes="R2",
            type=ComponentType.RESISTOR,
            cx=400,
            cy=495,
            orientation="v",
            pin_nets=("n_a", "0"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r2_val,
            display_value=r2_lbl,
        ),
        ComponentSpec(
            id="R3",
            refdes="R3",
            type=ComponentType.RESISTOR,
            cx=660,
            cy=235,
            orientation="v",
            pin_nets=("n_top", "n_b"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r3_val,
            display_value=r3_lbl,
        ),
        ComponentSpec(
            id="R4",
            refdes="R4",
            type=ComponentType.RESISTOR,
            cx=660,
            cy=515,
            orientation="v",
            pin_nets=("n_b", "0"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r4_val,
            display_value=r4_lbl,
        ),
        ComponentSpec(
            id="R5",
            refdes="R5",
            type=ComponentType.RESISTOR,
            cx=880,
            cy=495,
            orientation="v",
            pin_nets=("n_a", "0"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r5_val,
            display_value=r5_lbl,
        ),
        ComponentSpec(
            id="G1",
            refdes="G1",
            type=ComponentType.GND,
            cx=140,
            cy=640,
            orientation="v",
            pin_nets=("0",),
        ),
    ]
    wires = [
        WireSegment(((140, 344), (140, 150), (660, 150)), "n_top"),
        WireSegment(((400, 150), (400, 229)), "n_top"),
        WireSegment(((660, 150), (660, 199)), "n_top"),
        # n_a horizontal wire crosses straight over vertical n_b wire at (660, 380).
        WireSegment(((400, 301), (400, 459)), "n_a"),
        WireSegment(((400, 380), (880, 380), (880, 459)), "n_a"),
        WireSegment(((660, 271), (660, 479)), "n_b"),
        WireSegment(((140, 416), (140, 600), (880, 600), (880, 531)), "0"),
        WireSegment(((400, 531), (400, 600)), "0"),
        WireSegment(((660, 551), (660, 600)), "0"),
        WireSegment(((140, 600), (140, 640)), "0"),
    ]
    return CircuitTemplateInstance(
        template_name="dc_bridge_with_crossover",
        analysis_mode=AnalysisMode.OP,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        components=components,
        wires=wires,
        junctions=[
            JunctionSpec(400, 150),
            JunctionSpec(400, 380),
            JunctionSpec(400, 600),
            JunctionSpec(660, 600),
        ],
        crossovers=[CrossoverSpec(660, 380, style=_pick_crossing_style(rng))],
    )


def _make_dc_multi_branch_isrc(rng: random.Random) -> CircuitTemplateInstance:
    i_val, i_lbl = rng.choice(_IDC_VALUES)
    r_vals = [rng.choice(_R_MID) for _ in range(5)]
    components = [
        ComponentSpec(
            id="I1",
            refdes="I1",
            type=ComponentType.IDC,
            cx=130,
            cy=380,
            orientation="v",
            pin_nets=("0", "n1"),
            flip_polarity=True,  # tail (bottom) = 0, head (top) = n1
            label_sides=("left", "right"),
            dc_value_si=i_val,
            display_value=i_lbl,
        ),
        ComponentSpec(
            id="R1",
            refdes="R1",
            type=ComponentType.RESISTOR,
            cx=330,
            cy=380,
            orientation="v",
            pin_nets=("n1", "0"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r_vals[0][0],
            display_value=r_vals[0][1],
        ),
        ComponentSpec(
            id="R2",
            refdes="R2",
            type=ComponentType.RESISTOR,
            cx=455,
            cy=180,
            orientation="h",
            pin_nets=("n1", "n2"),
            label_sides=("above", "below"),
            resistor_style=_pick_style(rng),
            value_si=r_vals[1][0],
            display_value=r_vals[1][1],
        ),
        ComponentSpec(
            id="R3",
            refdes="R3",
            type=ComponentType.RESISTOR,
            cx=580,
            cy=380,
            orientation="v",
            pin_nets=("n2", "0"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r_vals[2][0],
            display_value=r_vals[2][1],
        ),
        ComponentSpec(
            id="R4",
            refdes="R4",
            type=ComponentType.RESISTOR,
            cx=720,
            cy=180,
            orientation="h",
            pin_nets=("n2", "n3"),
            label_sides=("above", "below"),
            resistor_style=_pick_style(rng),
            value_si=r_vals[3][0],
            display_value=r_vals[3][1],
        ),
        ComponentSpec(
            id="R5",
            refdes="R5",
            type=ComponentType.RESISTOR,
            cx=860,
            cy=380,
            orientation="v",
            pin_nets=("n3", "0"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r_vals[4][0],
            display_value=r_vals[4][1],
        ),
        ComponentSpec(
            id="G1",
            refdes="G1",
            type=ComponentType.GND,
            cx=130,
            cy=620,
            orientation="v",
            pin_nets=("0",),
        ),
    ]
    wires = [
        WireSegment(((130, 344), (130, 180), (419, 180)), "n1"),
        WireSegment(((330, 180), (330, 344)), "n1"),
        WireSegment(((491, 180), (684, 180)), "n2"),
        WireSegment(((580, 180), (580, 344)), "n2"),
        WireSegment(((756, 180), (860, 180), (860, 344)), "n3"),
        WireSegment(((130, 416), (130, 580), (860, 580), (860, 416)), "0"),
        WireSegment(((330, 416), (330, 580)), "0"),
        WireSegment(((580, 416), (580, 580)), "0"),
        WireSegment(((130, 580), (130, 620)), "0"),
    ]
    return CircuitTemplateInstance(
        template_name="dc_multi_branch_isrc",
        analysis_mode=AnalysisMode.OP,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        components=components,
        wires=wires,
        junctions=[
            JunctionSpec(330, 180),
            JunctionSpec(580, 180),
            JunctionSpec(330, 580),
            JunctionSpec(580, 580),
        ],
        crossovers=[],
    )


def _make_ac_rc_lowpass(rng: random.Random) -> CircuitTemplateInstance:
    v_val, v_lbl = rng.choice(_VAC_VALUES)
    r_val, r_lbl = rng.choice(_R_MID)
    c_val, c_lbl = rng.choice(_C_AC)
    components = [
        ComponentSpec(
            id="V1",
            refdes="V1",
            type=ComponentType.VAC,
            cx=220,
            cy=380,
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
            cx=460,
            cy=180,
            orientation="h",
            pin_nets=("n_in", "n_out"),
            label_sides=("above", "below"),
            resistor_style=_pick_style(rng),
            value_si=r_val,
            display_value=r_lbl,
        ),
        ComponentSpec(
            id="C1",
            refdes="C1",
            type=ComponentType.CAPACITOR,
            cx=700,
            cy=380,
            orientation="v",
            pin_nets=("n_out", "0"),
            label_sides=("left", "right"),
            value_si=c_val,
            display_value=c_lbl,
        ),
        ComponentSpec(
            id="G1",
            refdes="G1",
            type=ComponentType.GND,
            cx=220,
            cy=620,
            orientation="v",
            pin_nets=("0",),
        ),
    ]
    wires = [
        WireSegment(((220, 344), (220, 180), (424, 180)), "n_in"),
        WireSegment(((496, 180), (700, 180), (700, 344)), "n_out"),
        WireSegment(((220, 416), (220, 580), (700, 580), (700, 416)), "0"),
        WireSegment(((220, 580), (220, 620)), "0"),
    ]
    return CircuitTemplateInstance(
        template_name="ac_rc_lowpass",
        analysis_mode=AnalysisMode.BOTH,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        components=components,
        wires=wires,
        junctions=[],
        crossovers=[],
    )


def _make_ac_rl_highpass(rng: random.Random) -> CircuitTemplateInstance:
    v_val, v_lbl = rng.choice(_VAC_VALUES)
    r_val, r_lbl = rng.choice(_R_LOW)
    l_val, l_lbl = rng.choice(_L_AC)
    components = [
        ComponentSpec(
            id="V1",
            refdes="V1",
            type=ComponentType.VAC,
            cx=220,
            cy=380,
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
            cx=460,
            cy=180,
            orientation="h",
            pin_nets=("n_in", "n_out"),
            label_sides=("above", "below"),
            resistor_style=_pick_style(rng),
            value_si=r_val,
            display_value=r_lbl,
        ),
        ComponentSpec(
            id="L1",
            refdes="L1",
            type=ComponentType.INDUCTOR,
            cx=700,
            cy=380,
            orientation="v",
            pin_nets=("n_out", "0"),
            label_sides=("left", "right"),
            value_si=l_val,
            display_value=l_lbl,
        ),
        ComponentSpec(
            id="G1",
            refdes="G1",
            type=ComponentType.GND,
            cx=220,
            cy=620,
            orientation="v",
            pin_nets=("0",),
        ),
    ]
    wires = [
        WireSegment(((220, 344), (220, 180), (424, 180)), "n_in"),
        WireSegment(((496, 180), (700, 180), (700, 344)), "n_out"),
        WireSegment(((220, 416), (220, 580), (700, 580), (700, 416)), "0"),
        WireSegment(((220, 580), (220, 620)), "0"),
    ]
    return CircuitTemplateInstance(
        template_name="ac_rl_highpass",
        analysis_mode=AnalysisMode.BOTH,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        components=components,
        wires=wires,
        junctions=[],
        crossovers=[],
    )


def _make_ac_rlc_bandpass(rng: random.Random) -> CircuitTemplateInstance:
    v_val, v_lbl = rng.choice(_VAC_VALUES)
    l_val, l_lbl = rng.choice(_L_AC)
    c_val, c_lbl = rng.choice(_C_AC)
    r_val, r_lbl = rng.choice(_R_LOW)
    components = [
        ComponentSpec(
            id="V1",
            refdes="V1",
            type=ComponentType.VAC,
            cx=180,
            cy=380,
            orientation="v",
            pin_nets=("n_in", "0"),
            label_sides=("left", "right"),
            dc_value_si=0.0,
            ac_mag_si=v_val,
            display_value=v_lbl,
        ),
        ComponentSpec(
            id="L1",
            refdes="L1",
            type=ComponentType.INDUCTOR,
            cx=380,
            cy=180,
            orientation="h",
            pin_nets=("n_in", "n_mid"),
            label_sides=("above", "below"),
            value_si=l_val,
            display_value=l_lbl,
        ),
        ComponentSpec(
            id="C1",
            refdes="C1",
            type=ComponentType.CAPACITOR,
            cx=600,
            cy=180,
            orientation="h",
            pin_nets=("n_mid", "n_out"),
            label_sides=("above", "below"),
            value_si=c_val,
            display_value=c_lbl,
        ),
        ComponentSpec(
            id="R1",
            refdes="R1",
            type=ComponentType.RESISTOR,
            cx=800,
            cy=380,
            orientation="v",
            pin_nets=("n_out", "0"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r_val,
            display_value=r_lbl,
        ),
        ComponentSpec(
            id="G1",
            refdes="G1",
            type=ComponentType.GND,
            cx=180,
            cy=620,
            orientation="v",
            pin_nets=("0",),
        ),
    ]
    wires = [
        WireSegment(((180, 344), (180, 180), (344, 180)), "n_in"),
        WireSegment(((416, 180), (564, 180)), "n_mid"),
        WireSegment(((636, 180), (800, 180), (800, 344)), "n_out"),
        WireSegment(((180, 416), (180, 580), (800, 580), (800, 416)), "0"),
        WireSegment(((180, 580), (180, 620)), "0"),
    ]
    return CircuitTemplateInstance(
        template_name="ac_rlc_bandpass",
        analysis_mode=AnalysisMode.BOTH,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        components=components,
        wires=wires,
        junctions=[],
        crossovers=[],
    )


def _make_ac_rlc_notch(rng: random.Random) -> CircuitTemplateInstance:
    # Parallel L||C series tank driving shunt R: DC-valid via L1 and R1, notch at 1/(2*pi*sqrt(LC)).
    v_val, v_lbl = rng.choice(_VAC_VALUES)
    l_val, l_lbl = rng.choice(_L_AC)
    c_val, c_lbl = rng.choice(_C_AC)
    r_val, r_lbl = rng.choice(_R_MID)
    components = [
        ComponentSpec(
            id="V1",
            refdes="V1",
            type=ComponentType.VAC,
            cx=180,
            cy=395,
            orientation="v",
            pin_nets=("n_in", "0"),
            label_sides=("left", "right"),
            dc_value_si=0.0,
            ac_mag_si=v_val,
            display_value=v_lbl,
        ),
        ComponentSpec(
            id="L1",
            refdes="L1",
            type=ComponentType.INDUCTOR,
            cx=490,
            cy=130,
            orientation="h",
            pin_nets=("n_in", "n_out"),
            label_sides=("above", "below"),
            value_si=l_val,
            display_value=l_lbl,
        ),
        ComponentSpec(
            id="C1",
            refdes="C1",
            type=ComponentType.CAPACITOR,
            cx=490,
            cy=290,
            orientation="h",
            pin_nets=("n_in", "n_out"),
            label_sides=("above", "below"),
            value_si=c_val,
            display_value=c_lbl,
        ),
        ComponentSpec(
            id="R1",
            refdes="R1",
            type=ComponentType.RESISTOR,
            cx=800,
            cy=395,
            orientation="v",
            pin_nets=("n_out", "0"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r_val,
            display_value=r_lbl,
        ),
        ComponentSpec(
            id="G1",
            refdes="G1",
            type=ComponentType.GND,
            cx=180,
            cy=620,
            orientation="v",
            pin_nets=("0",),
        ),
    ]
    wires = [
        WireSegment(((180, 359), (180, 210), (340, 210)), "n_in"),
        WireSegment(((340, 210), (340, 130), (454, 130)), "n_in"),
        WireSegment(((340, 210), (340, 290), (454, 290)), "n_in"),
        WireSegment(((526, 130), (640, 130), (640, 210)), "n_out"),
        WireSegment(((526, 290), (640, 290), (640, 210)), "n_out"),
        WireSegment(((640, 210), (800, 210), (800, 359)), "n_out"),
        WireSegment(((180, 431), (180, 580), (800, 580), (800, 431)), "0"),
        WireSegment(((180, 580), (180, 620)), "0"),
    ]
    return CircuitTemplateInstance(
        template_name="ac_rlc_notch",
        analysis_mode=AnalysisMode.BOTH,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        components=components,
        wires=wires,
        junctions=[JunctionSpec(340, 210), JunctionSpec(640, 210)],
        crossovers=[],
    )


def _make_ac_parallel_rlc_with_junction_and_crossover(
    rng: random.Random,
) -> CircuitTemplateInstance:
    # Genuine 4-way solder-dot junction at (330, 260) AND 4-way crossover at (710, 260).
    i_val, i_lbl = rng.choice(_IAC_VALUES)
    r1_val, r1_lbl = rng.choice(_R_MID)
    r2_val, r2_lbl = rng.choice(_R_LOW)
    r3_val, r3_lbl = rng.choice(_R_MID)
    l1_val, l1_lbl = rng.choice(_L_AC)
    c1_val, c1_lbl = rng.choice(_C_AC)

    components = [
        ComponentSpec(
            id="I1",
            refdes="I1",
            type=ComponentType.IAC,
            cx=130,
            cy=420,
            orientation="v",
            pin_nets=("0", "n_in"),
            flip_polarity=True,  # tail (bottom) = 0, head (top) = n_in
            label_sides=("left", "right"),
            dc_value_si=0.0,
            ac_mag_si=i_val,
            display_value=i_lbl,
        ),
        ComponentSpec(
            id="R1",
            refdes="R1",
            type=ComponentType.RESISTOR,
            cx=330,
            cy=420,
            orientation="v",
            pin_nets=("n_in", "0"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r1_val,
            display_value=r1_lbl,
        ),
        ComponentSpec(
            id="R2",
            refdes="R2",
            type=ComponentType.RESISTOR,
            cx=510,
            cy=110,
            orientation="h",
            pin_nets=("n_in", "n_aux"),
            label_sides=("above", "below"),
            resistor_style=_pick_style(rng),
            value_si=r2_val,
            display_value=r2_lbl,
        ),
        ComponentSpec(
            id="L1",
            refdes="L1",
            type=ComponentType.INDUCTOR,
            cx=530,
            cy=420,
            orientation="v",
            pin_nets=("n_in", "0"),
            label_sides=("left", "right"),
            value_si=l1_val,
            display_value=l1_lbl,
        ),
        ComponentSpec(
            id="R3",
            refdes="R3",
            type=ComponentType.RESISTOR,
            cx=710,
            cy=420,
            orientation="v",
            pin_nets=("n_aux", "0"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r3_val,
            display_value=r3_lbl,
        ),
        ComponentSpec(
            id="C1",
            refdes="C1",
            type=ComponentType.CAPACITOR,
            cx=890,
            cy=420,
            orientation="v",
            pin_nets=("n_in", "0"),
            label_sides=("left", "right"),
            value_si=c1_val,
            display_value=c1_lbl,
        ),
        ComponentSpec(
            id="G1",
            refdes="G1",
            type=ComponentType.GND,
            cx=130,
            cy=620,
            orientation="v",
            pin_nets=("0",),
        ),
    ]
    wires = [
        # Main n_in horizontal bus crosses vertical n_aux wire at (710, 260).
        WireSegment(((130, 384), (130, 260), (890, 260), (890, 384)), "n_in"),
        WireSegment(((330, 260), (330, 384)), "n_in"),
        WireSegment(((530, 260), (530, 384)), "n_in"),
        WireSegment(((330, 260), (330, 110), (474, 110)), "n_in"),
        # n_aux passes vertically down straight through crossover (710, 260) to R3.
        WireSegment(((546, 110), (710, 110), (710, 384)), "n_aux"),
        WireSegment(((130, 456), (130, 580), (890, 580), (890, 456)), "0"),
        WireSegment(((330, 456), (330, 580)), "0"),
        WireSegment(((530, 456), (530, 580)), "0"),
        WireSegment(((710, 456), (710, 580)), "0"),
        WireSegment(((130, 580), (130, 620)), "0"),
    ]
    return CircuitTemplateInstance(
        template_name="ac_parallel_rlc_with_junction_and_crossover",
        analysis_mode=AnalysisMode.BOTH,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        components=components,
        wires=wires,
        junctions=[
            JunctionSpec(330, 260),  # 4-way solder-dot junction
            JunctionSpec(530, 260),
            JunctionSpec(330, 580),
            JunctionSpec(530, 580),
            JunctionSpec(710, 580),
        ],
        crossovers=[CrossoverSpec(710, 260, style=_pick_crossing_style(rng))],
    )


def _make_ac_shunt_rl_isrc_crossover(rng: random.Random) -> CircuitTemplateInstance:
    """Train-only AC current-source RLC circuit with vertical inductor and crossover."""
    i_val, i_lbl = rng.choice(_IAC_VALUES)
    l1_val, l1_lbl = rng.choice(_L_AC)
    r1_val, r1_lbl = rng.choice(_R_LOW)
    r2_val, r2_lbl = rng.choice(_R_MID)
    c1_val, c1_lbl = rng.choice(_C_AC)

    components = [
        ComponentSpec(
            id="I1",
            refdes="I1",
            type=ComponentType.IAC,
            cx=140,
            cy=410,
            orientation="v",
            pin_nets=("0", "n_in"),
            flip_polarity=True,  # tail (bottom) = 0, head (top) = n_in
            label_sides=("left", "right"),
            dc_value_si=0.0,
            ac_mag_si=i_val,
            display_value=i_lbl,
        ),
        ComponentSpec(
            id="R1",
            refdes="R1",
            type=ComponentType.RESISTOR,
            cx=350,
            cy=140,
            orientation="h",
            pin_nets=("n_in", "n_mid"),
            label_sides=("above", "below"),
            resistor_style=_pick_style(rng),
            value_si=r1_val,
            display_value=r1_lbl,
        ),
        ComponentSpec(
            id="L1",
            refdes="L1",
            type=ComponentType.INDUCTOR,
            cx=360,
            cy=410,
            orientation="v",
            pin_nets=("n_in", "0"),
            label_sides=("left", "right"),
            value_si=l1_val,
            display_value=l1_lbl,
        ),
        ComponentSpec(
            id="R2",
            refdes="R2",
            type=ComponentType.RESISTOR,
            cx=600,
            cy=410,
            orientation="v",
            pin_nets=("n_mid", "0"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r2_val,
            display_value=r2_lbl,
        ),
        ComponentSpec(
            id="C1",
            refdes="C1",
            type=ComponentType.CAPACITOR,
            cx=820,
            cy=410,
            orientation="v",
            pin_nets=("n_in", "0"),
            label_sides=("left", "right"),
            value_si=c1_val,
            display_value=c1_lbl,
        ),
        ComponentSpec(
            id="G1",
            refdes="G1",
            type=ComponentType.GND,
            cx=140,
            cy=630,
            orientation="v",
            pin_nets=("0",),
        ),
    ]
    wires = [
        # Main n_in horizontal bus crosses vertical n_mid drop at (600, 270).
        WireSegment(((140, 374), (140, 270), (820, 270), (820, 374)), "n_in"),
        WireSegment(((140, 270), (140, 140), (314, 140)), "n_in"),
        WireSegment(((360, 270), (360, 374)), "n_in"),
        WireSegment(((386, 140), (600, 140), (600, 374)), "n_mid"),
        WireSegment(((140, 446), (140, 580), (820, 580), (820, 446)), "0"),
        WireSegment(((360, 446), (360, 580)), "0"),
        WireSegment(((600, 446), (600, 580)), "0"),
        WireSegment(((140, 580), (140, 630)), "0"),
    ]
    return CircuitTemplateInstance(
        template_name="ac_shunt_rl_isrc_crossover",
        analysis_mode=AnalysisMode.BOTH,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        components=components,
        wires=wires,
        junctions=[
            JunctionSpec(140, 270),
            JunctionSpec(360, 270),
            JunctionSpec(360, 580),
            JunctionSpec(600, 580),
        ],
        crossovers=[CrossoverSpec(600, 270, style=_pick_crossing_style(rng))],
    )


def _make_dc_rl_two_branch_crossover(rng: random.Random) -> CircuitTemplateInstance:
    """Train-only DC voltage-source RL network with two vertical inductors and crossover."""
    v_val, v_lbl = rng.choice(_VDC_VALUES)
    r1_val, r1_lbl = rng.choice(_R_LOW)
    r2_val, r2_lbl = rng.choice(_R_HIGH)
    r3_val, r3_lbl = rng.choice(_R_MID)
    r4_val, r4_lbl = rng.choice(_R_MID)
    l1_val, l1_lbl = rng.choice(_L_VALUES)
    l2_val, l2_lbl = rng.choice(_L_VALUES)

    components = [
        ComponentSpec(
            id="V1",
            refdes="V1",
            type=ComponentType.VDC,
            cx=140,
            cy=400,
            orientation="v",
            pin_nets=("n_src", "0"),
            label_sides=("left", "right"),
            dc_value_si=v_val,
            display_value=v_lbl,
        ),
        ComponentSpec(
            id="R1",
            refdes="R1",
            type=ComponentType.RESISTOR,
            cx=290,
            cy=160,
            orientation="h",
            pin_nets=("n_src", "n_a"),
            label_sides=("above", "below"),
            resistor_style=_pick_style(rng),
            value_si=r1_val,
            display_value=r1_lbl,
        ),
        ComponentSpec(
            id="R3",
            refdes="R3",
            type=ComponentType.RESISTOR,
            cx=585,
            cy=160,
            orientation="h",
            pin_nets=("n_a", "n_c"),
            label_sides=("above", "below"),
            resistor_style=_pick_style(rng),
            value_si=r3_val,
            display_value=r3_lbl,
        ),
        ComponentSpec(
            id="L1",
            refdes="L1",
            type=ComponentType.INDUCTOR,
            cx=460,
            cy=280,
            orientation="v",
            pin_nets=("n_a", "n_b"),
            label_sides=("left", "right"),
            value_si=l1_val,
            display_value=l1_lbl,
        ),
        ComponentSpec(
            id="R2",
            refdes="R2",
            type=ComponentType.RESISTOR,
            cx=460,
            cy=495,
            orientation="v",
            pin_nets=("n_b", "0"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r2_val,
            display_value=r2_lbl,
        ),
        ComponentSpec(
            id="L2",
            refdes="L2",
            type=ComponentType.INDUCTOR,
            cx=695,
            cy=495,
            orientation="v",
            pin_nets=("n_c", "0"),
            label_sides=("left", "right"),
            value_si=l2_val,
            display_value=l2_lbl,
        ),
        ComponentSpec(
            id="R4",
            refdes="R4",
            type=ComponentType.RESISTOR,
            cx=885,
            cy=495,
            orientation="v",
            pin_nets=("n_b", "0"),
            label_sides=("left", "right"),
            resistor_style=_pick_style(rng),
            value_si=r4_val,
            display_value=r4_lbl,
        ),
        ComponentSpec(
            id="G1",
            refdes="G1",
            type=ComponentType.GND,
            cx=140,
            cy=640,
            orientation="v",
            pin_nets=("0",),
        ),
    ]
    wires = [
        WireSegment(((140, 364), (140, 160), (254, 160)), "n_src"),
        WireSegment(((326, 160), (549, 160)), "n_a"),
        WireSegment(((460, 160), (460, 244)), "n_a"),
        # n_b horizontal branch crosses vertical n_c drop at (695, 390).
        WireSegment(((460, 316), (460, 459)), "n_b"),
        WireSegment(((460, 390), (885, 390), (885, 459)), "n_b"),
        WireSegment(((621, 160), (695, 160), (695, 459)), "n_c"),
        WireSegment(((140, 436), (140, 600), (885, 600), (885, 531)), "0"),
        WireSegment(((460, 531), (460, 600)), "0"),
        WireSegment(((695, 531), (695, 600)), "0"),
        WireSegment(((140, 600), (140, 640)), "0"),
    ]
    return CircuitTemplateInstance(
        template_name="dc_rl_two_branch_crossover",
        analysis_mode=AnalysisMode.OP,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        components=components,
        wires=wires,
        junctions=[
            JunctionSpec(460, 160),
            JunctionSpec(460, 390),
            JunctionSpec(460, 600),
            JunctionSpec(695, 600),
        ],
        crossovers=[CrossoverSpec(695, 390, style=_pick_crossing_style(rng))],
    )


TemplateBuilder = Callable[[random.Random], CircuitTemplateInstance]

RLC_TEMPLATES: dict[str, TemplateBuilder] = {
    "dc_divider": _make_dc_divider,
    "dc_bridge_with_crossover": _make_dc_bridge_with_crossover,
    "dc_multi_branch_isrc": _make_dc_multi_branch_isrc,
    "dc_rl_two_branch_crossover": _make_dc_rl_two_branch_crossover,
    "ac_rc_lowpass": _make_ac_rc_lowpass,
    "ac_rl_highpass": _make_ac_rl_highpass,
    "ac_rlc_bandpass": _make_ac_rlc_bandpass,
    "ac_rlc_notch": _make_ac_rlc_notch,
    "ac_shunt_rl_isrc_crossover": _make_ac_shunt_rl_isrc_crossover,
    "ac_parallel_rlc_with_junction_and_crossover": (
        _make_ac_parallel_rlc_with_junction_and_crossover
    ),
}


def build_template(template_name: str, rng: random.Random) -> CircuitTemplateInstance:
    """Instantiate a named parametric RLC template using ``rng``."""
    builder = RLC_TEMPLATES.get(template_name)
    if builder is None:
        valid = ", ".join(sorted(RLC_TEMPLATES.keys()))
        raise ValueError(f"Unknown template {template_name!r}; expected one of: {valid}.")
    return builder(rng)


__all__ = [
    "CANVAS_HEIGHT",
    "CANVAS_WIDTH",
    "CROSS_HALF_HOP",
    "CROSS_HALF_PLUS",
    "JUNCTION_HALF",
    "RLC_TEMPLATES",
    "CircuitTemplateInstance",
    "ComponentSpec",
    "CrossoverSpec",
    "JunctionSpec",
    "WireSegment",
    "build_template",
    "component_bbox_and_ports",
]
