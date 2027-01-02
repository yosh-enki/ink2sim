"""TDD unit tests for Track R Physics-Guided Neuro-Symbolic Refiner (ERC-in-the-Loop)."""

from __future__ import annotations

import numpy as np
import pytest

from ink2sim.domain.analysis import AnalysisMode
from ink2sim.domain.ir import (
    CircuitIR,
    ComponentNode,
    ComponentParams,
    NetNode,
    PinBinding,
    SchematicPlacement,
    SketchGeometry,
    TextDetection,
)
from ink2sim.domain.registry import ComponentType
from ink2sim.pipeline.config import PipelineConfig
from ink2sim.ports.stages import NormalizedImage, RawDetection, RefinementContext, RefinerPort
from ink2sim.runtime.manifest import ENGINEERING_CHARSET
from ink2sim.stages.association.grammar import score_component_conditioned_grammar
from ink2sim.stages.ocr.parseq_ocr import ParseqOcrAdapter, decode_parseq_logits_grammar_beam
from ink2sim.stages.refine.physics_refiner import PhysicsGuidedRefiner
from ink2sim.stages.spice.erc import StaticPhysicsErcValidator


def _make_resistor(
    comp_id: str,
    p0_net: str | None,
    p1_net: str | None,
    bbox: tuple[float, float, float, float],
    ports: list[tuple[float, float]],
    value_si: float = 1000.0,
) -> ComponentNode:
    return ComponentNode(
        id=comp_id,
        type=ComponentType.RESISTOR,
        refdes=comp_id,
        sketch_geometry=SketchGeometry(bbox=bbox, port_coords=ports, confidence=0.95),
        schematic_layout=SchematicPlacement(gx=0, gy=0),
        pins=[
            PinBinding(slot="p0", net_id=p0_net),
            PinBinding(slot="p1", net_id=p1_net),
        ],
        params=ComponentParams(value_si=value_si, display_value=f"{value_si:g}Ω"),
    )


def _make_vdc(
    comp_id: str,
    pos_net: str | None,
    neg_net: str | None,
    bbox: tuple[float, float, float, float],
    ports: list[tuple[float, float]],
    dc_v: float = 5.0,
) -> ComponentNode:
    return ComponentNode(
        id=comp_id,
        type=ComponentType.VDC,
        refdes=comp_id,
        sketch_geometry=SketchGeometry(bbox=bbox, port_coords=ports, confidence=0.95),
        schematic_layout=SchematicPlacement(gx=0, gy=0),
        pins=[
            PinBinding(slot="pos", net_id=pos_net),
            PinBinding(slot="neg", net_id=neg_net),
        ],
        params=ComponentParams(dc_value_si=dc_v, value_si=dc_v, display_value=f"{dc_v:g}V"),
    )


def _make_gnd(
    comp_id: str,
    net_id: str | None,
    bbox: tuple[float, float, float, float],
    port: tuple[float, float],
) -> ComponentNode:
    return ComponentNode(
        id=comp_id,
        type=ComponentType.GND,
        refdes=comp_id,
        sketch_geometry=SketchGeometry(bbox=bbox, port_coords=[port], confidence=0.95),
        schematic_layout=SchematicPlacement(gx=0, gy=0),
        pins=[PinBinding(slot="p0", net_id=net_id)],
    )


def test_physics_guided_refiner_satisfies_refiner_port_and_noop_when_erc_passes() -> None:
    refiner = PhysicsGuidedRefiner(enable_r1_dangling_trace=True, r1_tau_path=0.35)
    assert isinstance(refiner, RefinerPort)

    ir = CircuitIR(
        image_size=(200, 200),
        components=[
            _make_vdc("V1", "N1", "0", (10, 50, 40, 110), [(25, 50), (25, 110)]),
            _make_resistor("R1", "N1", "0", (100, 50, 130, 110), [(115, 50), (115, 110)]),
            _make_gnd("G1", "0", (15, 120, 35, 140), (25, 120)),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="N1")],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(
        unet_prob=np.zeros((200, 200), dtype=np.float32),
        wire_cc_labels=np.zeros((200, 200), dtype=np.int32),
        cc_id_to_net_id={},
        blocked_mask=np.zeros((200, 200), dtype=bool),
        pin_coords={},
        analysis_mode=AnalysisMode.OP,
        erc_validator=erc,
    )
    refined = refiner.refine(ir, context=ctx)
    assert refined.model_dump() == ir.model_dump()


def test_r1_connects_unconnected_pin_across_faint_prob_bridge() -> None:
    """R1 traces from an unconnected pin across faint ink (prob=0.42) to target wire CC."""
    h, w = 160, 220
    cc_labels = np.zeros((h, w), dtype=np.int32)
    prob = np.full((h, w), 0.01, dtype=np.float32)

    # Top wire CC 1 (N1) ends at x=80; R1.p0 sits unconnected at (110, 40).
    cc_labels[39:42, 20:81] = 1
    prob[39:42, 20:81] = 0.90
    # Faint pencil stroke connecting x=81..110 (below hysteresis threshold, above tau=0.35).
    prob[39:42, 81:112] = 0.42

    # Bottom ground wire CC 2 ("0")
    cc_labels[119:122, 20:130] = 2
    prob[119:122, 20:130] = 0.90

    ir = CircuitIR(
        image_size=(w, h),
        components=[
            _make_vdc("V1", "N1", "0", (10, 40, 30, 120), [(20, 40), (20, 120)]),
            _make_resistor("R1", None, "0", (110, 40, 140, 120), [(110, 40), (125, 120)]),
            _make_gnd("G1", "0", (10, 125, 30, 145), (20, 125)),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="N1")],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(
        unet_prob=prob,
        wire_cc_labels=cc_labels,
        cc_id_to_net_id={1: "N1", 2: "0"},
        blocked_mask=np.zeros((h, w), dtype=bool),
        pin_coords={
            ("V1", "pos"): (20.0, 40.0),
            ("V1", "neg"): (20.0, 120.0),
            ("R1", "p0"): (110.0, 40.0),
            ("R1", "p1"): (125.0, 120.0),
            ("G1", "p0"): (20.0, 125.0),
        },
        analysis_mode=AnalysisMode.OP,
        erc_validator=erc,
    )

    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=True,
        r1_tau_path=0.35,
        r1_max_radius_px=60,
    )
    refined = refiner.refine(ir, context=ctx)
    r1 = next(c for c in refined.components if c.id == "R1")
    assert r1.pins[0].net_id == "N1"
    _, post_erc = erc.validate(refined, analysis_mode=AnalysisMode.OP)
    assert post_erc.passed is True


def test_r1_merges_two_degree1_wire_stubs_across_faint_break() -> None:
    """R1 traces from a degree-1 wire stub across a faint gap to merge with the other half."""
    h, w = 160, 240
    cc_labels = np.zeros((h, w), dtype=np.int32)
    prob = np.full((h, w), 0.01, dtype=np.float32)

    # Left stub CC 1 (N1, deg 1: V1.pos) x=20..90; right stub CC 2 (N2, deg 1: R1.p0) x=120..180.
    cc_labels[39:42, 20:91] = 1
    prob[39:42, 20:91] = 0.92
    cc_labels[39:42, 120:181] = 2
    prob[39:42, 120:181] = 0.92
    # Faint pencil gap x=91..120
    prob[39:42, 91:120] = 0.40

    # Ground wire CC 3 ("0")
    cc_labels[119:122, 20:181] = 3
    prob[119:122, 20:181] = 0.92

    ir = CircuitIR(
        image_size=(w, h),
        components=[
            _make_vdc("V1", "N1", "0", (10, 40, 30, 120), [(20, 40), (20, 120)]),
            _make_resistor("R1", "N2", "0", (170, 40, 190, 120), [(180, 40), (180, 120)]),
            _make_gnd("G1", "0", (10, 125, 30, 145), (20, 125)),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="N1"), NetNode(id="N2")],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(
        unet_prob=prob,
        wire_cc_labels=cc_labels,
        cc_id_to_net_id={1: "N1", 2: "N2", 3: "0"},
        blocked_mask=np.zeros((h, w), dtype=bool),
        pin_coords={
            ("V1", "pos"): (20.0, 40.0),
            ("V1", "neg"): (20.0, 120.0),
            ("R1", "p0"): (180.0, 40.0),
            ("R1", "p1"): (180.0, 120.0),
            ("G1", "p0"): (20.0, 125.0),
        },
        analysis_mode=AnalysisMode.OP,
        erc_validator=erc,
    )

    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=True,
        r1_tau_path=0.35,
        r1_max_radius_px=60,
    )
    refined = refiner.refine(ir, context=ctx)
    v1 = next(c for c in refined.components if c.id == "V1")
    r1 = next(c for c in refined.components if c.id == "R1")
    assert v1.pins[0].net_id == r1.pins[0].net_id
    assert v1.pins[0].net_id != "0"
    _, post_erc = erc.validate(refined, analysis_mode=AnalysisMode.OP)
    assert post_erc.passed is True


def test_r1_refuses_connection_when_no_ink_evidence_exists() -> None:
    """Zero-hallucination: pure background gap (prob=0.02) MUST stay DANGLING_PIN."""
    h, w = 160, 220
    cc_labels = np.zeros((h, w), dtype=np.int32)
    prob = np.full((h, w), 0.02, dtype=np.float32)

    cc_labels[39:42, 20:81] = 1
    prob[39:42, 20:81] = 0.90
    cc_labels[119:122, 20:130] = 2
    prob[119:122, 20:130] = 0.90

    ir = CircuitIR(
        image_size=(w, h),
        components=[
            _make_vdc("V1", "N1", "0", (10, 40, 30, 120), [(20, 40), (20, 120)]),
            _make_resistor("R1", None, "0", (110, 40, 140, 120), [(110, 40), (125, 120)]),
            _make_gnd("G1", "0", (10, 125, 30, 145), (20, 125)),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="N1")],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(
        unet_prob=prob,
        wire_cc_labels=cc_labels,
        cc_id_to_net_id={1: "N1", 2: "0"},
        blocked_mask=np.zeros((h, w), dtype=bool),
        pin_coords={("R1", "p0"): (110.0, 40.0)},
        analysis_mode=AnalysisMode.OP,
        erc_validator=erc,
    )

    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=True,
        r1_tau_path=0.35,
        r1_max_radius_px=60,
    )
    refined = refiner.refine(ir, context=ctx)
    r1 = next(c for c in refined.components if c.id == "R1")
    assert r1.pins[0].net_id is None
    _, post_erc = erc.validate(refined, analysis_mode=AnalysisMode.OP)
    assert post_erc.passed is False
    assert any(d.code == "DANGLING_PIN" for d in post_erc.diagnostics)


def test_r1_never_self_shorts_component_pins() -> None:
    """R1 MUST NOT connect R1.p0 to R1.p1's net ('0'), even with strong ink right beside it."""
    h, w = 160, 220
    cc_labels = np.zeros((h, w), dtype=np.int32)
    prob = np.full((h, w), 0.01, dtype=np.float32)

    # Ground wire CC 2 ("0") is right near R1.p0 with high prob, while N1 is far with no ink.
    cc_labels[45:48, 95:130] = 2
    prob[40:48, 105:115] = 0.80
    cc_labels[119:122, 20:130] = 2
    prob[119:122, 20:130] = 0.90

    ir = CircuitIR(
        image_size=(w, h),
        components=[
            _make_vdc("V1", "N1", "0", (10, 40, 30, 120), [(20, 40), (20, 120)]),
            _make_resistor("R1", None, "0", (105, 40, 135, 120), [(110, 40), (125, 120)]),
            _make_gnd("G1", "0", (10, 125, 30, 145), (20, 125)),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="N1")],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(
        unet_prob=prob,
        wire_cc_labels=cc_labels,
        cc_id_to_net_id={2: "0"},
        blocked_mask=np.zeros((h, w), dtype=bool),
        pin_coords={("R1", "p0"): (110.0, 40.0), ("R1", "p1"): (125.0, 120.0)},
        analysis_mode=AnalysisMode.OP,
        erc_validator=erc,
    )

    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=True,
        r1_tau_path=0.25,
        r1_max_radius_px=60,
    )
    refined = refiner.refine(ir, context=ctx)
    r1 = next(c for c in refined.components if c.id == "R1")
    assert r1.pins[0].net_id is None


def test_r1_respects_blocked_mask_for_component_and_crossover_barriers() -> None:
    """R1 MUST NOT trace through a blocked region (e.g., component interior or crossover box)."""
    h, w = 120, 200
    cc_labels = np.zeros((h, w), dtype=np.int32)
    prob = np.full((h, w), 0.01, dtype=np.float32)
    blocked = np.zeros((h, w), dtype=bool)

    cc_labels[59:62, 20:70] = 1
    prob[59:62, 20:115] = 0.85
    # Tall vertical barrier blocking x=80..95 across the full search radius.
    blocked[:, 80:96] = True

    ir = CircuitIR(
        image_size=(w, h),
        components=[
            _make_vdc("V1", "N1", "0", (10, 60, 30, 100), [(20, 60), (20, 100)]),
            _make_resistor("R1", None, "0", (110, 60, 140, 100), [(110, 60), (125, 100)]),
            _make_gnd("G1", "0", (10, 102, 30, 118), (20, 102)),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="N1")],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(
        unet_prob=prob,
        wire_cc_labels=cc_labels,
        cc_id_to_net_id={1: "N1"},
        blocked_mask=blocked,
        pin_coords={("R1", "p0"): (110.0, 60.0)},
        analysis_mode=AnalysisMode.OP,
        erc_validator=erc,
    )

    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=True,
        r1_tau_path=0.30,
        r1_max_radius_px=60,
    )
    refined = refiner.refine(ir, context=ctx)
    r1 = next(c for c in refined.components if c.id == "R1")
    assert r1.pins[0].net_id is None


def test_r1_does_not_inflate_gap_prob_via_unassigned_wire_fragment() -> None:
    """Gap mean probability must be averaged strictly over non-CC bridged pixels."""
    h, w = 120, 220
    cc_labels = np.zeros((h, w), dtype=np.int32)
    prob = np.full((h, w), 0.01, dtype=np.float32)

    # Target net CC 1 at x=20..40
    cc_labels[59:62, 20:41] = 1
    prob[59:62, 20:41] = 0.95
    # Pure white gap x=41..55 (15px, prob=0.01)
    # Unassigned wire CC 99 (no net!) at x=56..110 (55px, prob=0.99) touching pin at (110, 60)
    cc_labels[59:62, 56:112] = 99
    prob[59:62, 56:112] = 0.99

    ir = CircuitIR(
        image_size=(w, h),
        components=[
            _make_vdc("V1", "N1", "0", (10, 60, 30, 100), [(20, 60), (20, 100)]),
            _make_resistor("R1", None, "0", (110, 60, 140, 100), [(110, 60), (125, 100)]),
            _make_gnd("G1", "0", (10, 102, 30, 118), (20, 102)),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="N1")],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(
        unet_prob=prob,
        wire_cc_labels=cc_labels,
        cc_id_to_net_id={1: "N1"},  # CC 99 is unassigned!
        blocked_mask=np.zeros((h, w), dtype=bool),
        pin_coords={("R1", "p0"): (110.0, 60.0)},
        analysis_mode=AnalysisMode.OP,
        erc_validator=erc,
    )

    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=True,
        r1_tau_path=0.35,
        r1_max_radius_px=100,
    )
    refined = refiner.refine(ir, context=ctx)
    r1 = next(c for c in refined.components if c.id == "R1")
    # Mean gap prob over x=41..55 is 0.01 < 0.35 -> MUST refuse!
    assert r1.pins[0].net_id is None


def test_pipeline_config_validates_r1_refiner_parameters() -> None:
    cfg = PipelineConfig()
    assert cfg.refiner_r1_dangling_trace is True
    assert cfg.refiner_r1_tau_path == pytest.approx(0.10)
    assert cfg.refiner_r1_max_radius_px == 80

    with pytest.raises(ValueError):
        PipelineConfig(refiner_r1_tau_path=1.5)
    with pytest.raises(ValueError):
        PipelineConfig(refiner_r1_max_radius_px=0)


def _make_inductor(
    comp_id: str,
    p0_net: str | None,
    p1_net: str | None,
    bbox: tuple[float, float, float, float],
    value_si: float | None = None,
) -> ComponentNode:
    return ComponentNode(
        id=comp_id,
        type=ComponentType.INDUCTOR,
        refdes=comp_id,
        sketch_geometry=SketchGeometry(bbox=bbox, port_coords=[], confidence=0.95),
        schematic_layout=SchematicPlacement(gx=0, gy=0),
        pins=[
            PinBinding(slot="p0", net_id=p0_net),
            PinBinding(slot="p1", net_id=p1_net),
        ],
        params=ComponentParams(value_si=value_si),
    )


def _make_vac(
    comp_id: str,
    p0_net: str | None,
    p1_net: str | None,
    bbox: tuple[float, float, float, float],
    ac_mag_si: float | None = None,
) -> ComponentNode:
    return ComponentNode(
        id=comp_id,
        type=ComponentType.VAC,
        refdes=comp_id,
        sketch_geometry=SketchGeometry(bbox=bbox, port_coords=[], confidence=0.95),
        schematic_layout=SchematicPlacement(gx=0, gy=0),
        pins=[
            PinBinding(slot="p0", net_id=p0_net),
            PinBinding(slot="p1", net_id=p1_net),
        ],
        params=ComponentParams(ac_mag_si=ac_mag_si),
    )


def test_component_conditioned_grammar_enforces_unit_and_ac_semantics() -> None:
    assert score_component_conditioned_grammar("22mH", ComponentType.INDUCTOR) == 1.0
    assert score_component_conditioned_grammar("22mF", ComponentType.INDUCTOR) == 0.0
    assert score_component_conditioned_grammar("L1", ComponentType.INDUCTOR) == 0.0
    assert score_component_conditioned_grammar("220", ComponentType.INDUCTOR) == 0.0
    assert score_component_conditioned_grammar("100nF", ComponentType.CAPACITOR) == 1.0
    assert score_component_conditioned_grammar("100", ComponentType.CAPACITOR) == 0.0
    assert score_component_conditioned_grammar("10k", ComponentType.RESISTOR) == 1.0
    assert score_component_conditioned_grammar("10V AC", ComponentType.VAC, require_ac=True) == 1.0
    assert score_component_conditioned_grammar("10V DC", ComponentType.VAC, require_ac=True) == 0.0
    assert score_component_conditioned_grammar("XYZ", ComponentType.RESISTOR) == 0.0


def test_parseq_ocr_adapter_exposes_saved_logits_and_charset() -> None:
    charset = ENGINEERING_CHARSET
    vocab_size = 1 + len(charset) + 2
    char_to_id = {ch: idx + 1 for idx, ch in enumerate(charset)}

    logits_22mf = np.full((6, vocab_size), -5.0, dtype=np.float32)
    logits_22mf[0, char_to_id["2"]] = 8.0
    logits_22mf[1, char_to_id["2"]] = 8.0
    logits_22mf[2, char_to_id["m"]] = 8.0
    logits_22mf[3, char_to_id["F"]] = 5.0
    logits_22mf[3, char_to_id["H"]] = 4.9
    logits_22mf[4:, 0] = 8.0

    class _DummyInput:
        name = "input"

    class _FixedSession:
        def get_inputs(self) -> list[_DummyInput]:
            return [_DummyInput()]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def run(self, output_names: object, feed_dict: dict[str, np.ndarray]) -> list[np.ndarray]:
            del output_names
            n = feed_dict["input"].shape[0]
            return [np.repeat(logits_22mf[None, :, :], n, axis=0)]

    rgb = np.full((100, 160, 3), 240, dtype=np.uint8)
    gray = np.full((100, 160), 240, dtype=np.uint8)
    norm = NormalizedImage(
        rgb_u8=rgb, gray_u8=gray, original_size=(160, 100), scale_factor=1.0, exif_applied=False
    )
    det = RawDetection(type=ComponentType.TEXT, bbox=(20.0, 20.0, 100.0, 50.0))

    adapter = ParseqOcrAdapter(session=_FixedSession(), decode_mode="grammar_beam")
    res = adapter.recognize(norm, [det])
    assert len(res.texts) == 1
    assert res.texts[0].raw_text == "22mF"
    assert res.charset == charset
    assert 0 in res.logits_by_text_idx
    assert res.logits_by_text_idx[0][0].shape == (6, vocab_size)

    # Conditioned beam on INDUCTOR flips '22mF' -> '22mH' directly from saved logits.
    redecoded = decode_parseq_logits_grammar_beam(
        res.logits_by_text_idx[0][0][None, :, :],
        res.charset,
        eos_id=0,
        beam_width=10,
        grammar_bonus=2.0,
        component_hint=ComponentType.INDUCTOR,
    )
    assert redecoded[0][0] == "22mH"


def test_r2_recovers_missing_inductor_value_and_ac_stimulus_without_hallucination() -> None:
    charset = ENGINEERING_CHARSET
    vocab_size = 1 + len(charset) + 2
    char_to_id = {ch: idx + 1 for idx, ch in enumerate(charset)}

    # Unresolved text near L1: top raw is '22mm' (-0.8), runner-up '22mF' (-2.5), '22mH' (-2.55).
    l1_logits = np.full((6, vocab_size), -6.0, dtype=np.float32)
    l1_logits[0, char_to_id["2"]] = 8.0
    l1_logits[1, char_to_id["2"]] = 8.0
    l1_logits[2, char_to_id["m"]] = 8.0
    l1_logits[3, char_to_id["m"]] = 5.5
    l1_logits[3, char_to_id["F"]] = 4.5
    l1_logits[3, char_to_id["H"]] = 4.45
    l1_logits[4:, 0] = 8.0

    # Unresolved text near V1 (vac): top raw is '10NAAC', runner-up '10V AC'.
    v1_logits = np.full((8, vocab_size), -6.0, dtype=np.float32)
    v1_logits[0, char_to_id["1"]] = 8.0
    v1_logits[1, char_to_id["0"]] = 8.0
    v1_logits[2, char_to_id["N"]] = 5.0
    v1_logits[2, char_to_id["V"]] = 4.6
    v1_logits[3, char_to_id["A"]] = 5.0
    v1_logits[3, char_to_id[" "]] = 4.6
    v1_logits[4, char_to_id["A"]] = 8.0
    v1_logits[5, char_to_id["C"]] = 8.0
    v1_logits[6:, 0] = 8.0

    # High-confidence garbage near R2 (missing value) -> MUST remain refused!
    garbage_logits = np.full((6, vocab_size), -6.0, dtype=np.float32)
    garbage_logits[0, char_to_id["X"]] = 10.0
    garbage_logits[1, char_to_id["Y"]] = 10.0
    garbage_logits[2, char_to_id["Z"]] = 10.0
    garbage_logits[3:, 0] = 10.0

    ut_l1 = TextDetection(raw_text="22mF", bbox=(115.0, 20.0, 155.0, 42.0), confidence=0.75)
    ut_v1 = TextDetection(raw_text="10NAAC", bbox=(45.0, 60.0, 95.0, 82.0), confidence=0.65)
    ut_r2 = TextDetection(raw_text="XYZ", bbox=(215.0, 20.0, 255.0, 42.0), confidence=0.99)

    ir = CircuitIR(
        image_size=(300, 200),
        components=[
            _make_vac("V1", "N1", "0", (10, 50, 40, 110), ac_mag_si=None),
            _make_inductor("L1", "N1", "N2", (100, 50, 140, 90), value_si=None),
            _make_resistor("R2", "N2", "0", (200, 50, 240, 110), [], value_si=1000.0),
            _make_gnd("G1", "0", (15, 120, 35, 140), (25, 120)),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="N1"), NetNode(id="N2")],
        unresolved_texts=[ut_l1, ut_v1, ut_r2],
    )
    # Also test refusal when R2 is missing a value and only garbage 'XYZ' is nearby.
    ir.components[2].params.value_si = None

    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(
        ocr_logits_by_bbox={
            ut_l1.bbox: [l1_logits],
            ut_v1.bbox: [v1_logits],
            ut_r2.bbox: [garbage_logits],
        },
        ocr_charset=charset,
        analysis_mode=AnalysisMode.AC,
        erc_validator=erc,
    )
    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=False,
        enable_r2_conditioned_ocr=True,
        r2_beam_width=15,
        r2_grammar_bonus=2.0,
    )
    refined = refiner.refine(ir, context=ctx)
    v1 = next(c for c in refined.components if c.id == "V1")
    l1 = next(c for c in refined.components if c.id == "L1")
    r2 = next(c for c in refined.components if c.id == "R2")

    assert l1.params.value_si == pytest.approx(22e-3)
    assert l1.params.raw_ocr == "22mH"
    assert v1.params.ac_mag_si == pytest.approx(10.0)
    assert v1.params.raw_ocr == "10V AC"
    # Garbage near R2 MUST stay refused!
    assert r2.params.value_si is None
    assert [u.raw_text for u in refined.unresolved_texts] == ["XYZ"]


def test_pipeline_config_validates_r2_refiner_parameters() -> None:
    cfg = PipelineConfig()
    assert cfg.refiner_r2_conditioned_ocr is False
    assert cfg.refiner_r2_beam_width >= 1
    assert cfg.refiner_r2_grammar_bonus >= 0.0

    with pytest.raises(ValueError):
        PipelineConfig(refiner_r2_beam_width=0)
    with pytest.raises(ValueError):
        PipelineConfig(refiner_r2_grammar_bonus=-0.5)
