"""TDD unit tests for Track R Physics-Guided Neuro-Symbolic Refiner (ERC-in-the-Loop)."""

from __future__ import annotations

import numpy as np
import pytest

from ink2sim.domain.analysis import AnalysisMode
from ink2sim.domain.ir import (
    CircuitIR,
    ComponentNode,
    ComponentParams,
    ErcDiagnostic,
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


def test_r3_prunes_lower_support_overlapping_ghost_with_missing_value() -> None:
    """R3 prunes a lower-support overlapping ghost box implicated in MISSING_VALUE."""
    real_r1 = _make_resistor("R1", "N1", "0", (100, 50, 160, 90), [(100, 70), (160, 70)], 1000.0)
    assert real_r1.sketch_geometry is not None
    real_r1.sketch_geometry.confidence = 0.85

    # Overlapping ghost (IoU > 0.70) missing value -> lower joint support even with higher raw conf.
    ghost_r2 = ComponentNode(
        id="R2",
        type=ComponentType.RESISTOR,
        refdes="R2",
        sketch_geometry=SketchGeometry(
            bbox=(104, 52, 164, 92), port_coords=[(104, 72), (164, 72)], confidence=0.90
        ),
        schematic_layout=SchematicPlacement(gx=0, gy=0),
        pins=[PinBinding(slot="p0", net_id="N1"), PinBinding(slot="p1", net_id="0")],
        params=ComponentParams(value_si=None),
    )

    ir = CircuitIR(
        image_size=(240, 180),
        components=[
            _make_vdc("V1", "N1", "0", (10, 50, 40, 110), [(25, 50), (25, 110)]),
            real_r1,
            ghost_r2,
            _make_gnd("G1", "0", (15, 120, 35, 140), (25, 120)),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="N1")],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(analysis_mode=AnalysisMode.OP, erc_validator=erc)
    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=False,
        enable_r3_duplicate_prune=True,
        r3_overlap_iou=0.45,
    )
    refined = refiner.refine(ir, context=ctx)
    comp_ids = [c.id for c in refined.components]
    assert "R1" in comp_ids
    assert "R2" not in comp_ids
    _, post_erc = erc.validate(refined, analysis_mode=AnalysisMode.OP)
    assert post_erc.passed is True


def test_r3_prunes_self_shorted_overlapping_ghost_even_when_erc_warning_only() -> None:
    """R3 prunes a self-shorted passive ghost overlapping a healthy resistor (warning trigger)."""
    real_r1 = _make_resistor("R1", "N1", "0", (100, 50, 160, 90), [(100, 70), (160, 70)], 1000.0)
    ghost_r2 = _make_resistor("R2", "N1", "N1", (102, 50, 162, 90), [(102, 70), (162, 70)], 1000.0)
    assert real_r1.sketch_geometry is not None and ghost_r2.sketch_geometry is not None
    real_r1.sketch_geometry.confidence = 0.85
    ghost_r2.sketch_geometry.confidence = 0.88

    ir = CircuitIR(
        image_size=(240, 180),
        components=[
            _make_vdc("V1", "N1", "0", (10, 50, 40, 110), [(25, 50), (25, 110)]),
            real_r1,
            ghost_r2,
            _make_gnd("G1", "0", (15, 120, 35, 140), (25, 120)),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="N1")],
    )
    erc = StaticPhysicsErcValidator()
    # Passive self-short is warning-only, so initial ERC passes with a warning.
    _, pre_erc = erc.validate(ir, analysis_mode=AnalysisMode.OP)
    assert pre_erc.passed is True
    assert any(d.code == "SELF_SHORTED_COMPONENT" for d in pre_erc.diagnostics)

    ctx = RefinementContext(analysis_mode=AnalysisMode.OP, erc_validator=erc)
    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=False,
        enable_r3_duplicate_prune=True,
        r3_overlap_iou=0.45,
    )
    refined = refiner.refine(ir, context=ctx)
    comp_ids = [c.id for c in refined.components]
    assert "R1" in comp_ids
    assert "R2" not in comp_ids
    _, post_erc = erc.validate(refined, analysis_mode=AnalysisMode.OP)
    assert not any(d.code == "SELF_SHORTED_COMPONENT" for d in post_erc.diagnostics)


def test_r3_prunes_duplicate_voltage_source_resolving_voltage_source_loop() -> None:
    """R3 prunes a lower-support overlapping duplicate VDC causing VOLTAGE_SOURCE_LOOP."""
    real_v1 = _make_vdc("V1", "N1", "0", (10, 50, 50, 110), [(30, 50), (30, 110)], dc_v=5.0)
    ghost_v2 = _make_vdc("V2", "N1", "0", (12, 52, 52, 112), [(32, 52), (32, 112)], dc_v=5.0)
    assert real_v1.sketch_geometry is not None and ghost_v2.sketch_geometry is not None
    real_v1.sketch_geometry.confidence = 0.92
    ghost_v2.sketch_geometry.confidence = 0.62

    ir = CircuitIR(
        image_size=(240, 180),
        components=[
            real_v1,
            ghost_v2,
            _make_resistor("R1", "N1", "0", (110, 50, 150, 110), [(130, 50), (130, 110)], 1000.0),
            _make_gnd("G1", "0", (15, 120, 35, 140), (25, 120)),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="N1")],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(analysis_mode=AnalysisMode.OP, erc_validator=erc)
    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=False,
        enable_r3_duplicate_prune=True,
        r3_overlap_iou=0.45,
    )
    refined = refiner.refine(ir, context=ctx)
    comp_ids = [c.id for c in refined.components]
    assert "V1" in comp_ids
    assert "V2" not in comp_ids
    _, post_erc = erc.validate(refined, analysis_mode=AnalysisMode.OP)
    assert post_erc.passed is True


def test_r3_never_prunes_unsupported_symbol_even_when_overlapping_error() -> None:
    """Refusal-safe invariant: R3 MUST NEVER prune an unsupported_symbol detection."""
    real_r1 = _make_resistor("R1", "N1", "0", (100, 50, 160, 90), [(100, 70), (160, 70)], 1000.0)
    real_r1.params.value_si = None  # Triggers MISSING_VALUE while overlapping unsupported_symbol
    unsupported = ComponentNode(
        id="U1",
        type=ComponentType.UNSUPPORTED_SYMBOL,
        refdes="U1",
        sketch_geometry=SketchGeometry(bbox=(102, 52, 162, 92), port_coords=[], confidence=0.40),
        schematic_layout=SchematicPlacement(gx=0, gy=0),
        pins=[],
    )

    ir = CircuitIR(
        image_size=(240, 180),
        components=[
            _make_vdc("V1", "N1", "0", (10, 50, 40, 110), [(25, 50), (25, 110)]),
            real_r1,
            unsupported,
            _make_gnd("G1", "0", (15, 120, 35, 140), (25, 120)),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="N1")],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(analysis_mode=AnalysisMode.OP, erc_validator=erc)
    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=False,
        enable_r3_duplicate_prune=True,
        r3_overlap_iou=0.45,
    )
    refined = refiner.refine(ir, context=ctx)
    comp_ids = [c.id for c in refined.components]
    assert "U1" in comp_ids
    assert "R1" in comp_ids
    _, post_erc = erc.validate(refined, analysis_mode=AnalysisMode.OP)
    assert post_erc.passed is False
    assert any(d.code == "UNSUPPORTED_COMPONENT_TYPE" for d in post_erc.diagnostics)


def test_r3_refuses_to_prune_without_trigger_error_or_below_iou_threshold() -> None:
    """R3 does nothing when overlapping boxes have no trigger ERC error or IoU < threshold."""
    # Case A: Overlapping healthy resistors (IoU > 0.70), NO trigger ERC error (only an
    # unrelated MISSING_VALUE on a non-overlapping inductor L1).
    r1 = _make_resistor("R1", "N1", "0", (100, 50, 160, 90), [(100, 70), (160, 70)], 1000.0)
    r2 = _make_resistor("R2", "N1", "0", (104, 52, 164, 92), [(104, 72), (164, 72)], 2000.0)
    # Case B: L1 has MISSING_VALUE but overlaps R1 with IoU = 0.0 (< 0.45).
    l1 = _make_inductor("L1", "N1", "0", (180, 50, 220, 90), value_si=None)

    ir = CircuitIR(
        image_size=(260, 180),
        components=[
            _make_vdc("V1", "N1", "0", (10, 50, 40, 110), [(25, 50), (25, 110)]),
            r1,
            r2,
            l1,
            _make_gnd("G1", "0", (15, 120, 35, 140), (25, 120)),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="N1")],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(analysis_mode=AnalysisMode.OP, erc_validator=erc)
    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=False,
        enable_r3_duplicate_prune=True,
        r3_overlap_iou=0.45,
    )
    refined = refiner.refine(ir, context=ctx)
    assert [c.id for c in refined.components] == ["V1", "R1", "R2", "L1", "G1"]


def test_r3_never_prunes_both_boxes_in_overlapping_pair() -> None:
    """When two overlapping boxes have identical error & support, exactly one survives."""
    r1 = _make_resistor("R1", "N1", "0", (100, 50, 160, 90), [(100, 70), (160, 70)], 1000.0)
    r2 = _make_resistor("R2", "N1", "0", (100, 50, 160, 90), [(100, 70), (160, 70)], 1000.0)
    r1.params.value_si = None
    r2.params.value_si = None

    ir = CircuitIR(
        image_size=(240, 180),
        components=[
            _make_vdc("V1", "N1", "0", (10, 50, 40, 110), [(25, 50), (25, 110)]),
            r1,
            r2,
            _make_gnd("G1", "0", (15, 120, 35, 140), (25, 120)),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="N1")],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(analysis_mode=AnalysisMode.OP, erc_validator=erc)
    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=False,
        enable_r3_duplicate_prune=True,
        r3_overlap_iou=0.45,
    )
    refined = refiner.refine(ir, context=ctx)
    remaining_resistors = [c.id for c in refined.components if c.type == ComponentType.RESISTOR]
    assert len(remaining_resistors) == 1


def test_pipeline_config_validates_r3_refiner_parameters() -> None:
    cfg = PipelineConfig()
    assert cfg.refiner_r3_duplicate_prune is False
    assert cfg.refiner_r3_overlap_iou == pytest.approx(0.45)

    with pytest.raises(ValueError):
        PipelineConfig(refiner_r3_overlap_iou=1.2)
    with pytest.raises(ValueError):
        PipelineConfig(refiner_r3_overlap_iou=-0.1)


def _make_capacitor(
    comp_id: str,
    p0_net: str | None,
    p1_net: str | None,
    bbox: tuple[float, float, float, float],
    value_si: float = 1e-6,
) -> ComponentNode:
    return ComponentNode(
        id=comp_id,
        type=ComponentType.CAPACITOR,
        refdes=comp_id,
        sketch_geometry=SketchGeometry(bbox=bbox, port_coords=[], confidence=0.95),
        schematic_layout=SchematicPlacement(gx=0, gy=0),
        pins=[
            PinBinding(slot="p0", net_id=p0_net),
            PinBinding(slot="p1", net_id=p1_net),
        ],
        params=ComponentParams(value_si=value_si, display_value=f"{value_si:g}F"),
    )


def _build_r4_crossing_canvas(
    *,
    with_solder_dot: bool,
    dot_radius: int = 6,
    wire_half_w: int = 1,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Build a synthetic 160x200 crossing canvas centered at (100, 80) with cleared CC box."""
    h, w = 160, 200
    cx, cy = 100, 80
    box = (float(cx - 12), float(cy - 12), float(cx + 12), float(cy + 12))

    prob = np.full((h, w), 0.01, dtype=np.float32)
    # Horizontal wire y=cy (net A) and vertical wire x=cx (net B).
    prob[cy - wire_half_w : cy + wire_half_w + 1, 20:180] = 0.92
    prob[20:140, cx - wire_half_w : cx + wire_half_w + 1] = 0.92
    if with_solder_dot:
        yy, xx = np.ogrid[:h, :w]
        in_dot = (xx - cx) ** 2 + (yy - cy) ** 2 <= dot_radius**2
        prob[in_dot] = 0.95

    # Wire CC labels outside the cleared crossing box (matching WireCcTopologyBuilder).
    cc_labels = np.zeros((h, w), dtype=np.int32)
    cc_labels[cy - wire_half_w : cy + wire_half_w + 1, 20 : cx - 12] = 1
    cc_labels[cy - wire_half_w : cy + wire_half_w + 1, cx + 12 : 180] = 2
    cc_labels[20 : cy - 12, cx - wire_half_w : cx + wire_half_w + 1] = 3
    cc_labels[cy + 12 : 140, cx - wire_half_w : cx + wire_half_w + 1] = 4
    return prob, cc_labels, box


def test_r4_merges_ambiguous_crossing_with_solder_dot_resolving_no_dc_path() -> None:
    """R4 converts AMBIGUOUS_CROSSING -> junction when a clear solder dot resolves NO_DC_PATH."""
    prob, cc_labels, cross_box = _build_r4_crossing_canvas(with_solder_dot=True, dot_radius=6)

    # Floating capacitive island N2 (between C1 and C2) has NO_DC_PATH_TO_GROUND.
    # Crossing at cross_box separates N2 (horizontal, CC 1/2) from ground "0" (vertical, CC 3/4)
    # via resistor R1 on N3: merging N2 with N1 (DC-connected to ground via V1) resolves NO_DC_PATH.
    ir = CircuitIR(
        image_size=(200, 160),
        components=[
            _make_vdc("V1", "N1", "0", (10, 40, 30, 120), [(20, 40), (20, 120)], dc_v=5.0),
            _make_capacitor("C1", "N1", "N2", (40, 40, 70, 60), value_si=1e-6),
            _make_capacitor("C2", "N2", "0", (140, 40, 170, 60), value_si=1e-6),
            _make_resistor("R1", "N3", "0", (140, 100, 170, 120), [(140, 110), (170, 110)], 1000.0),
            _make_resistor("R2", "N1", "N3", (40, 100, 70, 120), [(40, 110), (70, 110)], 1000.0),
            _make_gnd("G1", "0", (10, 125, 30, 145), (20, 125)),
        ],
        nets=[
            NetNode(id="0", is_ground=True),
            NetNode(id="N1"),
            NetNode(id="N2"),
            NetNode(id="N3"),
        ],
        diagnostics=[
            ErcDiagnostic(
                code="AMBIGUOUS_CROSSING",
                severity="warning",
                message="Unmarked 4-branch wire crossing at (100.0, 80.0).",
                bbox=cross_box,
            )
        ],
    )
    erc = StaticPhysicsErcValidator()
    _, pre_erc = erc.validate(ir, analysis_mode=AnalysisMode.OP)
    assert pre_erc.passed is False
    assert any(d.code == "NO_DC_PATH_TO_GROUND" for d in pre_erc.diagnostics)

    ctx = RefinementContext(
        unet_prob=prob,
        wire_cc_labels=cc_labels,
        cc_id_to_net_id={1: "N2", 2: "N2", 3: "N3", 4: "N3"},
        analysis_mode=AnalysisMode.OP,
        erc_validator=erc,
    )
    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=False,
        enable_r4_crossing_recheck=True,
        r4_dot_prob_threshold=0.70,
        r4_dot_fill_ratio=0.55,
    )
    refined = refiner.refine(ir, context=ctx)
    c1 = next(c for c in refined.components if c.id == "C1")
    r1 = next(c for c in refined.components if c.id == "R1")
    assert c1.pins[1].net_id == r1.pins[0].net_id
    assert not any(d.code == "AMBIGUOUS_CROSSING" for d in refined.diagnostics)
    _, post_erc = erc.validate(refined, analysis_mode=AnalysisMode.OP)
    assert post_erc.passed is True


def test_r4_refuses_merge_on_clean_thin_plus_crossover_zero_false_merges() -> None:
    """Zero false merges: thin clean '+' intersection without solder dot MUST stay unmerged."""
    prob, cc_labels, cross_box = _build_r4_crossing_canvas(with_solder_dot=False, wire_half_w=1)

    ir = CircuitIR(
        image_size=(200, 160),
        components=[
            _make_vdc("V1", "N1", "0", (10, 40, 30, 120), [(20, 40), (20, 120)], dc_v=5.0),
            _make_capacitor("C1", "N1", "N2", (40, 40, 70, 60), value_si=1e-6),
            _make_capacitor("C2", "N2", "0", (140, 40, 170, 60), value_si=1e-6),
            _make_resistor("R1", "N3", "0", (140, 100, 170, 120), [(140, 110), (170, 110)], 1000.0),
            _make_resistor("R2", "N1", "N3", (40, 100, 70, 120), [(40, 110), (70, 110)], 1000.0),
            _make_gnd("G1", "0", (10, 125, 30, 145), (20, 125)),
        ],
        nets=[
            NetNode(id="0", is_ground=True),
            NetNode(id="N1"),
            NetNode(id="N2"),
            NetNode(id="N3"),
        ],
        diagnostics=[
            ErcDiagnostic(
                code="AMBIGUOUS_CROSSING",
                severity="warning",
                message="Unmarked 4-branch wire crossing at (100.0, 80.0).",
                bbox=cross_box,
            )
        ],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(
        unet_prob=prob,
        wire_cc_labels=cc_labels,
        cc_id_to_net_id={1: "N2", 2: "N2", 3: "N3", 4: "N3"},
        analysis_mode=AnalysisMode.OP,
        erc_validator=erc,
    )
    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=False,
        enable_r4_crossing_recheck=True,
        r4_dot_prob_threshold=0.70,
        r4_dot_fill_ratio=0.55,
    )
    refined = refiner.refine(ir, context=ctx)
    c1 = next(c for c in refined.components if c.id == "C1")
    r1 = next(c for c in refined.components if c.id == "R1")
    assert c1.pins[1].net_id == "N2"
    assert r1.pins[0].net_id == "N3"
    assert any(d.code == "AMBIGUOUS_CROSSING" for d in refined.diagnostics)


def test_r4_refuses_merge_when_no_dc_path_or_vloop_error_is_absent() -> None:
    """R4 does NOT merge even with a solder dot if neither NO_DC_PATH nor VLOOP is present."""
    prob, cc_labels, cross_box = _build_r4_crossing_canvas(with_solder_dot=True, dot_radius=6)

    # ERC fails only due to MISSING_VALUE on R2 (no NO_DC_PATH_TO_GROUND, no VOLTAGE_SOURCE_LOOP).
    r2 = _make_resistor("R2", "N2", "0", (140, 100, 170, 120), [(140, 110), (170, 110)], 1000.0)
    r2.params.value_si = None
    ir = CircuitIR(
        image_size=(200, 160),
        components=[
            _make_vdc("V1", "N1", "0", (10, 40, 30, 120), [(20, 40), (20, 120)], dc_v=5.0),
            _make_resistor("R1", "N1", "N2", (40, 40, 70, 60), [(40, 50), (70, 50)], 1000.0),
            r2,
            _make_gnd("G1", "0", (10, 125, 30, 145), (20, 125)),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="N1"), NetNode(id="N2")],
        diagnostics=[
            ErcDiagnostic(
                code="AMBIGUOUS_CROSSING",
                severity="warning",
                message="Unmarked 4-branch wire crossing at (100.0, 80.0).",
                bbox=cross_box,
            )
        ],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(
        unet_prob=prob,
        wire_cc_labels=cc_labels,
        cc_id_to_net_id={1: "N1", 2: "N1", 3: "N2", 4: "N2"},
        analysis_mode=AnalysisMode.OP,
        erc_validator=erc,
    )
    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=False,
        enable_r4_crossing_recheck=True,
        r4_dot_prob_threshold=0.70,
        r4_dot_fill_ratio=0.55,
    )
    refined = refiner.refine(ir, context=ctx)
    r1 = next(c for c in refined.components if c.id == "R1")
    assert r1.pins[0].net_id == "N1"
    assert r1.pins[1].net_id == "N2"


def test_r4_refuses_merge_if_it_would_introduce_voltage_source_loop() -> None:
    """Physics safety: R4 refuses a solder-dot merge that would create a VOLTAGE_SOURCE_LOOP."""
    prob, cc_labels, cross_box = _build_r4_crossing_canvas(with_solder_dot=True, dot_radius=6)

    # V1 is across N1-0; V2 is across N2-0 (Wait: V2 gives N2 a DC path unless V2 is across N2-N3
    # where N2 & N3 are isolated behind C1, C2).
    # Setup:
    # - V1 (N1 -> 0), V2 (N2 -> 0) wait -> if V2 is N2 -> N3 and N2, N3 are floating behind C1,
    #   merging N2 with N1 AND having V2(N2 -> 0) creates parallel V1/V2 loop!
    # Even simpler: V1(N1 -> 0), L1(N1 -> N2) wait L1 is DC-conductive.
    # Use: V1(N1 -> 0), C1(N1 -> N2), C2(N2 -> 0) [so N2 has NO_DC_PATH_TO_GROUND],
    # plus V2(N2 -> 0)? Wait V2 connects N2 to 0 (DC conductive!).
    # Instead: V1(N1 -> 0), V2(N2 -> N3), C1(N1 -> N2), C2(N3 -> 0) -> BOTH N2 and N3 have
    # NO_DC_PATH_TO_GROUND. Now add L1(N1 -> N3)?? No, L1 would ground N3.
    # Add V1(N1 -> 0), V2(N2 -> 0) wait -> we need N2 floating AND merging N2<->N1 creates a VLOOP
    # OR merging N3<->N1 creates a VLOOP while N2 is floating!
    # YES:
    # - N4 is floating behind C1(N1 -> N4) and C2(N4 -> 0) -> NO_DC_PATH_TO_GROUND on N4!
    # - V1(N1 -> 0) and V2(N3 -> 0) with R_load(N3 -> 0) -> valid, NO loop yet.
    # - Crossing is between N1 and N3! Merging N1 with N3 shorts V1 and V2 in parallel -> VLOOP!
    ir = CircuitIR(
        image_size=(200, 160),
        components=[
            _make_vdc("V1", "N1", "0", (10, 40, 30, 120), [(20, 40), (20, 120)], dc_v=5.0),
            _make_vdc("V2", "N3", "0", (160, 40, 180, 120), [(170, 40), (170, 120)], dc_v=3.3),
            _make_resistor("R1", "N3", "0", (130, 100, 155, 120), [(130, 110), (155, 110)], 1000.0),
            _make_capacitor("C1", "N1", "N4", (40, 40, 70, 60), value_si=1e-6),
            _make_capacitor("C2", "N4", "0", (80, 40, 110, 60), value_si=1e-6),
            _make_gnd("G1", "0", (10, 125, 30, 145), (20, 125)),
        ],
        nets=[
            NetNode(id="0", is_ground=True),
            NetNode(id="N1"),
            NetNode(id="N3"),
            NetNode(id="N4"),
        ],
        diagnostics=[
            ErcDiagnostic(
                code="AMBIGUOUS_CROSSING",
                severity="warning",
                message="Unmarked 4-branch wire crossing at (100.0, 80.0).",
                bbox=cross_box,
            )
        ],
    )
    erc = StaticPhysicsErcValidator()
    _, pre_erc = erc.validate(ir, analysis_mode=AnalysisMode.OP)
    assert any(d.code == "NO_DC_PATH_TO_GROUND" for d in pre_erc.diagnostics)
    assert not any(d.code == "VOLTAGE_SOURCE_LOOP" for d in pre_erc.diagnostics)

    ctx = RefinementContext(
        unet_prob=prob,
        wire_cc_labels=cc_labels,
        cc_id_to_net_id={1: "N1", 2: "N1", 3: "N3", 4: "N3"},
        analysis_mode=AnalysisMode.OP,
        erc_validator=erc,
    )
    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=False,
        enable_r4_crossing_recheck=True,
        r4_dot_prob_threshold=0.70,
        r4_dot_fill_ratio=0.55,
    )
    refined = refiner.refine(ir, context=ctx)
    v1 = next(c for c in refined.components if c.id == "V1")
    v2 = next(c for c in refined.components if c.id == "V2")
    assert v1.pins[0].net_id == "N1"
    assert v2.pins[0].net_id == "N3"
    _, post_erc = erc.validate(refined, analysis_mode=AnalysisMode.OP)
    assert not any(d.code == "VOLTAGE_SOURCE_LOOP" for d in post_erc.diagnostics)


def test_pipeline_config_validates_r4_refiner_parameters() -> None:
    cfg = PipelineConfig()
    assert cfg.refiner_r4_crossing_recheck is False
    assert cfg.refiner_r4_dot_prob_threshold == pytest.approx(0.70)
    assert cfg.refiner_r4_dot_fill_ratio == pytest.approx(0.55)

    with pytest.raises(ValueError):
        PipelineConfig(refiner_r4_dot_prob_threshold=1.5)
    with pytest.raises(ValueError):
        PipelineConfig(refiner_r4_dot_fill_ratio=-0.2)


def test_r4_refuses_merge_on_thick_plus_crossover_without_solder_dot() -> None:
    """Even a 5px-thick '+' crossing without a circular solder-dot bulge MUST stay unmerged."""
    prob, cc_labels, cross_box = _build_r4_crossing_canvas(with_solder_dot=False, wire_half_w=2)

    ir = CircuitIR(
        image_size=(200, 160),
        components=[
            _make_vdc("V1", "N1", "0", (10, 40, 30, 120), [(20, 40), (20, 120)], dc_v=5.0),
            _make_capacitor("C1", "N1", "N2", (40, 40, 70, 60), value_si=1e-6),
            _make_capacitor("C2", "N2", "0", (140, 40, 170, 60), value_si=1e-6),
            _make_resistor("R1", "N3", "0", (140, 100, 170, 120), [(140, 110), (170, 110)], 1000.0),
            _make_resistor("R2", "N1", "N3", (40, 100, 70, 120), [(40, 110), (70, 110)], 1000.0),
            _make_gnd("G1", "0", (10, 125, 30, 145), (20, 125)),
        ],
        nets=[
            NetNode(id="0", is_ground=True),
            NetNode(id="N1"),
            NetNode(id="N2"),
            NetNode(id="N3"),
        ],
        diagnostics=[
            ErcDiagnostic(
                code="AMBIGUOUS_CROSSING",
                severity="warning",
                message="Unmarked 4-branch wire crossing at (100.0, 80.0).",
                bbox=cross_box,
            )
        ],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(
        unet_prob=prob,
        wire_cc_labels=cc_labels,
        cc_id_to_net_id={1: "N2", 2: "N2", 3: "N3", 4: "N3"},
        analysis_mode=AnalysisMode.OP,
        erc_validator=erc,
    )
    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=False,
        enable_r4_crossing_recheck=True,
        r4_dot_prob_threshold=0.70,
        r4_dot_fill_ratio=0.55,
    )
    refined = refiner.refine(ir, context=ctx)
    c1 = next(c for c in refined.components if c.id == "C1")
    r1 = next(c for c in refined.components if c.id == "R1")
    assert c1.pins[1].net_id == "N2"
    assert r1.pins[0].net_id == "N3"


def test_r4_supports_grayscale_ink_fallback_when_unet_prob_is_absent() -> None:
    """When unet_prob is None (Classical IP mode), R4 falls back to dark-ink blob in gray_u8."""
    prob, cc_labels, cross_box = _build_r4_crossing_canvas(with_solder_dot=True, dot_radius=6)
    # Convert prob canvas to bright paper (240) with dark ink (30) strokes + solder dot.
    gray_u8 = np.where(prob >= 0.5, 30, 240).astype(np.uint8)

    ir = CircuitIR(
        image_size=(200, 160),
        components=[
            _make_vdc("V1", "N1", "0", (10, 40, 30, 120), [(20, 40), (20, 120)], dc_v=5.0),
            _make_capacitor("C1", "N1", "N2", (40, 40, 70, 60), value_si=1e-6),
            _make_capacitor("C2", "N2", "0", (140, 40, 170, 60), value_si=1e-6),
            _make_resistor("R1", "N3", "0", (140, 100, 170, 120), [(140, 110), (170, 110)], 1000.0),
            _make_resistor("R2", "N1", "N3", (40, 100, 70, 120), [(40, 110), (70, 110)], 1000.0),
            _make_gnd("G1", "0", (10, 125, 30, 145), (20, 125)),
        ],
        nets=[
            NetNode(id="0", is_ground=True),
            NetNode(id="N1"),
            NetNode(id="N2"),
            NetNode(id="N3"),
        ],
        diagnostics=[
            ErcDiagnostic(
                code="AMBIGUOUS_CROSSING",
                severity="warning",
                message="Unmarked 4-branch wire crossing at (100.0, 80.0).",
                bbox=cross_box,
            )
        ],
    )
    erc = StaticPhysicsErcValidator()
    ctx = RefinementContext(
        unet_prob=None,
        gray_u8=gray_u8,
        wire_cc_labels=cc_labels,
        cc_id_to_net_id={1: "N2", 2: "N2", 3: "N3", 4: "N3"},
        analysis_mode=AnalysisMode.OP,
        erc_validator=erc,
    )
    refiner = PhysicsGuidedRefiner(
        enable_r1_dangling_trace=False,
        enable_r4_crossing_recheck=True,
        r4_dot_prob_threshold=0.70,
        r4_dot_fill_ratio=0.55,
    )
    refined = refiner.refine(ir, context=ctx)
    c1 = next(c for c in refined.components if c.id == "C1")
    r1 = next(c for c in refined.components if c.id == "R1")
    assert c1.pins[1].net_id == r1.pins[0].net_id
    _, post_erc = erc.validate(refined, analysis_mode=AnalysisMode.OP)
    assert post_erc.passed is True
